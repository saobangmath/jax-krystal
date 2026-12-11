"""Pure-JAX sampling kernels for lifted Simulated Tempering.

One ST *sweep* moves every particle twice:

1. :func:`rw_metropolis` — random-walk MH inside the particle's current level.
2. :func:`ladder_jump` — one lifted MH jump ``I → I + V`` using the flow.

Both kernels act on a **single** particle. :func:`st_sweep` ``vmap``s them over
the whole ensemble. Kernels take:

- :class:`~krystal.tempering.context.STContext` — unchanging pipeline settings
- :class:`~krystal.tempering.context.SweepInputs` — frozen arrays for this
  ``implement`` (stacked flow params, ``λ``, Cholesky of ``local_cov``)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax, random
from jax.random import Key

from krystal.tempering.constants import RW_MH_OPTIMAL_SCALE
from krystal.tempering.context import STContext, SweepInputs


def rw_metropolis(
    key: Key, x: Array, level: Array, ctx: STContext, sweep: SweepInputs
) -> Array:
    """Run ``ctx.n_local`` random-walk MH steps targeting ``π_level``.

    Proposal: ``x' = x + (2.38 / √d) · chol @ ε`` with ``ε ~ N(0, I)`` and
    ``Σ_level = chol cholᵀ``, i.e. ``N(x, (2.38² / d) Σ_level)``. The proposal
    is symmetric, so the MH ratio is just ``π_level(x') / π_level(x)``.
    """
    dim = x.shape[-1]
    scale = RW_MH_OPTIMAL_SCALE / jnp.sqrt(dim)
    chol = sweep.cov_chols[level]

    def one_step(x: Array, step_key: Key) -> tuple[Array, None]:
        noise_key, accept_key = random.split(step_key)
        proposal = x + scale * (chol @ random.normal(noise_key, x.shape))
        beta = sweep.betas[level]
        log_alpha = (
            ctx.log_prob(beta, proposal[None, :])[0]
            - ctx.log_prob(beta, x[None, :])[0]
        )
        accept = jnp.log(random.uniform(accept_key)) < log_alpha
        return jnp.where(accept, proposal, x), None

    x, _ = lax.scan(one_step, x, random.split(key, ctx.n_local))
    return x


def ladder_jump(
    key: Key,
    x: Array,
    level: Array,
    direction: Array,
    ctx: STContext,
    sweep: SweepInputs,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Lifted MH jump from ``level`` to ``level + direction``.

    The flow is the proposal: going up uses ``forward`` of edge ``level``,
    going down uses ``inverse`` of edge ``level - 1``. Accept with probability
    ``min(1, exp(log_alpha))``, where::

        log_alpha = log λ_t + log π_t(y) - log λ_i - log π_i(x) + log|det J|

    On accept the particle moves and keeps its direction. On reject, or when
    the target level is off the ladder, it stays put and ``direction`` flips.

    Returns ``(x, level, direction, accept, edge, attempted)`` where
    ``attempted`` is false for boundary reflections (not counted toward edge
    acceptance rates) and ``edge`` is the bridge index ``0 … n_levels-2``.
    """
    target = level + direction
    off_ladder = (target < 0) | (target > ctx.n_levels - 1)
    target = jnp.clip(target, 0, ctx.n_levels - 1)  # keep indexing valid when off_ladder

    going_up = direction > 0
    edge = jnp.where(going_up, level, target)  # bridge between level and target
    edge = jnp.clip(edge, 0, ctx.n_levels - 2)
    params = jax.tree.map(lambda p: p[edge], sweep.stacked_params)

    # ``going_up`` is traced under ``vmap``, so evaluate both maps and select.
    y_up, log_det_up = ctx.flow.forward(params, x[None, :])
    y_down, log_det_down = ctx.flow.inverse(params, x[None, :])
    y = jnp.where(going_up, y_up[0], y_down[0])
    log_det = jnp.where(going_up, log_det_up[0], log_det_down[0])

    log_alpha = (
        sweep.log_lambda[target]
        + ctx.log_prob(sweep.betas[target], y[None, :])[0]
        - sweep.log_lambda[level]
        - ctx.log_prob(sweep.betas[level], x[None, :])[0]
        + log_det
    )
    attempted = ~off_ladder
    accept = attempted & (jnp.log(random.uniform(key)) < log_alpha)

    new_x = jnp.where(accept, y, x)
    new_level = jnp.where(accept, target, level)
    new_direction = jnp.where(accept, direction, -direction).astype(direction.dtype)
    return (
        new_x,
        new_level,
        new_direction,
        accept.astype(jnp.int32),
        edge.astype(jnp.int32),
        attempted.astype(jnp.int32),
    )


def refresh_level0(
    key: Key,
    x: Array,
    levels: Array,
    directions: Array,
    scale: float,
) -> tuple[Key, Array, Array]:
    """Regenerate every particle currently at level 0.

    Those particles are replaced by an independent ``N(0, scale² I)`` draw and
    their lift direction is set to ``+1``. Other particles are unchanged.
    ``x`` has shape ``(n, dim)``.
    """
    key, sub = random.split(key)
    draw = scale * random.normal(sub, x.shape, dtype=x.dtype)
    at_zero = levels == 0
    x = jnp.where(at_zero[:, None], draw, x)
    directions = jnp.where(at_zero, jnp.ones_like(directions), directions)
    return key, x, directions


def st_sweep(
    key: Key,
    x: Array,
    levels: Array,
    directions: Array,
    ctx: STContext,
    sweep: SweepInputs,
) -> tuple[Key, Array, Array, Array, Array, Array, Array]:
    """One ST sweep over all particles (``vmap`` of RW then ladder jump).

    Returns
    ``(key, x, levels, directions, level_counts, edge_attempts, edge_accepts)``
    where ``level_counts`` has shape ``(n_levels,)`` and the edge counts have shape
    ``(n_levels - 1,)``.
    """
    key, sweep_key = random.split(key)
    particle_keys = random.split(sweep_key, x.shape[0])
    n_edges = ctx.n_levels - 1

    def one_particle(
        particle_key: Key, x: Array, level: Array, direction: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        rw_key, jump_key = random.split(particle_key)
        x = rw_metropolis(rw_key, x, level, ctx, sweep)
        return ladder_jump(jump_key, x, level, direction, ctx, sweep)

    x, levels, directions, accept, edge, attempted = jax.vmap(one_particle)(
        particle_keys, x, levels, directions
    )
    level_counts = jnp.bincount(levels, length=ctx.n_levels)
    edge_attempts = jnp.bincount(edge, weights=attempted, length=n_edges)
    edge_accepts = jnp.bincount(edge, weights=accept, length=n_edges)
    return key, x, levels, directions, level_counts, edge_attempts, edge_accepts
