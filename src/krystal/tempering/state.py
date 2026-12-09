"""Pipeline state: ensemble + flow / weight parameters for Simulated Tempering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax import Array
from jax.random import Key
from jax.tree_util import register_pytree_node_class


@register_pytree_node_class
@dataclass
class Trainable:
    """A learnable pytree paired with its Optax optimizer state."""

    params: Any
    """Parameter pytree (e.g. flow weights or ``beta_logits``)."""

    opt_state: Any
    """Optax state matching ``params``."""

    def tree_flatten(self):
        return (self.params, self.opt_state), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


@register_pytree_node_class
@dataclass
class LocalCovState:
    """Per-level Welford stats and the derived RW proposal covariance.

    Fixed-size summaries only — no particle history. ``cov`` is
    ``M2 / (n - 1) + ridge`` when ``n >= 2``, otherwise ``I``.
    """

    n: Array
    """Sample count per level, shape ``(n_levels,)``."""

    mean: Array
    """Running mean per level, shape ``(n_levels, dim)``."""

    m2: Array
    """Sum of squared deviations ``M2`` per level, shape ``(n_levels, dim, dim)``."""

    cov: Array
    """Proposal covariance ``Σ`` per level, shape ``(n_levels, dim, dim)``."""

    @classmethod
    def init(cls, n_levels: int, dim: int, dtype=jnp.float32) -> LocalCovState:
        """Cold start: empty Welford stats and isotropic ``Σ = I``."""
        eye = jnp.eye(dim, dtype=dtype)
        return cls(
            n=jnp.zeros(n_levels, dtype=dtype),
            mean=jnp.zeros((n_levels, dim), dtype=dtype),
            m2=jnp.zeros((n_levels, dim, dim), dtype=dtype),
            cov=jnp.broadcast_to(eye, (n_levels, dim, dim)).copy(),
        )

    def tree_flatten(self):
        return (self.n, self.mean, self.m2, self.cov), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


@register_pytree_node_class
@dataclass
class PipelineState:
    """Ensemble + flow / weight parameters for one Pipeline."""

    x: Array
    """Particle configurations, shape ``(n_particles, dim)``."""

    levels: Array
    """Integer ladder index per particle, shape ``(n_particles,)``."""

    directions: Array
    """Persistent direction ``V ∈ {+1, -1}`` per particle, shape ``(n_particles,)``."""

    flows: list[Trainable]
    """Per-edge flow ``Trainable`` (params + opt state), length ``n_levels - 1``."""

    schedule: Trainable
    """Annealing schedule; ``params`` are ``beta_logits`` ``(n_edges,)``.

    Updated by ``tune_schedule`` from jump AR (not by Adam / reverse KL).
    ``opt_state`` is unused for now but kept for a uniform ``Trainable`` shape.
    """

    log_lambda: Array
    """Log tempering weights, shape ``(n_levels,)``."""

    key: Key
    """JAX PRNG key (``jax.random.Key`` / ``jax.random.key``)."""

    level_counts: Array
    """Visit counts from the last ``implement`` call, shape ``(n_levels,)``."""

    local_cov: LocalCovState
    """Welford adaptive proposal covariance (stats + derived ``Σ``)."""

    jump_attempts: Array
    """Per-edge ladder-jump attempts from the last ``implement``, shape ``(n_edges,)``."""

    jump_accepts: Array
    """Per-edge ladder-jump accepts from the last ``implement``, shape ``(n_edges,)``."""

    def tree_flatten(self):
        children = (
            self.x,
            self.levels,
            self.directions,
            self.flows,
            self.schedule,
            self.log_lambda,
            self.key,
            self.level_counts,
            self.local_cov,
            self.jump_attempts,
            self.jump_accepts,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)
