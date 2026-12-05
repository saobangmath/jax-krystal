"""Annealing schedules and learnable-β helpers."""

from __future__ import annotations

import jax.nn as jnn
import jax.numpy as jnp
from jax import Array


def linear(n_steps: int, *, start: float = 1.0, end: float = 0.0) -> Array:
    """Linear schedule from ``start`` to ``end`` inclusive."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    return jnp.linspace(start, end, n_steps)


def geometric(n_steps: int, *, start: float = 1.0, end: float = 1e-3) -> Array:
    """Geometric schedule from ``start`` to ``end`` inclusive."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    if start <= 0 or end <= 0:
        raise ValueError("start and end must be positive for a geometric schedule")
    return jnp.geomspace(start, end, n_steps)


def betas_from_logits(logits: Array) -> Array:
    """Map unconstrained spacings to a monotone schedule on ``[0, 1]``.

    ``logits`` has shape ``(n_levels - 1,)``. Softmax gives positive spacings
    that sum to 1; cumulative sums yield::

        β = (0, s₀, s₀+s₁, …, 1)

    so endpoints stay pinned and interior β's remain strictly increasing when
    every spacing is positive (always, under softmax).
    """
    spacings = jnn.softmax(logits)
    zero = jnp.zeros((1,), dtype=logits.dtype)
    return jnp.concatenate([zero, jnp.cumsum(spacings)])


def logits_from_betas(betas: Array) -> Array:
    """Inverse of :func:`betas_from_logits` (up to an additive logit shift).

    ``betas`` must be monotone with ``betas[0] = 0`` and ``betas[-1] = 1``.
    Returns ``log`` of the positive spacings so that ``softmax`` recovers them.
    """
    spacings = jnp.diff(betas)
    spacings = jnp.maximum(spacings, jnp.asarray(1e-12, dtype=betas.dtype))
    spacings = spacings / jnp.sum(spacings)
    return jnp.log(spacings)
