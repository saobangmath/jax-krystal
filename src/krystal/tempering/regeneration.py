"""Cut a fixed-length Simulated Tempering trace at the last visit to level 0."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def last_level0_index(levels: Array) -> Array:
    """Index of the last ``0`` along the step axis, or ``-1`` if it never occurs."""
    steps = jnp.arange(levels.shape[-1])
    return jnp.max(jnp.where(levels == 0, steps, -1), axis=-1)


def retained_mask(levels: Array) -> Array:
    """True up through the last level-0 step. False afterwards.

    ``levels`` has shape ``(..., n_steps)``. A chain with no level-0 step is
    dropped entirely.
    """
    steps = jnp.arange(levels.shape[-1])
    return steps <= last_level0_index(levels)[..., None]
