"""Fixed-budget regenerative collection for Simulated Tempering.

Question strategy. Run each chain for a fixed number of sweeps, starting at
level 0. Then drop the tail strictly after that chain's last recorded visit
to level 0. The retained prefix is what gets glued across chains.

A recorded level-0 state is a regeneration: before it is stored, ``x`` is
redrawn from the reference Gaussian and the lift direction is set to ``+1``.
The future of the chain depends only on that atom.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class RegenerativeCollect(NamedTuple):
    """Fixed-length trajectories with a per-chain tail mask.

    ``x`` and ``levels`` have a step axis of length ``n_sweeps``. Step ``t`` is
    the state at the start of sweep ``t``, after a level-0 refresh. ``retained``
    is true on the inclusive prefix up through the last level-0 step. A chain
    that never records level 0 has an all-false mask (``last_level0 == -1``).
    """

    x: Array
    """Configurations, shape ``(n_chains, n_sweeps, dim)``."""

    levels: Array
    """Ladder index, shape ``(n_chains, n_sweeps)``."""

    retained: Array
    """Boolean prefix mask, shape ``(n_chains, n_sweeps)``."""

    last_level0: Array
    """Last step with level 0, shape ``(n_chains,)``. ``-1`` if there is none."""


def last_level0_index(levels: Array) -> Array:
    """Index of the last ``0`` along the step axis, or ``-1`` if it never occurs."""
    n_steps = levels.shape[-1]
    steps = jnp.arange(n_steps)
    masked = jnp.where(levels == 0, steps, -1)
    return jnp.max(masked, axis=-1)


def retained_mask(levels: Array) -> Array:
    """Keep steps up through the last level-0 visit; drop the unfinished tail.

    ``levels`` shape ``(..., n_steps)``. The mask has the same shape. Chains
    with no level-0 step are dropped entirely.
    """
    last = last_level0_index(levels)
    steps = jnp.arange(levels.shape[-1])
    return steps <= last[..., None]
