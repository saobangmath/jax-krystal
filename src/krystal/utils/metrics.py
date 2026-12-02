"""Host-side metric accumulation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field

import jax.numpy as jnp
from jax import Array


@dataclass
class MetricTracker:
    """Accumulate per-edge ladder-jump acceptance over outer iterations.

    Each edge ``i`` is the bridge ``i → i+1``. Call :meth:`update` with the
    attempt / accept counts from one ``implement`` (see
    ``PipelineState.jump_attempts`` / ``jump_accepts``). Off-ladder boundary
    reflections are not counted as attempts.
    """

    n_edges: int
    edge_attempts: Array = field(init=False)
    edge_accepts: Array = field(init=False)

    def __post_init__(self) -> None:
        if self.n_edges < 1:
            raise ValueError("n_edges must be >= 1")
        self.edge_attempts = jnp.zeros(self.n_edges)
        self.edge_accepts = jnp.zeros(self.n_edges)

    def update(self, attempts: Array, accepts: Array) -> None:
        """Add one ``implement``'s per-edge jump counts."""
        if attempts.shape != (self.n_edges,) or accepts.shape != (self.n_edges,):
            raise ValueError(
                f"expected attempts/accepts shape ({self.n_edges},), "
                f"got {attempts.shape} / {accepts.shape}"
            )
        self.edge_attempts = self.edge_attempts + attempts.astype(self.edge_attempts.dtype)
        self.edge_accepts = self.edge_accepts + accepts.astype(self.edge_accepts.dtype)

    def edge_accept_rates(self) -> Array:
        """``accepts / attempts`` per edge; ``0`` when an edge had no attempts."""
        return self.edge_accepts / jnp.maximum(self.edge_attempts, 1.0)

    def reset(self) -> None:
        """Clear cumulative counts."""
        self.edge_attempts = jnp.zeros(self.n_edges)
        self.edge_accepts = jnp.zeros(self.n_edges)
