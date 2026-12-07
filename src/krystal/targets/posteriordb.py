"""JAX log-densities for a few classic [posteriordb](https://github.com/stan-dev/posteriordb) posteriors.

Parameters are always in **unconstrained** space (Stan-style), so they can be
fed directly to ``krystal.tempering.Pipeline``. Constrained summaries for
evaluation against reference draws are available via ``to_constrained``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import jax.scipy.stats as jss
from jax import Array
from jax.scipy.special import expit, logsumexp

LogProb = Callable[[Array], Array]
ToConstrained = Callable[[Array], dict[str, Array]]


def default_pdb_path(root: Path | None = None) -> Path:
    """Resolve ``third_party/posteriordb/posterior_database`` from the repo root."""
    if root is None:
        # src/krystal/targets/posteriordb.py → repo root is parents[3]
        root = Path(__file__).resolve().parents[3]
    return root / "third_party" / "posteriordb" / "posterior_database"


def load_pdb(pdb_path: Path | str | None = None):
    """Open a local ``PosteriorDatabase`` (requires ``pip install posteriordb``)."""
    try:
        from posteriordb import PosteriorDatabase
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "posteriordb is required for these targets. "
            "Install with `pip install posteriordb` and clone "
            "https://github.com/stan-dev/posteriordb into third_party/posteriordb."
        ) from exc

    path = Path(pdb_path) if pdb_path is not None else default_pdb_path()
    if not path.is_dir():
        raise FileNotFoundError(
            f"posteriordb path not found: {path}\n"
            "Clone with:\n"
            "  git clone --depth 1 https://github.com/stan-dev/posteriordb.git "
            "third_party/posteriordb"
        )
    return PosteriorDatabase(str(path.resolve()))


@dataclass(frozen=True)
class PosteriorTarget:
    """One posteriordb posterior with a JAX unconstrained log-density."""

    name: str
    dim: int
    log_prob: LogProb
    to_constrained: ToConstrained
    param_names: tuple[str, ...]
    description: str
    data: Mapping[str, Any]

    def make_bridge(self, n_levels: int | None = None, easy_scale: float = 1.0):
        """Geometric bridge ``(1-β) log π₀ + β log π`` with ``π₀ = N(0, s²I)``.

        Returns ``log_prob(beta, x)`` for the pipeline's learnable schedule.
        ``n_levels`` is accepted for call-site compatibility and ignored.
        """
        del n_levels

        def easy_log_prob(x: Array) -> Array:
            dim = x.shape[-1]
            return -0.5 * (
                dim * jnp.log(2.0 * jnp.pi * easy_scale**2)
                + jnp.sum((x / easy_scale) ** 2, axis=-1)
            )

        def log_prob(beta, x: Array) -> Array:
            return (1.0 - beta) * easy_log_prob(x) + beta * self.log_prob(x)

        return log_prob

    def reference_samples(self, pdb=None, max_samples: int | None = None) -> dict[str, Array]:
        """Constrained reference draws from posteriordb (chains concatenated).

        Returns
        -------
        dict[str, Array]
            Each value has shape ``(n_draws,)``. If ``max_samples`` is set, a
            contiguous prefix of the pooled draws is kept (deterministic).
        """
        pdb = pdb if pdb is not None else load_pdb()
        draws = pdb.posterior(self.name).reference_draws()
        out: dict[str, Array] = {}
        for name in draws[0]:
            vals = jnp.concatenate(
                [jnp.asarray(chain[name], dtype=jnp.float32) for chain in draws]
            )
            if max_samples is not None:
                vals = vals[:max_samples]
            out[name] = vals
        return out

    def reference_means(self, pdb=None) -> dict[str, float]:
        """Marginal means of constrained parameters from posteriordb reference draws."""
        return {name: float(jnp.mean(vals)) for name, vals in self.reference_samples(pdb).items()}


def _as_batch(x: Array) -> tuple[Array, bool]:
    if x.ndim == 1:
        return x[None, :], True
    return x, False


def _maybe_squeeze(y: Array, squeeze: bool) -> Array:
    return y[0] if squeeze else y


def _eight_schools_data(pdb) -> dict[str, Array]:
    raw = pdb.posterior("eight_schools-eight_schools_centered").data.values()
    return {
        "y": jnp.asarray(raw["y"], dtype=jnp.float32),
        "sigma": jnp.asarray(raw["sigma"], dtype=jnp.float32),
    }


def _eight_schools_centered(data: Mapping[str, Array]) -> PosteriorTarget:
    y = data["y"]
    sigma = data["sigma"]

    def log_prob(x: Array) -> Array:
        x, squeeze = _as_batch(x)
        theta, mu, log_tau = x[:, :8], x[:, 8], x[:, 9]
        tau = jnp.exp(log_tau)
        # likelihood + priors + Jacobian for tau = exp(log_tau)
        lp = jss.norm.logpdf(y, loc=theta, scale=sigma).sum(axis=-1)
        lp = lp + jss.norm.logpdf(theta, loc=mu[:, None], scale=tau[:, None]).sum(axis=-1)
        lp = lp + jss.norm.logpdf(mu, 0.0, 5.0)
        lp = lp + jss.cauchy.logpdf(tau, 0.0, 5.0) + log_tau
        return _maybe_squeeze(lp, squeeze)

    def to_constrained(x: Array) -> dict[str, Array]:
        x, _ = _as_batch(x)
        out = {f"theta[{i + 1}]": x[:, i] for i in range(8)}
        out["mu"] = x[:, 8]
        out["tau"] = jnp.exp(x[:, 9])
        return out

    return PosteriorTarget(
        name="eight_schools-eight_schools_centered",
        dim=10,
        log_prob=log_prob,
        to_constrained=to_constrained,
        param_names=tuple(f"theta[{i}]" for i in range(1, 9)) + ("mu", "tau"),
        description="Centered hierarchical 8-schools (Rubin 1981 / Gelman BDA).",
        data=data,
    )


def _eight_schools_noncentered(data: Mapping[str, Array]) -> PosteriorTarget:
    y = data["y"]
    sigma = data["sigma"]

    def log_prob(x: Array) -> Array:
        x, squeeze = _as_batch(x)
        eta, mu, log_tau = x[:, :8], x[:, 8], x[:, 9]
        tau = jnp.exp(log_tau)
        theta = mu[:, None] + tau[:, None] * eta
        lp = jss.norm.logpdf(y, loc=theta, scale=sigma).sum(axis=-1)
        lp = lp + jss.norm.logpdf(eta, 0.0, 1.0).sum(axis=-1)
        lp = lp + jss.norm.logpdf(mu, 0.0, 5.0)
        lp = lp + jss.cauchy.logpdf(tau, 0.0, 5.0) + log_tau
        return _maybe_squeeze(lp, squeeze)

    def to_constrained(x: Array) -> dict[str, Array]:
        x, _ = _as_batch(x)
        eta, mu, tau = x[:, :8], x[:, 8], jnp.exp(x[:, 9])
        theta = mu[:, None] + tau[:, None] * eta
        out = {f"theta[{i + 1}]": theta[:, i] for i in range(8)}
        out["mu"] = mu
        out["tau"] = tau
        return out

    return PosteriorTarget(
        name="eight_schools-eight_schools_noncentered",
        dim=10,
        log_prob=log_prob,
        to_constrained=to_constrained,
        param_names=tuple(f"theta[{i}]" for i in range(1, 9)) + ("mu", "tau"),
        description="Non-centered hierarchical 8-schools (same model, better geometry).",
        data=data,
    )


def _low_dim_gauss_mix(pdb) -> PosteriorTarget:
    raw = pdb.posterior("low_dim_gauss_mix-low_dim_gauss_mix").data.values()
    y = jnp.asarray(raw["y"], dtype=jnp.float32)
    data = {"N": int(raw["N"]), "y": y}

    def log_prob(x: Array) -> Array:
        # unconstrained: [mu1, log(mu2-mu1), log_sigma1, log_sigma2, logit_theta]
        x, squeeze = _as_batch(x)
        mu1 = x[:, 0]
        mu2 = mu1 + jnp.exp(x[:, 1])
        s1 = jnp.exp(x[:, 2])
        s2 = jnp.exp(x[:, 3])
        theta = expit(x[:, 4])

        # log_mix likelihood, vectorized over y and batch
        # shapes: y (N,), params (B,)
        a = jnp.log(theta)[:, None] + jss.norm.logpdf(y[None, :], mu1[:, None], s1[:, None])
        b = jnp.log1p(-theta)[:, None] + jss.norm.logpdf(y[None, :], mu2[:, None], s2[:, None])
        lp = logsumexp(jnp.stack([a, b], axis=0), axis=0).sum(axis=-1)

        # priors on constrained params + Jacobians
        lp = lp + jss.norm.logpdf(mu1, 0.0, 2.0) + jss.norm.logpdf(mu2, 0.0, 2.0) + x[:, 1]
        lp = lp + jss.norm.logpdf(s1, 0.0, 2.0) + x[:, 2]
        lp = lp + jss.norm.logpdf(s2, 0.0, 2.0) + x[:, 3]
        lp = lp + jss.beta.logpdf(theta, 5.0, 5.0)
        # d/dz sigmoid(z) = sigmoid(z)*(1-sigmoid(z))
        lp = lp + jnp.log(theta) + jnp.log1p(-theta)
        return _maybe_squeeze(lp, squeeze)

    def to_constrained(x: Array) -> dict[str, Array]:
        x, _ = _as_batch(x)
        mu1 = x[:, 0]
        return {
            "mu[1]": mu1,
            "mu[2]": mu1 + jnp.exp(x[:, 1]),
            "sigma[1]": jnp.exp(x[:, 2]),
            "sigma[2]": jnp.exp(x[:, 3]),
            "theta": expit(x[:, 4]),
        }

    return PosteriorTarget(
        name="low_dim_gauss_mix-low_dim_gauss_mix",
        dim=5,
        log_prob=log_prob,
        to_constrained=to_constrained,
        param_names=("mu[1]", "mu[2]", "sigma[1]", "sigma[2]", "theta"),
        description="1D ordered 2-component Gaussian mixture (posteriordb).",
        data=data,
    )


def _sblrc_blr(pdb) -> PosteriorTarget:
    raw = pdb.posterior("sblrc-blr").data.values()
    y = jnp.asarray(raw["y"], dtype=jnp.float32)
    X = jnp.asarray(raw["X"], dtype=jnp.float32)
    d_beta = int(raw["D"])
    data = {"y": y, "X": X, "D": d_beta, "N": int(raw["N"])}

    def log_prob(x: Array) -> Array:
        x, squeeze = _as_batch(x)
        beta = x[:, :d_beta]
        log_sigma = x[:, -1]
        sigma = jnp.exp(log_sigma)
        mu = beta @ X.T
        lp = jss.norm.logpdf(y, loc=mu, scale=sigma[:, None]).sum(axis=-1)
        lp = lp + jss.norm.logpdf(beta, 0.0, 10.0).sum(axis=-1)
        lp = lp + jss.norm.logpdf(sigma, 0.0, 10.0) + log_sigma
        return _maybe_squeeze(lp, squeeze)

    def to_constrained(x: Array) -> dict[str, Array]:
        x, _ = _as_batch(x)
        out = {f"beta[{i + 1}]": x[:, i] for i in range(d_beta)}
        out["sigma"] = jnp.exp(x[:, -1])
        return out

    return PosteriorTarget(
        name="sblrc-blr",
        dim=d_beta + 1,
        log_prob=log_prob,
        to_constrained=to_constrained,
        param_names=tuple(f"beta[{i}]" for i in range(1, d_beta + 1)) + ("sigma",),
        description="Bayesian linear regression on the sblrc dataset (posteriordb).",
        data=data,
    )


_BUILDERS: dict[str, Callable[..., PosteriorTarget]] = {
    "eight_schools-eight_schools_centered": lambda pdb: _eight_schools_centered(
        _eight_schools_data(pdb)
    ),
    "eight_schools-eight_schools_noncentered": lambda pdb: _eight_schools_noncentered(
        _eight_schools_data(pdb)
    ),
    "low_dim_gauss_mix-low_dim_gauss_mix": _low_dim_gauss_mix,
    "sblrc-blr": _sblrc_blr,
}


def list_targets() -> list[str]:
    """Names of built-in posteriordb targets with JAX log-densities."""
    return list(_BUILDERS)


def load_target(name: str, pdb=None, pdb_path: Path | str | None = None) -> PosteriorTarget:
    """Load one built-in posteriordb target by posterior name."""
    if name not in _BUILDERS:
        known = ", ".join(list_targets())
        raise KeyError(f"Unknown target {name!r}. Known: {known}")
    pdb = pdb if pdb is not None else load_pdb(pdb_path)
    return _BUILDERS[name](pdb)
