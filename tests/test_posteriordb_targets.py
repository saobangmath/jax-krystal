"""Smoke tests for built-in posteriordb JAX targets (skipped if DB missing)."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import pytest

from krystal.targets import default_pdb_path, list_targets, load_pdb, load_target


@pytest.fixture(scope="module")
def pdb():
    path = default_pdb_path(Path(__file__).resolve().parents[1])
    if not path.is_dir():
        pytest.skip(f"posteriordb not cloned at {path}")
    return load_pdb(path)


@pytest.mark.parametrize("name", list_targets())
def test_log_prob_shapes(pdb, name: str):
    target = load_target(name, pdb=pdb)
    x = jnp.zeros((7, target.dim))
    lp = target.log_prob(x)
    assert lp.shape == (7,)
    assert jnp.all(jnp.isfinite(lp))

    cons = target.to_constrained(x)
    for pname in target.param_names:
        assert pname in cons
        assert cons[pname].shape == (7,)


def test_bridge_and_reference_samples(pdb):
    target = load_target("sblrc-blr", pdb=pdb)
    log_prob = target.make_bridge(5)
    x = jnp.zeros((3, target.dim))
    assert log_prob(0.0, x).shape == (3,)
    assert log_prob(1.0, x).shape == (3,)
    samples = target.reference_samples(pdb, max_samples=50)
    assert set(samples) >= set(target.param_names)
    assert samples["sigma"].shape == (50,)
    means = target.reference_means(pdb)
    assert set(means) >= set(target.param_names)
