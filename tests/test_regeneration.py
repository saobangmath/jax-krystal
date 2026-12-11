"""Fixed-budget regenerative collect: refresh at level 0, then cut the tail."""

import jax.numpy as jnp
from jax import random

from krystal.tempering import Pipeline
from krystal.tempering.kernels import refresh_level0
from krystal.tempering.regeneration import last_level0_index, retained_mask
from krystal.transport import NICE


def _gaussian_log_prob(x, mean, var):
    dim = x.shape[-1]
    return -0.5 * (
        dim * jnp.log(2.0 * jnp.pi * var) + jnp.sum((x - mean) ** 2, axis=-1) / var
    )


def _log_prob(beta, x):
    return (1.0 - beta) * _gaussian_log_prob(x, 0.0, 1.0) + beta * _gaussian_log_prob(
        x, 2.0, 0.5
    )


def _pipe(**kwargs) -> Pipeline:
    defaults = dict(
        n_levels=3,
        flow=NICE(dim=2, n_layers=2, hidden_dims=(8,)),
        log_prob=_log_prob,
        n_inner=4,
        learn_steps=1,
    )
    defaults.update(kwargs)
    return Pipeline(**defaults)


def test_last_level0_and_mask_keep_inclusive_prefix():
    levels = jnp.array(
        [
            [0, 1, 2, 0, 3],
            [1, 2, 3, 1, 2],
            [0, 0, 0, 0, 0],
        ]
    )
    last = last_level0_index(levels)
    mask = retained_mask(levels)
    assert jnp.array_equal(last, jnp.array([3, -1, 4]))
    assert jnp.array_equal(mask[0], jnp.array([True, True, True, True, False]))
    assert not bool(jnp.any(mask[1]))
    assert bool(jnp.all(mask[2]))


def test_refresh_level0_redraws_only_the_hot_level():
    key = random.PRNGKey(0)
    x = jnp.array([[1000.0, 1000.0], [7.0, 8.0], [-3.0, 4.0]])
    levels = jnp.array([0, 0, 2])
    directions = jnp.array([-1, 1, -1])
    _, out, dirs = refresh_level0(key, x, levels, directions, scale=0.0)
    assert jnp.allclose(out[0], 0.0)
    assert jnp.allclose(out[1], 0.0)
    assert jnp.allclose(out[2], x[2])
    assert int(dirs[0]) == 1
    assert int(dirs[1]) == 1
    assert int(dirs[2]) == -1


def test_collect_regenerative_returns_retained_steps():
    pipe = _pipe(n_inner=6)
    n_chains = 5
    n_sweeps = 6
    x0 = jnp.full((n_chains, 2), 1000.0)
    state = pipe.init_state(random.PRNGKey(0), x0)
    x, levels = pipe.collect_regenerative(
        state, random.PRNGKey(1), n_sweeps=n_sweeps, reference_scale=0.0
    )
    assert x.shape == (levels.shape[0], 2)
    assert levels.ndim == 1
    # Opening state of every chain is level 0, so at least those steps survive.
    assert n_chains <= levels.shape[0] <= n_chains * n_sweeps
    assert jnp.allclose(x[levels == 0], 0.0)
    assert jnp.all((levels >= 0) & (levels < pipe.n_levels))
