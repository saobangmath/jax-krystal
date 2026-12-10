"""Fixed-budget regenerative collect: refresh at level 0, then cut the tail."""

import jax
import jax.numpy as jnp
from jax import random

from krystal.tempering import Pipeline, RegenerativeCollect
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


def test_collect_regenerative_cuts_after_last_level0():
    pipe = _pipe(n_inner=6)
    x0 = jnp.full((5, 2), 1000.0)
    state = pipe.init_state(random.PRNGKey(0), x0)
    collected = pipe.collect_regenerative(
        state, random.PRNGKey(1), n_sweeps=6, reference_scale=0.0
    )
    assert isinstance(collected, RegenerativeCollect)
    assert collected.x.shape == (5, 6, 2)
    assert collected.levels.shape == (5, 6)
    assert collected.retained.shape == (5, 6)
    # Restart + refresh: stored level-0 states are the reference draw, not x0.
    at_zero = collected.levels == 0
    assert bool(jnp.any(at_zero))
    assert jnp.allclose(collected.x[at_zero], 0.0)
    assert jnp.array_equal(collected.last_level0, last_level0_index(collected.levels))
    assert jnp.array_equal(collected.retained, retained_mask(collected.levels))
    for i in range(5):
        last = int(collected.last_level0[i])
        if last < 0:
            assert not bool(jnp.any(collected.retained[i]))
            continue
        assert int(collected.levels[i, last]) == 0
        assert bool(jnp.all(collected.retained[i, : last + 1]))
        if last + 1 < 6:
            assert not bool(jnp.any(collected.retained[i, last + 1 :]))


def test_collect_regenerative_jit():
    pipe = _pipe(n_inner=3)
    state = pipe.init_state(random.PRNGKey(0), random.normal(random.PRNGKey(1), (4, 2)))

    def run(key):
        return pipe.collect_regenerative(state, key, n_sweeps=3)

    collected = jax.jit(run)(random.PRNGKey(2))
    assert collected.x.shape == (4, 3, 2)
    assert collected.levels.shape == (4, 3)
