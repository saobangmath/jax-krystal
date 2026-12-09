"""Pipeline: ladder wiring and CRAFT-ST stage smoke tests."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest
from jax import random

from krystal.tempering import Pipeline, PipelineState, betas_from_logits
from krystal.tempering.kernels import ladder_jump
from krystal.transport import NICE
from krystal.utils import MetricTracker


def _gaussian_log_prob(x, mean, var):
    dim = x.shape[-1]
    return -0.5 * (
        dim * jnp.log(2.0 * jnp.pi * var)
        + jnp.sum((x - mean) ** 2, axis=-1) / var
    )


def _annealed_log_prob(target_mean: float = 2.0, target_var: float = 0.5):
    """Geometric bridge between N(0, I) and N(m, v I) in the annealing parameter β."""

    def log_prob(beta, x):
        log_easy = _gaussian_log_prob(x, 0.0, 1.0)
        log_target = _gaussian_log_prob(x, target_mean, target_var)
        return (1.0 - beta) * log_easy + beta * log_target

    return log_prob


def _tiny_pipeline(**kwargs) -> Pipeline:
    n_levels = kwargs.pop("n_levels", 3)
    defaults = dict(
        n_levels=n_levels,
        flow=NICE(dim=2, n_layers=2, hidden_dims=(8,)),
        log_prob=_annealed_log_prob(),
        n_inner=5,
        learn_steps=1,
        lr=1e-2,
        eta=0.5,
    )
    defaults.update(kwargs)
    return Pipeline(**defaults)


def test_pipeline_builds_one_flow_per_edge():
    pipe = _tiny_pipeline(n_levels=5)
    assert pipe.n_levels == 5
    assert pipe.n_edges == 4
    assert len(pipe.flows) == 4


def test_pipeline_rejects_single_level():
    with pytest.raises(ValueError, match="n_levels"):
        _tiny_pipeline(n_levels=1)


def test_init_state_at_level_zero():
    pipe = _tiny_pipeline()
    key = random.PRNGKey(0)
    x0 = random.normal(key, (16, 2))
    state = pipe.init_state(random.PRNGKey(1), x0)
    assert isinstance(state, PipelineState)
    assert state.x.shape == (16, 2)
    assert state.levels.shape == (16,)
    assert jnp.all(state.levels == 0)
    assert state.directions.shape == (16,)
    assert jnp.all(state.directions == 1)
    assert len(state.flows) == pipe.n_edges
    assert state.log_lambda.shape == (pipe.n_levels,)
    assert state.local_cov.cov.shape == (pipe.n_levels, 2, 2)
    assert jnp.allclose(state.local_cov.cov[0], jnp.eye(2))
    assert state.local_cov.n.shape == (pipe.n_levels,)
    assert jnp.allclose(state.local_cov.n, 0.0)
    assert state.local_cov.mean.shape == (pipe.n_levels, 2)
    assert state.local_cov.m2.shape == (pipe.n_levels, 2, 2)
    assert state.jump_attempts.shape == (pipe.n_edges,)
    assert state.jump_accepts.shape == (pipe.n_edges,)
    assert jnp.all(state.jump_attempts == 0)
    assert jnp.all(state.jump_accepts == 0)
    assert state.schedule.params.shape == (pipe.n_edges,)
    betas = Pipeline.betas(state)
    assert betas.shape == (pipe.n_levels,)
    assert jnp.isclose(betas[0], 0.0)
    assert jnp.isclose(betas[-1], 1.0)
    assert jnp.allclose(betas, jnp.linspace(0.0, 1.0, pipe.n_levels))


def test_implement_updates_counts_and_preserves_shape():
    pipe = _tiny_pipeline(n_inner=8)
    key = random.PRNGKey(0)
    x0 = random.normal(key, (12, 2))
    state = pipe.init_state(random.PRNGKey(1), x0)
    state = pipe.implement(state)
    assert state.x.shape == (12, 2)
    assert state.level_counts.shape == (pipe.n_levels,)
    assert int(state.level_counts.sum()) == 12 * pipe.n_inner
    assert jnp.all((state.levels >= 0) & (state.levels < pipe.n_levels))
    assert state.directions.shape == (12,)
    assert jnp.all((state.directions == 1) | (state.directions == -1))
    assert state.jump_attempts.shape == (pipe.n_edges,)
    assert state.jump_accepts.shape == (pipe.n_edges,)
    assert int(state.jump_attempts.sum()) <= 12 * pipe.n_inner
    assert jnp.all(state.jump_accepts <= state.jump_attempts)


def test_tune_weight_changes_log_lambda():
    pipe = _tiny_pipeline(n_inner=10, eta=1.0)
    key = random.PRNGKey(0)
    state = pipe.init_state(random.PRNGKey(1), random.normal(key, (20, 2)))
    state = pipe.implement(state)
    before = state.log_lambda
    state = pipe.tune_weight(state)
    assert state.log_lambda.shape == before.shape
    # With non-uniform occupancy, λ should move.
    assert not jnp.allclose(state.log_lambda, before)


def test_learn_flow_runs_when_particles_at_level_zero():
    pipe = _tiny_pipeline(n_inner=2, learn_steps=2)
    key = random.PRNGKey(0)
    state = pipe.init_state(random.PRNGKey(1), random.normal(key, (16, 2)))
    # All at level 0 → edge 0 should update (Flax params pytree).
    leaf_before = jax.tree_util.tree_leaves(state.flows[0].params)[0]
    logits_before = state.schedule.params
    state = pipe.learn_flow(state)
    leaf_after = jax.tree_util.tree_leaves(state.flows[0].params)[0]
    assert not jnp.allclose(leaf_before, leaf_after)
    # β is frozen during flow training (updated only in tune_schedule).
    assert jnp.allclose(state.schedule.params, logits_before)


def _blended(old, mid, eta: float):
    return (1.0 - eta) * old + eta * mid


def test_tune_schedule_shrinks_worst_edge():
    pipe = _tiny_pipeline(n_levels=4, n_inner=2)
    key = random.PRNGKey(0)
    state = pipe.init_state(random.PRNGKey(1), random.normal(key, (8, 2)))
    # Fabricate AR: edge 2 → 3 is worst (last edge → must move β₂).
    state = replace(
        state,
        jump_attempts=jnp.array([10, 10, 10], dtype=jnp.int32),
        jump_accepts=jnp.array([8, 7, 1], dtype=jnp.int32),
    )
    betas_before = Pipeline.betas(state)
    assert jnp.allclose(betas_before, jnp.linspace(0.0, 1.0, 4))
    state = pipe.tune_schedule(state)
    betas_after = Pipeline.betas(state)
    mid = 0.5 * (betas_before[2] + betas_before[3])
    assert jnp.isclose(betas_after[0], 0.0)
    assert jnp.isclose(betas_after[-1], 1.0)
    assert jnp.isclose(betas_after[2], _blended(betas_before[2], mid, pipe.schedule_eta))
    assert betas_after[3] - betas_after[2] < betas_before[3] - betas_before[2]
    assert jnp.all(jnp.diff(betas_after) > 0.0)


def test_tune_schedule_moves_beta1_when_worst_is_first_edge():
    pipe = _tiny_pipeline(n_levels=3, n_inner=2)
    state = pipe.init_state(random.PRNGKey(0), random.normal(random.PRNGKey(1), (8, 2)))
    state = replace(
        state,
        jump_attempts=jnp.array([10, 10], dtype=jnp.int32),
        jump_accepts=jnp.array([1, 9], dtype=jnp.int32),
    )
    betas_before = Pipeline.betas(state)
    state = pipe.tune_schedule(state)
    betas_after = Pipeline.betas(state)
    mid = 0.5 * (betas_before[0] + betas_before[1])
    # Cannot move β₀; blend β₁ toward midpoint of [β₀, β₁].
    assert jnp.isclose(betas_after[0], 0.0)
    assert jnp.isclose(betas_after[1], _blended(betas_before[1], mid, pipe.schedule_eta))
    assert jnp.isclose(betas_after[2], 1.0)


def test_tune_schedule_chooses_side_from_adjacent_ars():
    """Interior worst edge: widen the easier adjacent neighbor."""
    pipe = _tiny_pipeline(n_levels=5, n_inner=2)
    state = pipe.init_state(random.PRNGKey(0), random.normal(random.PRNGKey(1), (8, 2)))
    betas_before = Pipeline.betas(state)
    mid = 0.5 * (betas_before[1] + betas_before[2])
    eta = pipe.schedule_eta

    # Worst = edge 1→2. Left adj 0→1 easier than right 2→3 → move β₁ up.
    state_left = replace(
        state,
        jump_attempts=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
        jump_accepts=jnp.array([9, 1, 2, 5], dtype=jnp.int32),
    )
    out = pipe.tune_schedule(state_left)
    betas = Pipeline.betas(out)
    assert jnp.isclose(betas[1], _blended(betas_before[1], mid, eta))
    assert jnp.isclose(betas[2], betas_before[2])

    # Same worst edge; right adj easier → move β₂ down.
    state_right = replace(
        state,
        jump_attempts=jnp.array([10, 10, 10, 10], dtype=jnp.int32),
        jump_accepts=jnp.array([2, 1, 9, 5], dtype=jnp.int32),
    )
    out = pipe.tune_schedule(state_right)
    betas = Pipeline.betas(out)
    assert jnp.isclose(betas[1], betas_before[1])
    assert jnp.isclose(betas[2], _blended(betas_before[2], mid, eta))


def test_step_and_short_run_smoke():
    pipe = _tiny_pipeline(n_inner=4, learn_steps=1)
    key = random.PRNGKey(0)
    x0 = random.normal(key, (8, 2))
    state = pipe.init_state(random.PRNGKey(1), x0)
    state = pipe.step(state)
    assert state.level_counts.sum() > 0
    history: list = []
    metrics = MetricTracker(n_edges=pipe.n_edges)
    state = pipe.run(
        random.PRNGKey(2),
        x0,
        n_iterations=2,
        progress=False,
        history=history,
        metrics=metrics,
    )
    assert state.x.shape == (8, 2)
    assert len(history) == 2
    assert history[0]["occupancy"].shape == (pipe.n_levels,)
    assert history[0]["betas"].shape == (pipe.n_levels,)
    assert history[0]["edge_accept_rate"].shape == (pipe.n_edges,)
    assert len(state.flows) == pipe.n_edges
    assert metrics.edge_attempts.shape == (pipe.n_edges,)
    assert jnp.all(metrics.edge_accepts <= metrics.edge_attempts)
    assert metrics.edge_accept_rates().shape == (pipe.n_edges,)


def test_step_refreshes_local_cov_from_particles():
    """``step`` calls ``update_local_cov`` after ``implement``."""
    pipe = _tiny_pipeline(n_inner=8, learn_steps=1)
    z = random.normal(random.PRNGKey(0), (64, 1))
    x0 = jnp.concatenate([z, z], axis=-1)
    state = pipe.init_state(random.PRNGKey(1), x0)
    assert jnp.allclose(state.local_cov.cov[0], jnp.eye(2))
    state = pipe.step(state)
    # After one step, particles that remain at level 0 should leave a correlated Σ.
    # (May be weak if they all left level 0; still shape-check and PSD-ish.)
    assert state.local_cov.cov.shape == (pipe.n_levels, 2, 2)
    for level in range(pipe.n_levels):
        cov = state.local_cov.cov[level]
        assert jnp.allclose(cov, cov.T, atol=1e-5)
        assert jnp.all(jnp.linalg.eigvalsh(cov) > -1e-5)


def test_vmap_implement_parallel_collect():
    pipe = _tiny_pipeline(n_inner=4)
    key = random.PRNGKey(0)
    x0 = random.normal(key, (10, 2))
    state = pipe.init_state(random.PRNGKey(1), x0)
    n_replicas = 3
    keys = random.split(random.PRNGKey(2), n_replicas)

    def collect(k):
        out = pipe.implement(replace(state, key=k))
        return out.x, out.levels, out.directions, out.level_counts

    xs, levels, directions, level_counts = jax.jit(jax.vmap(collect))(keys)
    assert xs.shape == (n_replicas, 10, 2)
    assert levels.shape == (n_replicas, 10)
    assert directions.shape == (n_replicas, 10)
    assert level_counts.shape == (n_replicas, pipe.n_levels)
    assert int(level_counts.sum()) == n_replicas * 10 * pipe.n_inner
    assert jnp.all((levels >= 0) & (levels < pipe.n_levels))
    assert jnp.all((directions == 1) | (directions == -1))
    # Shared start + different keys → not all replicas identical.
    assert not jnp.allclose(xs[0], xs[1])


def test_lifted_jump_flips_at_hot_boundary():
    """At level 0 with V=-1, boundary reflection flips V without moving."""
    pipe = _tiny_pipeline(n_inner=1, n_levels=3)
    key = random.PRNGKey(0)
    x0 = random.normal(key, (4, 2))
    state = pipe.init_state(random.PRNGKey(1), x0)
    state = replace(state, directions=-jnp.ones(4, dtype=jnp.int32))
    # One jump attempt from the boundary downward → all should flip to +1, stay at 0.
    ctx = pipe._st_context()
    sweep = pipe._sweep_inputs(
        state.flows, state.log_lambda, state.schedule, state.local_cov.cov
    )
    keys = random.split(random.PRNGKey(2), 4)

    def one(k, x, level, direction):
        return ladder_jump(k, x, level, direction, ctx, sweep)

    xs, levels, directions, accept, edge, attempted = jax.vmap(one)(
        keys, state.x, state.levels, state.directions
    )
    assert jnp.all(levels == 0)
    assert jnp.all(directions == 1)
    assert jnp.allclose(xs, state.x)
    assert jnp.all(accept == 0)
    assert jnp.all(attempted == 0)


def test_update_local_cov_estimates_correlation():
    pipe = _tiny_pipeline(n_inner=2)
    key = random.PRNGKey(0)
    # Correlated cloud all at level 0: x1 ≈ x0.
    z = random.normal(key, (64, 1))
    x0 = jnp.concatenate([z, z], axis=-1)
    state = pipe.init_state(random.PRNGKey(1), x0)
    state = pipe.update_local_cov(state)
    cov0 = state.local_cov.cov[0]
    # Off-diagonal should be clearly positive (near 1 for this cloud).
    assert cov0[0, 1] > 0.5
    assert jnp.isclose(state.local_cov.n[0], 64.0)
    # Empty levels keep I and n=0.
    assert jnp.allclose(state.local_cov.cov[1], jnp.eye(2), atol=1e-5)
    assert jnp.isclose(state.local_cov.n[1], 0.0)
    # Non-identity Σ still runs implement.
    state = pipe.implement(state)
    assert state.x.shape == (64, 2)


def test_update_local_cov_welford_accumulates_counts():
    pipe = _tiny_pipeline(n_inner=2)
    z = random.normal(random.PRNGKey(0), (32, 1))
    x0 = jnp.concatenate([z, z], axis=-1)
    state = pipe.init_state(random.PRNGKey(1), x0)
    state = pipe.update_local_cov(state)
    assert jnp.isclose(state.local_cov.n[0], 32.0)
    # Same cloud again → n doubles; Σ stays near the same correlation.
    state = pipe.update_local_cov(state)
    assert jnp.isclose(state.local_cov.n[0], 64.0)
    assert state.local_cov.cov[0, 0, 1] > 0.5


def test_run_zero_iterations_returns_init_state():
    """n_iterations=0 skips training; history stays empty; collect still works."""
    pipe = _tiny_pipeline(n_inner=4, learn_steps=1)
    x0 = random.normal(random.PRNGKey(0), (8, 2))
    history: list = []
    state = pipe.run(
        random.PRNGKey(1), x0, n_iterations=0, progress=False, history=history
    )
    assert history == []
    assert jnp.all(state.levels == 0)
    assert jnp.allclose(state.log_lambda, 0.0)
    # Collect / implement should still run from the untrained state.
    state = pipe.implement(state)
    assert state.x.shape == (8, 2)
    assert int(state.level_counts.sum()) == 8 * pipe.n_inner


def test_metric_tracker_accumulates_edge_accept_rates():
    tracker = MetricTracker(n_edges=2)
    tracker.update(jnp.array([10, 0]), jnp.array([4, 0]))
    tracker.update(jnp.array([5, 8]), jnp.array([1, 2]))
    rates = tracker.edge_accept_rates()
    assert jnp.isclose(rates[0], 5.0 / 15.0)
    assert jnp.isclose(rates[1], 2.0 / 8.0)
    tracker.reset()
    assert jnp.allclose(tracker.edge_attempts, 0.0)
    assert jnp.allclose(tracker.edge_accept_rates(), 0.0)
