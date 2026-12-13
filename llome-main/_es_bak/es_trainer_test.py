"""Tests for the blackbox-optimization inner loop.

The point of NESOptimizer being LLM-free is that it can be checked against objectives
whose optimum and gradient are known in closed form. If these fail, nothing downstream
is worth debugging.
"""

import math

import numpy as np
import pytest
import torch

from es_trainer import (
    ESConfig,
    NESOptimizer,
    ParticleTracker,
    _json_safe,
    centered_fitness,
    rank_utilities,
    regret_from_score,
)


# --------------------------------------------------------------------------------------
# regret conversion -- every figure depends on this being right
# --------------------------------------------------------------------------------------
def test_regret_from_score_inverts_the_negate_convention():
    """ehrlich.jsonl is written with negate=true, so score_repo = -f_paper.

    The paper defines regret(y) = 1 - f(y), so regret = 1 + score_repo.
    """
    assert regret_from_score(0.0) == pytest.approx(1.0)  # f = 0   -> regret 1
    assert regret_from_score(-1.0) == pytest.approx(0.0)  # f = 1   -> regret 0 (optimal)
    assert regret_from_score(-0.031) == pytest.approx(0.969)


def test_regret_of_infeasible_is_one():
    """Infeasible particles score +inf here; the paper sets f = 0 for them (p. 6)."""
    assert regret_from_score(float("inf")) == pytest.approx(1.0)
    assert regret_from_score(float("nan")) == pytest.approx(1.0)
    assert regret_from_score(None) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# ParticleTracker
# --------------------------------------------------------------------------------------
class _FakeEhrlich:
    """Deterministic stand-in: score = -(count of zeros)/dim, odd first element => inf."""

    dim = 4
    num_states = 4

    def __init__(self):
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        vals = [int(v) for v in x[0].tolist()]
        if vals[0] % 2 == 1:
            return torch.tensor(float("inf"))
        return torch.tensor(-sum(1 for v in vals if v == 0) / len(vals))


def test_tracker_caches_and_counts_only_distinct_oracle_calls():
    """The headline reason the cache exists: oracle_calls must not count repeats."""
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.score([0, 0, 0, 0])
    t.score([0, 0, 0, 0])  # repeat
    t.score([2, 0, 0, 0])
    assert t.oracle_calls == 2
    assert len(t.cache) == 2
    assert fn.calls == 2, "the oracle itself must not be re-invoked on a cache hit"


def test_tracker_records_best_particle():
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.score([2, 2, 2, 2])  # no zeros -> score 0.0
    t.score([0, 0, 0, 0])  # all zeros -> score -1.0, the best
    t.score([0, 0, 2, 2])  # -0.5
    assert t.best_score == pytest.approx(-1.0)
    assert t.best_particle == [0, 0, 0, 0]
    assert t.best_regret_so_far == pytest.approx(0.0)


def test_tracker_observe_parses_and_skips_garbage():
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.begin_step()
    t.observe(["[0, 0, 0, 0]", "not json", "[2, 2, 2, 2]", "[1, 2]"])
    assert t.total_generated == 4
    assert t.num_parsable == 2  # wrong-length "[1, 2]" is rejected by dim check
    snap = t.snapshot()
    assert snap["step_pct_parsable"] == pytest.approx(0.5)
    assert snap["cum_oracle_calls"] == 2


def test_tracker_step_uniqueness_and_feasibility():
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.begin_step()
    #              feasible      feasible (dup)  infeasible (odd first)
    t.observe(["[0, 0, 0, 0]", "[0, 0, 0, 0]", "[1, 0, 0, 0]"])
    snap = t.snapshot()
    assert snap["step_generated"] == 3
    assert snap["step_pct_unique"] == pytest.approx(2 / 3)
    assert snap["step_pct_feasible_of_unique"] == pytest.approx(0.5)
    assert snap["cum_feasible_unique"] == 1


def test_tracker_mean_hamming_against_seeds():
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.begin_step()
    t.observe(["[0, 0, 0, 0]"], seed_particles=[[0, 0, 2, 2]])
    assert t.snapshot()["step_mean_hamming"] == pytest.approx(0.5)


def test_tracker_best_so_far_is_monotone():
    """Fig. 2a is a best-SO-FAR curve; it must never go up."""
    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    regrets = []
    for p in ([0, 0, 0, 0], [2, 2, 2, 2], [0, 0, 2, 2], [2, 2, 2, 2]):
        t.score(p)
        regrets.append(t.best_regret_so_far)
    assert all(b <= a + 1e-12 for a, b in zip(regrets, regrets[1:])), regrets


def test_tracker_dump_is_strict_json(tmp_path):
    import json as _json

    fn = _FakeEhrlich()
    t = ParticleTracker(fn)
    t.score([0, 0, 0, 0])
    t.score([1, 0, 0, 0])  # infeasible -> inf, must serialize as null
    fp = t.dump(str(tmp_path / "particles.jsonl"))
    rows = [
        _json.loads(
            line,
            parse_constant=lambda c: (_ for _ in ()).throw(
                AssertionError(f"invalid JSON constant: {c}")
            ),
        )
        for line in open(fp, encoding="utf-8")
    ]
    assert len(rows) == 2
    infeasible = [r for r in rows if not r["feasible"]]
    assert len(infeasible) == 1
    assert infeasible[0]["score"] is None
    assert infeasible[0]["regret"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# history serialization
# --------------------------------------------------------------------------------------
def test_json_safe_nulls_non_finite():
    """NaN/inf must become null: `json.dumps(nan)` emits invalid JSON.

    es_history.jsonl is read back with pandas.read_json / jq, both of which reject a
    bare NaN token, and get_ehrlich_metrics_for_outputs returns NaN whenever a rate has
    an empty denominator (which happens on every step where nothing parses).
    """
    assert _json_safe(float("nan")) is None
    assert _json_safe(float("inf")) is None
    assert _json_safe(np.nan) is None
    assert _json_safe(None) is None
    assert _json_safe(0.5) == pytest.approx(0.5)
    assert _json_safe(True) is True
    assert _json_safe("ok") == "ok"


def test_json_safe_output_is_strict_json():
    """Round-trip through a STRICT parser, which is what pandas/jq use."""
    import json

    metrics = {"a": float("nan"), "b": 1.0, "c": None}
    payload = json.dumps({k: _json_safe(v) for k, v in metrics.items()})
    # parse_constant fires on NaN/Infinity tokens; raising proves none were emitted
    parsed = json.loads(
        payload,
        parse_constant=lambda c: (_ for _ in ()).throw(
            AssertionError(f"invalid JSON constant emitted: {c}")
        ),
    )
    assert parsed == {"a": None, "b": 1.0, "c": None}


# --------------------------------------------------------------------------------------
# fitness shaping
# --------------------------------------------------------------------------------------
def test_rank_utilities_sum_to_zero():
    """The baseline subtraction must make the weights sum to zero."""
    u = rank_utilities(np.array([3.0, 1.0, 2.0, 0.0, 5.0, 4.0]))
    assert u.sum() == pytest.approx(0.0, abs=1e-12)


def test_rank_utilities_order():
    """Weights must be monotone non-increasing in rank.

    Note the bottom half of the population is deliberately floored: NES utilities are
    max(0, log(n/2+1) - log(rank)), so every member below the median gets weight 0 and
    they all tie at -1/n after centering. So the lowest-fitness member is AMONG the
    minima, not uniquely the argmin -- asserting the latter would encode a bug.
    """
    f = np.array([3.0, 1.0, 2.0, 0.0, 5.0, 4.0])
    u = rank_utilities(f)
    assert np.argmax(u) == int(np.argmax(f))
    assert u[int(np.argmin(f))] == pytest.approx(u.min())
    # sorting by fitness descending must give non-increasing weights
    by_fitness = u[np.argsort(-f)]
    assert np.all(np.diff(by_fitness) <= 1e-12)


def test_rank_utilities_floors_bottom_half():
    """Explicitly pin the flooring behavior the test above relies on."""
    f = np.arange(8.0)  # 0..7, so ranks are unambiguous
    u = rank_utilities(f)
    # the four worst all collapse to the same (minimum) weight
    worst_four = np.sort(f)[:4]
    weights = [u[int(np.where(f == v)[0][0])] for v in worst_four]
    assert all(w == pytest.approx(weights[0]) for w in weights)


def test_rank_utilities_ignores_fitness_scale():
    """Rank shaping must be invariant to monotone rescaling of F.

    This is exactly the property we need for quantized Ehrlich scores.
    """
    f = np.array([0.1, 0.2, 0.3, 0.4])
    u1 = rank_utilities(f)
    u2 = rank_utilities(f * 1000.0 + 7.0)
    np.testing.assert_allclose(u1, u2)


def test_centered_fitness_is_zero_mean():
    f = np.array([1.0, 2.0, 3.0, 10.0])
    c = centered_fitness(f)
    assert c.mean() == pytest.approx(0.0, abs=1e-12)


def test_centered_fitness_handles_constant_input():
    """A flat population must not produce NaNs (it should just produce zeros)."""
    c = centered_fitness(np.array([2.0, 2.0, 2.0, 2.0]))
    assert np.all(np.isfinite(c))
    np.testing.assert_allclose(c, np.zeros(4))


# --------------------------------------------------------------------------------------
# the Eq. 10 estimator
# --------------------------------------------------------------------------------------
def test_gradient_estimate_aligns_with_analytic_gradient():
    """Eq. 10 should recover the direction of the true gradient on a smooth objective.

    F(theta) = -||theta - target||^2  =>  grad F = -2 (theta - target).
    We only check direction (cosine similarity): the Monte Carlo estimate of Eq. 10 is
    unbiased for grad F_sigma, not for grad F, so magnitudes differ.
    """
    d = 32
    torch.manual_seed(0)
    target = torch.randn(d)

    def objective(theta):
        return float(-((theta - target) ** 2).sum())

    cfg = ESConfig(population_size=512, sigma_init=0.05, seed=0)
    opt = NESOptimizer(torch.zeros(d), cfg)

    estimate = opt.estimate_gradient(objective)
    analytic = -2.0 * (opt.theta - target)

    cos = torch.nn.functional.cosine_similarity(
        estimate.unsqueeze(0), analytic.unsqueeze(0)
    ).item()
    assert cos > 0.9, f"cosine similarity {cos:.3f} too low"


def test_gradient_estimate_improves_with_population_size():
    """More Monte Carlo samples -> a better-aligned estimate. Guards the estimator."""
    d = 32
    torch.manual_seed(0)
    target = torch.randn(d)

    def objective(theta):
        return float(-((theta - target) ** 2).sum())

    def cosine_for(n):
        cfg = ESConfig(population_size=n, sigma_init=0.05, seed=0)
        opt = NESOptimizer(torch.zeros(d), cfg)
        est = opt.estimate_gradient(objective)
        analytic = -2.0 * (opt.theta - target)
        return torch.nn.functional.cosine_similarity(
            est.unsqueeze(0), analytic.unsqueeze(0)
        ).item()

    assert cosine_for(1024) > cosine_for(16)


# --------------------------------------------------------------------------------------
# convergence
# --------------------------------------------------------------------------------------
def test_optimizer_ascends_a_quadratic():
    """The whole loop must actually climb. Sphere function, maximized at `target`."""
    d = 16
    torch.manual_seed(0)
    target = torch.randn(d)

    def objective(theta):
        return float(-((theta - target) ** 2).sum())

    cfg = ESConfig(
        population_size=64,
        sigma_init=0.3,
        lr_theta=0.5,
        lr_sigma=0.05,
        learn_sigma=True,
        seed=0,
    )
    opt = NESOptimizer(torch.zeros(d), cfg)

    start = objective(opt.theta)
    for _ in range(60):
        opt.step(objective)
    end = objective(opt.theta)

    assert end > start, f"objective did not improve: {start:.4f} -> {end:.4f}"
    # and it should get materially closer to the optimum, not merely nudge
    start_dist = (torch.zeros(d) - target).norm().item()
    end_dist = (opt.theta - target).norm().item()
    assert end_dist < 0.5 * start_dist, f"distance {start_dist:.3f} -> {end_dist:.3f}"


def test_isotropic_baseline_also_ascends():
    """learn_sigma=False is the literal Eq. 9/10 baseline; it must still work."""
    d = 16
    torch.manual_seed(0)
    target = torch.randn(d)

    def objective(theta):
        return float(-((theta - target) ** 2).sum())

    cfg = ESConfig(
        population_size=64,
        sigma_init=0.3,
        lr_theta=0.5,
        learn_sigma=False,
        seed=0,
    )
    opt = NESOptimizer(torch.zeros(d), cfg)
    start = objective(opt.theta)
    for _ in range(60):
        opt.step(objective)
    assert objective(opt.theta) > start

    # sigma must be untouched when the distribution is not being learned
    assert torch.allclose(opt.sigma, torch.full((d,), 0.3))


def test_raw_fitness_weights_also_ascend():
    """rank_shaping=False (literal Eq. 10 weights) must converge on a smooth objective.

    Rank shaping matters for quantized objectives; it should not be load-bearing here.
    """
    d = 16
    torch.manual_seed(0)
    target = torch.randn(d)

    def objective(theta):
        return float(-((theta - target) ** 2).sum())

    cfg = ESConfig(
        population_size=64,
        sigma_init=0.3,
        lr_theta=0.5,
        rank_shaping=False,
        learn_sigma=False,
        seed=0,
    )
    opt = NESOptimizer(torch.zeros(d), cfg)
    start = objective(opt.theta)
    for _ in range(60):
        opt.step(objective)
    assert objective(opt.theta) > start


# --------------------------------------------------------------------------------------
# the learned distribution (the bonus question)
# --------------------------------------------------------------------------------------
def test_learned_sigma_becomes_anisotropic():
    """sNES must learn a NON-isotropic sigma on an anisotropic objective.

    F penalizes coordinate 0 a thousand times more than the rest. A learned per-
    coordinate sigma should end up much smaller on coordinate 0 (fine steps where the
    landscape is steep) than on the flat coordinates. An isotropic N(0, I_d) cannot
    express this -- which is the entire point of the bonus question.
    """
    d = 8
    scales = torch.ones(d)
    scales[0] = 1000.0

    def objective(theta):
        return float(-(scales * theta**2).sum())

    cfg = ESConfig(
        population_size=128,
        sigma_init=0.1,
        lr_theta=0.05,
        lr_sigma=0.15,
        learn_sigma=True,
        seed=0,
    )
    opt = NESOptimizer(torch.zeros(d), cfg)
    for _ in range(80):
        opt.step(objective)

    steep = opt.sigma[0].item()
    flat = opt.sigma[1:].mean().item()
    assert steep < flat, (
        f"sigma on the steep coordinate ({steep:.5f}) should contract below the flat "
        f"ones ({flat:.5f})"
    )


def test_sigma_respects_clamp_bounds():
    d = 4

    def objective(theta):
        return float(-(theta**2).sum())

    cfg = ESConfig(
        population_size=32,
        sigma_init=0.1,
        lr_sigma=5.0,  # absurdly large, to drive sigma into the bounds
        sigma_min=0.01,
        sigma_max=0.2,
        learn_sigma=True,
        seed=0,
    )
    opt = NESOptimizer(torch.zeros(d), cfg)
    for _ in range(30):
        opt.step(objective)
    assert float(opt.sigma.min()) >= 0.01 - 1e-9
    assert float(opt.sigma.max()) <= 0.2 + 1e-9


# --------------------------------------------------------------------------------------
# population mechanics
# --------------------------------------------------------------------------------------
def test_antithetic_population_is_mirrored():
    cfg = ESConfig(population_size=8, antithetic=True, seed=0)
    opt = NESOptimizer(torch.zeros(5), cfg)
    noise = opt._draw_population()
    assert noise.shape == (8, 5)
    torch.testing.assert_close(noise[:4], -noise[4:])


def test_non_antithetic_population_is_not_mirrored():
    cfg = ESConfig(population_size=8, antithetic=False, seed=0)
    opt = NESOptimizer(torch.zeros(5), cfg)
    noise = opt._draw_population()
    assert noise.shape == (8, 5)
    assert not torch.allclose(noise[:4], -noise[4:])


def test_odd_population_size_is_rounded_down():
    cfg = ESConfig(population_size=9, seed=0)
    opt = NESOptimizer(torch.zeros(3), cfg)
    assert opt._draw_population().shape[0] == 8


def test_step_counts_evaluations():
    cfg = ESConfig(population_size=10, seed=0)
    opt = NESOptimizer(torch.zeros(3), cfg)
    opt.step(lambda t: float(-(t**2).sum()))
    opt.step(lambda t: float(-(t**2).sum()))
    assert opt.num_evaluations == 20


def test_flat_objective_reports_zero_spread():
    """A constant F must be detectable (std == 0) rather than silently doing nothing.

    This is the failure mode the Ehrlich reward clipping can produce.
    """
    cfg = ESConfig(population_size=16, seed=0)
    opt = NESOptimizer(torch.zeros(4), cfg)
    record = opt.step(lambda t: 1.0)
    assert record["pop_fitness_std"] == pytest.approx(0.0)


# --------------------------------------------------------------------------------------
# scalarization of the Ehrlich objective
# --------------------------------------------------------------------------------------
def test_scalarize_handles_nan_metrics():
    """get_ehrlich_metrics_for_outputs returns NaN when nothing parses; F must stay finite."""
    from es_trainer import EhrlichGenerationObjective

    obj = EhrlichGenerationObjective.__new__(EhrlichGenerationObjective)
    obj.cfg = ESConfig()
    metrics = {
        "avg_reward": float("nan"),
        "%_feasible": float("nan"),
        "%_parsable": 0.0,
        "%_repeated_input": float("nan"),
    }
    assert math.isfinite(obj.scalarize(metrics))
    assert obj.scalarize(metrics) == pytest.approx(0.0)


def test_scalarize_rewards_parsable_output():
    """A policy that at least emits parsable particles must score above one that does not.

    This is the dense signal that keeps the ES gradient alive before any reward appears.
    """
    from es_trainer import EhrlichGenerationObjective

    obj = EhrlichGenerationObjective.__new__(EhrlichGenerationObjective)
    obj.cfg = ESConfig()
    garbage = {"avg_reward": float("nan"), "%_feasible": 0.0, "%_parsable": 0.0}
    parsable = {"avg_reward": float("nan"), "%_feasible": 0.0, "%_parsable": 1.0}
    assert obj.scalarize(parsable) > obj.scalarize(garbage)


def test_scalarize_penalizes_echoing_the_prompt():
    from es_trainer import EhrlichGenerationObjective

    obj = EhrlichGenerationObjective.__new__(EhrlichGenerationObjective)
    obj.cfg = ESConfig()
    base = {"avg_reward": 0.0, "%_feasible": 1.0, "%_parsable": 1.0}
    echoed = {**base, "%_repeated_input": 1.0}
    assert obj.scalarize(echoed) < obj.scalarize(base)
