"""Inference helpers used for the reported backtest intervals and tests."""

import numpy as np
import pytest

from src.backtest import stats as S


def test_stationary_bootstrap_indices_valid_and_blocky():
    rng = np.random.default_rng(0)
    idx = S.stationary_bootstrap_indices(1000, 20, rng)
    assert idx.min() >= 0 and idx.max() < 1000 and len(idx) == 1000
    consecutive = np.mean(np.diff(idx) == 1)
    assert 0.9 < consecutive < 0.99  # mean block 20 -> ~95% consecutive steps


def test_bootstrap_is_seed_deterministic():
    r = {"a": np.random.default_rng(1).normal(0, 0.01, 300), "b": np.random.default_rng(2).normal(0, 0.01, 300)}
    x = S.bootstrap_portfolio(r, n_boot=200, block=10, seed=7, benchmark="b")
    y = S.bootstrap_portfolio(r, n_boot=200, block=10, seed=7, benchmark="b")
    assert x == y
    s = x["a"]["sharpe"]
    assert s["ci_low"] <= s["value"] <= s["ci_high"]
    assert s["n"] == 300


def test_sharpe_and_drawdown_known():
    assert S.sharpe(np.array([0.01, 0.01, 0.01])) == 0.0  # zero variance
    assert S.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)


def test_binomial_known_answer():
    b = S.binomial_vs_half(50, 100)
    assert b["p_value"] == pytest.approx(1.0)
    b = S.binomial_vs_half(60, 100)
    assert b["p_value"] == pytest.approx(0.05688793364098078, rel=1e-6)
    assert b["clopper_pearson_low"] < 0.6 < b["clopper_pearson_high"]


def test_permutation_detects_perfect_foresight_and_not_noise():
    rng = np.random.default_rng(3)
    R = rng.normal(0, 0.01, size=(400, 4))
    foresight = np.vstack([(R[1:] > 0).astype(float), np.zeros((1, 4))])  # position for t+1 set at t
    p_good = S.permutation_test(R, foresight, 0.0, n_perm=99, seed=1, mode="circular_shift")["p_value_one_sided"]
    assert p_good == pytest.approx(0.01)  # smallest attainable with 99 permutations
    # Under the null (random signals) p-values are ~uniform: few are small.
    ps = [S.permutation_test(R, (rng.random((400, 4)) > 0.5).astype(float), 0.0, n_perm=49, seed=s,
                             mode="shuffle")["p_value_one_sided"] for s in range(20)]
    assert np.mean(np.array(ps) <= 0.05) <= 0.2
    assert 0.3 < np.mean(ps) < 0.7


def test_paired_across_tickers():
    out = S.paired_across_tickers([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 1.0, 1.0], n_boot=500, seed=0)
    assert out["value"] == pytest.approx(1.75)
    assert out["wins"] == 4 and out["losses"] == 0
    assert out["ci_low"] > 0
    zero = S.paired_across_tickers([1.0, 2.0], [1.0, 2.0], n_boot=10, seed=0)
    assert zero["wilcoxon_p"] is None and zero["value"] == 0


def test_hit_rate_cluster_bootstrap():
    h = np.array([3, 2, 4, 1])
    n = np.array([4, 4, 4, 4])
    out = S.hit_rate_cluster_bootstrap(h, n, n_boot=500, block=2, seed=0)
    assert out["value"] == pytest.approx(10 / 16)
    assert out["n"] == 16 and out["n_dates"] == 4


def test_day_clustered_hit_rate():
    h = np.array([3, 2, 4, 1])
    u = np.array([2, 3, 3, 2])
    n = np.array([4, 4, 4, 4])
    out = S.day_clustered_hit_rate(h, u, n, n_boot=1000, seed=42)
    assert out["rf_directional"]["value"] == pytest.approx(10 / 16)
    assert out["always_up_baseline"]["value"] == pytest.approx(10 / 16)
    assert out["rf_minus_always_up"]["value"] == pytest.approx(0.0)
    assert out["rf_directional"]["ci_low"] <= out["rf_directional"]["value"] <= out["rf_directional"]["ci_high"]


def test_binomial_vs_baseline():
    b = S.binomial_vs_baseline(55, 100, 0.53)
    assert b["k"] == 55
    assert b["n"] == 100
    assert b["baseline_p0"] == 0.53
    assert b["hit_rate"] == 0.55
    assert 0 <= b["p_value"] <= 1.0
