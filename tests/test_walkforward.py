import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM

from src.backtest.walkforward import (
    equity_from_returns,
    hmm_filtered_state_probs,
    make_yearly_folds,
    performance,
    purge_train,
    sleeve_net_returns,
)


def test_yearly_folds_cover_partial_last_year():
    folds = make_yearly_folds(2020, pd.Timestamp("2022-06-30"))
    assert [f.test_start.year for f in folds] == [2020, 2021, 2022]
    assert folds[-1].test_end == pd.Timestamp("2022-06-30")


def test_purge_drops_labels_that_reach_into_test_period():
    dates = pd.bdate_range("2020-12-21", periods=10)
    df = pd.DataFrame({"date": dates, "target_end_date": pd.Series(dates).shift(-5)})
    test_start = pd.Timestamp("2021-01-01")
    kept = purge_train(df.dropna(), test_start)
    assert (kept["date"] < test_start).all()
    assert (kept["target_end_date"] < test_start).all()
    # 2020-12-21..12-31 are 9 bdays before test start; only those whose t+5 is before it survive.
    assert len(kept) == 4


def test_sleeve_returns_charge_cost_on_each_trade_and_hold_next_day():
    r = pd.Series([0.0, 0.10, 0.10, -0.05, 0.02])
    pos = pd.Series([1.0, 1.0, 0.0, 0.0, 1.0])
    net = sleeve_net_returns(r, pos, cost=0.01)
    # day0: buy (cost 1%); day1: held, +10%; day2: held +10%, sell cost 1%;
    # day3: flat; day4: flat, buy cost 1%.
    np.testing.assert_allclose(net.values, [-0.01, 0.10, 0.09, 0.0, -0.01])


def test_buy_and_hold_sleeve_pays_one_entry_cost():
    r = pd.Series([0.0, 0.01, -0.02, 0.03])
    net = sleeve_net_returns(r, pd.Series([1.0] * 4), cost=0.002)
    eq = equity_from_returns(net)
    assert eq.iloc[-1] == pytest.approx(0.998 * 1.01 * 0.98 * 1.03)


def test_performance_known_values():
    eq = pd.Series([1.10, 0.88, 0.99])
    m = performance(eq)
    assert m["total_return"] == pytest.approx(-0.01)
    assert m["max_drawdown"] == pytest.approx(0.88 / 1.10 - 1)


def test_hmm_filter_is_causal():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0.002, 0.005, 200), rng.normal(-0.003, 0.02, 200)])
    m = GaussianHMM(n_components=2, covariance_type="diag", n_iter=50, random_state=0)
    m.fit(x.reshape(-1, 1))
    full = hmm_filtered_state_probs(m, x)
    prefix = hmm_filtered_state_probs(m, x[:250])
    np.testing.assert_allclose(full[:250], prefix)
    # Changing the future must not change past probabilities.
    y = x.copy()
    y[300:] = 0.05
    np.testing.assert_allclose(hmm_filtered_state_probs(m, y)[:300], full[:300])
    assert np.allclose(full.sum(axis=1), 1.0)
