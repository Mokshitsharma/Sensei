"""Known-answer tests for the backtest engines on synthetic price series."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import run_backtest
from src.backtest.metrics import calculate_metrics
from src.backtest import stats as S
from src.backtest.walkforward import equity_from_returns, performance, sleeve_net_returns


def _prices(values):
    return pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=len(values)), "close": values})


def test_buy_and_hold_equity_tracks_price():
    px = [100.0, 110.0, 99.0, 121.0]
    out = run_backtest(_prices(px), pd.Series(["BUY", "HOLD", "HOLD", "HOLD"]), initial_capital=1000)
    np.testing.assert_allclose(out["equity"].values, [1000, 1100, 990, 1210])
    m = calculate_metrics(out["equity"])
    assert m["total_return"] == pytest.approx(0.21)
    assert m["max_drawdown"] == pytest.approx(990 / 1100 - 1)


def test_fixed_signal_round_trip():
    px = [100.0, 120.0, 90.0, 60.0, 80.0]
    sig = pd.Series(["BUY", "SELL", "HOLD", "BUY", "HOLD"])
    out = run_backtest(_prices(px), sig, initial_capital=1000)
    # buy at 100 -> 10 sh; sell at 120 -> 1200 cash; flat at 90; buy at 60 -> 20 sh; 80 -> 1600
    np.testing.assert_allclose(out["equity"].values, [1000, 1200, 1200, 1200, 1600])


def test_never_trading_keeps_cash():
    out = run_backtest(_prices([10.0, 5.0, 20.0]), pd.Series(["HOLD"] * 3), initial_capital=500)
    assert (out["equity"] == 500).all()


def test_sell_without_position_is_noop_and_missing_close_raises():
    out = run_backtest(_prices([10.0, 12.0]), pd.Series(["SELL", "SELL"]))
    assert (out["equity"] == 100000).all()
    with pytest.raises(ValueError):
        run_backtest(pd.DataFrame({"price": [1.0]}), pd.Series(["BUY"]))


def test_costs_known_answer_round_trip():
    # Long for one day of +10% with 0.2% per side: 0.998 * 1.10 * 0.998
    r = pd.Series([0.0, 0.10, 0.0])
    net = sleeve_net_returns(r, pd.Series([1.0, 0.0, 0.0]), cost=0.002)
    assert equity_from_returns(net).iloc[-1] == pytest.approx(0.998 * 1.098)
    np.testing.assert_allclose(net.values, [-0.002, 0.10 - 0.002, 0.0])


def test_vectorised_portfolio_matches_sleeve_engine():
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, size=(60, 3))
    P = (rng.random((60, 3)) > 0.5).astype(float)
    cost = 0.002
    eq = np.mean([equity_from_returns(sleeve_net_returns(pd.Series(R[:, j]), pd.Series(P[:, j]), cost)).values
                  for j in range(3)], axis=0)
    port = S.portfolio_returns_matrix(R, P, cost)
    np.testing.assert_allclose(np.cumprod(1 + port), eq, rtol=1e-10)


def test_performance_sharpe_known():
    rets = pd.Series([0.01, -0.01, 0.02, 0.0])
    eq = equity_from_returns(rets)
    m = performance(eq)
    # performance() uses returns between equity points (3 of them)
    r = eq.pct_change().dropna()
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert m["days"] == 4


def test_zero_cost_flat_strategy_is_exactly_flat():
    r = pd.Series(np.linspace(-0.02, 0.02, 10))
    net = sleeve_net_returns(r, pd.Series(np.zeros(10)), cost=0.01)
    assert (net == 0).all()
