"""Trade plan levels and path simulation (SYNTHETIC bars)."""

import numpy as np
import pandas as pd
import pytest

from src.horizon.tradeplan import make_plan, simulate, summarize


def plan(**kw):
    base = dict(side="BUY", close=100.0, atr=2.0, p10=94.0, p50=104.0, p90=110.0,
                support=97.0, resistance=106.0, next_resistance=108.0)
    base.update(kw)
    return make_plan(**base)


def test_buy_plan_levels():
    p = plan()
    assert p.t1 == 104.0               # min(p50, resistance 106)
    assert p.t2 == 108.0               # min(p90, next resistance)
    assert p.sl == 96.0                # max(p10 94, support 97 - 0.5*ATR)
    assert p.rr == pytest.approx(4 / 4)
    assert (p.entry_lo, p.entry_hi) == (99.0, 101.0)


def test_sell_plan_mirrors():
    p = plan(side="SELL", p10=92.0, p50=96.0, p90=106.0, support=95.0, resistance=103.0, next_support=93.0)
    assert p.t1 == 96.0 and p.t2 == 93.0 and p.sl == 104.0 and p.valid


def test_invalid_when_median_below_entry():
    assert not plan(p50=99.0).valid


def bars(path):
    a = np.asarray(path, float)  # rows: open, high, low, close
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def test_same_day_target_and_stop_counts_as_stop():
    p = plan()
    r = simulate(p, *bars([[100, 105, 95, 100]]))  # T1 104 and SL 96 both inside the first bar
    assert r["sl_hit"] and not r["t1_hit"]
    assert r["ret"] == pytest.approx(-0.04 - 0.005)


def test_t1_then_t2():
    p = plan()
    r = simulate(p, *bars([[100, 101, 99, 100], [100, 104.5, 99.5, 104], [104, 109, 103, 108]]))
    assert r["t1_hit"] and r["t2_hit"] and r["days_to_t1"] == 2
    assert r["ret"] == pytest.approx(0.5 * 0.04 + 0.5 * 0.08 - 0.005)


def test_t1_then_trailed_stop_at_entry():
    p = plan()
    r = simulate(p, *bars([[100, 104.5, 99.5, 104], [103, 103, 99, 99.5]]))
    assert r["t1_hit"] and not r["t2_hit"] and not r["sl_hit"]
    assert r["ret"] == pytest.approx(0.5 * 0.04 + 0.5 * (99 / 100 - 1) * 0 + 0.5 * 0 - 0.005, abs=0.011)


def test_gap_outside_entry_zone_is_not_filled():
    assert not simulate(plan(), *bars([[103, 104, 102, 103]]))["filled"]


def test_expired_exits_at_last_close():
    r = simulate(plan(), *bars([[100, 101, 99, 100], [100, 102, 99, 101.5]]))
    assert r["expired"] and r["ret"] == pytest.approx(0.015 - 0.005)


def test_summary_counts():
    rows = [dict(date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), rr=1.0,
                 **simulate(plan(), *bars(b))) for i, b in enumerate(
        [[[100, 105, 95, 100]], [[100, 104.5, 99.5, 104], [104, 109, 103, 108]], [[103, 104, 102, 103]]])]
    s = summarize(pd.DataFrame(rows))
    assert s["n_signals"] == 3 and s["n_trades"] == 2
    assert s["sl_hit"] == 0.5 and s["t1_hit"] == 0.5 and s["t2_hit"] == 0.5
