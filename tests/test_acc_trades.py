import numpy as np
import pandas as pd

from src.acc.trades import forward_bars, simulate, touch


def _panel(rows):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df["ticker"] = "X"
    df["date"] = pd.bdate_range("2024-01-01", periods=len(df))
    return df


def test_close_entry_target_hit_intrabar():
    p = _panel([(100, 100, 100, 100), (100.2, 101.5, 99.8, 100.5)])
    fb = forward_bars(p, 1)
    d = np.array([np.log(1.01), np.nan])
    r = simulate(fb, "up", d, entry="close")
    assert r["hit"][0] and abs(r["ret"][0] - np.log(1.01)) < 1e-9
    assert touch(fb, "up", d)[0] == 1.0 and np.isnan(touch(fb, "up", d)[1])


def test_gap_past_target_close_entry_wins_at_open_next_open_skips():
    p = _panel([(100, 100, 100, 100), (102, 103, 101.5, 102.5)])
    fb = forward_bars(p, 1)
    d = np.array([np.log(1.01), np.nan])
    r = simulate(fb, "up", d, entry="close")
    assert r["hit"][0] and abs(r["ret"][0] - np.log(1.02)) < 1e-9
    r2 = simulate(fb, "up", d, entry="next_open")
    assert r2["skipped"][0] and not r2["traded"][0]


def test_stop_first_when_both_touched_and_costs():
    p = _panel([(100, 100, 100, 100), (100, 101.5, 98.5, 100)])
    fb = forward_bars(p, 1)
    d, s = np.array([np.log(1.01), np.nan]), np.array([np.log(1 / 0.99), np.nan])
    r = simulate(fb, "up", d, entry="close", stop=s, cost=0.001)
    assert not r["hit"][0] and abs(r["ret"][0] - (np.log(0.99) - 0.002)) < 1e-9


def test_short_side_and_time_exit():
    p = _panel([(100, 100, 100, 100), (100, 100.5, 99.5, 99.7)])
    fb = forward_bars(p, 1)
    d = np.array([np.log(1.01), np.nan])
    r = simulate(fb, "dn", d, entry="close")
    assert not r["hit"][0] and abs(r["ret"][0] - np.log(100 / 99.7)) < 1e-9
