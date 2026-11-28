"""Forecast-engine labels and calibration (SYNTHETIC bars, labelled as such)."""

import numpy as np
import pandas as pd

from src.forecast import calib
from src.forecast.labels import ticker_labels


def bars(close, high=None, low=None, open_=None, sigma=0.01):
    close = np.asarray(close, float)
    return pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=len(close)),
                         "open": close if open_ is None else np.asarray(open_, float),
                         "high": close * 1.001 if high is None else np.asarray(high, float),
                         "low": close * 0.999 if low is None else np.asarray(low, float),
                         "close": close, "sigma": sigma})


def test_touch_and_target_before_stop():
    # SYNTHETIC: flat at 100 for 20 days (ATR ~0.2), then a +3% day
    c = np.r_[np.full(20, 100.0), 103.0, 103.0, 103.0]
    g = bars(c)
    lab = ticker_labels(g, h=2, ks=(1.0,))
    t = 19  # day before the jump; d = 1.0 * 0.01 * sqrt(2) = 1.41%
    assert lab.loc[t, "up_1.0"] == 1 and lab.loc[t, "tb_1.0"] == 1 and lab.loc[t, "tbo_1.0"] == 1
    assert np.isnan(lab.loc[10, "up_1.0"])  # ATR14 not yet defined
    assert lab.loc[15, "up_1.0"] == 0 and lab.loc[15, "tbo_1.0"] == 0  # flat window: time-out
    assert np.isnan(lab.loc[len(c) - 1, "up_1.0"])  # no future window


def test_stop_first_and_same_day_is_stop():
    c = np.full(25, 100.0)
    lo = c * 0.999
    hi = c * 1.001
    lo[20], hi[20] = 95.0, 103.0  # one day touches both: conservative = stop
    g = bars(c, high=hi, low=lo)
    lab = ticker_labels(g, h=3, ks=(1.0,))
    assert lab.loc[19, "tbo_1.0"] == -1 and lab.loc[19, "tb_1.0"] == 0


def test_gap_open_past_target_counts_as_target():
    c = np.full(25, 100.0)
    o, hi, lo = c.copy(), c * 1.001, c * 0.999
    o[20], hi[20], lo[20] = 104.0, 104.5, 95.0  # opens above target, later falls through the stop
    g = bars(c, high=hi, low=lo, open_=o)
    lab = ticker_labels(g, h=3, ks=(1.0,))
    assert lab.loc[19, "tbo_1.0"] == 1


def test_isotonic_calibration_and_ece():
    rng = np.random.default_rng(0)  # SYNTHETIC scores: true p = score**2
    s = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < s ** 2).astype(float)
    cal = calib.fit(s[:10000], y[:10000])
    p = cal.predict(s[10000:])
    assert calib.ece(p, y[10000:]) < 0.02
    assert calib.ece(s[10000:], y[10000:]) > 0.1  # raw scores are miscalibrated


def _lever_frame(seed=0, n_days=60, n_tk=12):
    rng = np.random.default_rng(seed)  # SYNTHETIC
    days = pd.bdate_range("2024-01-01", periods=n_days)
    tks = [f"T{i}.NS" for i in range(n_tk)]
    rows = [{"date": d, "ticker": t, "fwd": rng.normal(0, 0.02), "gap_next": rng.normal(0, 0.003),
             "score": rng.normal(), "sigma": rng.uniform(0.01, 0.03), "stop_dist": 0.05,
             "tbo_1.0": rng.choice([-1.0, 0.0, 1.0])} for d in days for t in tks]
    return pd.DataFrame(rows)


def test_lever_sim_costs_and_turnover():
    from src.forecast.levers import COST, simulate

    d = _lever_frame()
    pr = simulate(d, 5, buffer=15)
    assert len(pr) == 12
    first = pr.iloc[0]
    assert abs(first["gross"] - first["net"] - 1.0 * COST) < 1e-12  # first period buys 100% of the book
    assert (pr["net"] <= pr["gross"] + 1e-12).all()


def test_lever_sector_cap_and_invvol():
    from src.forecast.levers import simulate

    d = _lever_frame(1)
    d["ticker"] = d["ticker"].map({f"T{i}.NS": t for i, t in enumerate(
        ["TCS.NS", "INFY.NS", "WIPRO.NS", "HCLTECH.NS", "TECHM.NS", "LTM.NS", "SBIN.NS", "ITC.NS", "NTPC.NS",
         "ONGC.NS", "TITAN.NS", "BEL.NS"])})
    from src.data.nifty50 import TICKER_SECTOR

    pr = simulate(d, 5, buffer=15, sector_cap=2)
    for held in pr["held"]:
        secs = [TICKER_SECTOR[t] for t in held.split("|")]
        assert max(secs.count(s) for s in secs) <= 2
    assert len(simulate(d, 5, buffer=15, weights="invvol")) == len(pr)
