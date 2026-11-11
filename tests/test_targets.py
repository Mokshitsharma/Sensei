"""Price-target stack: point-in-time features, labels, CPCV purging, win
metrics (SYNTHETIC data)."""

import numpy as np
import pandas as pd
import pytest

from src.data.clean import clean_prices
from src.horizon.levels import build_all
from src.targets.cv import covering_splits, cpcv_splits
from src.targets.features import CANDIDATES, build_target_panel
from src.targets.labels import add_labels
from src.targets.metrics import near_metrics, range_metrics, touch_metrics

N = 900
TICKERS = ["AAA.NS", "BBB.NS", "CCC.NS"]


def raw_bars(perturb_from=None, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=N)
    frames = []
    for i, t in enumerate(["^NSEI", *TICKERS]):
        r = rng.normal(0.0003, 0.012 + 0.003 * i, N)
        if perturb_from is not None:
            r[perturb_from:] = np.random.default_rng(50 + i).normal(-0.002, 0.03, N - perturb_from)
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(np.random.default_rng(90 + i).normal(0, 0.003, N))
        frames.append(pd.DataFrame({"ticker": t, "date": dates, "open": o, "high": np.maximum(c, o) * 1.01,
                                    "low": np.minimum(c, o) * 0.99, "close": c, "volume": 1e6 + i}))
    return pd.concat(frames, ignore_index=True)


def macro(perturb_from=None):
    """SYNTHETIC macro series on their own calendars (US dates include days
    the NSE calendar does not)."""
    rng = np.random.default_rng(3)
    out = []
    for t, cal in (("^INDIAVIX", pd.bdate_range("2015-01-01", periods=N)),
                   ("INR=X", pd.date_range("2015-01-01", periods=int(N * 1.4), freq="D")),
                   ("BZ=F", pd.bdate_range("2014-12-31", periods=N)),
                   ("^GSPC", pd.bdate_range("2014-12-31", periods=N))):
        v = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(cal))))
        if perturb_from is not None:
            cut = pd.bdate_range("2015-01-01", periods=N)[perturb_from]
            v = np.where(cal >= cut, v * 3, v)
        out.append(pd.DataFrame({"ticker": t, "date": cal, "close": v}))
    return pd.concat(out, ignore_index=True)


def panel(perturb_from=None):
    bars, _ = clean_prices(raw_bars(perturb_from))
    _, lv = build_all(bars)
    return build_target_panel(bars, macro(perturb_from), lv)


def test_every_feature_ignores_future_data():
    k = 600
    a, b = panel(), panel(perturb_from=k)
    cut = pd.bdate_range("2015-01-01", periods=N)[k - 1]
    feats = [c for c in CANDIDATES if c != "sector"]
    fa = a[a.date <= cut].set_index(["ticker", "date"])[feats]
    fb = b[b.date <= cut].set_index(["ticker", "date"])[feats]
    for f in feats:  # one assertion per feature so a failure names it
        pd.testing.assert_series_equal(fa[f], fb[f], check_names=False, obj=f)
    later = a[a.date > cut].set_index(["ticker", "date"])[feats]
    assert not later.equals(b[b.date > cut].set_index(["ticker", "date"])[feats])


def test_macro_from_other_markets_is_lagged_one_day():
    p = panel()
    m = macro()
    sp = m[m.ticker == "^GSPC"].set_index("date")["close"]
    row = p[p.ticker == "AAA.NS"].iloc[400]
    prior = sp[sp.index < row["date"]]
    expected = np.log(prior.iloc[-1] / prior.iloc[-2])
    assert row["sp500_ret_1"] == pytest.approx(expected, rel=1e-5)


def test_touch_labels_match_brute_force():
    p = add_labels(panel(), h=5, ks=(1.0,))
    g = p[p.ticker == "BBB.NS"].reset_index(drop=True)
    i = 300
    c, s = g.at[i, "close"], g.at[i, "sigma"]
    up = g.loc[i + 1:i + 5, "high"].max() >= c * np.exp(s * np.sqrt(5))
    dn = g.loc[i + 1:i + 5, "low"].min() <= c * np.exp(-s * np.sqrt(5))
    assert g.at[i, "up_1.0"] == float(up) and g.at[i, "dn_1.0"] == float(dn)
    assert g.at[i, "fwd"] == pytest.approx(np.log(g.at[i + 5, "close"] / c))
    assert np.isnan(g["up_1.0"].iloc[-1]) and g["end"].iloc[-6] == g["date"].iloc[-1]


def test_cpcv_split_count_covering_and_embargo():
    p = add_labels(panel(), h=10, ks=(1.0,)).dropna(subset=["fwd"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    splits = cpcv_splits(p["date"], p["end"], cal, n_groups=6, k_test=2, embargo=10)
    assert len(splits) == 15
    groups = np.array_split(np.sort(p["date"].unique()), 6)
    for s in splits:
        tr = p.iloc[s.train]
        for g in s.test_groups:
            end = groups[g][-1]
            j = min(len(cal) - 1, cal.searchsorted(end) + 10)
            assert not ((tr["date"] > end) & (tr["date"] <= cal[j])).any()  # embargo
    cov = covering_splits(splits)
    assert len(cov) == 3 and sorted(np.concatenate([s.test for s in cov])) == list(range(len(p)))


def test_cpcv_train_windows_never_overlap_test_groups():
    p = add_labels(panel(), h=10, ks=(1.0,)).dropna(subset=["fwd"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(p["date"].unique()))
    groups = np.array_split(np.sort(p["date"].unique()), 6)
    for s in cpcv_splits(p["date"], p["end"], cal, embargo=10):
        tr = p.iloc[s.train]
        for g in s.test_groups:
            a, b = groups[g][0], groups[g][-1]
            assert not ((tr["date"] <= b) & (tr["end"] >= a)).any()


def test_touch_metrics_baselines_and_coverage():
    rng = np.random.default_rng(0)
    n = 4000
    rows = pd.DataFrame({"date": np.repeat(pd.bdate_range("2020-01-01", periods=400), 10),
                         "up_1.0": (rng.uniform(size=n) < 0.4).astype(float),
                         "dn_1.0": (rng.uniform(size=n) < 0.3).astype(float),
                         "touch0": 1.0, "sigma": 0.01})
    rows["pub_side"] = np.where(rows["up_1.0"] == 1, "up", None)  # a perfect up-picker
    rows["pub_k"] = np.where(rows["pub_side"].notna(), 1.0, np.nan)
    m = touch_metrics(rows, (1.0,), h=5)
    assert m["win_rate"] == 1.0 and m["coverage"] == pytest.approx(rows["up_1.0"].mean())
    assert m["baseline_always_up"] == pytest.approx(rows["up_1.0"].mean())
    assert m["baseline_random"] == pytest.approx(0.5 * (rows["up_1.0"].mean() + rows["dn_1.0"].mean()))
    assert m["edge_lo"] > 0.5


def test_near_and_range_metrics_against_hand_computed():
    rows = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=4), "fwd": [0.01, -0.02, 0.0, 0.05],
                         "q50": [0.01, 0.02, 0.0, 0.0], "sigma": 0.01, "lo": [-0.02] * 4, "hi": [0.02] * 4})
    b = near_metrics(rows, 0.005, h=1)
    assert b["win_rate"] == 0.5          # rows 0 and 2 land on target
    assert b["flat_reference"] == 0.25   # only row 2 closes flat
    c = range_metrics(rows, "lo", "hi", h=1)
    assert c["win_rate"] == 0.75 and c["baseline_flat_same_width"] == 0.75
    assert c["avg_width_pct"] == pytest.approx(np.exp(0.02) - np.exp(-0.02))
