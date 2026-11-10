"""features_daily: incremental appends equal a full recompute; store-built
panel equals build_panel; universe ranks (SYNTHETIC data)."""

import numpy as np
import pandas as pd

from src.etl import serving_store as ss
from src.horizon import feature_store as fs
from src.horizon.features import FEATURES, build_panel
from tests.test_horizon_leakage import synthetic_bars


def test_incremental_sync_matches_full_recompute():
    bars = synthetic_bars()
    dates = sorted(bars["date"].unique())
    con = ss.connect(":memory:")
    fs.sync(con, bars[bars["date"] <= dates[-30]])
    for d in dates[-29:]:  # one new day at a time, like the nightly job
        assert fs.sync(con, bars[bars["date"] <= d]) == 4
    assert fs.sync(con, bars) == 0
    stored = ss.read_features(con).set_index(["ticker", "date"]).sort_index()
    full = build_panel(bars, horizons=[]).set_index(["ticker", "date"]).sort_index()
    cols = [c for c in FEATURES if c in stored.columns]
    np.testing.assert_allclose(stored.loc[full.index, cols].to_numpy(float), full[cols].to_numpy(float),
                               rtol=1e-5, atol=1e-6)


def test_panel_from_store_labels_match_build_panel():
    bars = synthetic_bars()
    con = ss.connect(":memory:")
    fs.sync(con, bars, tail=10_000)
    a = fs.panel_from_store(con, [21]).set_index(["ticker", "date"]).sort_index()
    b = build_panel(bars, horizons=[21]).set_index(["ticker", "date"]).sort_index()
    np.testing.assert_allclose(a.loc[b.index, "fwd_21"], b["fwd_21"], rtol=1e-5, atol=1e-6)


def test_universe_ranks_match_cross_sectional_rank():
    bars = synthetic_bars()
    panel = build_panel(bars, horizons=[])
    last = panel[panel["date"] == panel["date"].max()]
    one = last[last["ticker"] == "AAA.NS"].assign(rank_ret_63=1.0)  # what a 1-ticker panel would say
    fixed = fs.universe_ranks(one, panel)
    assert fixed["rank_ret_63"].iloc[0] == last.loc[last.ticker == "AAA.NS", "rank_ret_63"].iloc[0]


def test_training_panel_from_store_equals_build_panel(tmp_path):
    bars = synthetic_bars()
    a = fs.training_panel(bars, [21], tmp_path / "s.duckdb").set_index(["ticker", "date"]).sort_index()
    b = build_panel(bars, horizons=[21]).set_index(["ticker", "date"]).sort_index()
    assert a.index.equals(b.index)
    cols = [c for c in FEATURES if c in a.columns] + ["fwd_21"]
    np.testing.assert_allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), rtol=1e-5, atol=1e-6)
