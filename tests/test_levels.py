"""Support/resistance store: point-in-time correctness and incremental
updates (SYNTHETIC data)."""

import numpy as np
import pandas as pd
import pytest

from src.etl import serving_store as ss
from src.horizon import levels as lv


def bars(n=700, seed=0, perturb_from=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.015, n)
    if perturb_from is not None:
        r[perturb_from:] = np.random.default_rng(7).normal(-0.004, 0.04, n - perturb_from)
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": pd.bdate_range("2018-01-01", periods=n), "close": close,
                         "high": close * (1 + rng.uniform(0, 0.02, n)), "low": close * (1 - rng.uniform(0, 0.02, n))})


def test_level_features_do_not_use_future_bars():
    k = 450
    _, a = lv.build(bars(), "X")
    _, b = lv.build(bars(perturb_from=k), "X")
    pd.testing.assert_frame_equal(a.iloc[:k], b.iloc[:k])
    assert not a.iloc[k + 20:].equals(b.iloc[k + 20:])


def test_pivot_is_first_seen_only_after_confirmation_window():
    g = bars()
    st, _ = lv.build(g, "X")
    dates = list(g["date"])
    for L in st.levels:
        assert dates.index(L.first_seen) >= lv.W  # a pivot needs W later bars


def test_levels_as_of_excludes_levels_from_after_T():
    g = bars()
    st, _ = lv.build(g, "X")
    con = ss.connect(":memory:")
    ss.write_levels(con, st)
    table = ss.levels_table(con)
    T = g["date"].iloc[300]
    pit = lv.levels_as_of(table, "X", T)
    assert len(pit) > 0
    assert (pd.to_datetime(pit["first_seen"]) <= T).all()
    assert (pd.to_datetime(pit["broken_on"]).isna() | (pd.to_datetime(pit["broken_on"]) > T)).all()
    # same ids as a state built only from bars up to T (prices/touch counts may have moved on later)
    st_T, _ = lv.build(g[g["date"] <= T], "X")
    assert set(pit["level_id"]) == {L.level_id for L in st_T.levels if L.active}


def test_incremental_update_matches_full_build():
    g = bars()
    con = ss.connect(":memory:")
    first = g.iloc[:650]
    assert ss.update_levels(con, first, "X") == 650
    assert ss.update_levels(con, g, "X") == 50  # only the new bars are stepped
    assert ss.update_levels(con, g, "X") == 0
    full, _ = lv.build(g, "X")
    inc = ss.load_state(con, "X")
    a = sorted((L.level_id, round(L.level, 8), L.touches, L.active) for L in full.levels)
    b = sorted((L.level_id, round(L.level, 8), L.touches, L.active) for L in inc.levels)
    assert a == b and inc.n_bars == full.n_bars
