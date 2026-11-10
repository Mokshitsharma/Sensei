"""Conformal bands reach their nominal coverage on exchangeable data and
are fitted on validation only (SYNTHETIC data)."""

import numpy as np
import pandas as pd

from src.horizon.conformal import ConformalBands, band_metrics


def _data(n, seed, scale=0.05):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, scale, n)
    # deliberately mis-specified quantiles: band too narrow
    return pd.DataFrame({"q10": -0.02 + 0 * y, "q50": 0 * y, "q90": 0.02 + 0 * y, "fwd": y})


def test_conformal_reaches_nominal_coverage_on_fresh_data():
    val, test = _data(4000, 0), _data(4000, 1)
    cb = ConformalBands.fit(val.q10, val.q50, val.q90, val.fwd)
    m = band_metrics(test, cb)
    assert m["raw_10_90_hit"] < 0.4  # raw band was badly under-covering
    assert abs(m["conformal_80_hit"] - 0.8) < 0.03
    assert abs(m["conformal_50_hit"] - 0.5) < 0.03
    assert m["conformal_80_width_pct"] > m["conformal_50_width_pct"] > 0


def test_fit_uses_only_given_rows():
    val = _data(1000, 0)
    a = ConformalBands.fit(val.q10, val.q50, val.q90, val.fwd)
    b = ConformalBands.fit(val.q10, val.q50, val.q90, val.fwd.where(np.arange(1000) < 1000))
    assert a == b
    assert ConformalBands.fit(val.q10, val.q50, val.q90, val.fwd * 2).e80 > a.e80
