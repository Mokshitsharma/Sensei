"""No-lookahead tests for the multi-horizon engine (SYNTHETIC data)."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.horizon_engine import (
    EngineConfig, RegimeCache, assign_periods, calibrate_and_tune, replay, walk_forward,
)
from src.data.clean import clean_prices, trading_calendar
from src.horizon.features import FEATURES, build_panel
from src.horizon.model import HorizonModel
from src.horizon.regime import index_log_returns
from src.horizon.signal import tune_rule

N = 1100
TICKERS = ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"]
H = 21


def synthetic_bars(seed=0, perturb_from=None):
    """SYNTHETIC random-walk bars, not market data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=N)
    frames = []
    for i, t in enumerate(["^NSEI", *TICKERS]):
        r = rng.normal(0.0004, 0.012 + 0.002 * i, N)
        if perturb_from is not None:
            r[perturb_from:] = np.random.default_rng(99 + i).normal(-0.003, 0.03, N - perturb_from)
        close = 100 * np.exp(np.cumsum(r))
        frames.append(pd.DataFrame({"ticker": t, "date": dates, "open": close, "high": close * 1.01,
                                    "low": close * 0.99, "close": close,
                                    "volume": rng.integers(1e5, 1e6, N).astype(float)}))
    bars, _ = clean_prices(pd.concat(frames, ignore_index=True))
    return bars


CFG = EngineConfig(horizons=[H], refit_every=60, train_stride=5, min_train_rows=150,
                   test_days=150, val_days=200, min_val_days=100)


def run(bars):
    cal = trading_calendar(bars)
    panel = build_panel(bars, horizons=[H])
    rc = RegimeCache(index_log_returns(bars[bars.ticker == "^NSEI"].set_index("date")["close"]))
    preds, folds = walk_forward(panel, cal, rc, H, CFG, log=lambda *_: None)
    return cal, panel, preds, folds


@pytest.fixture(scope="module")
def base():
    return run(synthetic_bars())


def test_every_fold_trains_only_on_resolved_labels(base):
    cal, panel, preds, folds = base
    assert len(folds) >= 5
    for f in folds:
        assert pd.Timestamp(f.train_max_target_end) <= pd.Timestamp(f.refit_date)
        assert pd.Timestamp(f.train_max_date) <= pd.Timestamp(f.refit_date)
        assert pd.Timestamp(f.regime_fit_end) <= pd.Timestamp(f.refit_date)
    # each prediction comes from a model fitted on or before its date
    assert (preds["refit_date"] <= preds["date"]).all()


def test_features_ignore_future_prices():
    k = 800
    a = build_panel(synthetic_bars(), horizons=[H]).set_index(["ticker", "date"])
    b = build_panel(synthetic_bars(perturb_from=k), horizons=[H]).set_index(["ticker", "date"])
    cut = pd.bdate_range("2012-01-02", periods=N)[k - 1]
    feats = [f for f in FEATURES if f in a.columns]
    pd.testing.assert_frame_equal(a.loc[(slice(None), slice(None, cut)), feats],
                                  b.loc[(slice(None), slice(None, cut)), feats])


def test_predictions_unchanged_when_future_prices_change(base):
    k = 800
    _, _, pa, _ = base
    _, _, pb, _ = run(synthetic_bars(perturb_from=k))
    cut = pd.bdate_range("2012-01-02", periods=N)[k - 1]
    cols = ["ticker", "date", "p_raw", "q10", "q50", "q90", "p_calm"]
    a = pa.loc[pa.date <= cut, cols].reset_index(drop=True)
    b = pb.loc[pb.date <= cut, cols].reset_index(drop=True)
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)
    later_a = pa.loc[pa.date > cut, "p_raw"].to_numpy()
    later_b = pb.loc[pb.date > cut, "p_raw"].to_numpy()
    assert not np.allclose(later_a, later_b)  # the perturbation did reach later predictions


def test_validation_labels_resolve_before_test_starts(base):
    cal, _, preds, _ = base
    p, split = assign_periods(preds, cal, H, CFG)
    assert split.mode == "held_out_test"
    val, test = p[p.period == "validation"], p[p.period == "test"]
    assert len(val) and len(test)
    assert val["end"].max() < test["date"].min()


def test_calibration_and_thresholds_ignore_test_outcomes(base):
    cal, _, preds, _ = base
    p, _ = assign_periods(preds, cal, H, CFG)
    _, cal_a, rule_a = calibrate_and_tune(p, H, CFG)
    p2 = p.copy()
    test = p2.period == "test"
    p2.loc[test, "fwd"] = -p2.loc[test, "fwd"]  # flip every test outcome
    _, cal_b, rule_b = calibrate_and_tune(p2, H, CFG)
    assert cal_a == cal_b and rule_a == rule_b


def test_model_roundtrip(tmp_path, base):
    _, panel, _, _ = base
    train = panel.dropna(subset=[f"fwd_{H}"]).assign(p_calm=0.5).iloc[::3]
    m = HorizonModel(horizon=H, cost=0.005).fit(train)
    m.save(tmp_path)
    m2 = HorizonModel.load(tmp_path, H, runtime="native")
    x = train.head(50)
    pd.testing.assert_frame_equal(m.predict(x), m2.predict(x))


def test_replay_returns_one_row_per_horizon(base):
    cal, _, preds, _ = base
    p, _ = assign_periods(preds, cal, H, CFG)
    p, _, _ = calibrate_and_tune(p, H, CFG)
    r = replay(p, "AAA.NS", str(p.date.iloc[len(p) // 2].date()))
    assert len(r) == 1 and r["horizon"].iloc[0] == H


def test_tune_rule_picks_lowest_threshold_meeting_target():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    fwd = np.where(rng.uniform(0, 1, 20000) < p, 0.05, -0.05)  # perfectly calibrated
    rule = tune_rule(21, p, fwd, np.ones_like(p), np.ones_like(p), cost=0.005)
    assert rule.buy_target_met
    assert 0.55 <= rule.buy_threshold <= 0.65  # mean P(up | p>=t) = (1+t)/2 >= 0.8 at t~0.6
    assert rule.val_buy_precision >= 0.8


def test_tcn_predictions_unchanged_when_future_prices_change():
    """TCN classifier: lookback windows and scaler use only past rows."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    import dataclasses
    cfg = dataclasses.replace(CFG, tcn_horizons=[H])

    def run_tcn(bars):
        cal = trading_calendar(bars)
        panel = build_panel(bars, horizons=[H])
        rc = RegimeCache(index_log_returns(bars[bars.ticker == "^NSEI"].set_index("date")["close"]))
        return walk_forward(panel, cal, rc, H, cfg, log=lambda *_: None)[0]

    k = 800
    a = run_tcn(synthetic_bars())
    b = run_tcn(synthetic_bars(perturb_from=k))
    cut = pd.bdate_range("2012-01-02", periods=N)[k - 1]
    pa = a.loc[a.date <= cut, "p_raw"].to_numpy()
    pb = b.loc[b.date <= cut, "p_raw"].to_numpy()
    assert len(pa) > 100
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-6)


def test_onnx_runtime_matches_native(tmp_path, base):
    pytest.importorskip("onnxmltools")
    pytest.importorskip("onnxruntime")
    _, panel, _, _ = base
    train = panel.dropna(subset=[f"fwd_{H}"]).assign(p_calm=0.5).iloc[::3]
    m = HorizonModel(horizon=H, cost=0.005).fit(train)
    m.save(tmp_path)
    x = train.head(40)
    native = HorizonModel.load(tmp_path, H, runtime="native").predict(x)
    onnx = HorizonModel.load(tmp_path, H, runtime="onnx")
    assert onnx.onnx and onnx.clf is None
    np.testing.assert_allclose(onnx.predict(x).to_numpy(), native.to_numpy(), atol=1e-5)
    assert onnx.native_clf() is not None  # lazy native load for SHAP
