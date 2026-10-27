"""No-lookahead: changing prices after day k must not change any feature,
prediction or position on days <= k (synthetic data, labelled as such)."""

import numpy as np
import pandas as pd
import pytest

from src.backtest.walkforward import purge_train
from src.domain.indicators import add_indicators
from src.ml.features import build_features
from src.ml.model import build_model
from src.utils.config import FEATURE_COLUMNS, TARGET_RETURN


def synthetic_ohlcv(n=400, seed=0, start="2019-01-01"):
    """SYNTHETIC random-walk bars, not market data."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({"date": pd.bdate_range(start, periods=n), "open": close, "high": high,
                         "low": low, "close": close, "volume": rng.integers(1e5, 1e6, n).astype(float)})


def perturb_after(df, k, seed=1):
    out = df.copy()
    rng = np.random.default_rng(seed)
    f = np.exp(np.cumsum(rng.normal(0, 0.05, len(df) - k)))
    for c in ("open", "high", "low", "close"):
        out.loc[k:, c] = out.loc[k:, c].values * f
    return out


def features(df):
    f = build_features(add_indicators(df))
    f["target_end_date"] = f["date"].shift(-5)
    return f


@pytest.mark.parametrize("k", [120, 250, 399])
def test_features_do_not_use_future_prices(k):
    df = synthetic_ohlcv()
    a = features(df)
    b = features(perturb_after(df, k))
    pd.testing.assert_frame_equal(a.loc[: k - 1, FEATURE_COLUMNS], b.loc[: k - 1, FEATURE_COLUMNS])


def walk_forward_positions(df, test_start, test_end):
    f = features(df)
    train = purge_train(f.dropna(subset=FEATURE_COLUMNS + [TARGET_RETURN, "target_end_date"]), test_start)
    test = f[(f["date"] >= test_start) & (f["date"] <= test_end)].dropna(subset=FEATURE_COLUMNS)
    m = build_model("random_forest", task="regression")
    m.set_params(n_estimators=30, n_jobs=1)  # small for test speed; same algorithm
    m.fit(train[FEATURE_COLUMNS].values, train[TARGET_RETURN].values)
    pred = pd.Series(m.predict(test[FEATURE_COLUMNS].values), index=test["date"])
    return pred, (pred > 0).astype(float)


def test_walk_forward_signals_unchanged_when_future_changes():
    df = synthetic_ohlcv(n=500)
    test_start = df["date"].iloc[300]
    test_end = df["date"].iloc[399]
    pred_a, pos_a = walk_forward_positions(df, test_start, test_end)
    # Change everything after the test window and also the second half of it.
    k = 350
    pred_b, pos_b = walk_forward_positions(perturb_after(df, k), test_start, test_end)
    cut = df["date"].iloc[k - 1]
    pd.testing.assert_series_equal(pred_a[:cut], pred_b[:cut])
    pd.testing.assert_series_equal(pos_a[:cut], pos_b[:cut])
    assert not pred_a[cut:].equals(pred_b[cut:])  # the perturbation did reach later days


def test_purged_training_set_ignores_test_period_prices():
    df = synthetic_ohlcv(n=500)
    test_start = df["date"].iloc[300]
    f1 = features(df)
    f2 = features(perturb_after(df, 300))
    t1 = purge_train(f1.dropna(subset=FEATURE_COLUMNS + [TARGET_RETURN, "target_end_date"]), test_start)
    t2 = purge_train(f2.dropna(subset=FEATURE_COLUMNS + [TARGET_RETURN, "target_end_date"]), test_start)
    pd.testing.assert_frame_equal(t1[FEATURE_COLUMNS + [TARGET_RETURN]], t2[FEATURE_COLUMNS + [TARGET_RETURN]])
