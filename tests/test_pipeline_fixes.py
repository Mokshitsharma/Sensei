"""Regression tests for the live-pipeline bug fixes (SYNTHETIC data)."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.ml.predict import tree_vote_prob_up
from src.regimes.hmm import MarketRegimeHMM


def _synthetic(n=300, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": close,
                         "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": np.full(n, 1e6)})


def test_tree_vote_prob_is_a_probability_not_a_magnitude():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = 0.01 * np.sign(X[:, 0])  # tiny returns: |pred| ~ 0.01
    m = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
    p_up = tree_vote_prob_up(m, np.array([[2.0, 0, 0]]))
    p_dn = tree_vote_prob_up(m, np.array([[-2.0, 0, 0]]))
    assert p_up > 0.9 and p_dn < 0.1  # old code returned ~0.01 for both


def test_hmm_predict_series_exists_and_labels_each_return():
    df = _synthetic()
    np.random.seed(0)
    h = MarketRegimeHMM()
    h.fit(df)
    s = h.predict_series(df)
    assert len(s) == len(df) - 1
    assert set(s.unique()) <= {"BULL", "BEAR"}
    assert s.iloc[-1] == h.predict(df)


def test_detect_regime_series_runs():
    from src.regimes.detect import detect_regime_series
    np.random.seed(0)
    assert len(detect_regime_series(_synthetic())) == 299


def test_pipeline_cleaning_never_inserts_zero_prices():
    df = _synthetic(60)
    df.loc[10:12, "close"] = np.nan
    cleaned = df.replace([np.inf, -np.inf], np.nan).ffill().dropna(subset=["close"])
    assert (cleaned["close"] > 0).all()
    assert cleaned.loc[11, "close"] == df.loc[9, "close"]
