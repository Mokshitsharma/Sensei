"""Point-in-time checks for scripts/acc_run.with_ext (earnings + news)."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSEI_HOME", str(tmp_path))
    sys.path.insert(0, str(ROOT))
    import scripts.acc_run as A
    return importlib.reload(A)


def test_earnings_and_news_are_point_in_time(monkeypatch, tmp_path):
    A = _load(monkeypatch, tmp_path)
    days = pd.bdate_range("2024-01-01", periods=10)
    df = pd.DataFrame({"ticker": "X.NS", "date": days})
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    pd.DataFrame({"ticker": ["X.NS"], "date": [days[5]]}).to_parquet(data / "earnings.parquet")
    pd.DataFrame({"ticker": "X.NS", "date": days, "tone": np.arange(10, dtype=float),
                  "articles": 1.0}).to_parquet(data / "news_gdelt.parquet")
    out = A.with_ext(df)
    # results on day 5: flagged on days 3 and 4 (within 2 sessions), not on day 5 itself or after
    assert out["earn_in_2"].tolist()[:5] == [0, 0, 0, 1, 1] and np.isnan(out.loc[5, "earn_in_2"])  # no later date known
    assert out.loc[5, "days_since_earn"] == 0 and out.loc[7, "days_since_earn"] == 2
    assert np.isnan(out.loc[2, "days_since_earn"])
    # news for date t is the value dated strictly before t
    assert np.isnan(out.loc[0, "news_tone_1"]) and out.loc[4, "news_tone_1"] == 3.0
