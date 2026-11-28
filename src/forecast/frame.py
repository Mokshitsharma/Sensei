"""Forecast-engine frame: v1 target-panel features + Alpha158-style features on the corrected
calendar (^NSEI dates + NSE sessions it lacks), plus labels for one horizon.

Caches in SENSEI_HOME/cache, keyed by the prices file and the calendar version:
    fc_panel_<key>.parquet       features, all dates
    fc_h<h>_<key>.parquet        features + labels for horizon h
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import paths

HOLD_START = pd.Timestamp("2026-05-11")
VERSION = "fc1"


def _key() -> str:
    pq = paths.prices_parquet()
    cal = Path(__file__).resolve().parents[1] / "data" / "nse_extra_sessions.json"
    cal_h = hashlib.sha256(cal.read_bytes()).hexdigest()[:8] if cal.exists() else "none"
    return hashlib.sha256(f"{pq.stat().st_size}-{pq.stat().st_mtime}-{cal_h}-{VERSION}".encode()).hexdigest()[:12]


def panel() -> pd.DataFrame:
    from src.acc.alpha import alpha_features
    from src.data.clean import clean_prices, nse_extra_sessions
    from src.data.nifty50 import INDEX_TICKER, MACRO_TICKERS, TICKER_SECTOR, backtest_universe
    from src.etl.store import read_prices_parquet
    from src.horizon.levels import build_all
    from src.targets.features import build_target_panel

    cache = paths.home() / "cache" / f"fc_panel_{_key()}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    pq = paths.prices_parquet()
    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    bars, _ = clean_prices(read_prices_parquet(pq, tickers=backtest_universe() + [INDEX_TICKER], columns=cols),
                           extra_sessions=nse_extra_sessions())
    macro = read_prices_parquet(pq, tickers=list(MACRO_TICKERS.values()), columns=["ticker", "date", "close"])
    _, lv = build_all(bars)
    p = build_target_panel(bars, macro, lv)
    stocks = bars[bars["ticker"] != INDEX_TICKER]
    codes = {s: i for i, s in enumerate(sorted(set(TICKER_SECTOR.values())))}
    al = alpha_features(stocks, pd.Series({t: codes[s] for t, s in TICKER_SECTOR.items()}))
    p = p.merge(al, on=["ticker", "date"], how="left")
    if "volume" not in p:
        p = p.merge(stocks[["ticker", "date", "volume"]], on=["ticker", "date"], how="left")
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    p = p[p["vol_21"] > 0].reset_index(drop=True)
    p["sigma"] = p["vol_21"].astype(float)
    cache.parent.mkdir(parents=True, exist_ok=True)
    p.to_parquet(cache, index=False)
    return p


def frame(h: int) -> pd.DataFrame:
    from src.forecast.labels import add_labels

    cache = paths.home() / "cache" / f"fc_h{h}_{_key()}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    p = panel()
    f = add_labels(p, h)
    f["ex"] = f["fwd"] - f.groupby("date")["fwd"].transform("mean")
    f["rid"] = np.arange(len(f))
    f.to_parquet(cache, index=False)
    (cache.with_suffix(".json")).write_text(json.dumps({"h": h, "rows": len(f), "key": _key()}))
    return f


def dev_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose label resolves before the holdout. The holdout itself is never returned here."""
    return df[(df["date"] < HOLD_START) & (df["end"] < HOLD_START) & df["fwd"].notna()].reset_index(drop=True)
