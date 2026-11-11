"""Point-in-time features for the price-target models.

Every value at NSE date t uses data available at t's close:
- stock bars dated <= t (src/horizon/features.build_panel + extras below)
- same-date cross-sections of the universe (ranks, breadth, sector means)
- India VIX (an NSE series) dated <= t
- USDINR, Brent, S&P 500: the last value dated STRICTLY BEFORE t. The US
  session for date t closes after the NSE closes, and Yahoo's FX/futures
  daily bars are not aligned to NSE hours, so same-date values could leak.
- support/resistance distances from src/horizon/levels (bar by bar)

CANDIDATES is the pool; scripts/targets_run.py keeps <= 30 that are stable
across CV folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.nifty50 import MACRO_TICKERS, TICKER_SECTOR
from src.horizon.features import build_panel

BASE = ["ret_5", "ret_10", "ret_21", "ret_63", "ret_252", "vol_21", "vol_63", "atr_pct", "rsi_14", "macd_hist_pct",
        "dist_ema20", "dist_sma200", "dist_52w_high", "dist_52w_low", "drawdown_504", "volume_z", "rel_63",
        "rel_252", "rank_ret_21", "rank_ret_63", "rank_ret_252", "idx_ret_21", "idx_ret_63", "idx_vol_21",
        "idx_dist_sma200"]
EXTRA = ["ret_1", "z_20", "z_50", "sector_rel_5", "sector_rel_21", "breadth_50", "adv_share", "gap", "range_pct",
         "close_loc", "vix", "vix_chg_5", "usdinr_ret_5", "brent_ret_5", "sp500_ret_1", "sp500_ret_5",
         "dist_support", "dist_resistance", "support_strength", "resistance_strength"]
CANDIDATES = BASE + EXTRA + ["sector"]
CATEGORICAL = ["sector"]


def _stock_extras(g: pd.DataFrame) -> pd.DataFrame:
    c, o, hi, lo = g["close"], g["open"], g["high"], g["low"]
    lc = np.log(c)
    out = pd.DataFrame(index=g.index)
    out["ret_1"] = lc.diff()
    for n in (20, 50):
        m, s = c.rolling(n).mean(), c.rolling(n).std()
        out[f"z_{n}"] = (c - m) / s
    out["gap"] = np.log(o / c.shift())
    out["range_pct"] = (hi - lo) / c
    out["close_loc"] = (c - lo) / (hi - lo).replace(0, np.nan)
    out["above_50"] = (c > c.rolling(50).mean()).astype(float).where(c.rolling(50).count() == 50)
    return out


def _asof(series: pd.Series, dates: pd.Series, strict: bool) -> np.ndarray:
    """Value of `series` (DatetimeIndex) as of each date; strict = dated before."""
    s = series.dropna().sort_index()
    left = pd.DataFrame({"date": pd.to_datetime(dates).values.astype("datetime64[ns]")}).reset_index()
    right = pd.DataFrame({"date": pd.DatetimeIndex(s.index).values.astype("datetime64[ns]"), "v": s.values})
    m = pd.merge_asof(left.sort_values("date"), right, on="date", allow_exact_matches=not strict)
    return m.sort_values("index")["v"].to_numpy()


def macro_features(dates: pd.Series, macro_raw: pd.DataFrame) -> pd.DataFrame:
    """macro_raw: long frame (ticker, date, close) of MACRO_TICKERS."""
    out = pd.DataFrame(index=dates.index)
    by = {t: g.set_index("date")["close"].sort_index() for t, g in macro_raw.groupby("ticker")}
    vix = by.get(MACRO_TICKERS["india_vix"])
    if vix is not None:
        out["vix"] = _asof(vix, dates, strict=False)
        out["vix_chg_5"] = _asof(np.log(vix).diff(5), dates, strict=False)
    for name, col, lags in (("usdinr", "usdinr_ret_5", 5), ("brent", "brent_ret_5", 5), ("sp500", "sp500_ret_5", 5)):
        s = by.get(MACRO_TICKERS[name])
        if s is not None:
            out[col] = _asof(np.log(s).diff(lags), dates, strict=True)
    sp = by.get(MACRO_TICKERS["sp500"])
    if sp is not None:
        out["sp500_ret_1"] = _asof(np.log(sp).diff(), dates, strict=True)
    return out


def build_target_panel(bars: pd.DataFrame, macro_raw: pd.DataFrame | None = None,
                       level_feats: pd.DataFrame | None = None) -> pd.DataFrame:
    """bars: cleaned stocks + ^NSEI (src/data/clean.py). Returns one row per
    (ticker, date) with CANDIDATES plus close/open/high/low for labels."""
    panel = build_panel(bars, horizons=[])
    stocks = bars[bars["ticker"] != "^NSEI"].sort_values(["ticker", "date"]).reset_index(drop=True)
    ex = stocks.groupby("ticker", group_keys=False)[["open", "high", "low", "close"]].apply(_stock_extras)
    ex = pd.concat([stocks[["ticker", "date", "open", "high", "low"]], ex], axis=1)
    panel = panel.merge(ex, on=["ticker", "date"], how="left")
    # cross-sections on the same date
    sec = panel["ticker"].map(TICKER_SECTOR).fillna("OTHER")
    for k in (5, 21):
        col = f"ret_{k}"
        panel[f"sector_rel_{k}"] = panel[col] - panel.groupby([panel["date"], sec])[col].transform("mean")
    panel["breadth_50"] = panel.groupby("date")["above_50"].transform("mean")
    panel["adv_share"] = panel.groupby("date")["ret_1"].transform(lambda s: (s > 0).mean())
    panel = panel.drop(columns=["above_50"])
    if macro_raw is not None and len(macro_raw):
        m = macro_features(panel["date"], macro_raw)
        for c in m.columns:
            panel[c] = m[c].to_numpy()
    if level_feats is not None:
        panel = panel.merge(level_feats[["ticker", "date", "dist_support", "dist_resistance", "support_strength",
                                         "resistance_strength"]], on=["ticker", "date"], how="left")
    for c in CANDIDATES:
        if c not in panel:
            panel[c] = np.nan
    num = [c for c in CANDIDATES if c != "sector"]
    panel[num] = panel[num].replace([np.inf, -np.inf], np.nan).astype("float32")
    return panel.sort_values(["ticker", "date"]).reset_index(drop=True)
