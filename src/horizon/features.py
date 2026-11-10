"""Past-only features and forward labels for the per-horizon models.

Input: cleaned long-format bars (src/data/clean.py) including the index
ticker. Output: one row per (ticker, date) with

- FEATURES: every value at date t uses bars dated <= t only (rolling windows,
  shifts into the past, same-date cross-sectional ranks).
- fwd_<h>: log return from close[t] to close[t+h] (NaN when unknown), and
  end_<h>: the date of close[t+h] (the label's "target end date"). A row may
  train a model fitted at T only if end_<h> <= T.

The regime feature (p_calm) is not built here: it depends on when the HMM
is fitted and is added by the backtest / inference code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.nifty50 import INDEX_TICKER, TICKER_SECTOR

HORIZONS = [5, 10, 21, 42, 63, 126, 252, 504, 1260]
HORIZON_LABELS = {5: "1W", 10: "2W", 21: "1M", 42: "2M", 63: "3M", 126: "6M",
                  252: "1Y", 504: "2Y", 1260: "5Y"}

SECTOR_CODES = {s: i for i, s in enumerate(sorted(set(TICKER_SECTOR.values())))}

STOCK_FEATURES = [
    "ret_5", "ret_10", "ret_21", "ret_63", "ret_126", "ret_252",
    "vol_21", "vol_63", "atr_pct", "rsi_14", "macd_hist_pct",
    "dist_ema20", "dist_ema50", "dist_sma200",
    "dist_52w_high", "dist_52w_low", "drawdown_504", "volume_z",
    "rel_63", "rel_252", "rank_ret_21", "rank_ret_63", "rank_ret_252",
]
INDEX_FEATURES = ["idx_ret_21", "idx_ret_63", "idx_ret_252", "idx_vol_21", "idx_dist_sma200"]
REGIME_FEATURES = ["p_calm"]
CATEGORICAL = ["sector"]
FEATURES = STOCK_FEATURES + INDEX_FEATURES + REGIME_FEATURES + CATEGORICAL

# A row is usable as a model input once its slowest feature exists.
REQUIRED = ["ret_252", "dist_sma200", "idx_ret_252"]


def _per_ticker(g: pd.DataFrame) -> pd.DataFrame:
    close, high, low = g["close"], g["high"], g["low"]
    lc = np.log(close)
    r1 = lc.diff()
    out = pd.DataFrame(index=g.index)
    for k in (5, 10, 21, 63, 126, 252):
        out[f"ret_{k}"] = lc - lc.shift(k)
    out["vol_21"] = r1.rolling(21).std()
    out["vol_63"] = r1.rolling(63).std()
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    out["atr_pct"] = tr.rolling(14).mean() / close
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    out["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-12))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    out["macd_hist_pct"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    out["dist_ema20"] = close / close.ewm(span=20, adjust=False).mean() - 1
    out["dist_ema50"] = close / close.ewm(span=50, adjust=False).mean() - 1
    out["dist_sma200"] = close / close.rolling(200).mean() - 1
    # Baseline only (not a model feature): 50/200-day moving-average crossover.
    out["sma_cross_up"] = (close.rolling(50).mean() > close.rolling(200).mean()).astype("int8")
    out["dist_52w_high"] = close / high.rolling(252).max() - 1
    out["dist_52w_low"] = close / low.rolling(252).min() - 1
    out["drawdown_504"] = close / close.rolling(504, min_periods=252).max() - 1
    lv = np.log1p(g["volume"].where(~g["filled"]))
    out["volume_z"] = (lv.rolling(21, min_periods=10).mean() - lv.rolling(252, min_periods=126).mean()) \
        / lv.rolling(252, min_periods=126).std()
    return out


def build_panel(bars: pd.DataFrame, horizons: list[int] = HORIZONS,
                index_ticker: str = INDEX_TICKER) -> pd.DataFrame:
    bars = bars.sort_values(["ticker", "date"]).reset_index(drop=True)
    stocks = bars[bars["ticker"] != index_ticker]
    idx = bars[bars["ticker"] == index_ticker].set_index("date")

    lic = np.log(idx["close"])
    ir1 = lic.diff()
    index_feats = pd.DataFrame({
        "idx_ret_21": lic - lic.shift(21),
        "idx_ret_63": lic - lic.shift(63),
        "idx_ret_252": lic - lic.shift(252),
        "idx_vol_21": ir1.rolling(21).std(),
        "idx_dist_sma200": idx["close"] / idx["close"].rolling(200).mean() - 1,
    })

    feats = stocks.groupby("ticker", group_keys=False)[["close", "high", "low", "volume", "filled"]] \
        .apply(_per_ticker)
    panel = pd.concat([stocks[["ticker", "date", "close", "filled"]], feats], axis=1)
    panel = panel.join(index_feats, on="date")
    panel["rel_63"] = panel["ret_63"] - panel["idx_ret_63"]
    panel["rel_252"] = panel["ret_252"] - panel["idx_ret_252"]
    for k in (21, 63, 252):
        panel[f"rank_ret_{k}"] = panel.groupby("date")[f"ret_{k}"].rank(pct=True)
    panel["sector"] = panel["ticker"].map(TICKER_SECTOR).map(SECTOR_CODES).fillna(-1).astype(int)

    # Forward labels (log return) and the date each label resolves on.
    g = panel.groupby("ticker")
    lc = np.log(panel["close"])
    for h in horizons:
        panel[f"fwd_{h}"] = (g["close"].shift(-h).pipe(np.log) - lc).astype("float32")
        panel[f"end_{h}"] = g["date"].shift(-h)

    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel = panel.dropna(subset=REQUIRED).reset_index(drop=True)
    float_cols = [c for c in STOCK_FEATURES + INDEX_FEATURES if c in panel]
    panel[float_cols] = panel[float_cols].astype("float32")
    return panel
