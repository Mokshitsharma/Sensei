"""Forecast-engine labels (pre-registered in brain/PREREG/2026-11-28-forecast-engine.md).

For a stock on day t (decision after the close of t; levels fixed in rupees from close_t; the
path starts at the open of t+1):

- Target ladder: up level  U_k = close_t * exp(+k * sigma * sqrt(h)), down level D_k = close_t * exp(-k * sigma * sqrt(h)),
  k in KS. sigma = 21-day std of daily log returns at t. `up_k` = 1 if any high in t+1..t+h >= U_k,
  `dn_k` = 1 if any low <= D_k.
- Triple barrier (Lopez de Prado): target U_k, stop S = close_t - STOP_ATR * ATR14_t * sqrt(h)
  (in log terms s = -log(1 - STOP_ATR * ATR14/close * sqrt(h))), time-out at the close of t+h.
  `tb_k` = 1 if U_k is reached before S. A day where the open gaps past a barrier resolves at that
  barrier's side; a day whose range touches both resolves as the stop (conservative). Time-out = 0.
  `tbo_k` keeps the outcome: +1 target first, -1 stop first, 0 time-out.

All arrays are built per ticker with sliding windows, so memory stays per-ticker even at h = 126.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

KS = (1.0, 1.5, 2.0)
STOP_ATR = 1.0


def atr14(g: pd.DataFrame) -> pd.Series:
    pc = g["close"].shift(1)
    tr = pd.concat([g["high"] - g["low"], (g["high"] - pc).abs(), (g["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def _windows(x: np.ndarray, h: int) -> np.ndarray:
    """(n, h) view of x[t+1 .. t+h] for each t; rows without a full window are NaN."""
    n = len(x)
    out = np.full((n, h), np.nan)
    if n > h:
        out[: n - h] = sliding_window_view(x[1:], h)[: n - h]
    return out


def _first(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, h (= never) if none."""
    h = mask.shape[1]
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), h)


def ticker_labels(g: pd.DataFrame, h: int, ks=KS, stop_atr: float = STOP_ATR) -> pd.DataFrame:
    """g: one ticker's bars sorted by date with open/high/low/close and sigma (daily log vol).
    Returns label columns aligned to g's index."""
    lc = np.log(g["close"].to_numpy(float))
    O = _windows(np.log(g["open"].to_numpy(float)), h) - lc[:, None]
    H = _windows(np.log(g["high"].to_numpy(float)), h) - lc[:, None]
    L = _windows(np.log(g["low"].to_numpy(float)), h) - lc[:, None]
    C = _windows(lc, h) - lc[:, None]
    ok = np.isfinite(H).all(axis=1) & np.isfinite(L).all(axis=1) & np.isfinite(O).all(axis=1)
    sig = g["sigma"].to_numpy(float)
    atr_frac = (atr14(g) / g["close"]).to_numpy(float)
    sq = np.sqrt(h)
    out = {"fwd": np.where(ok, C[:, -1], np.nan), "gap_next": np.where(ok, O[:, 0], np.nan),
           "mfe": np.where(ok, H.max(axis=1), np.nan), "mae": np.where(ok, L.min(axis=1), np.nan)}
    sfrac = np.clip(stop_atr * atr_frac * sq, 0, 0.95)
    s = -np.log(1 - sfrac)  # stop distance in log terms (positive)
    out["stop_dist"] = s
    valid = ok & np.isfinite(sig) & (sig > 0) & np.isfinite(s) & (s > 0)
    jt_stop = _first(L <= -s[:, None])
    for k in ks:
        d = k * sig * sq
        up = H.max(axis=1) >= d
        dn = L.min(axis=1) <= -d
        out[f"up_{k}"] = np.where(valid, up, np.nan)
        out[f"dn_{k}"] = np.where(valid, dn, np.nan)
        jt = _first(H >= d[:, None])
        res = np.zeros(len(g))
        res[jt < jt_stop] = 1
        res[jt_stop < jt] = -1
        same = (jt == jt_stop) & (jt < h)
        if same.any():  # same day: an open gap past the target counts as target, else stop
            rows = np.where(same)[0]
            gap_t = O[rows, jt[rows]] >= d[rows]
            res[rows] = np.where(gap_t, 1, -1)
        out[f"tbo_{k}"] = np.where(valid, res, np.nan)
        out[f"tb_{k}"] = np.where(valid, (res == 1).astype(float), np.nan)
    return pd.DataFrame(out, index=g.index).astype("float32")


def add_labels(panel: pd.DataFrame, h: int, ks=KS) -> pd.DataFrame:
    """panel sorted by (ticker, date) with open/high/low/close/sigma. Adds labels + end date."""
    parts = [ticker_labels(g, h, ks) for _, g in panel.groupby("ticker", sort=False)]
    lab = pd.concat(parts).reindex(panel.index)
    out = pd.concat([panel, lab], axis=1)
    out["end"] = out.groupby("ticker")["date"].shift(-h)
    return out
