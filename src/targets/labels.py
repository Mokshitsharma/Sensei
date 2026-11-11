"""Forward labels for price targets (never used as features).

For horizon h (trading days) and row t of one ticker:
  sigma_t   = vol_21 at t (std of daily log returns, known at t)
  d_k       = k * sigma_t * sqrt(h)            (log distance)
  up_k      = max(high[t+1..t+h]) >= close_t * exp(d_k)   target touched (A)
  dn_k      = min(low [t+1..t+h]) <= close_t * exp(-d_k)
  fwd       = log(close[t+h] / close_t)        (B, C)
  touch0    = min(low) <= close_t <= max(high)  (flat-target reference for A)
  end       = date of bar t+h                    (label resolves then)
Rows whose window is incomplete get NaN labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KS = (0.5, 1.0, 1.5, 2.0)
HORIZONS = (1, 5, 10, 21)
LABEL_NAMES = {1: "1D", 5: "1W", 10: "2W", 21: "1M"}


def _fwd_extreme(x: np.ndarray, h: int, fn) -> np.ndarray:
    """fn over x[t+1 .. t+h] for every t; NaN where the window is short."""
    n = len(x)
    out = np.full(n, np.nan)
    if n <= h:
        return out
    win = np.lib.stride_tricks.sliding_window_view(x[1:], h)  # win[i] = x[i+1 .. i+h]
    out[: len(win)] = fn(win, axis=1)
    return out


def add_labels(panel: pd.DataFrame, h: int, ks=KS) -> pd.DataFrame:
    """panel sorted by (ticker, date) with close/high/low/vol_21. Adds
    sigma, end, fwd, touch0 and up_k / dn_k for every k (float: 1/0/NaN)."""
    out = panel.copy()
    cols = {"end": [], "fwd": [], "mx": [], "mn": []}
    for _, g in out.groupby("ticker", sort=False):
        c, hi, lo = (g[x].to_numpy(float) for x in ("close", "high", "low"))
        mx, mn = _fwd_extreme(hi, h, np.max), _fwd_extreme(lo, h, np.min)
        fwd = np.full(len(c), np.nan)
        if len(c) > h:
            fwd[:-h] = np.log(c[h:] / c[:-h])
        end = g["date"].shift(-h).to_numpy()
        cols["end"].append(end)
        cols["fwd"].append(fwd)
        cols["mx"].append(mx)
        cols["mn"].append(mn)
    for k_, v in cols.items():
        out[k_] = np.concatenate(v)
    close = out["close"].to_numpy(float)
    known = np.isfinite(out["mx"].to_numpy()) & np.isfinite(out["fwd"].to_numpy())
    out["sigma"] = out["vol_21"].astype(float)
    up_log = np.log(out["mx"].to_numpy() / close)
    dn_log = np.log(out["mn"].to_numpy() / close)
    for k in ks:
        d = k * out["sigma"].to_numpy() * np.sqrt(h)
        out[f"up_{k}"] = np.where(known, (up_log >= d).astype(float), np.nan)
        out[f"dn_{k}"] = np.where(known, (dn_log <= -d).astype(float), np.nan)
    out["touch0"] = np.where(known, ((dn_log <= 0) & (up_log >= 0)).astype(float), np.nan)
    out["end"] = pd.to_datetime(out["end"])
    return out.drop(columns=["mx", "mn"]).assign(up_log=up_log, dn_log=dn_log)
