"""Alpha158-style price/volume features (Microsoft Qlib), point-in-time:
every value at date t uses bars dated <= t of the same stock.

K-bar shape:  kmid, klen, kup, klow, ksft
Per window w in (5, 10, 20):
  ma_w    close / mean(close, w) - 1
  std_w   std(close, w) / close
  rsv_w   (close - min low_w) / (max high_w - min low_w)
  corr_w  corr(close, log volume) over w
  cntp_w  share of up days over w
  vma_w   mean(volume, w) / volume
  vstd_w  std(volume, w) / mean(volume, w)
  imax_w  days since the w-day high / w
  imin_w  days since the w-day low / w
Plus vol_ratio = std(ret, 5) / std(ret, 21) and sector-relative vol_21.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = (5, 10, 20)
KBAR = ["kmid", "klen", "kup", "klow", "ksft"]
ROLL = ["ma", "std", "rsv", "corr", "cntp", "vma", "vstd", "imax", "imin"]
ALPHA = KBAR + [f"{f}_{w}" for w in WINDOWS for f in ROLL] + ["vol_ratio", "sector_rel_vol"]


def _one(g: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (g[x].astype(float) for x in ("open", "high", "low", "close", "volume"))
    out = pd.DataFrame(index=g.index)
    out["kmid"] = (c - o) / o
    out["klen"] = (h - l) / o
    out["kup"] = (h - np.maximum(o, c)) / o
    out["klow"] = (np.minimum(o, c) - l) / o
    out["ksft"] = (2 * c - h - l) / o
    lv = np.log1p(v)
    r = np.log(c).diff()
    for w in WINDOWS:
        out[f"ma_{w}"] = c / c.rolling(w).mean() - 1
        out[f"std_{w}"] = c.rolling(w).std() / c
        lo, hi = l.rolling(w).min(), h.rolling(w).max()
        out[f"rsv_{w}"] = (c - lo) / (hi - lo).replace(0, np.nan)
        out[f"corr_{w}"] = c.rolling(w).corr(lv)
        out[f"cntp_{w}"] = (r > 0).astype(float).rolling(w).mean()
        vm = v.rolling(w).mean()
        out[f"vma_{w}"] = vm / v.replace(0, np.nan)
        out[f"vstd_{w}"] = v.rolling(w).std() / vm.replace(0, np.nan)
        out[f"imax_{w}"] = (w - 1 - h.rolling(w).apply(np.argmax, raw=True)) / w
        out[f"imin_{w}"] = (w - 1 - l.rolling(w).apply(np.argmin, raw=True)) / w
    out["vol_ratio"] = r.rolling(5).std() / r.rolling(21).std()
    return out


def alpha_features(bars: pd.DataFrame, sector: pd.Series | None = None) -> pd.DataFrame:
    """bars: cleaned stock bars (ticker, date, open, high, low, close, volume).
    Returns (ticker, date, ALPHA...) as float32."""
    b = bars.sort_values(["ticker", "date"]).reset_index(drop=True)
    feats = b.groupby("ticker", group_keys=False)[["open", "high", "low", "close", "volume"]].apply(_one)
    out = pd.concat([b[["ticker", "date"]], feats], axis=1)
    vol21 = np.log(b["close"]).groupby(b["ticker"]).diff().groupby(b["ticker"]).transform(lambda s: s.rolling(21).std())
    if sector is not None:
        sec = b["ticker"].map(sector).fillna(-1)
        out["sector_rel_vol"] = vol21 - vol21.groupby([b["date"], sec]).transform("mean")
    else:
        out["sector_rel_vol"] = np.nan
    cols = ALPHA
    out[cols] = out[cols].replace([np.inf, -np.inf], np.nan).astype("float32")
    return out
