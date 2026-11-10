"""Split-conformal price bands, fitted on the validation window.

All in log-return space (y = log(P[t+h] / P[t])), from the quantile models'
q10 / q50 / q90:

- 80% band: conformalised quantile regression (Romano et al. 2019).
  Score s = max(q10 - y, y - q90); e80 = the ceil((n+1)*0.8)/n empirical
  quantile of s on validation; band = [q10 - e80, q90 + e80]. e80 < 0
  narrows a band that was too wide.
- 50% band: absolute residual around the median. s = |y - q50|;
  e50 = the ceil((n+1)*0.5)/n quantile; band = q50 ± e50.

The coverage guarantee assumes exchangeability; overlapping h-day labels
and regime shifts break it, so the backtest reports the realised hit rate
and the band width on the held-out test window next to the nominal level.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

LEVELS = (0.5, 0.8)


def _conformal_quantile(scores: np.ndarray, level: float) -> float:
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = min(n - 1, max(0, int(np.ceil((n + 1) * level)) - 1))
    return float(s[k])


@dataclass
class ConformalBands:
    e50: float
    e80: float
    n_val: int

    @classmethod
    def fit(cls, q10, q50, q90, y) -> "ConformalBands":
        q10, q50, q90, y = (np.asarray(a, float) for a in (q10, q50, q90, y))
        ok = np.isfinite(y)
        q10, q50, q90, y = q10[ok], q50[ok], q90[ok], y[ok]
        e80 = _conformal_quantile(np.maximum(q10 - y, y - q90), 0.8)
        e50 = _conformal_quantile(np.abs(y - q50), 0.5)
        return cls(e50=e50, e80=e80, n_val=int(ok.sum()))

    def bands(self, q10, q50, q90) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        q10, q50, q90 = (np.asarray(a, float) for a in (q10, q50, q90))
        return {"50": (q50 - self.e50, q50 + self.e50), "80": (q10 - self.e80, q90 + self.e80)}

    def to_dict(self) -> dict:
        return asdict(self)


def band_metrics(df: pd.DataFrame, cb: ConformalBands) -> dict:
    """Hit rate AND mean width (% of price) for the raw 10-90 band and the
    conformal 50% / 80% bands. Width = (upper - lower) / close."""
    d = df.dropna(subset=["fwd"])
    y = d["fwd"].to_numpy(float)
    out = {"n": int(len(d))}
    if not len(d):
        return out
    raw = (d["q10"].to_numpy(float), d["q90"].to_numpy(float))
    sets = {"raw_10_90": raw, **{f"conformal_{k}": v for k, v in cb.bands(d["q10"], d["q50"], d["q90"]).items()}}
    for name, (lo, hi) in sets.items():
        out[f"{name}_hit"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"{name}_width_pct"] = float(np.mean(np.exp(hi) - np.exp(lo)))
    return out
