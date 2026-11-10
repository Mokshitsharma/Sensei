"""Calibration and the BUY/SELL/HOLD rule.

- Calibration: isotonic regression of the classifier's raw probability onto
  the realised outcome, fitted on the validation period only. Stored as two
  arrays and applied with np.interp, so it serialises to JSON.
- Rule (per horizon): BUY if calibrated P(return > cost) >= buy_threshold
  (and, if `use_regime`, the market is not bearish); SELL if
  P <= sell_threshold (and, if `use_regime`, the market is not calm and
  rising); else HOLD.
- Threshold tuning, on validation only: the lowest threshold whose BUY
  precision is >= target with coverage >= min_coverage; if none, the
  threshold with the best precision at that coverage, flagged as missing
  the target. SELL is switched off entirely when even its best threshold
  does not beat the share of falling stocks on validation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Calibrator:
    x: list[float]
    y: list[float]

    @classmethod
    def fit(cls, p_raw: np.ndarray, outcome: np.ndarray) -> "Calibrator":
        from sklearn.isotonic import IsotonicRegression  # fitting only; inference is np.interp

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.asarray(p_raw, float), np.asarray(outcome, float))
        return cls(x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())

    def __call__(self, p_raw) -> np.ndarray:
        return np.interp(np.asarray(p_raw, float), self.x, self.y)


def regime_bearish(p_calm: pd.Series | np.ndarray, idx_ret_63: pd.Series | np.ndarray) -> np.ndarray:
    """Turbulent market (P(calm) < 0.5) that is also falling over 3 months."""
    return (np.asarray(p_calm) < 0.5) & (np.asarray(idx_ret_63) < 0)


def regime_bullish(p_calm, idx_ret_63) -> np.ndarray:
    return (np.asarray(p_calm) >= 0.5) & (np.asarray(idx_ret_63) > 0)


@dataclass
class SignalRule:
    horizon: int
    buy_threshold: float
    sell_threshold: float
    use_regime: bool
    buy_target_met: bool
    sell_target_met: bool
    val_buy_precision: float
    val_buy_coverage: float
    val_sell_precision: float
    val_sell_coverage: float
    val_base_rate: float

    def decide(self, p_cal, p_calm, idx_ret_63) -> np.ndarray:
        p = np.asarray(p_cal, float)
        buy = p >= self.buy_threshold
        sell = p <= self.sell_threshold
        if self.use_regime:
            buy &= ~regime_bearish(p_calm, idx_ret_63)
            sell &= ~regime_bullish(p_calm, idx_ret_63)
        return np.where(buy, "BUY", np.where(sell, "SELL", "HOLD"))

    def to_dict(self) -> dict:
        return asdict(self)


def _best_threshold(score, good, allowed, side, target, min_cov, grid):
    """Pick a threshold for one side. score: calibrated P (BUY) or 1-P (SELL)."""
    n = len(score)
    rows = []
    for t in grid:
        sel = (score >= t) & allowed
        k = int(sel.sum())
        if k == 0:
            continue
        rows.append((t, good[sel].mean(), k / n))
    if not rows:
        return None
    eligible = [r for r in rows if r[2] >= min_cov]
    hits = [r for r in eligible if r[1] >= target]
    if hits:
        t, prec, cov = min(hits, key=lambda r: r[0])
        return t, prec, cov, True
    if eligible:
        t, prec, cov = max(eligible, key=lambda r: (r[1], r[2]))
        return t, prec, cov, False
    t, prec, cov = max(rows, key=lambda r: r[2])
    return t, prec, cov, False


def tune_rule(horizon: int, p_cal: np.ndarray, fwd_log_ret: np.ndarray, p_calm: np.ndarray,
              idx_ret_63: np.ndarray, cost: float, target: float = 0.80,
              min_coverage: float = 0.05) -> SignalRule:
    """Choose thresholds and the regime switch on validation data only."""
    lc = np.log1p(cost)
    up = fwd_log_ret > lc
    down = fwd_log_ret < -lc
    grid = np.round(np.arange(0.30, 0.991, 0.01), 2)
    best = None
    for use_regime in (False, True):
        allow_buy = ~regime_bearish(p_calm, idx_ret_63) if use_regime else np.ones_like(up)
        allow_sell = ~regime_bullish(p_calm, idx_ret_63) if use_regime else np.ones_like(up)
        b = _best_threshold(p_cal, up, allow_buy, "BUY", target, min_coverage, grid)
        s = _best_threshold(1 - p_cal, down, allow_sell, "SELL", target, min_coverage, grid)
        if s is not None and not s[3] and s[1] <= down.mean():
            s = None  # SELL has no edge over "always SELL" on validation: never issue it
        if b is None:
            continue
        key = (b[3], b[1] if not b[3] else b[2])  # met target, then precision (or coverage if met)
        if best is None or key > best[0]:
            best = (key, use_regime, b, s)
    if best is None:
        raise ValueError("no usable BUY threshold on validation")
    _, use_regime, b, s = best
    s = s or (2.0, float("nan"), 0.0, False)  # no SELL threshold: sell_threshold -1 never fires
    return SignalRule(
        horizon=horizon, buy_threshold=float(b[0]), sell_threshold=float(round(1 - s[0], 2)),
        use_regime=use_regime, buy_target_met=bool(b[3]), sell_target_met=bool(s[3]),
        val_buy_precision=float(b[1]), val_buy_coverage=float(b[2]),
        val_sell_precision=float(s[1]), val_sell_coverage=float(s[2]),
        val_base_rate=float(up.mean()),
    )
