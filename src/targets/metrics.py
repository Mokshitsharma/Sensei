"""Price-target win rates, baselines at the same distance/width, and edge CIs.

Distances are in units of sigma*sqrt(h) (sigma = 21-day daily log-return
volatility at prediction time). Buckets: <0.5, 0.5-1, 1-2, >=2. Rows in the
<0.5 bucket never count toward a headline.

A  target touched within h days (high for up-targets, low for down)
   baselines, same k: always-up = unconditional touch rate of the up target
   at that k on all rows of the period; random = mean of up and down rates.
B  close at h within ±X of the target (target = model median price)
   baselines, same |distance|: target above close (always-up), coin-flip
   direction (random); flat target (= close) reported as a reference.
C  close at h inside the predicted [low, high]
   baseline: a range of the same log width centred on today's close.
Edge = win rate - best baseline; 95% CI by stationary bootstrap of
prediction dates (block ~ h), recomputing model and baselines together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.stats import stationary_bootstrap_indices

BUCKETS = [(0.0, 0.5, "<0.5σ"), (0.5, 1.0, "0.5–1σ"), (1.0, 2.0, "1–2σ"), (2.0, np.inf, "≥2σ")]
N_BOOT = 1000
SEED = 20261111


def bucket(dist_sigma: np.ndarray) -> np.ndarray:
    out = np.empty(len(dist_sigma), dtype=object)
    for lo, hi, name in BUCKETS:
        out[(dist_sigma >= lo) & (dist_sigma < hi)] = name
    return out


def _date_groups(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    codes, uniq = pd.factorize(pd.to_datetime(dates), sort=True)
    return codes, np.arange(len(uniq))


def _boot(dates, stat_fn, h: int, n_boot: int = N_BOOT) -> tuple[float | None, float | None]:
    """stat_fn(row_weights) -> value; row_weights = how many times each row's
    date was drawn."""
    codes, uniq = _date_groups(dates)
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        draw = stationary_bootstrap_indices(len(uniq), max(1.0, float(h)), rng)
        w_date = np.bincount(draw, minlength=len(uniq)).astype(float)
        v = stat_fn(w_date[codes])
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < 50:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _wmean(x, w):
    s = w.sum()
    return float((x * w).sum() / s) if s > 0 else np.nan


# ---------------------------------------------------------------- A: touched

def touch_metrics(rows: pd.DataFrame, ks, h: int) -> dict:
    """rows: all evaluable stock-days of one period with columns date,
    up_<k>, dn_<k>, and for published rows pub_side in {'up','dn'} and pub_k
    (NaN/None where nothing was published)."""
    pub = rows["pub_side"].notna().to_numpy()
    if not pub.any():
        return {"n": 0, "coverage": 0.0}
    side = rows["pub_side"].to_numpy()
    kk = rows["pub_k"].to_numpy()
    hit = np.full(len(rows), np.nan)
    for k in ks:
        for s in ("up", "dn"):
            m = pub & (side == s) & (kk == k)
            hit[m] = rows.loc[m, f"{s}_{k}"].to_numpy()
    up = {k: rows[f"up_{k}"].to_numpy(float) for k in ks}
    dn = {k: rows[f"dn_{k}"].to_numpy(float) for k in ks}

    def stats(w):
        wp = w * pub
        win = _wmean(np.nan_to_num(hit), wp)
        rate_up = {k: _wmean(up[k], w) for k in ks}
        rate_dn = {k: _wmean(dn[k], w) for k in ks}
        k_pub = kk[pub]
        w_pub = w[pub]
        b_up = _wmean(np.array([rate_up[k] for k in k_pub]), w_pub)
        b_rand = _wmean(np.array([0.5 * (rate_up[k] + rate_dn[k]) for k in k_pub]), w_pub)
        return win, b_up, b_rand

    w1 = np.ones(len(rows))
    win, b_up, b_rand = stats(w1)
    best = max(b_up, b_rand)
    lo, hi = _boot(rows["date"], lambda w: (lambda a: a[0] - max(a[1], a[2]))(stats(w)), h)
    return {"n": int(pub.sum()), "coverage": float(pub.mean()), "win_rate": win,
            "baseline_always_up": b_up, "baseline_random": b_rand, "best_baseline": best,
            "edge": win - best, "edge_lo": lo, "edge_hi": hi,
            "avg_k_sigma": float(np.mean(kk[pub])),
            "avg_distance_pct": float(np.mean(np.expm1(kk[pub] * rows["sigma"].to_numpy()[pub] * np.sqrt(h)))),
            "flat_target_touch_rate": _wmean(rows["touch0"].to_numpy(float), w1)}


# ---------------------------------------------------------------- B: close near target

def near_metrics(rows: pd.DataFrame, x: float, h: int) -> dict:
    """rows: fwd (log return to h), q50 (model median log return), sigma."""
    fwd, q = rows["fwd"].to_numpy(float), rows["q50"].to_numpy(float)
    d = np.abs(q)
    model = (np.abs(np.expm1(fwd - q)) <= x).astype(float)
    b_up = (np.abs(np.expm1(fwd - d)) <= x).astype(float)
    b_dn = (np.abs(np.expm1(fwd + d)) <= x).astype(float)
    b_rand = 0.5 * (b_up + b_dn)
    flat = (np.abs(np.expm1(fwd)) <= x).astype(float)

    def edge(w):
        return _wmean(model, w) - max(_wmean(b_up, w), _wmean(b_rand, w))

    lo, hi = _boot(rows["date"], edge, h)
    w = np.ones(len(rows))
    win, bu, br = _wmean(model, w), _wmean(b_up, w), _wmean(b_rand, w)
    return {"n": int(len(rows)), "x": x, "win_rate": win, "baseline_always_up": bu, "baseline_random": br,
            "best_baseline": max(bu, br), "edge": win - max(bu, br), "edge_lo": lo, "edge_hi": hi,
            "flat_reference": _wmean(flat, w),
            "avg_distance_sigma": float(np.mean(d / (rows["sigma"].to_numpy() * np.sqrt(h)))),
            "avg_distance_pct": float(np.mean(np.expm1(d)))}


# ---------------------------------------------------------------- C: inside range

def range_metrics(rows: pd.DataFrame, lo_col: str, hi_col: str, h: int) -> dict:
    fwd = rows["fwd"].to_numpy(float)
    lo, hi = rows[lo_col].to_numpy(float), rows[hi_col].to_numpy(float)
    model = ((fwd >= lo) & (fwd <= hi)).astype(float)
    half = (hi - lo) / 2
    flat = (np.abs(fwd) <= half).astype(float)

    def edge(w):
        return _wmean(model, w) - _wmean(flat, w)

    clo, chi = _boot(rows["date"], edge, h)
    w = np.ones(len(rows))
    return {"n": int(len(rows)), "win_rate": _wmean(model, w), "baseline_flat_same_width": _wmean(flat, w),
            "edge": _wmean(model, w) - _wmean(flat, w), "edge_lo": clo, "edge_hi": chi,
            "avg_width_pct": float(np.mean(np.exp(hi) - np.exp(lo))),
            "avg_width_sigma": float(np.mean((hi - lo) / (rows["sigma"].to_numpy() * np.sqrt(h))))}
