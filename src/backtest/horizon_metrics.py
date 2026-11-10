"""Per-horizon accuracy metrics, baselines and bootstrap CIs.

Inputs are rows of the walk-forward prediction panel restricted to one
period (validation or test) and to metric cutoffs. Definitions:

- BUY precision: share of BUY calls whose h-day return beat +cost.
  SELL precision: share of SELL calls whose return was below -cost.
- Coverage: share of (stock, cutoff) pairs that got a BUY (or SELL).
- Base rate: share of all (stock, cutoff) pairs whose return beat +cost —
  i.e. the precision of "always BUY". Precision only means something next
  to it.
- Price error: MAE (rupees, adjusted) and MAPE of the median forecast.
- Interval coverage: share of actual prices inside the 10-90% band
  (well calibrated = ~80%).
- CIs: moving-block bootstrap over cutoff dates (all stocks on a date stay
  together; block length ~ h, since overlapping h-day labels are
  correlated), 2,000 resamples, fixed seed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.backtest.stats import stationary_bootstrap_indices


def _safe(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def _precision(sel: np.ndarray, good: np.ndarray) -> float:
    k = sel.sum()
    return float(good[sel].mean()) if k else float("nan")


def bootstrap_precision(df: pd.DataFrame, side: str, good: np.ndarray, h: int, cutoff_every: int,
                        n_boot: int = 2000, seed: int = 20261110) -> dict:
    """CI for precision and for precision - base rate, resampling cutoff dates."""
    sel = (df["signal"] == side).to_numpy()
    d = pd.DataFrame({"date": df["date"].to_numpy(), "_sel": sel, "_good": good, "_hit": sel & good})
    by = d.groupby("date").agg(k=("_sel", "sum"), hit=("_hit", "sum"), n=("_sel", "size"),
                               base=("_good", "sum"))
    k, hit, n, base = (by[c].to_numpy(float) for c in ("k", "hit", "n", "base"))
    if len(by) < 2 or k.sum() == 0:
        return {"lo": None, "hi": None, "edge_lo": None, "edge_hi": None}
    rng = np.random.default_rng(seed)
    block = max(1.0, h / cutoff_every)
    prec, edge = [], []
    for _ in range(n_boot):
        ix = stationary_bootstrap_indices(len(by), block, rng)
        ks = k[ix].sum()
        if ks == 0:
            continue
        p = hit[ix].sum() / ks
        prec.append(p)
        edge.append(p - base[ix].sum() / n[ix].sum())
    if not prec:
        return {"lo": None, "hi": None, "edge_lo": None, "edge_hi": None}
    return {"lo": float(np.percentile(prec, 2.5)), "hi": float(np.percentile(prec, 97.5)),
            "edge_lo": float(np.percentile(edge, 2.5)), "edge_hi": float(np.percentile(edge, 97.5))}


def horizon_metrics(df: pd.DataFrame, h: int, cost: float, cutoff_every: int, with_ci: bool = True) -> dict:
    df = df.dropna(subset=["fwd"])
    if df.empty:
        return {"n": 0}
    lc = np.log1p(cost)
    fwd = df["fwd"].to_numpy()
    up = fwd > lc
    down = fwd < -lc
    sig = df["signal"].to_numpy()
    buy, sell = sig == "BUY", sig == "SELL"
    simple = np.expm1(fwd)
    actual, pred, close = df["actual_price"].to_numpy(), df["pred_price"].to_numpy(), df["close"].to_numpy()
    sma = df["sma_cross_up"].to_numpy() == 1

    m = {
        "n": int(len(df)), "n_cutoffs": int(df["date"].nunique()), "n_stocks": int(df["ticker"].nunique()),
        "start": str(df["date"].min().date()), "end": str(df["date"].max().date()),
        "base_rate": float(up.mean()), "share_up": float((fwd > 0).mean()), "share_down_cost": float(down.mean()),
        "buy_precision": _precision(buy, up), "buy_coverage": float(buy.mean()), "n_buy": int(buy.sum()),
        "sell_precision": _precision(sell, down), "sell_coverage": float(sell.mean()), "n_sell": int(sell.sum()),
        "mae": float(np.mean(np.abs(pred - actual))),
        "mape": float(np.mean(np.abs(pred - actual) / actual)),
        "direction_accuracy": float(np.mean((df["q50"].to_numpy() > 0) == (fwd > 0))),
        "interval_coverage": float(np.mean((actual >= df["price_lo"].to_numpy()) & (actual <= df["price_hi"].to_numpy()))),
        "avg_return_buy": float(simple[buy].mean()) if buy.any() else None,
        "median_return_buy": float(np.median(simple[buy])) if buy.any() else None,
        "avg_return_all": float(simple.mean()),
        "median_return_all": float(np.median(simple)),
        "buy_return_pctiles": [float(x) for x in np.percentile(simple[buy], [10, 25, 50, 75, 90])] if buy.any() else None,
        "all_return_pctiles": [float(x) for x in np.percentile(simple, [10, 25, 50, 75, 90])],
        # baselines
        "flat_mae": float(np.mean(np.abs(close - actual))),
        "flat_mape": float(np.mean(np.abs(close - actual) / actual)),
        "always_up_direction_accuracy": float((fwd > 0).mean()),
        "sma_buy_precision": _precision(sma, up), "sma_buy_coverage": float(sma.mean()),
        "avg_return_sma_buy": float(simple[sma].mean()) if sma.any() else None,
    }
    m["buy_edge"] = m["buy_precision"] - m["base_rate"] if buy.any() else None
    if with_ci:
        ci = bootstrap_precision(df, "BUY", up, h, cutoff_every)
        m.update({"buy_precision_lo": ci["lo"], "buy_precision_hi": ci["hi"],
                  "buy_edge_lo": ci["edge_lo"], "buy_edge_hi": ci["edge_hi"]})
    return {k: (_safe(v) if isinstance(v, float) else v) for k, v in m.items()}


def per_stock(df: pd.DataFrame, h: int, cost: float, cutoff_every: int) -> pd.DataFrame:
    rows = []
    for t, g in df.groupby("ticker"):
        m = horizon_metrics(g, h, cost, cutoff_every, with_ci=False)
        if m.get("n"):
            rows.append({"ticker": t, **{k: m[k] for k in (
                "n", "base_rate", "buy_precision", "buy_coverage", "n_buy", "sell_precision",
                "sell_coverage", "mape", "flat_mape", "direction_accuracy", "interval_coverage",
                "avg_return_buy", "avg_return_all", "sma_buy_precision")}})
    return pd.DataFrame(rows)


def precision_coverage_curve(df: pd.DataFrame, cost: float, grid=None) -> list[dict]:
    """BUY precision and coverage at each calibrated-probability threshold
    (no regime filter). For charts; thresholds are never chosen from this
    when it is computed on the test period."""
    df = df.dropna(subset=["fwd"])
    grid = np.round(np.arange(0.30, 0.991, 0.02), 2) if grid is None else grid
    up = (df["fwd"] > np.log1p(cost)).to_numpy()
    p = df["p_cal"].to_numpy()
    out = []
    for t in grid:
        sel = p >= t
        if sel.sum() == 0:
            break
        out.append({"threshold": float(t), "precision": float(up[sel].mean()),
                    "coverage": float(sel.mean()), "n": int(sel.sum())})
    return out
