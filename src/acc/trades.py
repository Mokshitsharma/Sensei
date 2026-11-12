"""Path-based labels and trade simulation for price targets.

All prices are in log space relative to close_t (the signal bar). For side
"up" the target is +d above close_t and the stop (optional) is s below it;
"dn" mirrors that (a short, which needs F&O for an overnight hold).

Entry modes
  close      enter at close_t (optimistic: the signal needs the close)
  next_open  enter at open_{t+1}; if that open is already at or past the
             target (or the stop), the trade is skipped

Each bar j = 1..h after the signal:
  - at the open (from j = 1 for "close", from j = 2 for "next_open"): an
    open at or past the target exits there (gap win); an open at or past
    the stop exits there (gap loss)
  - inside the bar: target and stop both touched -> the stop is assumed
    first (conservative); otherwise whichever was touched
  - after bar h: exit at close_{t+h}
Return per trade = exit - entry - 2 * cost (log, ~ simple return).
Rows whose window is incomplete get traded = False and NaN returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_bars(panel: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
    """log(open/high/low/close at t+j) - log(close_t) for j = 1..h, shape
    (rows, h). panel must be sorted by (ticker, date) with open/high/low/close."""
    lc = np.log(panel["close"].to_numpy(float))
    g = panel.groupby("ticker", sort=False)
    out = {}
    for col in ("open", "high", "low", "close"):
        lx = np.log(panel[col].astype(float))
        out[col] = np.column_stack([lx.groupby(panel["ticker"], sort=False).shift(-j).to_numpy() - lc
                                    for j in range(1, h + 1)])
    del g
    return out


def touch(fb: dict[str, np.ndarray], side: str, d: np.ndarray) -> np.ndarray:
    """1.0 if the target (+d up, -d down, from close_t) is touched within h
    bars, NaN where the window is incomplete. Same as src/targets/labels."""
    if side == "up":
        ext = fb["high"].max(axis=1)
        hit = ext >= d
    else:
        ext = fb["low"].min(axis=1)
        hit = ext <= -d
    ok = np.isfinite(fb["high"]).all(axis=1) & np.isfinite(fb["low"]).all(axis=1)
    return np.where(ok, hit.astype(float), np.nan)


def simulate(fb: dict[str, np.ndarray], side: str, d: np.ndarray, entry: str = "close",
             stop: np.ndarray | None = None, cost: float = 0.0) -> pd.DataFrame:
    """Trade outcome per row. d, stop: positive log distances (arrays)."""
    sg = 1.0 if side == "up" else -1.0
    o = sg * fb["open"]
    fav = fb["high"] if side == "up" else -fb["low"]
    adv = fb["low"] if side == "up" else -fb["high"]
    c_end = sg * fb["close"][:, -1]
    n, h = o.shape
    d = np.asarray(d, float)
    s = np.full(n, np.inf) if stop is None else np.asarray(stop, float)
    ok = np.isfinite(o).all(axis=1) & np.isfinite(fav).all(axis=1) & np.isfinite(adv).all(axis=1) & np.isfinite(d)
    entry_px = np.zeros(n)
    skipped = np.zeros(n, bool)
    if entry == "next_open":
        entry_px = o[:, 0].copy()
        skipped = ok & ((entry_px >= d) | (entry_px <= -s))
    elif entry != "close":
        raise ValueError(entry)
    active = ok & ~skipped
    exit_px = np.full(n, np.nan)
    hit = np.zeros(n, bool)
    for j in range(h):
        if not (entry == "next_open" and j == 0):
            gap_t = active & (o[:, j] >= d)
            gap_s = active & ~gap_t & (o[:, j] <= -s)
            exit_px[gap_t], hit[gap_t] = o[gap_t, j], True
            exit_px[gap_s] = o[gap_s, j]
            active &= ~(gap_t | gap_s)
        t_hit = active & (fav[:, j] >= d)
        s_hit = active & (adv[:, j] <= -s)
        both = t_hit & s_hit
        exit_px[s_hit] = -s[s_hit]
        only_t = t_hit & ~both
        exit_px[only_t], hit[only_t] = d[only_t], True
        active &= ~(t_hit | s_hit)
    exit_px[active] = c_end[active]
    traded = ok & ~skipped
    ret = np.where(traded, exit_px - entry_px - 2 * cost, np.nan)
    return pd.DataFrame({"traded": traded, "skipped": skipped, "hit": hit & traded, "ret": ret})


def trade_stats(ret: np.ndarray) -> dict:
    r = np.asarray(ret, float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return {"trades": 0}
    w, l = r[r > 0], r[r <= 0]
    return {"trades": int(len(r)), "expectancy": float(r.mean()), "std": float(r.std(ddof=1)) if len(r) > 1 else None,
            "t_stat": float(r.mean() / r.std(ddof=1) * np.sqrt(len(r))) if len(r) > 1 and r.std(ddof=1) > 0 else None,
            "win_rate": float((r > 0).mean()),
            "avg_win": float(w.mean()) if len(w) else None, "avg_loss": float(l.mean()) if len(l) else None,
            "profit_factor": float(w.sum() / -l.sum()) if len(l) and l.sum() < 0 else None,
            "total_log_return": float(r.sum())}
