"""Trade plan per BUY/SELL signal and its path-dependent backtest.

Plan for a BUY on day t (everything known at t's close):
  entry zone  close ± 0.5·ATR (ATR = 14-day average true range at t)
  T1          min(p50 price, nearest active resistance above)    book half
  T2          min(p90 price, next resistance above T1's level)    book the rest
  SL          max(p10 price, nearest active support below − 0.5·ATR)
  R:R         (T1 − entry) / (entry − SL), entry = close at t
SELL mirrors it (targets below, stop above). A plan is invalid when T1 is
not beyond the entry or SL is not on the other side.

Simulation (daily bars t+1 … t+h, OHLC, adjusted):
- Fill at the open of t+1 if it is inside the entry zone; otherwise the
  trade is "not filled" (gapped away) and skipped.
- Each day: if the stop and a target both fall inside the day's range,
  the stop counts (conservative, the intraday order is unknown).
  A gap through the stop exits at the open.
- T1 hit: half booked at T1, stop trails to entry. Then T2 hit books the
  rest, the trailed stop exits it at entry. At day h, what remains exits at
  the close ("expired").
- Return = 0.5·leg1 + 0.5·leg2 − round-trip cost (default 0.5%).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ATR_ENTRY = 0.5
ATR_STOP = 0.5


@dataclass
class Plan:
    side: str
    entry: float
    entry_lo: float
    entry_hi: float
    t1: float
    t2: float
    sl: float
    rr: float
    valid: bool


def make_plan(side: str, close: float, atr: float, p10: float, p50: float, p90: float,
              support: float, resistance: float, next_resistance: float = np.nan,
              next_support: float = np.nan) -> Plan:
    nan = np.isnan
    if side == "BUY":
        t1 = p50 if nan(resistance) else min(p50, resistance)
        t2_cap = next_resistance if not nan(next_resistance) else resistance
        t2 = p90 if nan(t2_cap) else min(p90, t2_cap)
        t2 = max(t2, t1)
        sl = p10 if nan(support) else max(p10, support - ATR_STOP * atr)
        valid = t1 > close and sl < close
        rr = (t1 - close) / (close - sl) if valid else 0.0
    else:
        t1 = p50 if nan(support) else max(p50, support)
        t2_cap = next_support if not nan(next_support) else support
        t2 = p10 if nan(t2_cap) else max(p10, t2_cap)
        t2 = min(t2, t1)
        sl = p90 if nan(resistance) else min(p90, resistance + ATR_STOP * atr)
        valid = t1 < close and sl > close
        rr = (close - t1) / (sl - close) if valid else 0.0
    return Plan(side, close, close - ATR_ENTRY * atr, close + ATR_ENTRY * atr, float(t1), float(t2),
                float(sl), float(rr), bool(valid))


def simulate(plan: Plan, o: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray,
             cost: float = 0.005) -> dict:
    """o/hi/lo/cl: the h bars after the signal day. Returns outcome fields."""
    out = {"filled": False, "t1_hit": False, "t2_hit": False, "sl_hit": False, "expired": False,
           "days_to_t1": np.nan, "days_held": np.nan, "ret": np.nan, "fill": np.nan}
    if len(o) == 0 or not plan.valid:
        return out
    fill = o[0]
    if not (plan.entry_lo <= fill <= plan.entry_hi):
        return out
    out["filled"], out["fill"] = True, float(fill)
    long = plan.side == "BUY"
    sgn = 1.0 if long else -1.0
    stop, legs = plan.sl, []
    t1_done = False
    for d in range(len(o)):
        h_, l_, o_ = hi[d], lo[d], o[d]
        target = plan.t2 if t1_done else plan.t1
        stop_hit = (l_ <= stop) if long else (h_ >= stop)
        tgt_hit = (h_ >= target) if long else (l_ <= target)
        if stop_hit:  # stop wins ties (same-day ambiguity)
            px = (min(o_, stop) if long else max(o_, stop)) if d > 0 else stop
            if not t1_done:
                out["sl_hit"] = True
                legs = [px, px]
            else:
                legs.append(px)
            out["days_held"] = d + 1
            break
        if tgt_hit:
            if not t1_done:
                t1_done = True
                out["t1_hit"], out["days_to_t1"] = True, d + 1
                legs.append(plan.t1)
                stop = fill  # trail stop to entry
                # same bar reaching T2 as well: allowed only if the trailed stop is not also inside the bar
                if ((h_ >= plan.t2) if long else (l_ <= plan.t2)) and not ((l_ <= stop) if long else (h_ >= stop)):
                    out["t2_hit"] = True
                    legs.append(plan.t2)
                    out["days_held"] = d + 1
                    break
            else:
                out["t2_hit"] = True
                legs.append(plan.t2)
                out["days_held"] = d + 1
                break
    else:
        out["expired"] = True
        out["days_held"] = len(o)
        while len(legs) < 2:
            legs.append(cl[-1])
    rets = [sgn * (px / fill - 1) for px in legs[:2]]
    out["ret"] = float(np.mean(rets) - cost)
    return out


def summarize(trades: pd.DataFrame) -> dict:
    t = trades[trades["filled"]]
    n = len(t)
    if not n:
        return {"n_signals": int(len(trades)), "n_trades": 0}
    r = t["ret"].to_numpy(float)
    wins, losses = r[r > 0].sum(), -r[r < 0].sum()
    # equity: each trade is a 1-unit stake, P&L booked on its exit day,
    # scaled by the average number of trades open at once
    exit_day = t["date"] + pd.to_timedelta(t["days_held"].fillna(0) * 1.4, unit="D")
    pnl = pd.Series(r, index=exit_day).sort_index().groupby(level=0).sum()
    avg_open = max(1.0, float(t["days_held"].mean() * n / max(1, (exit_day.max() - t["date"].min()).days / 1.4)))
    eq = 1 + pnl.cumsum() / avg_open
    dd = float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0
    return {
        "n_signals": int(len(trades)), "n_trades": int(n), "fill_rate": float(n / len(trades)),
        "t1_hit": float(t["t1_hit"].mean()), "t2_hit": float(t["t2_hit"].mean()),
        "sl_hit": float(t["sl_hit"].mean()),
        "expired_no_target": float((t["expired"] & ~t["t1_hit"]).mean()),
        "avg_days_to_t1": float(t["days_to_t1"].mean()) if t["t1_hit"].any() else None,
        "avg_return": float(r.mean()), "median_return": float(np.median(r)),
        "win_rate": float((r > 0).mean()),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "max_drawdown": dd,
        "avg_rr": float(t["rr"].mean()),
    }
