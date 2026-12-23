"""Paper portfolio that follows Sensei's own calls (recomputed from the saved calls every day: no state).

Rules: 5 equal slots, start Rs 10,00,000. After each evening's calls, every free slot buys the highest-S
"Strong Bullish" stock not already held, at the next session's open. Each position exits by the same rule
as call scoring (1σ target / ATR stop / close of the 5th session; a day touching both is the stop; an open
past a barrier exits at the open). Costs: 0.15% of value on each buy and each sell (STT, stamp duty, exchange,
SEBI, GST, DP charge, slippage; src/acc/costs.py). Idle cash earns nothing. Benchmark: Nifty 50 from the open of the
first day, the same moment the first positions are bought. (Until 23 Dec 2026 it started at that day's close, so the
first day's index move was missing from the comparison.) The index itself pays no costs. A stock without a bar on some
day is valued at its last close, like the index.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SLOTS = 5
START = 1_000_000.0
COST = 0.0015


def run(calls: pd.DataFrame, bars: pd.DataFrame, nifty: pd.DataFrame) -> dict:
    """calls: signal_date, ticker, label, S, target, stop, h. bars: ticker, date, open, high, low, close.
    nifty: open and close indexed by date."""
    if calls.empty:
        return {"equity": [], "trades": [], "stats": {}, "open": []}
    o = bars.pivot(index="date", columns="ticker", values="open").sort_index()
    hi = bars.pivot(index="date", columns="ticker", values="high").sort_index()
    lo = bars.pivot(index="date", columns="ticker", values="low").sort_index()
    cl = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    cal = cl.index
    mark = cl.ffill()
    first = cal.searchsorted(pd.Timestamp(calls["signal_date"].min()), side="right")
    if first >= len(cal):
        return {"equity": [], "trades": [], "stats": {}, "open": []}
    by_day = {pd.Timestamp(d): g[g["label"] == "Strong Bullish"].sort_values("S", ascending=False)
              for d, g in calls.groupby("signal_date")}
    cash, pos, trades, curve = START, [], [], []
    for i in range(first, len(cal)):
        day = cal[i]
        still = []
        for p in pos:  # exits (positions bought today are checked from today on)
            t = p["ticker"]
            op, h_, l_ = o.at[day, t], hi.at[day, t], lo.at[day, t]
            px, why = None, None
            if np.isnan(op):
                still.append(p)
                continue
            if op >= p["target"]:
                px, why = op, "target"
            elif op <= p["stop"]:
                px, why = op, "stop"
            elif l_ <= p["stop"]:
                px, why = p["stop"], "stop"
            elif h_ >= p["target"]:
                px, why = p["target"], "target"
            elif i - p["i0"] + 1 >= p["h"]:
                px, why = cl.at[day, t], "timeout"
            if px is None:
                still.append(p)
                continue
            value = p["shares"] * px
            cash += value * (1 - COST)
            trades.append({"ticker": t, "entry_date": str(p["d0"].date()), "exit_date": str(day.date()), "outcome": why,
                           "entry": p["entry"], "exit": float(px), "net": float(value * (1 - COST) / p["cost_basis"] - 1)})
        pos = still
        prev = cal[i - 1] if i > 0 else None
        cand = by_day.get(prev) if prev is not None else None
        if cand is not None and len(pos) < SLOTS:  # buys at today's open from last evening's calls
            held = {p["ticker"] for p in pos}
            equity_now = cash + sum(p["shares"] * o.at[day, p["ticker"]] for p in pos if not np.isnan(o.at[day, p["ticker"]]))
            for _, c in cand.iterrows():
                if len(pos) >= SLOTS:
                    break
                t = c["ticker"]
                if t in held or t not in o or np.isnan(o.at[day, t]):
                    continue
                alloc = min(equity_now / SLOTS, cash)
                if alloc <= 0:
                    break
                entry = float(o.at[day, t])
                shares = alloc * (1 - COST) / entry
                cash -= alloc
                pos.append({"ticker": t, "shares": shares, "entry": entry, "cost_basis": alloc, "d0": day, "i0": i,
                            "target": float(c["target"]), "stop": float(c["stop"]), "h": int(c["h"])})
                held.add(t)
                # a position bought at today's open can already hit a barrier today
                p = pos[-1]
                h_, l_ = hi.at[day, t], lo.at[day, t]
                if l_ <= p["stop"] or h_ >= p["target"]:
                    px, why = (p["stop"], "stop") if l_ <= p["stop"] else (p["target"], "target")
                    value = shares * px
                    cash += value * (1 - COST)
                    trades.append({"ticker": t, "entry_date": str(day.date()), "exit_date": str(day.date()), "outcome": why,
                                   "entry": entry, "exit": float(px), "net": float(value * (1 - COST) / alloc - 1)})
                    pos.pop()
        eq = cash + sum(p["shares"] * mark.at[day, p["ticker"]] for p in pos)
        curve.append({"date": str(day.date()), "equity": float(eq)})
    nf = nifty["close"].reindex(cal[first:]).ffill()
    n0 = o.index[first]
    base = float(nifty["open"].get(n0, np.nan))
    for c, v in zip(curve, nf.to_numpy()):
        c["nifty"] = float(START * v / base) if base == base and v == v else None
    eqs = np.array([c["equity"] for c in curve])
    peak = np.maximum.accumulate(eqs) if len(eqs) else eqs
    stats = {"start": str(n0.date()), "days": len(curve), "return": float(eqs[-1] / START - 1) if len(eqs) else None,
             "nifty_return": float(curve[-1]["nifty"] / START - 1) if curve and curve[-1]["nifty"] else None,
             "nifty_from": "open", "max_drawdown": float((eqs / peak - 1).min()) if len(eqs) else None, "trades": len(trades),
             "win_rate": float(np.mean([t["net"] > 0 for t in trades])) if trades else None}
    return {"equity": curve, "trades": trades[-200:], "stats": stats,
            "open": [{"ticker": p["ticker"], "entry_date": str(p["d0"].date()), "entry": p["entry"],
                      "target": p["target"], "stop": p["stop"]} for p in pos]}
