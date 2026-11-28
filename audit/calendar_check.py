"""Calendar defect check: NSE sessions missing from Sensei's ^NSEI series drop out of the whole panel,
so an "h-day" label that spans one is really h+1 sessions.

1. Lists sessions where any universe stock has a bar but ^NSEI has none (Sensei's own price file).
2. Confirms each against the NSE bhavcopy archive (independent source, via audit/recompute.fetch).
3. Counts the h=5 development rows and the h5 rank_ext V2 rebalances whose window spans one,
   and the ledger's mean net return with and without them.

    python audit/calendar_check.py     # writes audit/out/calendar.json
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import recompute as R  # noqa: E402  (the independent audit module)

HOME = Path(os.environ.get("SENSEI_HOME") or "E:/sensei")
HOLD_START = pd.Timestamp("2026-05-11")


def main() -> int:
    from datetime import date as _d

    if R.fetch(_d(2025, 11, 3)) is None:  # a known session: NSE refuses this machine
        print("SKIPPED: NSE archive not reachable from this machine")
        return 3
    px = pd.read_parquet(HOME / "data" / "prices.parquet", columns=["ticker", "date"])
    stocks = px[px["ticker"].str.endswith(".NS")]
    idx = set(px.loc[px["ticker"] == "^NSEI", "date"])
    lo = max(stocks["date"].min(), min(idx))  # the index series starts in 2007
    cand = sorted(d for d in set(stocks["date"]) - idx if d >= lo and d < HOLD_START)
    confirmed = []
    for d in cand:
        b = R.fetch(d.date())
        confirmed.append({"date": str(d.date()), "nse_session": bool(b is not None and len(b)),
                          "stocks_with_bar": int((stocks["date"] == d).sum())})
    miss = [pd.Timestamp(c["date"]) for c in confirmed if c["nse_session"]]

    caches = glob.glob(str(HOME / "cache" / "acc_h5_*.parquet"))
    if caches:
        f = pd.read_parquet(caches[0], columns=["date", "end", "fwd"])
    else:  # fresh runner: windows of the corrected fc1 frame show what the index-only calendar would have missed
        sys.path.insert(0, str(HERE.parent))
        from src.forecast import frame as F

        f = F.frame(5)[["date", "end", "fwd"]]
    dev = f[(f["date"] < HOLD_START) & (f["end"] < HOLD_START) & f["fwd"].notna()]
    mv = np.array(miss, dtype="datetime64[ns]")

    def spans(dates: pd.Series, ends: pd.Series) -> np.ndarray:
        d, e = dates.to_numpy()[:, None], ends.to_numpy()[:, None]
        return ((mv[None, :] > d) & (mv[None, :] <= e)).any(axis=1) if len(mv) else np.zeros(len(dates), bool)

    dev_hit = spans(dev["date"], dev["end"])
    lf = HOME / "results" / "acc" / "ledgers" / "h5_rank_ext_V2.csv"
    led = pd.read_csv(lf if lf.exists() else HERE / "fixtures" / "h5_rank_ext_V2.csv", parse_dates=["date"])
    ends = dev.drop_duplicates("date").set_index("date")["end"]
    led["end"] = led["date"].map(ends)
    hit = spans(led["date"], led["end"])
    x = led["net"].to_numpy()
    out = {"check": "calendar", "candidates": confirmed, "missing_nse_sessions": [str(d.date()) for d in miss],
           "h5_dev_rows": int(len(dev)), "h5_dev_rows_spanning": int(dev_hit.sum()),
           "h5_dev_share_spanning": float(dev_hit.mean()),
           "ledger": "h5_rank_ext_V2", "rebalances": int(len(led)), "rebalances_spanning": int(hit.sum()),
           "mean_net_all": float(x.mean()), "mean_net_clean": float(x[~hit].mean()),
           "t_all": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
           "t_clean": float(x[~hit].mean() / x[~hit].std(ddof=1) * np.sqrt((~hit).sum())),
           "share_positive_clean": float((x[~hit] > 0).mean()),
           "pass": len(miss) == 0}
    # sessions to add to the modelling calendar: an NSE session on which most stocks have a yfinance bar
    n_live = stocks.groupby("date")["ticker"].nunique()
    typical = n_live.rolling(20, min_periods=1).median()
    extra = [c["date"] for c in confirmed if c["nse_session"]
             and c["stocks_with_bar"] >= 0.5 * typical.get(pd.Timestamp(c["date"]), 1)]
    out["extra_sessions_for_calendar"] = extra
    committed_f = HERE.parent / "src" / "data" / "nse_extra_sessions.json"
    committed = set(json.loads(committed_f.read_text())["sessions"]) if committed_f.exists() else set()
    out["uncovered_sessions"] = sorted(set(extra) - committed)
    # PASS = the forecast engine's corrected calendar covers every NSE session yfinance's index lacks.
    # (The index data itself still has the gaps; the older v1/v2 pipelines are still affected.)
    out["pass"] = not out["uncovered_sessions"]
    ROOT = HERE.parent
    if not caches:  # on a fresh runner only report; the committed session list is not rewritten
        extra_target = HERE / "out" / "nse_extra_sessions_ci.json"
    else:
        extra_target = ROOT / "src" / "data" / "nse_extra_sessions.json"
    extra_target.parent.mkdir(exist_ok=True)
    extra_target.write_text(json.dumps(
        {"source": "audit/calendar_check.py (NSE bhavcopy exists, >= half the stocks have a yfinance bar)",
         "sessions": extra}, indent=1))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "calendar.json").write_text(json.dumps(out, indent=1))
    print(f"uncovered by the corrected calendar: {out['uncovered_sessions'] or 'none'}")
    print(f"{len(miss)} NSE sessions missing from ^NSEI (of {len(cand)} candidates); h5 dev rows spanning one: "
          f"{dev_hit.sum()} ({dev_hit.mean():.2%}); V2 rebalances spanning one: {hit.sum()}/{len(led)}; "
          f"mean net {x.mean():.4%} all vs {x[~hit].mean():.4%} clean")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
