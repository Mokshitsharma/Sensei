"""Weekly summary of the price-target forward test.

    python scripts/targets_weekly.py              # all resolved forward rows
    python scripts/targets_weekly.py --days 7     # also a block for rows dated in the last 7 days

Reads the append-only forward log (SENSEI_HOME/results/targets/forward/
log.csv), keeps rows logged before the next session opened, scores the
published touch targets (A) with the same metrics and baselines as CV/test,
and prints per horizon: n, coverage, forward win rate, best same-distance
baseline, edge with 95% bootstrap CI, next to the one-shot test numbers.
Writes SENSEI_HOME/results/targets/forward/weekly/weekly_<date>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import scripts.targets_run as T  # noqa: E402
from src.targets.forward import read_log, resolved  # noqa: E402
from src.targets.labels import KS, add_labels  # noqa: E402
from src.targets.metrics import touch_metrics  # noqa: E402
from src.utils import paths  # noqa: E402

FWD = paths.results_dir("targets", "forward")
LOG = FWD / "log.csv"


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def pp(x):
    return "–" if x is None else f"{100 * x:+.1f}"


def row(name: str, a: dict) -> str:
    if not a.get("n"):
        return f"| {name} | 0 | {pct(a.get('coverage'))} | – | – | – |"
    return (f"| {name} | {a['n']} | {pct(a['coverage'])} | {pct(a['win_rate'])} | {pct(a['best_baseline'])} | "
            f"{pp(a['edge'])} ({pp(a['edge_lo'])}, {pp(a['edge_hi'])}) |")


def summarize(log: pd.DataFrame, panel: pd.DataFrame, days: int, today: pd.Timestamp) -> str:
    L = [f"# Price-target forward test: weekly summary ({today.date()})", "",
         f"Log: {len(log)} rows, dates {log['date'].min().date()} .. {log['date'].max().date()}, "
         f"{log['date'].nunique()} prediction days.", ""]
    recent = log[log["date"] >= today - pd.Timedelta(days=days)]
    L += [f"Logged in the last {days} days: {recent['date'].nunique()} prediction days "
          f"({', '.join(sorted(recent['date'].dt.strftime('%Y-%m-%d').unique())) or 'none'}).", "",
          "Touch target (A), published rows only, logged before the next open. Edge = win rate − best "
          "same-distance baseline; 95% CI by stationary bootstrap of dates (needs enough dates; '–' until then).",
          "", "| horizon / window | n | coverage | win rate | baseline | edge (95% CI) |", "|---|---|---|---|---|---|"]
    for h in sorted(log["h"].astype(int).unique()):
        r = resolved(log, add_labels(panel, h), h)
        late = int((~r["logged_before_outcome"]).sum())
        r = r[r["logged_before_outcome"]]
        test = (T.read_json(T.hdir(h) / "test_metrics.json") or {}).get("A", {}).get("all", {})
        if len(r):
            L.append(row(f"h{h} all resolved ({r['date'].min().date()} .. {r['date'].max().date()})",
                         touch_metrics(r, KS, h)))
            rr = r[r["date"] >= today - pd.Timedelta(days=days)]
            if len(rr):
                L.append(row(f"h{h} last {days} days", touch_metrics(rr, KS, h)))
        else:
            L.append(f"| h{h}: no resolved rows yet | – | – | – | – | – |")
        if test:
            L.append(row(f"h{h} one-shot test (reference)", test))
        if late:
            L.append(f"| h{h}: {late} rows excluded (logged after the next open) | | | | | |")
    L += ["", "A forward win rate far below the test reference, or an edge CI that includes 0 once n is in the "
          "hundreds, means the test result is not holding up."]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    log = read_log(LOG)
    if log.empty:
        print("forward log is empty")
        return 0
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    text = summarize(log, T.load_panel(), args.days, today)
    out = FWD / "weekly"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"weekly_{today.date()}.md").write_text(text, encoding="utf-8")
    print(text)
    print(json.dumps({"written": str(out / f"weekly_{today.date()}.md")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
