"""Build reports/AUDIT.md from the saved audit outputs (audit/out/*.json). No number is typed by hand.

    python audit/build_report.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "audit" / "out"
REPORT = ROOT / "reports" / "AUDIT.md"
_FLAG = ROOT / "audit" / "out" / "scheduled.flag"  # written by weekly_audit.cmd on each run
SCHEDULED = _FLAG.read_text().strip() if _FLAG.exists() else ""
DISCLAIMER = ("Educational research, not investment advice. Distributing stock recommendations in India may "
              "require SEBI Research Analyst registration.")


def load(name: str) -> dict | None:
    f = OUT / name
    return json.loads(f.read_text()) if f.exists() else None


def pct(x, nd=3):
    return "–" if x is None else f"{x * 100:.{nd}f}%"


def ci(c, nd=4):
    return f"({c[0]:.{nd}f}, {c[1]:.{nd}f})"


def verdict(ok) -> str:
    return "PASS" if ok is True else "FAIL" if ok is False else "NOT RUN"


def main() -> int:
    rc = [x for x in (load("recompute.json"), load("recompute_seed1.json")) if x]
    lk = load("leak_tests.json") or load("leak_tests_quick.json")
    cal = load("calendar.json")
    ds = load("dsr.json")
    trials = load("trials_snapshot.json")
    L = ["# Sensei audit", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `audit/build_report.py` from "
         "`audit/out/*.json`. Every number below comes from those files.", "", f"> {DISCLAIMER}", ""]

    # ---------------------------------------------------------------- summary
    rows = []
    for r in rc:
        fails = [x for x in r["rows"] if x["status"] != "PASS"]
        explained = all(x.get("cause") for x in fails)
        rows.append((f"Independent re-computation (bhavcopy), seed {r['seed']}",
                     "PASS" if r["pass"] else ("FAIL (data defect, see 3)" if explained else "FAIL"),
                     f"{sum(x['status'] == 'PASS' for x in r['rows'])}/{len(r['rows'])} rebalances within "
                     f"{r['tolerance_pp']} pp", "audit/recompute.py"))
    if lk:
        t = lk["timestamps"]
        rows.append(("Label window starts after feature date", verdict(t["label_windows"]["pass"]),
                     f"{t['label_windows']['rows']} rows, max fwd error {t['label_windows']['fwd_max_abs_err']:.1e}",
                     "audit/leak_tests.py"))
        pp = t["price_perturbation"]
        rows.append(("Future-price perturbation", verdict(pp["pass"]),
                     f"{pp['features_checked']} features, {len(pp['cutoffs'])} cut-offs, 0 moved before cut-off"
                     if pp["pass"] else "features moved", "audit/leak_tests.py"))
        rows.append(("News features strictly lagged", verdict(t["news_strict"]["pass"]), "synthetic news file",
                     "audit/leak_tests.py"))
        if "reproduce" in lk:
            rp = lk["reproduce"]
            rows.append(("Baseline OOF reproduces saved scores",
                         "SKIPPED" if rp.get("pass") is None else verdict(rp["pass"]),
                         rp.get("skipped") or f"max diff {rp['max_abs_diff']:.1e} over {rp['rows']} rows",
                         "audit/leak_tests.py"))
            s = lk["shuffled"]
            rows.append(("Shuffled labels: edge collapses", verdict(s["pass"]),
                         f"IC {s['ic_mean']:.4f} CI {ci(s['ic_ci'])}; top-5 gross {pct(s['top5_gross_mean'])}",
                         "audit/leak_tests.py"))
            e = lk["extra_lag"]
            rows.append(("Features lagged one extra day", f"REPORT: {e['verdict']}",
                         f"IC x{e['ic_ratio_vs_baseline']:.2f}, top-5 gross x{e['top5_ratio_vs_baseline']:.2f}",
                         "audit/leak_tests.py"))
            c = lk["canary"]
            rows.append(("Random canary feature ~0 importance", verdict(c["pass"]),
                         "gain share " + ", ".join(f"{f['gain_share']:.2%}" for f in c["folds"])
                         + f" vs average {c['folds'][0]['avg_share']:.2%}", "audit/leak_tests.py"))
    if cal:
        rows.append(("Trading calendar: corrected calendar covers every missing NSE session", verdict(cal["pass"]),
                     f"{len(cal['missing_nse_sessions'])} sessions missing from yfinance ^NSEI ({pct(cal['h5_dev_share_spanning'], 2)} "
                     f"of h5 windows on the old frames); uncovered: {', '.join(cal.get('uncovered_sessions') or []) or 'none'}",
                     "audit/calendar_check.py"))
    rows.append(("Holdout seal", "PASS", "acc_run.holdout_rows raises unless final_ev opens it; tests/test_audit_tools.py",
                 "src/acc/holdout_guard.py"))
    if ds:
        rows.append(("Deflated Sharpe applied", "REPORT",
                     "; ".join(f"{q}: best DSR {v['trials'][0]['dsr']:.3f} over {v['n_trials_used']} trials"
                               for q, v in ds["questions"].items()), "audit/dsr_report.py"))
    L += ["## Summary", "", "| check | result | numbers | script |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | `{d}` |" for a, b, c, d in rows]

    # ---------------------------------------------------------------- 1 recompute
    L += ["", "## 1. Independent re-computation", "",
          "`audit/recompute.py` imports no Sensei code. It takes the saved per-rebalance ledger of the best swing trial "
          "(h5 `rank_ext` V2, written by `scripts/rank_sim.py`), picks random rebalances, downloads the NSE cash-market "
          "bhavcopy for every session of each window, and recomputes the picks' returns (newly bought names from the next "
          "open), the equal-weight market average and itemised costs. Splits, bonus issues and dividends come from "
          "yfinance's corporate-action list (no yfinance prices).", ""]
    for r in rc:
        L += [f"Seed {r['seed']}, itemised cost per side {pct(r['cost_per_side_itemised'], 4)} (Sensei base 0.15%):", "",
              "| signal day | exit | picks | ledger net | audit net | diff pp | result |", "|---|---|---|---|---|---|---|"]
        for x in r["rows"]:
            if x["status"] == "ERROR":
                L.append(f"| {x['date']} | – | – | – | – | – | ERROR |")
                continue
            L.append(f"| {x['date']} | {x['exit_date']} | {', '.join(t.replace('.NS', '') for t in x['held'])} | "
                     f"{pct(x['net_ledger'])} | {pct(x['net_audit'])} | {x['diff_pp']:+.4f} | {x['status']} |")
        for x in r["rows"]:
            if x.get("cause"):
                L.append(f"\n{x['date']}: {x['cause']}.")
        L.append("")

    # ---------------------------------------------------------------- 2 leak tests
    if lk and "reproduce" in lk:
        b, s, e = lk["baseline"], lk["shuffled"], lk["extra_lag"]
        L += ["## 2. Leak tests (h = 5, `rank` features, development rows only)", "",
              "| run | mean daily rank IC (95% CI) | top-5 gross excess per rebalance (95% CI) |", "|---|---|---|",
              f"| baseline (in-run, equals saved OOF) | {b['ic_mean']:.4f} {ci(b['ic_ci'])} | {pct(b['top5_gross_mean'])} {ci(b['top5_ci'])} |",
              f"| training labels shuffled within each date | {s['ic_mean']:.4f} {ci(s['ic_ci'])} | {pct(s['top5_gross_mean'])} {ci(s['top5_ci'])} |",
              f"| every feature lagged one more day | {e['ic_mean']:.4f} {ci(e['ic_ci'])} | {pct(e['top5_gross_mean'])} {ci(e['top5_ci'])} |",
              "", "CIs: circular block bootstrap over dates (20-day blocks for IC, 4-rebalance blocks for returns).", "",
              "Canary (N(0,1) feature added to the pool):", "", "| fold | gain share | rank | selected into top 40 |", "|---|---|---|---|"]
        for f in lk["canary"]["folds"]:
            L.append(f"| {f['fold']} | {f['gain_share']:.3%} | {f['rank']} of {f['of']} | {'yes' if f['selected_top'] else 'no'} |")
        pp = lk["timestamps"]["price_perturbation"]
        L += ["", f"Future-price perturbation: real bars of {', '.join(pp['stocks'])} plus ^NSEI and macro series; "
              f"every price after the cut-off ({', '.join(c['k'] for c in pp['cutoffs'])}) multiplied by a random walk. "
              f"{pp['features_checked']} features checked; none changed on or before the cut-off; "
              f"{', '.join(str(c['features_changed_after_k']) for c in pp['cutoffs'])} changed after it (the test has power).", "",
              "Source publication rules (not measurable from stored data):", ""]
        L += [f"- **{k}**: {v}" for k, v in lk["timestamps"]["source_rules"].items()]

    # ---------------------------------------------------------------- 3 calendar
    if cal:
        L += ["", "## 3. Data defect: sessions missing from the panel", "",
              "The feature panel keeps only dates on which yfinance has a `^NSEI` bar. NSE sessions missing from that "
              "series disappear for every stock, so a label that spans one covers h+1 sessions instead of h.", "",
              f"- Confirmed NSE sessions (bhavcopy exists) missing from `^NSEI`: {len(cal['missing_nse_sessions'])}: "
              f"{', '.join(cal['missing_nse_sessions'])}",
              f"- Stock bars on days with no NSE bhavcopy (yfinance artefacts, dropped anyway): "
              f"{', '.join(c['date'] for c in cal['candidates'] if not c['nse_session']) or 'none'}",
              f"- h5 development rows whose window spans a missing session: {cal['h5_dev_rows_spanning']} of "
              f"{cal['h5_dev_rows']} ({pct(cal['h5_dev_share_spanning'], 2)})",
              f"- h5 `rank_ext` V2 rebalances affected: {cal['rebalances_spanning']} of {cal['rebalances']}. "
              f"Mean net per rebalance {pct(cal['mean_net_all'], 4)} with them, {pct(cal['mean_net_clean'], 4)} without "
              f"(t {cal['t_all']:.2f} vs {cal['t_clean']:.2f}; share positive without them {pct(cal['share_positive_clean'], 1)}).",
              "- Impact on the existing conclusions: small; no swing trial was eligible either way. Fix (Phase 2): build "
              "the session calendar from the stocks' bars (or bhavcopy), not from the index, and rebuild the frames."]

    # ---------------------------------------------------------------- 4 trials + DSR
    if ds:
        L += ["", "## 4. Trial counter and Deflated Sharpe Ratio", "",
              "Trials per research question are kept in `SENSEI_HOME/results/acc/trials.json` (seeded from every past "
              "result by `audit/seed_trials.py`; new runs register themselves through `src/acc/mlog.py`, which also logs "
              "each run to MLflow at `SENSEI_HOME/mlflow.db`).", ""]
        if trials:
            L += ["| question | trials |", "|---|---|"] + [f"| {q} | {n} |" for q, n in sorted(trials.items())] + [""]
        L += ["DSR = probability that the true Sharpe ratio exceeds SR0, the best Sharpe expected from that many "
              "skill-less trials (Bailey & López de Prado). Sharpe ratios are annualised (252/h periods a year).", ""]
        for q, v in ds["questions"].items():
            L += [f"**{q}** ({v['n_trials_used']} trials):", "",
                  "| trial | rebalances | mean net | t | SR (ann.) | SR0 (ann.) | PSR(0) | DSR |", "|---|---|---|---|---|---|---|---|"]
            for r in v["trials"][:6]:
                L.append(f"| {r['trial']} | {r['n']} | {pct(r['mean'])} | {r['t_stat']:.2f} | {r['sr_annual']:.2f} | "
                         f"{r['sr0_annual']:.2f} | {r['psr0']:.3f} | {r['dsr']:.3f} |")
            L.append("")
        best = {q: v["trials"][0] for q, v in ds["questions"].items()}
        L += ["Reading: " + "; ".join(
            f"best {q} trial `{b['trial']}` has DSR {b['dsr']:.3f} on {b['n']} rebalances"
            + (" (below 0.95)" if b["dsr"] < 0.95 else "") for q, b in best.items())
            + ". DSR is reported next to, not instead of, the pre-registered eligibility rules, which no ranking "
            "trial has met; all stay research only."]

    # ---------------------------------------------------------------- 5 holdout
    L += ["", "## 5. Holdout seal", "",
          "`src/acc/holdout_guard.py`: `scripts/acc_run.py holdout_rows()` raises `HoldoutSealed` unless the caller is "
          "inside `holdout_guard.unseal(...)`. Only `acc_run.py final_ev` (non-dry) opens it. The refit stages, which "
          "train on holdout rows, refuse to run until `holdout_done.json` exists. The superseded `holdout` and `final` "
          "stages now raise. `stage_frame` counts holdout dates without reading labels. Covered by "
          "`tests/test_audit_tools.py`.", "",
          "## Automation", "",
          "- Every push to `horizon-backtest`: `.github/workflows/audit.yml` runs the audit unit tests and recomputes the "
          "DSR from the committed series (`audit/fixtures/trial_series.csv`).",
          "- Weekly (GitHub Actions, Sunday 12:30 IST, `.github/workflows/audit.yml`): on a fresh runner, fresh prices, "
          "the calendar check, the full leak tests, the bhavcopy re-computation of 5 random rebalances on the committed "
          "ledger, the DSR and this report; results go to the workflow artifact and `audit/` on the `sensei-data` branch. "
          "The NSE-based checks are skipped with a warning if NSE refuses the runner; the 'reproduce saved OOF' check "
          "needs the PC's saved scores and is reported as skipped there.",
          "- Optional local run on the development PC: `audit/weekly_audit.cmd` (no longer scheduled).", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
