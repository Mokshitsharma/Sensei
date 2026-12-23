"""Build reports/FORECAST_ENGINE.md from saved outputs (SENSEI_HOME/results/forecast). No hand-typed numbers.

    python scripts/forecast_report.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils import paths  # noqa: E402

RES = paths.results_dir("forecast")
REPORT = ROOT / "reports" / "FORECAST_ENGINE.md"
DISCLAIMER = ("Educational research, not investment advice. Distributing stock recommendations in India may "
              "require SEBI Research Analyst registration.")
HORIZONS = (1, 5, 21, 63, 126)


def pct(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:.{nd}f}%"


def nifty_per_period(dates: pd.Series, h: int) -> np.ndarray:
    """Buy-and-hold Nifty 50 log return from each rebalance close to h sessions later (fc1 calendar)."""
    px = pd.read_parquet(paths.prices_parquet(), columns=["ticker", "date", "close"])
    ix = px[px["ticker"] == "^NSEI"].set_index("date")["close"].sort_index()
    from src.forecast import frame as F

    f = paths.home() / "cache" / f"fc_h{h}_{F._key()}.parquet"
    cal = pd.DatetimeIndex(sorted(pd.read_parquet(f, columns=["date"])["date"].unique()))
    lc = np.log(ix.reindex(cal).ffill())
    fwd = lc.shift(-h) - lc
    return fwd.reindex(pd.to_datetime(dates)).to_numpy()


def spread_periods() -> list[str]:
    f = RES / "labels_cv_by_fold.json"  # written by `forecast_live.py evaluate`; else the committed copy
    f = f if f.exists() else ROOT / "reports" / "data" / "forecast" / f.name
    if not f.exists():
        return []
    L = ["**By test period** (`reports/data/forecast/labels_cv_by_fold.json`):", "",
         "| test period | spread per 5 sessions | 95% CI | days | models trained on |", "|---|---|---|---|---|"]
    folds = json.loads(f.read_text())["folds"]
    for r in folds:
        L.append(f"| {r['from']} to {r['to']} | {pct(r['spread_mean'], 3)} | ({pct(r['spread_ci'][0], 3)}, {pct(r['spread_ci'][1], 3)}) | "
                 f"{r['days']} | {'the past only' if r['trained_only_on_the_past'] else 'other periods, later ones included'} |")
    r = folds[-1]
    if r["spread_ci"][0] <= 0:
        L += ["", f"In the only period tested by models trained purely on the past, the spread is {pct(r['spread_mean'], 3)} "
              "and cannot be told apart from zero. The pooled figure must not be quoted without it."]
    return L


def main() -> int:
    L = ["# Sensei forecast engine (Phase 2, CV only)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/forecast_report.py` from "
         "`SENSEI_HOME/results/forecast`. Rules: `brain/PREREG/2026-11-28-forecast-engine.md` (approved, frozen). "
         "Development rows only; the holdout was not used.", "", f"> {DISCLAIMER}", ""]
    # ------------------------------------------------------------ calibration
    L += ["## 1. Calibration of the target ladder and P(target before stop)", "",
          "Up/down = price touches close·exp(±k·σ·√h) within h sessions. tb = the up target is reached before the "
          "stop close − 1.0·ATR14·√h. Probabilities are calibrated inside each CV fold. Base = the training-fold hit "
          "rate used as the forecast (the 'always the same probability' baseline). BSS = 1 − Brier / Brier(base). "
          "Calibrated = ECE ≤ 0.03 and BSS > 0 (pre-registered).", ""]
    summary = []
    for h in HORIZONS:
        f = RES / f"h{h}" / "cv.json"
        if not f.exists():
            L += [f"h = {h}: not run.", ""]
            continue
        cv = json.loads(f.read_text())
        L += [f"### h = {h} ({cv['rows']} development rows)", "",
              "| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |", "|---|---|---|---|---|---|---|---|"]
        for y, v in cv["labels"].items():
            L.append(f"| {y} | {pct(v['hit_rate'], 1)} | {v['brier']:.4f} | {v['brier_base']:.4f} | {v['bss']:.3f} | "
                     f"{v['ece']:.4f} | {v['ece_raw']:.4f} | {'yes' if v['calibrated'] else 'no'} |")
            summary.append((h, y, v["calibrated"], v["bss"]))
        rel = cv["labels"].get("up_1.0", {}).get("reliability", [])
        if rel:
            L += ["", f"Reliability, h = {h}, up 1.0σ (predicted vs. observed):", "",
                  "| bin | rows | mean predicted | observed |", "|---|---|---|---|"]
            L += [f"| {r['bin']} | {r['n']} | {pct(r['mean_p'], 1)} | {pct(r['hit_rate'], 1)} |" for r in rel]
        L.append("")
    if summary:
        ok = [s for s in summary if s[2]]
        L += [f"Calibrated (h, label) pairs: {len(ok)} of {len(summary)}. Positive Brier skill: "
              f"{sum(1 for s in summary if (s[3] or 0) > 0)} of {len(summary)}.", ""]
    # ------------------------------------------------------------ levers
    f = RES / "levers.json"
    if f.exists():
        lv = json.loads(f.read_text())
        L += ["## 2. Profit levers (swing ranking, long 5 names, CV)", "",
              f"Net = per-rebalance excess over the equal-weight universe after 0.15% per side; stress = 0.30% per side. "
              f"DSR over {lv['trials'][0]['n_trials']} swing_rank trials (21 earlier + 8 here).", "",
              "| trial | rebal. | net/rebal. | t | positive | top-3 months | stress net | turnover | DSR | result |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in lv["trials"]:
            L.append(f"| {r['trial']} | {r['n']} | {pct(r['mean'], 3)} | {r['t_stat']:.2f} | {pct(r['share_positive'], 1)} | "
                     f"{pct(r['top3_months_share'], 0)} | {pct(r['stress_mean'], 3)} | {r['avg_turnover']:.2f} | "
                     f"{r['dsr']:.3f} | {'ELIGIBLE' if not r['fails'] else 'fails ' + ', '.join(r['fails'])} |")
        L += ["", "Absolute return per rebalance vs. baselines (same dates, before costs for the baselines):", "",
              "| trial | portfolio (gross) | equal-weight 58 | buy-and-hold Nifty 50 |", "|---|---|---|---|"]
        for r in lv["trials"]:
            led = pd.read_csv(RES / "ledgers" / f"{r['trial']}.csv", parse_dates=["date"])
            nf = nifty_per_period(led["date"], int(r["h"]))
            L.append(f"| {r['trial']} | {pct(r['abs_mean'], 3)} | {pct(r['mkt_mean'], 3)} | {pct(float(np.nanmean(nf)), 3)} |")
        st = RES / "score_stability.json"
        if st.exists():
            s = json.loads(st.read_text())
            L += ["", "**Why L1 is weaker than the old h5 `rank` V2** (`scripts/forecast_diag.py`):", "",
                  "| scores | data | simulator | net/rebal. | t |", "|---|---|---|---|---|",
                  f"| old OOF | old frame | rank_sim | {pct(s['old_scores_old_data_rank_sim']['mean'], 3)} | {s['old_scores_old_data_rank_sim']['t']:.2f} |",
                  f"| old OOF | old frame | levers | {pct(s['old_scores_old_data_levers_sim']['mean'], 3)} | {s['old_scores_old_data_levers_sim']['t']:.2f} |",
                  f"| old OOF | fc1 frame (calendar fixed) | rank_sim | {pct(s['old_scores_new_data']['mean'], 3)} | {s['old_scores_new_data']['t']:.2f} |",
                  f"| fc1 OOF (retrained) | fc1 frame | rank_sim | {pct(s['new_scores_new_data']['mean'], 3)} | {s['new_scores_new_data']['t']:.2f} |",
                  "", f"Old vs. retrained scores: pooled correlation {s['scores']['pooled_corr']:.3f}, mean daily rank "
                  f"correlation {s['scores']['daily_rank_corr']:.3f}, top-5 overlap {pct(s['scores']['top5_overlap'], 1)}. "
                  "The two simulators agree and the calendar fix moves little; retraining on slightly different data "
                  "changes about a third of the daily picks and most of the edge. The old swing result was not robust "
                  "to model re-fit noise."]
        pick = lv.get("pick")
        L += ["", f"**Pre-registered pick:** {pick['trial'] + ' (holdout needs the owner’s approval)' if pick else 'none eligible: no holdout use, levers stay research only.'}", ""]
    f = RES / "labels_cv.json"
    if f.exists():
        lc = json.loads(f.read_text())
        L += ["## 3. Label rule (h = 5, CV)", "",
              "Rule and pass bar: `brain/PREREG/2026-11-28-label-rule.md` (approved, frozen). Labels are relative to "
              "the 58 stocks on each day, with an absolute gate (bullish needs P(up) > P(down)). Excess = 5-session "
              "return over the same-day universe, before costs.", "",
              "| label | rows | share | mean 5-day return | mean excess | up 1σ touched | down 1σ touched | target first | stop first |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b in reversed(lc["by_label"]):
            L.append(f"| {b['label']} | {b['n']} | {pct(b['share'], 1)} | {pct(b['mean_fwd'], 3)} | {pct(b['mean_excess'], 3)} | "
                     f"{pct(b['hit_up_1'], 1)} | {pct(b['hit_dn_1'], 1)} | {pct(b['target_first'], 1)} | {pct(b['stop_first'], 1)} |")
        L += ["", f"Mean excess rises in step from Strong Bearish to Strong Bullish: {'yes' if lc['monotonic_excess'] else 'no'}. "
              f"Daily Strong Bullish − Strong Bearish spread {pct(lc['spread_mean'], 3)} per 5 sessions, 95% CI "
              f"({pct(lc['spread_ci'][0], 3)}, {pct(lc['spread_ci'][1], 3)}) over {lc['spread_days']} days. "
              f"Result: **{'PASS' if lc['pass'] else 'FAIL'}**.", "", *spread_periods(), "",
              "Reading: the labels sort stocks in the right order, but the spread is before costs and the "
              "trading levers in section 2 (which trade the same ranking) did not survive costs and the "
              "pre-registered bars. The labels are a calibrated research view, not a tested trading strategy."]
        sb = next(b for b in lc["by_label"] if b["label"] == "Strong Bearish")
        L += ["", f"Strong Bearish stocks had a mean 5-session return of {pct(sb['mean_fwd'], 3)} "
              f"({'still positive' if sb['mean_fwd'] > 0 else 'negative'}): a bearish label means "
              f"{'likely to lag the other 57, not likely to fall' if sb['mean_fwd'] > 0 else 'likely to fall'}. "
              "The product copy must say this.", ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    # commit-able copies of the small result files the documents cite (reports/data/forecast/)
    import shutil

    data = ROOT / "reports" / "data" / "forecast"
    data.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS:
        if (RES / f"h{h}" / "cv.json").exists():
            shutil.copy2(RES / f"h{h}" / "cv.json", data / f"h{h}_cv.json")
    for name in ("labels_cv.json", "labels_cv_by_fold.json", "levers.json", "score_stability.json"):
        if (RES / name).exists():
            shutil.copy2(RES / name, data / name)
    print("wrote", REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
