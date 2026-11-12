"""Write results/acc/RESULTS.md from every accuracy-v2 result in SENSEI_HOME/results/acc.

    python scripts/acc_report.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.acc.costs import COST_PER_SIDE, STRESS_COST_PER_SIDE  # noqa: E402
from src.utils import paths  # noqa: E402

SRC = paths.results_dir("acc")
OUT = ROOT / "results" / "acc" / "RESULTS.md"
HS = (1, 5, 10, 21, 63, 126, 252)
EXPS = ["v1", "t82", "alpha", "xgb", "cat", "ens", "de", "tb", "ext"]
NOTES = {"v1": "old frozen config", "t82": "v1 + 82% CV threshold + k=0.75", "alpha": "+ Alpha158-style features",
         "xgb": "XGBoost", "cat": "CatBoost", "ens": "mean of LightGBM, XGBoost, CatBoost", "de": "DoubleEnsemble-lite",
         "tb": "triple-barrier label", "ext": "+ NSE delivery/OI/PCR, FII positioning, earnings, news"}


def rj(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def pc(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def edge(a):
    if a.get("edge") is None:
        return "–"
    return f"{100 * a['edge']:+.1f} ({pc(a.get('edge_lo'))}, {pc(a.get('edge_hi'))})"


METHOD = f"""## Method

**Data.** Daily OHLCV for 58 Nifty 50 stocks (current members plus recent leavers), 2005 to 2026-11-11. The data was re-downloaded on 2026-11-12, which fixed a partial bar and the dividend adjustment for two stocks.

**What is predicted.** For horizon h trading days, "price touches close × exp(±k·σ·√h) within h days", where σ is the 21-day volatility and k is one of 0.5, 0.75, 1.0 (v1: 0.5, 1.0, 1.5, 2.0). One classifier is trained per side and k.

**Accuracy (the old way).** A published target counts as a win if price touches it within h days. The edge is the win rate minus the best same-distance baseline (always-up, or a random side), with a 95% CI from a stationary bootstrap over dates.

**Profit.** Each published signal is simulated as a trade:
- Entry at the next open; skipped if the open is already past the target.
- Exit at the target if touched, otherwise at the close on day h.
- Real Indian delivery costs: {COST_PER_SIDE:.2%} per side base, {STRESS_COST_PER_SIDE:.2%} stress (STT, stamp duty, exchange charges, DP charge, slippage).
- Expectancy = mean net log return per trade.
- Short trades need stock futures.

**Validation.**
- The 2024-09-25 test window was already used, so it is spent.
- Development data = rows whose label resolves before 2026-05-11.
- New one-shot holdout = 2026-05-11 to 2026-11-09.
- CV = 3 purged, embargoed time folds. Every threshold, calibrator, meta model and EV map applied to a fold is fitted on the other folds only (nested), so CV numbers are not tuned on the rows they score.

**Publish rules compared.**
1. **Threshold**: the smallest calibrated probability whose CV win rate is at least 80% (v1) or 82%.
2. **Meta**: a second model on the threshold signals, predicting a profitable trade.
3. **EV (profit-first)**: an isotonic map from model probability to expected net return. Publish the best (side, k) when the expected return is above 0.1% (fixed, not tuned).

**Selection** (pre-registered in `brain/ACCURACY-PREREG.md` before any holdout use). An EV candidate must have:
- at least 300 trades
- expectancy > 0
- an edge CI lower bound > 0
- at least 55% of months positive
- top 3 months under 50% of profit

The pick is the eligible candidate with the highest t-statistic. Its holdout is used once. It goes live only if the holdout expectancy and edge CI are both > 0.

**Models.** LightGBM (v1 params), XGBoost, CatBoost, their mean, and DoubleEnsemble-lite. Alpha158-style price/volume features are selected per fold (top 40 by gain). Phase 3 features: NSE delivery %, F&O OI/PCR (2016 on), FII/DII/client index-futures positioning, earnings proximity, and Google News + FinBERT headline tone (lagged one day).
"""


def main() -> int:
    L = [f"# Accuracy and profit results (v2)", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/acc_report.py`.", "",
         METHOD]
    for h in HS:
        hd = SRC / f"h{h}"
        if not hd.exists():
            continue
        L += [f"## h = {h} trading day{'s' if h > 1 else ''}", "",
              "### Threshold rule (CV, accuracy-first)", "",
              "| exp | what | signals | coverage | win rate | best baseline | edge pp (95% CI) | exp/trade next open, long |",
              "|---|---|---|---|---|---|---|---|"]
        for e in EXPS:
            r = rj(hd / e / "cv.json")
            if not r:
                continue
            a = r["A"]
            t = r["trades"]["next_open|nostop|long"]
            L.append(f"| {e} | {NOTES.get(e, '')} | {a.get('n', 0)} | {pc(a.get('coverage'))} | {pc(a.get('win_rate'))} "
                     f"| {pc(a.get('best_baseline'))} | {edge(a)} | {pc(t.get('expectancy'), 3)} |")
        meta_rows = [(e, rj(hd / e / "meta.json")) for e in EXPS]
        meta_rows = [(e, m) for e, m in meta_rows if m]
        if meta_rows:
            L += ["", "### Meta-label filter (CV)", "", "| exp | signals | win rate | edge pp | exp/trade next open, long |",
                  "|---|---|---|---|---|"]
            for e, m in meta_rows:
                a, t = m["meta"]["A"], m["meta"]["trades"]["next_open|nostop|long"]
                L.append(f"| {e} | {a.get('n', 0)} | {pc(a.get('win_rate'))} | {edge(a)} | {pc(t.get('expectancy'), 3)} |")
        ev_rows = [(e, rj(hd / e / "ev.json")) for e in EXPS]
        ev_rows = [(e, v) for e, v in ev_rows if v]
        if ev_rows:
            L += ["", "### Profit-first (EV) rule (CV, entry at next open)", "",
                  "| exp | sides | trades | win rate | edge pp (95% CI) | exp/trade | stress | profit factor | t-stat | months + | top-3 months share |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for e, v in ev_rows:
                for rule, tk in (("next_open|long", "next_open|nostop|long"), ("next_open|both", "next_open|nostop|all")):
                    r = v.get(rule)
                    if not r:
                        continue
                    a, t, c = r["A"], r["trades"][tk], r.get("concentration", {})
                    s = r["trades"].get(tk + "|stress", {})
                    pf = t.get("profit_factor")
                    ts = "–" if t.get("t_stat") is None else f"{t['t_stat']:.2f}"
                    pfs = "–" if pf is None else f"{pf:.2f}"
                    L.append(f"| {e} | {rule.split('|')[1]} | {t.get('trades', 0)} | {pc(a.get('win_rate'))} | {edge(a)} "
                             f"| {pc(t.get('expectancy'), 3)} | {pc(s.get('expectancy'), 3)} | {pfs} "
                             f"| {ts} "
                             f"| {c.get('months_positive', '–')}/{c.get('months_active', '–')} | {pc(c.get('top3_months_share_of_pnl'), 0)} |")
        for rname in ("rank", "rank_ext"):
          rk = rj(hd / rname / "cv.json")
          if rk:
            L += ["", f"### Ranking{' + NSE/earnings/news features' if rname == 'rank_ext' else ''} (CV): long top 5 / short bottom 5 by predicted excess return, rebalanced every h days", "",
                  f"Mean daily rank IC {rk.get('ic_mean') and round(rk['ic_mean'], 4)}, IC IR {rk.get('ic_ir') and round(rk['ic_ir'], 3)}.", "",
                  "| portfolio | rebalances | mean net / rebalance | t-stat | share positive | annualised | top-3 months share |",
                  "|---|---|---|---|---|---|---|"]
            for c, nm in (("ls", "long-short"), ("lx", "long top 5 vs. market"), ("ls_gross", "long-short before costs")):
                r = rk.get(c)
                if r:
                    L.append(f"| {nm} | {r['n']} | {pc(r['mean'], 3)} | {r['t_stat'] and round(r['t_stat'], 2)} | {pc(r['share_positive'])} "
                             f"| {pc(r['ann_return'])} | {pc(r.get('top3_months_share'), 0)} |")
        sel = rj(hd / "selection.json")
        if sel:
            p = sel.get("pick")
            pick_txt = f"`{p['exp']}` with `{p['rule']}`" if p else "none eligible: no product for this horizon, holdout not used"
            L += ["", f"**Pre-registered pick:** {pick_txt}."]
            fails = {}
            for c in sel["candidates"]:
                for k, ok in c["checks"].items():
                    if not ok:
                        fails[k] = fails.get(k, 0) + 1
            if fails:
                L.append(f"Failed checks across {len(sel['candidates'])} candidates: "
                         + ", ".join(f"{k} ({n})" for k, n in sorted(fails.items(), key=lambda x: -x[1])) + ".")
        for e in EXPS:
            for sname in ("long", "both"):
                f = rj(hd / e / f"final_ev_{sname}.json")
                if not f:
                    continue
                a, t = f["holdout"]["A"], f["holdout"]["trades"][f["trade_key"]]
                s = f["holdout"]["trades"][f["trade_key"] + "|stress"]
                d = f.get("deflated_sharpe") or {}
                L += ["", f"### HOLDOUT (one shot, 2026-05-11 to 2026-11-09): `{e}` `{f['pick']['rule']}`", "",
                      f"- Signals {a.get('n', 0)}; win rate {pc(a.get('win_rate'))} vs. baseline {pc(a.get('best_baseline'))}; edge {edge(a)}",
                      f"- Trades {t.get('trades', 0)}; expectancy {pc(t.get('expectancy'), 3)} per trade (stress {pc(s.get('expectancy'), 3)}); "
                      f"profit factor {t.get('profit_factor') and round(t['profit_factor'], 2)}",
                      f"- Deflated Sharpe P(true Sharpe > 0) = {d.get('p_true_sharpe_above_0') and round(d['p_true_sharpe_above_0'], 3)} "
                      f"over {d.get('n_trials')} configurations",
                      f"- **Goes live: {f['goes_live']}**"]
        L.append("")
    L += ["## Notes", "",
          "- h1 threshold-rule setups reach 80-84% accuracy with a real edge, but entry at the next open loses money after costs: average target ~0.6% vs. average miss ~-1.6%.",
          "- The h1 v1 meta-filter result (+0.69% per trade) did not replicate on 4 other primaries, so it is treated as luck.",
          "- The h1 EV rule's best setup (`ens`, +0.46% per trade on CV) earned its whole profit in 2020 (COVID crash); 2021-2026 are net negative. The pre-registered rule rejected it.",
          "- Entry at the close is profitable on CV for several setups, but it needs a live intraday feed (signal at ~15:20), which Sensei does not have.",
          "- NSE F&O archives before 2016 return HTTP 403, so OI/PCR features start in 2016. The GDELT news API was rate-limited and was replaced by Google News RSS + FinBERT."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
