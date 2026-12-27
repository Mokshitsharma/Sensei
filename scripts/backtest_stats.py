"""Statistical inference on a saved walk-forward backtest run.

    python scripts/backtest_stats.py                 # newest backtest run
    python scripts/backtest_stats.py --run-dir results/runs/<id>

Reads <run>/oos_panel.csv.gz + backtest_walkforward.json, writes
<run>/metrics.json and <run>/report.md, records the run in
results/index.sqlite, points results/latest.json at it and regenerates the
docs/RESEARCH_NOTES.md block between <!-- RESULTS:START --> and <!-- RESULTS:END -->.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.backtest import stats as S  # noqa: E402

SEED = 20261026
N_BOOT = 10_000
N_PERM = 1_000
BLOCK = 21  # mean stationary-bootstrap block length, ~1 trading month
LABEL = "ret_5d"


def latest_backtest_run() -> Path:
    runs = sorted((ROOT / "results" / "runs").glob("*-backtest-walkforward"))
    runs = [r for r in runs if (r / "oos_panel.csv.gz").exists()]
    if not runs:
        raise SystemExit("No backtest run found. Run: make backtest")
    return runs[-1]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def analyse(run: Path) -> dict:
    bt = json.loads((run / "backtest_walkforward.json").read_text())
    cost = bt["config"]["cost_bps_per_side"] / 1e4
    label = bt["config"].get("label", LABEL)
    df = pd.read_csv(run / "oos_panel.csv.gz", parse_dates=["date"])

    R = df.pivot(index="date", columns="ticker", values="asset_ret").sort_index()
    pos = {
        "buy_and_hold_equal_weight": np.ones(R.shape),
        "rf": df.pivot(index="date", columns="ticker", values="pos_rf").reindex_like(R).fillna(0).values,
        "rf_hmm": df.pivot(index="date", columns="ticker", values="pos_rf_hmm").reindex_like(R).fillna(0).values,
    }
    Rv = R.values
    port = {k: S.portfolio_returns_matrix(Rv, p, cost) for k, p in pos.items()}

    out: dict = {"run_id": run.name, "cost_per_side": cost, "n_days": int(len(R)), "n_tickers": int(R.shape[1]),
                 "oos_start": str(R.index[0].date()), "oos_end": str(R.index[-1].date()),
                 "settings": {"seed": SEED, "n_boot": N_BOOT, "n_perm": N_PERM, "mean_block_days": BLOCK}}

    out["portfolio"] = S.bootstrap_portfolio(port, n_boot=N_BOOT, block=BLOCK, seed=SEED,
                                             benchmark="buy_and_hold_equal_weight")
    for k, r in port.items():
        out["portfolio"][k]["total_return"] = S.metric(float(np.prod(1 + r) - 1), n=len(r))

    # Directional hit rate of the RF forecast (pred > 0 vs realised 5-day return > 0).
    sc = df.dropna(subset=["pred", label]).copy()
    sc["hit"] = ((sc["pred"] > 0) == (sc[label] > 0)).astype(int)
    sc["up"] = (sc[label] > 0).astype(int)
    g = sc.groupby("date").agg(h=("hit", "sum"), u=("up", "sum"), n=("hit", "size"))
    dchr = S.day_clustered_hit_rate(g["h"].values, g["u"].values, g["n"].values, n_boot=N_BOOT, seed=SEED)
    nonoverlap_dates = g.index[::5]  # 5-day labels overlap; keep every 5th date
    gn = g.loc[nonoverlap_dates]
    p_base = dchr["always_up_baseline"]["value"]
    b_test = S.binomial_vs_baseline(int(gn["h"].sum()), int(gn["n"].sum()), p_base)
    out["hit_rate"] = {
        "rf_directional": dchr["rf_directional"],
        "always_up_baseline": dchr["always_up_baseline"],
        "rf_minus_always_up": dchr["rf_minus_always_up"],
        "binomial_vs_always_up_non_overlapping": b_test,
        "note": "Day-clustered bootstrap (10,000 resamples, fixed seed) resamples trading days "
                "keeping all tickers of a day together. Binomial test tests against the always-up base rate.",
    }

    out["permutation"] = {
        k: [S.permutation_test(Rv, pos[k], cost, n_perm=N_PERM, seed=SEED, mode="circular_shift"),
            S.permutation_test(Rv, pos[k], 0.0, n_perm=N_PERM, seed=SEED, mode="shuffle")]
        for k in ("rf", "rf_hmm")
    }

    # Per-ticker sleeves: strategy vs buy-and-hold on the same ticker.
    per_ticker = {k: [] for k in pos}
    for j, t in enumerate(R.columns):
        for k, p in pos.items():
            r = S.portfolio_returns_matrix(Rv[:, [j]], p[:, [j]], cost)
            per_ticker[k].append({"ticker": t, "sharpe": S.sharpe(r), "total_return": float(np.prod(1 + r) - 1),
                                  "max_drawdown": S.max_drawdown(r)})
    out["paired_across_tickers"] = {}
    for k in ("rf", "rf_hmm"):
        out["paired_across_tickers"][k] = {
            m: S.paired_across_tickers([x[m] for x in per_ticker[k]],
                                       [x[m] for x in per_ticker["buy_and_hold_equal_weight"]],
                                       n_boot=N_BOOT, seed=SEED)
            for m in ("sharpe", "total_return", "max_drawdown")
        }
    out["per_ticker"] = per_ticker

    def beats(k):
        d = out["portfolio"][k]["sharpe_minus_benchmark"]
        return d["ci_low"] > 0
    out["verdict"] = {k: ("beats buy-and-hold (Sharpe diff CI > 0)" if beats(k)
                          else "does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0)")
                      for k in ("rf", "rf_hmm")}
    return out


def flat_metrics(a: dict) -> dict:
    m = {}
    for k, v in a["portfolio"].items():
        for name, val in v.items():
            m[f"{k}.{name}"] = {x: val[x] for x in ("value", "ci_low", "ci_high", "n")}
    for name in ("rf_directional", "always_up_baseline", "rf_minus_always_up"):
        v = a["hit_rate"][name]
        m[f"hit_rate.{name}"] = {x: v[x] for x in ("value", "ci_low", "ci_high", "n")}
    for k, v in a["paired_across_tickers"].items():
        for name, val in v.items():
            m[f"paired_tickers.{k}.{name}_diff"] = {x: val[x] for x in ("value", "ci_low", "ci_high", "n")}
    return m


def results_block(a: dict) -> str:
    P = a["portfolio"]
    names = {"buy_and_hold_equal_weight": "Buy-and-hold (equal weight)", "rf": "Random Forest", "rf_hmm": "RF + HMM"}
    lines = [
        f"Walk-forward out-of-sample backtest, {a['oos_start']} to {a['oos_end']} ({a['n_days']} trading days, "
        f"{a['n_tickers']} Nifty 50 tickers, {a['cost_per_side'] * 1e4:g} bps per side). "
        f"95% CIs: stationary bootstrap ({a['settings']['n_boot']:,} resamples, mean block "
        f"{a['settings']['mean_block_days']} days, seed {a['settings']['seed']}). Run `{a['run_id']}`.",
        "",
        "| Strategy | Sharpe [95% CI] | Max drawdown [95% CI] | Total return | Sharpe minus B&H [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for k, label in names.items():
        p = P[k]
        diff = p.get("sharpe_minus_benchmark")
        d = "-" if diff is None else f"{f2(diff['value'])} [{f2(diff['ci_low'])}, {f2(diff['ci_high'])}]"
        lines.append(f"| {label} | {f2(p['sharpe']['value'])} [{f2(p['sharpe']['ci_low'])}, {f2(p['sharpe']['ci_high'])}] "
                     f"| {pct(p['max_drawdown']['value'])} [{pct(p['max_drawdown']['ci_low'])}, {pct(p['max_drawdown']['ci_high'])}] "
                     f"| {pct(p['total_return']['value'])} | {d} |")
    h = a["hit_rate"]
    b = h.get("binomial_vs_always_up_non_overlapping")
    lines += [
        "",
        f"- RF 5-day directional hit rate: {pct(h['rf_directional']['value'])} "
        f"[{pct(h['rf_directional']['ci_low'])}, {pct(h['rf_directional']['ci_high'])}] (n = {h['rf_directional']['n']:,} ticker-days); "
        f"always-predict-up baseline: {pct(h['always_up_baseline']['value'])} "
        f"[{pct(h['always_up_baseline']['ci_low'])}, {pct(h['always_up_baseline']['ci_high'])}]; difference "
        f"{pct(h['rf_minus_always_up']['value'])} [{pct(h['rf_minus_always_up']['ci_low'])}, {pct(h['rf_minus_always_up']['ci_high'])}].",
    ]
    if b:
        lines.append(
            f"- Binomial test vs always-up baseline ({pct(b['baseline_p0'])}, non-overlapping 5-day windows, n = {b['n']:,}): "
            f"hit rate {pct(b['hit_rate'])}, p = {b['p_value']:.3g}."
        )
    for k in ("rf", "rf_hmm"):
        circ, shuf = a["permutation"][k]
        pt = a["paired_across_tickers"][k]["sharpe"]
        lines.append(
            f"- {names[k]}: permutation test vs randomly shifted signals p = {circ['p_value_one_sided']:.3g} "
            f"(shuffled signals, zero cost: p = {shuf['p_value_one_sided']:.3g}); per-ticker Sharpe minus B&H "
            f"{f2(pt['value'])} [{f2(pt['ci_low'])}, {f2(pt['ci_high'])}], wins {pt['wins']}/{pt['n']}, "
            f"Wilcoxon p = {pt['wilcoxon_p']:.3g}. **Verdict: {a['verdict'][k]}.**")
    lines.append("")
    lines.append("Full numbers: `results/runs/" + a["run_id"] + "/report.md` and `metrics.json`.")
    return "\n".join(lines)


def update_index(run: Path, a: dict, m: dict) -> None:
    con = sqlite3.connect(ROOT / "results" / "index.sqlite")
    con.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, kind TEXT, path TEXT, manifest TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS metrics (run_id TEXT, name TEXT, value REAL, ci_low REAL, ci_high REAL, n INTEGER,"
                " PRIMARY KEY (run_id, name))")
    man = (run / "manifest.json").read_text() if (run / "manifest.json").exists() else "{}"
    con.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?)", (run.name, "backtest", str(run.relative_to(ROOT)), man))
    for k, v in m.items():
        con.execute("INSERT OR REPLACE INTO metrics VALUES (?,?,?,?,?,?)",
                    (run.name, k, v["value"], v["ci_low"], v["ci_high"], v["n"]))
    con.commit()
    con.close()


def store_in_duckdb(run: Path, m: dict) -> None:
    """Also keep the backtest metrics next to the live-signal log (data/signals.duckdb)."""
    from src.etl import signal_log

    try:
        con = signal_log.connect()
    except Exception as e:  # locked by a running API; the sqlite index above still has them
        print(f"warning: could not store metrics in DuckDB: {e}", file=sys.stderr)
        return
    try:
        signal_log.store_backtest_metrics(con, run.name, m)
    finally:
        con.close()


def write_latest(kind: str, run: Path) -> None:
    f = ROOT / "results" / "latest.json"
    cur = json.loads(f.read_text()) if f.exists() else {}
    cur[kind] = run.relative_to(ROOT).as_posix()
    f.write_text(json.dumps(cur, indent=2) + "\n")


def replace_block(path: Path, block: str, tag: str = "RESULTS") -> None:
    s = path.read_text(encoding="utf-8")
    start, end = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
    if start not in s:
        return
    pre, rest = s.split(start, 1)
    _, post = rest.split(end, 1)
    path.write_text(f"{pre}{start}\n{block}\n{end}{post}", encoding="utf-8")




def limitations_markdown() -> str:
    return (
        "## Limitations\n\n"
        "- **Survivorship bias:** The backtest universe applies today's Nifty 50 constituents retrospectively from 2018 to 2026 "
        "(and only the 45 tickers with continuous price history across the window), ignoring historical index additions and deletions.\n"
        "- **Execution cost assumptions:** A flat 20 bps cost per side is assumed with no slippage or market impact modeled; "
        "real-world execution in volatile conditions would degrade net performance further.\n"
        "- **No demonstrated edge over buy-and-hold:** The strategy fails to achieve a statistically significant edge over equal-weight "
        "buy-and-hold; the paired Sharpe difference 95% bootstrap confidence interval includes zero and is predominantly negative.\n"
        "- **Educational and research use only:** Not investment advice, a recommendation, or an offer to buy/sell securities. "
        "Past backtest results do not guarantee future live performance."
    )

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--no-readme", action="store_true")
    args = ap.parse_args()
    run = Path(args.run_dir) if args.run_dir else latest_backtest_run()
    a = analyse(run)
    m = flat_metrics(a)
    (run / "analysis.json").write_text(json.dumps(a, indent=2))
    (run / "metrics.json").write_text(json.dumps(m, indent=2))
    block = results_block(a)
    (run / "report.md").write_text("# Walk-forward backtest report\n\n" + block + "\n\n" + limitations_markdown() + "\n", encoding="utf-8")
    update_index(run, a, m)
    store_in_duckdb(run, m)
    write_latest("backtest", run)
    if not args.no_readme:
        replace_block(ROOT / "docs" / "RESEARCH_NOTES.md", block)
    print(block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
