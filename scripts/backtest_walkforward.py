"""Walk-forward out-of-sample backtest of Sensei's Random Forest signal,
with and without the HMM regime filter, against equal-weight buy-and-hold.

Reads prices from the DuckDB warehouse (run scripts/ingest.py first) and
writes results/runs/<ts>-backtest-walkforward/ (manifest.json,
backtest_walkforward.json, oos_panel.csv.gz). scripts/backtest_stats.py then
adds metrics.json and report.md with bootstrap CIs and tests.

    python scripts/backtest_walkforward.py
    python scripts/backtest_walkforward.py --cost-bps 20 --end 2026-09-30

Method (all choices are fixed here so a re-run reproduces the numbers):
- Universe: the repo's Nifty 50 ticker list, restricted to tickers with
  data on/before --universe-start and through --end (current constituents
  only, so the result carries survivorship bias; see docs/RESEARCH_NOTES.md).
- Features: the same 9 features the app's Random Forest uses
  (src/ml/features.py, src/utils/config.py FEATURE_COLUMNS); label is the
  5-day forward return.
- Folds: one per calendar year from --first-test-year. For year Y, one
  pooled RandomForestRegressor (same hyper-parameters as src/ml/model.py)
  is trained on all tickers' rows before Jan 1 of Y whose label is fully
  known before Jan 1 of Y (purge), then predicts every day of year Y.
- RF strategy: long a ticker's sleeve while predicted 5-day return > 0,
  else flat (cash, 0% return).
- RF + HMM: additionally require the ticker's 2-state GaussianHMM (the
  app's src/regimes/hmm.py, refit per fold on training-period returns) to
  put > 50% causal (forward-filtered) probability on the higher-mean state.
- Benchmark: every sleeve always long (equal-weight buy-and-hold), paying
  the entry cost once. The Nifty 50 price index (^NSEI) is also reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src.backtest.walkforward import (  # noqa: E402
    equity_from_returns,
    hmm_filtered_state_probs,
    make_yearly_folds,
    performance,
    purge_train,
    sleeve_net_returns,
)
from src.data.nifty50 import NIFTY_50  # noqa: E402
from src.domain.indicators import add_indicators  # noqa: E402
from src.etl import store  # noqa: E402
from src.ml.features import build_features  # noqa: E402
from src.ml.model import build_model  # noqa: E402
from src.regimes.hmm import MarketRegimeHMM  # noqa: E402
from src.utils.config import FEATURE_COLUMNS, TARGET_RETURN  # noqa: E402

HORIZON = 5
INDEX = "^NSEI"


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_universe(con, start: str, end: str, universe_start: str):
    tickers = sorted(set(NIFTY_50.values()))
    raw = store.read_prices(con, tickers, start=start, end=end)
    first = raw.groupby("ticker")["date"].min()
    last = raw.groupby("ticker")["date"].max()
    end_ts = pd.Timestamp(end)
    # "through --end": last bar within 5 business days of the end date.
    ok = first[(first <= pd.Timestamp(universe_start)) & (last >= end_ts - pd.offsets.BDay(5))].index
    excluded = sorted(set(tickers) - set(ok))
    return raw[raw["ticker"].isin(ok)].copy(), sorted(ok), excluded


def build_panel(raw: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for t, g in raw.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        f = build_features(add_indicators(g))
        f["ticker"] = t
        f["asset_ret"] = f["close"].pct_change()
        f["target_end_date"] = f["date"].shift(-HORIZON)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(store.DEFAULT_DB_PATH))
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--universe-start", default="2015-03-31")
    p.add_argument("--end", default="2026-09-30")
    p.add_argument("--first-test-year", type=int, default=2018)
    p.add_argument("--cost-bps", type=float, default=20.0, help="per-side cost in basis points")
    p.add_argument("--sensitivity-bps", default="0,10,20,30")
    p.add_argument("--run-dir", default=None, help="default results/runs/<UTC timestamp>-backtest-walkforward")
    args = p.parse_args()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_dir = Path(args.run_dir) if args.run_dir else (
        ROOT / "results" / "runs" / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-backtest-walkforward"))
    run_dir.mkdir(parents=True, exist_ok=True)
    args.out = str(run_dir / "backtest_walkforward.json")

    t0 = time.time()
    np.random.seed(0)  # MarketRegimeHMM.fit adds tiny random jitter
    con = store.connect(args.db)
    raw, universe, excluded = load_universe(con, args.start, args.end, args.universe_start)
    index_px = store.read_prices(con, [INDEX], start=args.start, end=args.end)
    con.close()
    if not universe:
        print("No data. Run: python scripts/ingest.py", file=sys.stderr)
        return 1

    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(raw[["ticker", "date", "close"]], index=False).values.tobytes()
    ).hexdigest()[:16]

    panel = build_panel(raw)
    panel["pred"] = np.nan
    panel["bull_prob"] = np.nan
    folds = make_yearly_folds(args.first_test_year, pd.Timestamp(args.end))
    fold_stats = []

    for fold in folds:
        train = purge_train(panel.dropna(subset=FEATURE_COLUMNS + [TARGET_RETURN, "target_end_date"]), fold.test_start)
        test_mask = (panel["date"] >= fold.test_start) & (panel["date"] <= fold.test_end)
        test = panel[test_mask & panel[FEATURE_COLUMNS].notna().all(axis=1)]

        model = build_model("random_forest", task="regression")
        model.fit(train[FEATURE_COLUMNS].values, train[TARGET_RETURN].values)
        panel.loc[test.index, "pred"] = model.predict(test[FEATURE_COLUMNS].values)

        # HMM: per ticker, fit on training-period prices, forward-filter over
        # the full history up to the test end (causal), keep test-period rows.
        for t in universe:
            hist = panel[(panel["ticker"] == t) & (panel["date"] <= fold.test_end)]
            tr = hist[hist["date"] < fold.test_start]
            hmm = MarketRegimeHMM()
            hmm.fit(tr[["close"]])
            rets = hist["close"].pct_change().fillna(0.0).clip(-0.5, 0.5).values
            probs = hmm_filtered_state_probs(hmm.model, rets)
            bull = int(np.argmax(hmm.model.means_.reshape(-1)))
            idx = hist.index[hist["date"] >= fold.test_start]
            panel.loc[idx, "bull_prob"] = probs[-len(idx):, bull] if len(idx) else []

        scored = panel.loc[test.index].dropna(subset=[TARGET_RETURN])
        hit = float(((scored["pred"] > 0) == (scored[TARGET_RETURN] > 0)).mean())
        ic = float(spearmanr(scored["pred"], scored[TARGET_RETURN]).correlation)
        fold_stats.append({
            "test_year": fold.test_start.year,
            "test_start": str(fold.test_start.date()),
            "test_end": str(fold.test_end.date()),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "rf_directional_hit_rate": hit,
            "rf_base_rate_up": float((scored[TARGET_RETURN] > 0).mean()),
            "rf_spearman_ic": ic,
            "rf_fraction_predicted_up": float((scored["pred"] > 0).mean()),
        })
        print(f"fold {fold.test_start.year}: train={len(train)} test={len(test)} hit={hit:.3f} ic={ic:.3f}")

    oos = panel[panel["date"] >= folds[0].test_start].copy()
    oos["pos_rf"] = (oos["pred"] > 0).astype(float)
    oos["pos_rf_hmm"] = ((oos["pred"] > 0) & (oos["bull_prob"] > 0.5)).astype(float)
    oos["pos_bh"] = 1.0
    # Per ticker-day signals/returns for scripts/backtest_stats.py (git-ignored).
    oos[["date", "ticker", "asset_ret", "pred", "bull_prob", TARGET_RETURN, "pos_rf", "pos_rf_hmm"]].to_csv(
        run_dir / "oos_panel.csv.gz", index=False, compression="gzip")

    def run(pos_col: str, cost: float) -> tuple[pd.Series, dict]:
        sleeves = {}
        for t, g in oos.groupby("ticker"):
            g = g.set_index("date").sort_index()
            sleeves[t] = equity_from_returns(sleeve_net_returns(g["asset_ret"], g[pos_col], cost))
        eq = pd.DataFrame(sleeves).sort_index().ffill().mean(axis=1)
        stats = performance(eq)
        pos = oos.pivot(index="date", columns="ticker", values=pos_col)
        stats["avg_exposure"] = float(pos.mean().mean())
        stats["annual_turnover_per_sleeve"] = float(pos.diff().abs().sum().mean() / (len(pos) / 252))
        return eq, stats

    strategies = {"buy_and_hold_equal_weight": "pos_bh", "rf": "pos_rf", "rf_hmm": "pos_rf_hmm"}
    cost = args.cost_bps / 1e4
    results, curves = {}, {}
    for name, col in strategies.items():
        curves[name], results[name] = run(col, cost)

    idx = index_px.set_index("date")["close"]
    idx = idx[(idx.index >= folds[0].test_start)]
    results["nifty50_price_index_buy_and_hold"] = performance(idx / idx.iloc[0] * (1 - cost)) if len(idx) else None

    sensitivity = {}
    for bps in [float(x) for x in args.sensitivity_bps.split(",") if x]:
        sensitivity[f"{bps:g}bps"] = {n: run(c, bps / 1e4)[1] for n, c in strategies.items()}

    yearly = {}
    for name, eq in curves.items():
        yr = eq.groupby(eq.index.year).last()
        prev = pd.concat([pd.Series([1.0]), yr.iloc[:-1].reset_index(drop=True)])
        yearly[name] = {int(y): float(v) for y, v in zip(yr.index, yr.values / prev.values - 1)}

    bh = results["buy_and_hold_equal_weight"]
    verdict = {
        name: {
            "beats_benchmark_total_return": results[name]["total_return"] > bh["total_return"],
            "beats_benchmark_sharpe": results[name]["sharpe"] > bh["sharpe"],
            "smaller_max_drawdown": results[name]["max_drawdown"] > bh["max_drawdown"],
        }
        for name in ("rf", "rf_hmm")
    }

    out = {
        "generated_by": "scripts/backtest_walkforward.py",
        "git_commit": git_commit(),
        "config": {
            "start": args.start, "end": args.end, "universe_start": args.universe_start,
            "first_test_year": args.first_test_year, "cost_bps_per_side": args.cost_bps,
            "horizon_days": HORIZON, "features": FEATURE_COLUMNS, "label": TARGET_RETURN,
            "model": "RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42), pooled, refit yearly",
            "sharpe_risk_free_rate": 0.0,
        },
        "data": {
            "source": "Yahoo Finance via yfinance (auto_adjust=True), stored in DuckDB",
            "universe_size": len(universe), "universe": universe, "excluded_tickers": excluded,
            "oos_start": str(oos["date"].min().date()), "oos_end": str(oos["date"].max().date()),
            "price_data_sha256_16": data_hash,
        },
        "results": results,
        "verdict_vs_equal_weight_buy_and_hold": verdict,
        "cost_sensitivity": sensitivity,
        "calendar_year_returns": yearly,
        "folds": fold_stats,
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "runtime_seconds": round(time.time() - t0, 1)},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    manifest = {
        "run_id": run_dir.name, "project": "sensei", "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git_commit(), "git_dirty": bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()),
        "config_hash": hashlib.sha256(json.dumps(out["config"], sort_keys=True).encode()).hexdigest()[:16],
        "dataset_hash": data_hash, "seed": 0,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "command": "python " + " ".join(sys.argv),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"results": results, "verdict": verdict}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
