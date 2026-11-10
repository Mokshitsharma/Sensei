"""Multi-horizon walk-forward backtest of Sensei's per-horizon LightGBM signal.

    python scripts/backtest_horizons.py                        # all horizons
    python scripts/backtest_horizons.py --horizons 21,252      # subset
    python scripts/backtest_horizons.py --replay RELIANCE.NS 2025-11-10
                                                               # single-date replay from the latest run

Reads data/prices.parquet (python scripts/ingest.py writes it). Writes
results/horizon/<UTC timestamp>/: run.json, metrics_by_horizon.csv,
metrics_by_stock.csv, predictions.parquet, REPORT.md, manifest.json.
Method: src/backtest/horizon_engine.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.backtest.horizon_engine import (  # noqa: E402
    EngineConfig, RegimeCache, assign_periods, calibrate_and_tune, folds_to_records, replay, walk_forward,
)
from src.backtest.horizon_metrics import horizon_metrics, per_stock, precision_coverage_curve  # noqa: E402
from src.backtest.horizon_report import build_report  # noqa: E402
from src.data.clean import clean_prices, trading_calendar  # noqa: E402
from src.data.nifty50 import FORMER_CONSTITUENTS, INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import HORIZON_LABELS, build_panel  # noqa: E402
from src.horizon.regime import index_log_returns  # noqa: E402

OUT_ROOT = ROOT / "results" / "horizon"
PRED_COLS = ["ticker", "date", "horizon", "period", "is_cutoff", "close", "p_raw", "p_cal", "signal",
             "q10", "q50", "q90", "price_lo", "pred_price", "price_hi", "fwd", "end", "actual_price",
             "refit_date", "p_calm", "idx_ret_63", "sma_cross_up"]


def git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_bars(parquet: str):
    raw = read_prices_parquet(parquet, tickers=backtest_universe() + [INDEX_TICKER])
    bars, adjustments = clean_prices(raw)
    return bars, adjustments


def run(args) -> int:
    cfg = EngineConfig(cost=args.cost, refit_every=args.refit_every, cutoff_every=args.cutoff_every)
    if args.horizons:
        cfg.horizons = [int(x) for x in args.horizons.split(",")]
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = Path(args.out or OUT_ROOT / run_id)
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.time()

    bars, adjustments = load_bars(args.parquet)
    cal = trading_calendar(bars)
    panel = build_panel(bars)
    regimes = RegimeCache(index_log_returns(bars[bars.ticker == INDEX_TICKER].set_index("date")["close"]))
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(
        bars[["ticker", "date", "close"]], index=False).values.tobytes()).hexdigest()[:16]
    print(f"panel {panel.shape}, {panel.ticker.nunique()} stocks, {panel.date.min().date()}..{panel.date.max().date()}")

    result = {
        "run_id": run_id, "started_at": started, "git_sha": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config": dataclasses.asdict(cfg),
        "data": {
            "source": "Yahoo Finance via yfinance (auto_adjust=True), data/prices.parquet",
            "n_stocks": int(panel.ticker.nunique()),
            "n_former": len(set(FORMER_CONSTITUENTS.values()) & set(panel.ticker)),
            "start": str(cal[0].date()), "end": str(cal[-1].date()), "sha256_16": data_hash,
            "corporate_action_adjustments": [
                {"ticker": a.ticker, "date": str(a.date.date()), "ratio": round(a.ratio, 4)} for a in adjustments],
        },
        "horizons": {},
    }
    all_preds, stock_rows, metric_rows = [], [], []
    for h in cfg.horizons:
        th = time.time()
        preds, folds = walk_forward(panel, cal, regimes, h, cfg)
        preds, split = assign_periods(preds, cal, h, cfg)
        preds, calibrator, rule = calibrate_and_tune(preds, h, cfg)
        grid = preds[preds["is_cutoff"]]
        val = grid[grid.period == "validation"]
        test = grid[grid.period == "test"]
        m_val = horizon_metrics(val, h, cfg.cost, cfg.cutoff_every)
        m_test = horizon_metrics(test, h, cfg.cost, cfg.cutoff_every) if len(test) else {}
        result["horizons"][str(h)] = {
            "label": HORIZON_LABELS[h], "split": dataclasses.asdict(split), "rule": rule.to_dict(),
            "calibrator": dataclasses.asdict(calibrator), "validation": m_val, "test": m_test,
            "curve_validation": precision_coverage_curve(val, cfg.cost),
            "curve_test": precision_coverage_curve(test, cfg.cost) if len(test) else [],
            "folds": folds_to_records(folds), "seconds": round(time.time() - th, 1),
        }
        for period, m in (("validation", m_val), ("test", m_test)):
            if m:
                metric_rows.append({"horizon": h, "label": HORIZON_LABELS[h], "period": period,
                                    "mode": split.mode, **{k: v for k, v in m.items() if not isinstance(v, list)}})
        if len(test):
            ps = per_stock(test, h, cfg.cost, cfg.cutoff_every)
            ps.insert(0, "horizon", h)
            stock_rows.append(ps)
        all_preds.append(preds[PRED_COLS])
        print(f"h={h}: {split.mode} test BUY prec={m_test.get('buy_precision')} cov={m_test.get('buy_coverage')} "
              f"base={m_test.get('base_rate')} ({time.time() - th:.0f}s)")

    preds = pd.concat(all_preds, ignore_index=True)
    preds["signal"] = preds["signal"].astype("category")
    preds["period"] = preds["period"].astype("category")
    preds.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(metric_rows).to_csv(out / "metrics_by_horizon.csv", index=False)
    if stock_rows:
        pd.concat(stock_rows, ignore_index=True).to_csv(out / "metrics_by_stock.csv", index=False)
    result["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result["runtime_seconds"] = round(time.time() - t0, 1)
    result["environment"] = {"python": platform.python_version(), "lightgbm": lightgbm.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__}
    (out / "run.json").write_text(json.dumps(result, indent=2, default=str))
    (out / "REPORT.md").write_text(build_report(result), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "run_id": run_id, "git_sha": result["git_sha"], "git_dirty": result["git_dirty"],
        "dataset_hash": data_hash, "config_hash": hashlib.sha256(
            json.dumps(result["config"], sort_keys=True).encode()).hexdigest()[:16],
        "command": "python " + " ".join(sys.argv), "seconds": result["runtime_seconds"]}, indent=2))
    if not args.out:
        (OUT_ROOT / "LATEST").write_text(run_id)
    print(f"wrote {out}")
    return 0


def do_replay(args) -> int:
    run_dir = Path(args.out) if args.out else OUT_ROOT / (OUT_ROOT / "LATEST").read_text().strip()
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    r = replay(preds, args.replay[0], args.replay[1])
    if r.empty:
        print("no prediction for that ticker on or before that date")
        return 1
    pd.set_option("display.width", 200)
    r["horizon"] = r["horizon"].map(lambda h: f"{HORIZON_LABELS[h]} ({h}d)")
    print(f"{args.replay[0]} as of {r['date'].iloc[0].date()} (close {r['close'].iloc[0]:.2f}), run {run_dir.name}")
    print(r[["horizon", "period", "signal", "p_cal", "price_lo", "pred_price", "price_hi", "end",
             "actual_price", "inside_band"]].round(3).to_string(index=False))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", default=str(ROOT / DEFAULT_PARQUET_PATH))
    p.add_argument("--horizons", default=None, help="comma list, default all 9")
    p.add_argument("--cost", type=float, default=0.005)
    p.add_argument("--refit-every", type=int, default=63)
    p.add_argument("--cutoff-every", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--replay", nargs=2, metavar=("TICKER", "DATE"))
    args = p.parse_args()
    return do_replay(args) if args.replay else run(args)


if __name__ == "__main__":
    sys.exit(main())
