"""Copy what the Render demo serves into deploy/demo/ (committed):

  deploy/demo/backtest/  run.json, metrics_by_horizon.csv, metrics_by_stock.csv,
                         REPORT.md, predictions.parquet (demo tickers only)
  deploy/demo/state/     signals.json for the demo tickers (seed; the server
                         refreshes it after each NSE close)
  web/public/data/       static JSON the web app reads first (signals,
                         backtest summary + per horizon, per-ticker series)

Models are read from models/horizon/ (committed, ~MBs of gzipped text).

    python scripts/build_demo_bundle.py --tickers RELIANCE.NS,HDFCBANK.NS,ICICIBANK.NS,INFY.NS,TCS.NS
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

import pandas as pd  # noqa: E402

DEMO = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEMO))
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    tks = args.tickers.split(",")
    runs = paths.results_dir("horizon")
    run_dir = runs / (args.run or (runs / "LATEST").read_text().strip())
    out = ROOT / "deploy" / "demo"
    bt = out / "backtest"
    bt.mkdir(parents=True, exist_ok=True)
    for f in ("run.json", "metrics_by_horizon.csv", "metrics_by_stock.csv", "REPORT.md", "TRADEPLAN.md"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, bt / f)
    if (run_dir / "tradeplan").exists():
        (bt / "tradeplan").mkdir(exist_ok=True)
        for f in ("summary.json", "track_record.json"):
            shutil.copy2(run_dir / "tradeplan" / f, bt / "tradeplan" / f)
    src = run_dir / "predictions"
    p = pd.read_parquet(src if src.is_dir() else run_dir / "predictions.parquet",
                        filters=[("ticker", "in", tks)])
    p["ticker"] = p["ticker"].astype(str)
    shutil.rmtree(bt / "predictions", ignore_errors=True)
    (bt / "predictions.parquet").unlink(missing_ok=True)
    p.to_parquet(bt / "predictions.parquet", index=False, compression="zstd")
    print(f"predictions: {len(p)} rows, {(bt / 'predictions.parquet').stat().st_size / 1e6:.1f} MB")

    os.environ["SENSEI_STATE_DIR"] = str(out / "state")
    os.environ["SENSEI_BACKTEST_DIR"] = str(bt)
    os.environ["SENSEI_TICKERS"] = ",".join(tks)
    from api import horizon_service
    res = horizon_service.refresh_signals(tks)
    print(f"signals as of {res['as_of']} -> {out / 'state' / 'signals.json'}")
    static = ROOT / "web" / "public" / "data"
    shutil.rmtree(static, ignore_errors=True)
    n = horizon_service.export_static(static, res, series_tickers=tks)
    print(f"static JSON: {n} files -> {static}")
    (out / "state" / "serving.duckdb").unlink(missing_ok=True)  # rebuilt on the server
    return 0


if __name__ == "__main__":
    sys.exit(main())
