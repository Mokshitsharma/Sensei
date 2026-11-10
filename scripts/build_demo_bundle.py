"""Copy what the Render demo serves into deploy/demo/ (committed):

  deploy/demo/backtest/  run.json, metrics_by_horizon.csv, metrics_by_stock.csv,
                         REPORT.md, predictions.parquet (demo tickers only)
  deploy/demo/state/     signals.json for the demo tickers (seed; the server
                         refreshes it after each NSE close)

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

import pandas as pd  # noqa: E402

DEMO = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEMO))
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    tks = args.tickers.split(",")
    runs = ROOT / "results" / "horizon"
    run_dir = runs / (args.run or (runs / "LATEST").read_text().strip())
    out = ROOT / "deploy" / "demo"
    bt = out / "backtest"
    bt.mkdir(parents=True, exist_ok=True)
    for f in ("run.json", "metrics_by_horizon.csv", "metrics_by_stock.csv", "REPORT.md"):
        shutil.copy2(run_dir / f, bt / f)
    src = run_dir / "predictions"
    p = pd.read_parquet(src if src.is_dir() else run_dir / "predictions.parquet",
                        filters=[("ticker", "in", tks)])
    p["ticker"] = p["ticker"].astype(str)
    p.to_parquet(bt / "predictions.parquet", index=False, compression="zstd")
    print(f"predictions: {len(p)} rows, {(bt / 'predictions.parquet').stat().st_size / 1e6:.1f} MB")

    os.environ["SENSEI_STATE_DIR"] = str(out / "state")
    from api import horizon_service
    res = horizon_service.refresh_signals(tks)
    print(f"signals as of {res['as_of']} -> {out / 'state' / 'signals.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
