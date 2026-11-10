"""Nightly job: compute the latest per-horizon signals and write
results/live/signals.json (or $SENSEI_STATE_DIR/signals.json), which the API
serves as-is. Run after the NSE close (16:00 IST).

    python scripts/precompute_signals.py                  # tickers from $SENSEI_TICKERS or the Nifty 50
    python scripts/precompute_signals.py --ingest         # update the warehouse from Yahoo first
    python scripts/precompute_signals.py --tickers RELIANCE.NS,TCS.NS
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api import horizon_service  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=None)
    ap.add_argument("--ingest", action="store_true")
    args = ap.parse_args()
    if args.ingest:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "ingest.py")], cwd=ROOT, check=True)
    t0 = time.time()
    tks = args.tickers.split(",") if args.tickers else None
    out = horizon_service.refresh_signals(tks)
    n = len({r["ticker"] for r in out["rows"]})
    print(f"{n} tickers x {len(out['rows']) // max(n, 1)} horizons as of {out['as_of']} "
          f"in {time.time() - t0:.1f}s -> {horizon_service.state_dir() / 'signals.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
