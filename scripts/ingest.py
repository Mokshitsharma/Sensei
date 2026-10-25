"""Ingest Nifty 50 daily bars into DuckDB, then run data-quality checks.

Usage:
    python scripts/ingest.py                      # incremental update of data/market.duckdb
    python scripts/ingest.py --start 2015-01-01   # first-run backfill start date
    python scripts/ingest.py --checks-only        # just run the DQ checks

Exit code is 1 if ingestion fails or any error-level data-quality check fails
(coverage gaps are warnings).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.nifty50 import NIFTY_50  # noqa: E402
from src.etl import quality, store  # noqa: E402
from src.etl.ingest import ingest  # noqa: E402

BENCHMARK_INDEX = "^NSEI"  # Nifty 50 price index, stored for reference


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(store.DEFAULT_DB_PATH))
    p.add_argument("--start", default="2015-01-01", help="backfill start for tickers not yet stored")
    p.add_argument("--end", default=None, help="exclusive end date (default: today)")
    p.add_argument("--max-stale-bdays", type=int, default=4)
    p.add_argument("--checks-only", action="store_true")
    args = p.parse_args()

    con = store.connect(args.db)
    tickers = sorted(set(NIFTY_50.values())) + [BENCHMARK_INDEX]
    if not args.checks_only:
        summary = ingest(con, tickers, default_start=args.start, end=args.end)
        print(json.dumps({"ingest": summary}))

    results = quality.run_checks(con, max_business_days=args.max_stale_bdays, expected_tickers=tickers)
    for r in results:
        status = "PASS" if r.passed else ("WARN" if r.severity == "warn" else "FAIL")
        print(f"[{status}] {r.name}: {r.detail}")
    con.close()
    return 1 if quality.failed(results) else 0


if __name__ == "__main__":
    sys.exit(main())
