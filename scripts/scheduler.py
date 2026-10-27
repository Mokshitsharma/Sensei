"""Scheduler role: one tick of the daily batch work, meant to be run by a
scheduler (AWS EventBridge -> ECS RunTask in infra/, or cron locally).

1. Incremental ingestion of Nifty 50 bars into data/market.duckdb (skippable).
2. Fill realised outcomes for logged live signals whose 5-day horizon passed.
3. One accuracy-agent cycle (evaluate due predictions, snapshot today's).

    python scripts/scheduler.py               # all steps
    python scripts/scheduler.py --skip-ingest # offline: only steps 2-3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.etl import signal_log, store  # noqa: E402


def fill_signal_outcomes(market_db: str, signals_db: str | None = None) -> dict:
    mcon = store.connect(market_db)
    scon = signal_log.connect(signals_db)
    try:
        n = signal_log.fill_outcomes(scon, mcon)
        return {"filled": n, **signal_log.summary(scon)}
    finally:
        scon.close()
        mcon.close()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(store.DEFAULT_DB_PATH))
    p.add_argument("--skip-ingest", action="store_true")
    p.add_argument("--skip-accuracy", action="store_true")
    args = p.parse_args()
    out: dict = {}
    rc = 0
    if not args.skip_ingest:
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / "ingest.py"), "--db", args.db])
        out["ingest_exit_code"] = rc
    out["signal_outcomes"] = fill_signal_outcomes(args.db)
    if not args.skip_accuracy:
        from api import db
        from api.main import _accuracy_agent_tick

        db.init_db()
        _accuracy_agent_tick()
        out["accuracy_agent"] = "ran"
    print(json.dumps(out, default=str))
    return rc


if __name__ == "__main__":
    sys.exit(main())
