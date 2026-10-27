"""Worker role: claims and runs background analysis jobs (api/jobs.py).

    SENSEI_ROLE=api uvicorn api.main:app        # API only enqueues
    python scripts/worker.py                     # this process runs the jobs

Stops gracefully on SIGINT/SIGTERM after the current job.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from api import db, jobs  # noqa: E402


def main() -> int:
    db.init_db()
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    print(f"worker {os.getpid()} started; queue={jobs.queue_depth()}", flush=True)
    jobs.worker_loop(stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
