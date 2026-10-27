"""Background jobs for heavy analyses, with status polling.

The API role only enqueues (POST /api/jobs/analysis) and reads status
(GET /api/jobs/{id}); the worker role claims and runs jobs. Both share the
SQLite `jobs` table in data/sensei.db, so they can be separate processes on
one host (or two containers sharing one volume) without adding Redis/SQS.

- Bounded queue: submit() refuses when MAX_QUEUED jobs are waiting
  (the route answers 503 + Retry-After).
- De-duplication: an identical queued/running job is returned instead of a
  new one (single-flight for jobs).
- Retries: failed attempts are re-queued with exponential backoff + jitter
  (jobs are read-only analyses, so retrying is safe); after MAX_ATTEMPTS the
  job moves to status "dead" (the dead-letter state) and keeps its error.
- Stuck jobs: a "running" job older than LEASE_S (crashed worker) is
  re-queued by the next claim.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid

from api import db

MAX_QUEUED = int(os.environ.get("SENSEI_MAX_QUEUED_JOBS", "50"))
MAX_ATTEMPTS = 3
LEASE_S = 900.0
BASE_BACKOFF_S = 2.0

HANDLERS: dict = {}


class QueueFull(RuntimeError):
    pass


def handler(kind: str):
    def deco(fn):
        HANDLERS[kind] = fn
        return fn
    return deco


def _row(r) -> dict:
    d = dict(r)
    d["params"] = json.loads(d.pop("params_json"))
    res = d.pop("result_json", None)
    d["result"] = json.loads(res) if res else None
    d.pop("dedupe_key", None)
    return d


def submit(kind: str, params: dict, now: float | None = None) -> dict:
    if kind not in HANDLERS:
        raise ValueError(f"unknown job kind {kind}")
    now = time.time() if now is None else now
    dedupe = kind + ":" + json.dumps(params, sort_keys=True)
    with db.cursor() as cur:
        cur.execute("SELECT * FROM jobs WHERE dedupe_key = ? AND status IN ('queued','running') LIMIT 1",
                    (dedupe,))
        existing = cur.fetchone()
        if existing is not None:
            return _row(existing)
        cur.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'")
        if cur.fetchone()[0] >= MAX_QUEUED:
            raise QueueFull("job queue full")
        job_id = uuid.uuid4().hex
        cur.execute("INSERT INTO jobs (id, kind, params_json, dedupe_key, status, created_at, run_after) "
                    "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
                    (job_id, kind, json.dumps(params, sort_keys=True), dedupe, now, now))
        cur.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return _row(cur.fetchone())


def get(job_id: str) -> dict | None:
    with db.cursor() as cur:
        cur.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
        r = cur.fetchone()
    return None if r is None else _row(r)


def queue_depth() -> dict:
    with db.cursor() as cur:
        cur.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")
        rows = {s: n for s, n in cur.fetchall()}
    return {s: rows.get(s, 0) for s in ("queued", "running", "done", "failed", "dead")}


def claim(worker: str, now: float | None = None) -> dict | None:
    now = time.time() if now is None else now
    with db.cursor() as cur:
        cur.execute("UPDATE jobs SET status = 'queued', worker = NULL WHERE status = 'running' AND started_at < ?",
                    (now - LEASE_S,))
        cur.execute(
            "UPDATE jobs SET status = 'running', started_at = ?, worker = ?, attempts = attempts + 1 "
            "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND run_after <= ? "
            "ORDER BY created_at LIMIT 1) RETURNING *",
            (now, worker, now))
        r = cur.fetchone()
    return None if r is None else _row(r)


def run_one(worker: str = "inline", now: float | None = None) -> dict | None:
    job = claim(worker, now)
    if job is None:
        return None
    now = time.time() if now is None else now
    try:
        result = HANDLERS[job["kind"]](**job["params"])
        with db.cursor() as cur:
            cur.execute("UPDATE jobs SET status = 'done', finished_at = ?, result_json = ?, error = NULL "
                        "WHERE id = ?", (time.time(), json.dumps(result, default=str), job["id"]))
    except Exception as e:  # noqa: BLE001 - recorded on the job
        err = f"{type(e).__name__}: {e}"[:500]
        if job["attempts"] >= MAX_ATTEMPTS:
            status, run_after = "dead", now
        else:
            status = "queued"
            run_after = now + BASE_BACKOFF_S * 2 ** (job["attempts"] - 1) * (1 + random.random())
        with db.cursor() as cur:
            cur.execute("UPDATE jobs SET status = ?, run_after = ?, error = ?, finished_at = ? WHERE id = ?",
                        (status, run_after, err, time.time(), job["id"]))
    return get(job["id"])


def worker_loop(stop: threading.Event, worker: str | None = None, idle_sleep: float = 1.0) -> None:
    worker = worker or f"{os.getpid()}-{threading.get_ident()}"
    while not stop.is_set():
        try:
            if run_one(worker) is None:
                stop.wait(idle_sleep)
        except Exception:  # keep the worker alive; error is on the job row
            stop.wait(idle_sleep)


@handler("analysis")
def _analysis(ticker: str, timeframe: str = "1y") -> dict:
    from api.routes.stock import build_analysis

    return build_analysis(ticker, timeframe)


@handler("scheduler_tick")
def _scheduler_tick(skip_ingest: bool = False) -> dict:
    """Daily batch work (ingest, fill signal outcomes, accuracy agent), run by
    the worker when the scheduler (EventBridge) calls the internal endpoint."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts" / "scheduler.py")] + (["--skip-ingest"] if skip_ingest else [])
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0:
        raise RuntimeError(f"scheduler exited {proc.returncode}: {proc.stderr[-300:]}")
    return {"stdout_tail": proc.stdout[-500:]}
