"""Per-horizon signals and horizon-backtest results.

GET  /api/v2/signals                 latest signals, every served ticker
GET  /api/v2/signals/{ticker}
GET  /api/backtest/results           per-horizon summary (split, rule, validation + test metrics)
GET  /api/backtest/results/{h}       one horizon incl. precision-coverage curves and per-stock rows
GET  /api/backtest/series            ?ticker&horizon predicted vs actual at each cutoff
GET  /api/backtest/replay            ?ticker&date single-date replay across horizons
POST /api/backtest/run               start a backtest (only if SENSEI_ALLOW_BACKTEST_RUN=1)
GET  /api/backtest/status
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

from fastapi import APIRouter, HTTPException, Request

from api import horizon_service as hs
from api.http_cache import cached

router = APIRouter()
_TICKER = re.compile(r"^[A-Z0-9&\-^.]{1,20}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _ticker(t: str) -> str:
    t = t.upper()
    if not _TICKER.match(t):
        raise HTTPException(400, "bad ticker")
    return t


def _horizon(h: int) -> str:
    run = _summary()
    if str(h) not in run["horizons"]:
        raise HTTPException(404, f"horizon {h} not in this backtest")
    return str(h)


def _summary() -> dict:
    try:
        return hs.run_summary()
    except FileNotFoundError:
        raise HTTPException(503, "no backtest results available")


def _sig_version() -> str:
    d = hs.signals_payload()
    return f"{d.get('generated_at')}|{d.get('bundle')}"


def _run_version() -> str:
    return _summary()["run_id"]


def _signals_public() -> None:
    # Current signals are predictions: locked behind POST /api/unlock in the app.
    # Only a deployment that opts in (the old static demo) serves them openly.
    if os.environ.get("SENSEI_PUBLIC_SIGNALS") != "1":
        raise HTTPException(404, "Not found")


@router.get("/v2/signals")
def signals(request: Request):
    _signals_public()
    return cached(request, ("signals", None, _sig_version()), hs.grouped_signals)


@router.get("/v2/signals/{ticker}")
def signal(ticker: str, request: Request):
    _signals_public()
    t = _ticker(ticker)
    if not hs.grouped_signals(t)["tickers"]:
        raise HTTPException(404, "ticker not served")
    return cached(request, ("signals", t, _sig_version()), lambda: hs.grouped_signals(t))


@router.get("/backtest/results")
def results(request: Request):
    _summary()
    return cached(request, ("results", _run_version()), hs.results_payload)


@router.get("/backtest/results/{h}")
def result(h: int, request: Request):
    _horizon(h)
    return cached(request, ("result", h, _run_version()), lambda: hs.result_payload(h))


@router.get("/backtest/series")
def series(ticker: str, horizon: int, request: Request):
    _horizon(horizon)
    t = _ticker(ticker)
    return cached(request, ("series", t, horizon, _run_version()), lambda: hs.series_payload(t, horizon))


@router.get("/backtest/replay")
def replay(ticker: str, date: str, request: Request):
    if not _DATE.match(date):
        raise HTTPException(400, "date must be YYYY-MM-DD")
    t = _ticker(ticker)
    return cached(request, ("replay", t, date, _run_version()),
                  lambda: {**hs.replay(t, date), "disclaimer": hs.DISCLAIMER})


_job: dict = {"status": "idle"}
_job_lock = threading.Lock()


def _run_backtest(horizons: str | None):
    cmd = [sys.executable, str(hs.ROOT / "scripts" / "backtest_horizons.py")]
    if horizons:
        cmd += ["--horizons", horizons]
    p = subprocess.run(cmd, cwd=hs.ROOT, capture_output=True, text=True)
    with _job_lock:
        _job.update(status="done" if p.returncode == 0 else "failed", finished_at=time.time(),
                    tail=(p.stdout or p.stderr)[-2000:])
    hs._run_json.cache_clear()
    hs._predictions.cache_clear()
    hs._per_stock.cache_clear()


@router.post("/backtest/run", status_code=202)
def run(horizons: str | None = None):
    if os.environ.get("SENSEI_ALLOW_BACKTEST_RUN") != "1":
        raise HTTPException(403, "backtest runs are disabled on this deployment")
    if horizons and not re.match(r"^\d+(,\d+)*$", horizons):
        raise HTTPException(400, "horizons must be a comma list of integers")
    with _job_lock:
        if _job["status"] == "running":
            raise HTTPException(409, "a backtest is already running")
        _job.clear()
        _job.update(status="running", started_at=time.time(), horizons=horizons)
    threading.Thread(target=_run_backtest, args=(horizons,), daemon=True).start()
    return {"status": "running", "poll": "/api/backtest/status"}


@router.get("/backtest/status")
def status():
    with _job_lock:
        return dict(_job)
