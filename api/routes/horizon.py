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

from fastapi import APIRouter, HTTPException

from api import horizon_service as hs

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


@router.get("/v2/signals")
def signals():
    return hs.grouped_signals()


@router.get("/v2/signals/{ticker}")
def signal(ticker: str):
    out = hs.grouped_signals(_ticker(ticker))
    if not out["tickers"]:
        raise HTTPException(404, "ticker not served")
    return out


@router.get("/backtest/results")
def results():
    run = _summary()
    hz = {}
    for h, r in run["horizons"].items():
        hz[h] = {k: r[k] for k in ("label", "split", "rule", "validation", "test")}
    return {"run_id": run["run_id"], "finished_at": run.get("finished_at"), "config": run["config"],
            "data": {k: v for k, v in run["data"].items() if k != "corporate_action_adjustments"},
            "horizons": hz, "disclaimer": hs.DISCLAIMER}


@router.get("/backtest/results/{h}")
def result(h: int):
    key = _horizon(h)
    r = _summary()["horizons"][key]
    return {**{k: r[k] for k in ("label", "split", "rule", "validation", "test",
                                 "curve_validation", "curve_test")},
            "n_refits": len(r.get("folds", [])), "per_stock": hs.per_stock(h), "disclaimer": hs.DISCLAIMER}


@router.get("/backtest/series")
def series(ticker: str, horizon: int):
    _horizon(horizon)
    return {"ticker": _ticker(ticker), "horizon": horizon, "rows": hs.series(_ticker(ticker), horizon)}


@router.get("/backtest/replay")
def replay(ticker: str, date: str):
    if not _DATE.match(date):
        raise HTTPException(400, "date must be YYYY-MM-DD")
    _summary()
    return {**hs.replay(_ticker(ticker), date), "disclaimer": hs.DISCLAIMER}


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
