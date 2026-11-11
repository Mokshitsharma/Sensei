import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import datetime as dt
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from api.rate_limit import RateLimitMiddleware, SecurityHeadersMiddleware
from api.observability import RequestLogMiddleware, metrics_text
from api.routes import meta, stock, screener, predictions, portfolio, internal, horizon, verify, webdata, jobs as jobs_routes
from api import accuracy, compute, db, hf_sync, jobs

# Process role (12-factor): "all" (default; API + in-process worker + loops,
# used by the single free Hugging Face container), "api" (serve requests
# only), or run scripts/worker.py / scripts/scheduler.py for the other roles.
ROLE = os.environ.get("SENSEI_ROLE", "all")

logger = logging.getLogger("sensei.prewarm")

_IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

# Keep the stocks people actually land on (home page cards) hot in cache so
# clicking one never hits the ~15-20s cold ML pipeline. Re-warms just under
# the 300s cache TTL so they stay warm indefinitely while the server runs.
_PREWARM_INTERVAL_S = 240

# The gainers/losers + market-cap sections use a 30-min-cached heuristic
# forecast (compute.prediction_7d) across ~45 curated tickers — re-warm
# just under that TTL, in parallel, so /movers and /by-cap rarely hit cold.
_PREDICTION_PREWARM_INTERVAL_S = 1500


def _prewarm_loop():
    while True:
        for name, ticker in meta.POPULAR:
            try:
                compute.decision(ticker, "1y")
                compute.support_resistance(ticker, "1y")
                compute.trade_setup(ticker, "1y", "swing")
            except Exception:
                logger.exception("Pre-warm failed for %s", ticker)
        time.sleep(_PREWARM_INTERVAL_S)


def _prediction_prewarm_loop():
    while True:
        tickers = list(meta._MOVERS_UNIVERSE.values())
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(compute.prediction_7d, tickers))
        time.sleep(_PREDICTION_PREWARM_INTERVAL_S)


def _seconds_until_next_ist_920() -> float:
    now = dt.datetime.now(_IST)
    target = now.replace(hour=9, minute=20, second=0, microsecond=0)
    if target <= now:
        target += dt.timedelta(days=1)
    return (target - now).total_seconds()


def _accuracy_agent_tick():
    """One agent cycle: score any predictions whose target date has
    arrived (checked first, so a prediction never gets evaluated on the
    same run it's created), then store today's new predictions."""
    try:
        n = accuracy.evaluate_due_predictions()
        if n:
            logger.info("Accuracy agent: evaluated %d due predictions", n)
    except Exception:
        logger.exception("Accuracy evaluation failed")
    try:
        accuracy.snapshot_predictions()
    except Exception:
        logger.exception("Accuracy snapshot failed")


def _accuracy_snapshot_loop():
    # Cheap (news-heuristic only, no torch/sklearn) — safe to run
    # unconditionally, unlike the heavier prewarm loops above. Runs once
    # immediately so local dev has data without waiting for a real day
    # boundary, then daily at 9:20 IST (just after market open) — daily is
    # the right cadence since prices here are daily-close granularity;
    # checking more often wouldn't see a new price anyway.
    _accuracy_agent_tick()
    while True:
        time.sleep(_seconds_until_next_ist_920())
        _accuracy_agent_tick()


@asynccontextmanager
async def lifespan(app: FastAPI):
    hf_sync.restore()
    db.init_db()
    stop = threading.Event()
    threading.Thread(target=hf_sync.backup_loop, args=(stop,), daemon=True, name="hf-backup").start()

    if ROLE == "all":
        # Prewarm disabled by default for local dev — the concurrent startup
        # burst (full ML pipeline across ~50+ tickers) was getting the process
        # hard-killed by a resource limit within ~15s of boot. With the
        # stale-while-revalidate cache the 240 s loop refreshes in the
        # background and never stampedes (single-flight per key).
        if os.environ.get("SENSEI_ENABLE_PREWARM") == "1":
            threading.Thread(target=_prewarm_loop, daemon=True).start()
            threading.Thread(target=_prediction_prewarm_loop, daemon=True).start()
        threading.Thread(target=_accuracy_snapshot_loop, daemon=True).start()
        threading.Thread(target=jobs.worker_loop, args=(stop,), daemon=True, name="job-worker").start()
    yield
    stop.set()  # graceful shutdown: worker finishes its current job, claims no more
    try:
        hf_sync.backup()  # last snapshot before the Space container goes away
    except Exception as e:
        logging.getLogger("sensei").warning("hf_sync: final backup failed: %s", e)


app = FastAPI(title="Sensei AI API", version="0.1.0", lifespan=lifespan)

# Per-IP limits per minute; stricter on expensive routes. SENSEI_RATE_LIMIT_MULTIPLIER
# scales all of them (only for local load tests from a single IP).
_rl_mult = max(1, int(os.environ.get("SENSEI_RATE_LIMIT_MULTIPLIER", "1")))
app.add_middleware(
    RateLimitMiddleware,
    default_limit=60 * _rl_mult,
    window_seconds=60,
    path_limits={k: v * _rl_mult for k, v in
                 {"/analysis": 20, "/trade": 20, "/portfolio": 60, "/history": 60, "/verify": 10}.items()},
)
app.add_middleware(SecurityHeadersMiddleware)
if os.environ.get("SENSEI_GZIP", "1") == "1":
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
app.add_middleware(RequestLogMiddleware)

# Strict allowlist: set ALLOWED_ORIGINS (comma-separated) to the deployed
# frontend, e.g. "https://sensei-ai.vercel.app". Defaults to local dev only.
# "*" is still accepted for a throwaway demo but is not the default.
_allowed_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _allowed_origins == "*" else _allowed_origins.split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(meta.router, prefix="/api")
app.include_router(stock.router, prefix="/api")
app.include_router(screener.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")
app.include_router(portfolio.router, prefix="/api")
app.include_router(jobs_routes.router, prefix="/api")
app.include_router(internal.router, prefix="/api")
app.include_router(horizon.router, prefix="/api")
app.include_router(verify.router, prefix="/api")
app.include_router(webdata.router, prefix="/api")


DISCLAIMER = "Sensei AI is for education and research only. It is not investment advice."


@app.get("/api/health")
def health():
    return {"status": "ok", "disclaimer": DISCLAIMER}


@app.get("/api/live")
def live():
    return {"status": "alive"}


@app.get("/api/ready")
def ready():
    from fastapi.responses import JSONResponse

    from src.security.outbound import BREAKERS

    try:
        with db.cursor() as cur:
            cur.execute("SELECT 1")
    except Exception:
        return JSONResponse(status_code=503, content={"status": "db unavailable"})
    return {"status": "ready", "breakers": {k: b.state for k, b in BREAKERS.items()}}


@app.get("/api/metrics")
def metrics():
    from fastapi.responses import PlainTextResponse

    return PlainTextResponse(metrics_text(), media_type="text/plain; version=0.0.4")
