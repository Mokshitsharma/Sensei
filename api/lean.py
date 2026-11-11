"""Lean API: per-horizon signals + horizon backtest only.

No torch, no stable-baselines3, no news/fundamentals fetching: the image
needs fastapi, pandas, numpy, scipy, lightgbm (and yfinance for the daily
refresh). This is what the Render demo runs:

    uvicorn api.lean:app --host 0.0.0.0 --port $PORT
"""

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from api import horizon_service
from api.observability import RequestLogMiddleware, metrics_text
from api.rate_limit import RateLimitMiddleware, SecurityHeadersMiddleware
from api.routes import horizon, verify, webdata

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    stop = threading.Event()
    if os.environ.get("SENSEI_LIVE_REFRESH", "1") == "1":
        threading.Thread(target=horizon_service.refresh_loop, args=(stop,), daemon=True,
                         name="signal-refresh").start()
    yield
    stop.set()


app = FastAPI(title="Sensei (lean)", lifespan=lifespan)
app.add_middleware(RateLimitMiddleware, default_limit=120, window_seconds=60,
                   path_limits={"/backtest/replay": 60, "/backtest/series": 60, "/verify": 10})
app.add_middleware(SecurityHeadersMiddleware)
if os.environ.get("SENSEI_GZIP", "1") == "1":
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
app.add_middleware(RequestLogMiddleware)
_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _origins == "*" else [o.strip() for o in _origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(horizon.router, prefix="/api")
app.include_router(verify.router, prefix="/api")
app.include_router(webdata.router, prefix="/api")


@app.get("/api/health")
def health():
    sig = horizon_service.signals_payload()
    return {"status": "ok", "signals_as_of": sig.get("as_of"), "signals_generated_at": sig.get("generated_at"),
            "disclaimer": horizon_service.DISCLAIMER}


@app.get("/metrics")
def metrics():
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(metrics_text())
