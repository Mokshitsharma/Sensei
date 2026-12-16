"""Public app data: prices, charts, support/resistance, trend, regime,
accuracy. Precomputed only (api/appdata.py); no predictions are served here
(those are in api/routes/unlock.py, behind login and an unlock).

GET /api/app/meta                data date, model versions, next refresh
GET /api/app/market              index snapshot, regime, one row per stock (screener / Explore)
GET /api/app/accuracy            held-out accuracy per horizon
GET /api/app/stocks/{ticker}     quote, previous session, trend, S/R levels
GET /api/app/chart/{ticker}      daily OHLC, last 5 years
GET /api/app/live/{ticker}       delayed live price (display only; api/live_quote.py), cached 2 min

All responses: in-process LRU + ETag/If-None-Match + Cache-Control until the
next 16:30 IST refresh, stale-while-revalidate 1 h.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api import appdata as A
from api.http_cache import cached, seconds_until_next_refresh
from api.live_quote import live_quote

router = APIRouter(prefix="/app")


def _pub(request: Request, key: tuple, build):
    return cached(request, ("app", A.version(), *key), build, max_age=seconds_until_next_refresh())


@router.get("/meta")
def meta(request: Request):
    m = A.manifest()
    return _pub(request, ("meta",), lambda: {k: v for k, v in m.items() if k != "files"})


@router.get("/market")
def market(request: Request):
    return _pub(request, ("market",), A.market)


@router.get("/accuracy")
def accuracy(request: Request):
    return _pub(request, ("accuracy",), A.accuracy)


@router.get("/stocks/{ticker}")
def stock(ticker: str, request: Request):
    return _pub(request, ("stock", ticker), lambda: A.stock(ticker))


@router.get("/chart/{ticker}")
def chart(ticker: str, request: Request):
    A.slug_for(ticker)  # 404 for a ticker outside the universe
    return _pub(request, ("chart", ticker), lambda: {"ticker": ticker, "bars": A.bars(ticker)})


@router.get("/live/{ticker}")
def live(ticker: str):
    A.slug_for(ticker)  # 404 for a ticker outside the universe: no arbitrary upstream lookups
    q = live_quote(ticker)
    if q is None:
        return JSONResponse({"available": False}, status_code=503, headers={"Cache-Control": "no-store"})
    return JSONResponse({"available": True, **q}, headers={"Cache-Control": "public, max-age=60"})
