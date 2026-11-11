"""Market overview routes. Request paths read precomputed data only
(api/appdata.py, deploy/data/v3): no Yahoo call or model run per request.
The ticker sets below are still used by the background accuracy agent."""

from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, Request

from api import appdata as A
from api.http_cache import cached, seconds_until_next_refresh

from src.data.nifty50 import NIFTY_50
from src.data.nse_stocks import ALL_NSE_STOCKS
from src.data.market_cap import MID_CAP, SMALL_CAP
from api import compute
from api.serializers import to_jsonable

router = APIRouter()

CAP_SEGMENTS = {
    "large": dict(list(NIFTY_50.items())[:16]),
    "mid": MID_CAP,
    "small": SMALL_CAP,
}

_MOVERS_UNIVERSE: dict[str, str] = {}
for _segment in CAP_SEGMENTS.values():
    _MOVERS_UNIVERSE.update(_segment)


def _predict_many(universe: dict[str, str]) -> list[dict]:
    """Run compute.prediction_7d across a curated ticker set in parallel —
    each call is I/O-bound (news fetch), so a small thread pool keeps a
    cold (uncached) request from taking dozens of seconds sequentially."""
    tickers = list(universe.values())
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(compute.prediction_7d, tickers))
    return [to_jsonable(r) for r in results if r.get("current_price", 0) > 0]


INDICES = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
}

# Curated large-cap set for the home page cards + background pre-warming —
# deliberately NOT the full ~2,400-stock universe (see NEXT_STEPS.md on
# why pre-warming everything isn't feasible on a single free instance).
POPULAR = list(NIFTY_50.items())[:8]

# Full searchable universe: every NSE-listed stock, deduped by ticker (not
# name) so a stock never appears twice under two different display names —
# NIFTY_50's curated names take precedence where they overlap.
_TICKER_TO_NAME = {ticker: name for name, ticker in ALL_NSE_STOCKS.items()}
_TICKER_TO_NAME.update({ticker: name for name, ticker in NIFTY_50.items()})
ALL_STOCKS = [{"name": name, "ticker": ticker} for ticker, name in _TICKER_TO_NAME.items()]


def _pub(request: Request, key: tuple, build):
    return cached(request, ("meta", A.version(), *key), build, max_age=seconds_until_next_refresh())


def _indices() -> dict:
    out = {}
    for name, q in A.market()["indices"].items():
        v, c = q.get("value"), q.get("change_pct")
        out[name] = None if v is None else {
            "value": v, "change": None if c is None else round(v - v / (1 + c), 2),
            "pct": None if c is None else round(c * 100, 2)}
    return out


@router.get("/indices")
def get_indices(request: Request):
    # NIFTY 50 and India VIX from the nightly snapshot (the warehouse has no SENSEX or BANK NIFTY).
    return _pub(request, ("indices",), _indices)


@router.get("/stocks")
def list_stocks(request: Request):
    # The stocks with precomputed data: the app's universe.
    return _pub(request, ("stocks",), lambda: [{"name": r["name"], "ticker": r["ticker"]} for r in A.market()["stocks"]])


@router.get("/stocks/popular")
def popular_stocks(request: Request):
    def build():
        rows = A.rows_by_ticker()
        return [{"name": name, "ticker": t, "quote": A.quote(t)} for name, t in POPULAR if t in rows]
    return _pub(request, ("popular",), build)


@router.get("/stocks/movers")
def stock_movers():
    """Top 5 predicted gainers and losers over the next 7 days, from the
    curated large/mid/small-cap universe (see market_cap.py)."""
    # Was computed live per request. Predictions are now precomputed and
    # locked (POST /api/unlock); day gainers/losers come from /api/app/market.
    raise A.not_ready("movers")


@router.get("/stocks/by-cap")
def stocks_by_cap(segment: str):
    if segment not in CAP_SEGMENTS:
        raise HTTPException(status_code=400, detail="segment must be large, mid, or small")
    raise A.not_ready("cap segments")
