"""Per-stock routes. Precomputed data only (api/appdata.py): quote, price
history and support/resistance. Everything that used to run the ML pipeline
or fetch news or fundamentals per request now answers 503 "not ready";
predictions are served only through POST /api/unlock."""

from src.security.validation import TIMEFRAMES, is_valid_ticker
from fastapi import APIRouter, HTTPException, Request

from api import appdata as A
from api import compute
from api.http_cache import cached, seconds_until_next_refresh
from api.serializers import to_jsonable

_SPAN = {"1d": 2, "5d": 5, "1mo": 21, "3mo": 63, "6mo": 126, "1y": 252, "2y": 504, "5y": 1260, "max": 10**6}


def _pub(request: Request, key: tuple, build):
    return cached(request, ("stock", A.version(), *key), build, max_age=seconds_until_next_refresh())

router = APIRouter(prefix="/stocks/{ticker}")


def _validate(ticker: str, timeframe: str = "1y") -> None:
    if not is_valid_ticker(ticker, compute.TICKER_TO_COMPANY):
        raise HTTPException(status_code=404, detail="Unknown ticker")
    if timeframe not in TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"timeframe must be one of {sorted(TIMEFRAMES)}")


@router.get("/quote")
def get_quote(ticker: str, request: Request):
    A.slug_for(ticker)
    return _pub(request, ("quote", ticker), lambda: A.quote(ticker))


@router.get("/price")
def get_price(ticker: str, request: Request, timeframe: str = "1y"):
    if timeframe not in _SPAN:
        raise HTTPException(status_code=400, detail=f"timeframe must be one of {sorted(_SPAN)}")
    A.slug_for(ticker)

    def build():
        bars = A.bars(ticker)[-_SPAN[timeframe]:]
        return {"ticker": ticker, "company": A.stock(ticker)["name"], "timeframe": timeframe,
                "records": [{"date": d, "open": o, "high": h, "low": lo, "close": c, "volume": None}
                            for d, o, h, lo, c in bars]}
    return _pub(request, ("price", ticker, timeframe), build)


@router.get("/fundamentals")
def get_fundamentals(ticker: str):
    raise A.not_ready("fundamentals")


@router.get("/news")
def get_news(ticker: str):
    raise A.not_ready("news")


@router.get("/support-resistance")
def get_support_resistance_route(ticker: str, request: Request, timeframe: str = "1y"):
    A.slug_for(ticker)
    return _pub(request, ("sr", ticker), lambda: A.stock(ticker)["levels"])


@router.get("/setup")
def get_setup(ticker: str, mode: str = "swing", timeframe: str = "1y"):
    raise A.not_ready("setups (use POST /api/unlock)")


@router.get("/backtest")
def get_backtest(ticker: str, timeframe: str = "1y"):
    raise A.not_ready("per-stock backtest")


@router.get("/outlook")
def get_outlook(ticker: str, horizon: str = "30d"):
    raise A.not_ready("outlook (use POST /api/unlock)")


def build_analysis(ticker: str, timeframe: str = "1y") -> dict:
    """Signals, AI decision, news forecast, support/resistance and both trade
    setups. Used by the synchronous route and by the background job."""
    signals = compute.signal_pipeline(ticker, timeframe)
    dec = compute.decision(ticker, timeframe)
    forecast = compute.news_price_forecast(ticker, timeframe)
    sr = compute.support_resistance(ticker, timeframe)
    intraday_setup = compute.trade_setup(ticker, timeframe, "intraday")
    swing_setup = compute.trade_setup(ticker, timeframe, "swing")

    return to_jsonable({
        "ticker": ticker,
        "company": compute.company_for(ticker),
        "signals": signals,
        "decision": dec,
        "news_price_forecast": forecast,
        "support_resistance": sr,
        "setup": {
            "intraday": intraday_setup,
            "swing": swing_setup,
        },
        "disclaimer": "Educational use only. Not investment advice.",
    })


@router.get("/analysis")
def get_analysis(ticker: str, timeframe: str = "1y"):
    """Combined endpoint mirroring what the Streamlit detail view renders.
    Heaviest endpoint — hits the ML pipeline (cached per ticker). For a cold
    ticker prefer POST /api/jobs/analysis and poll the job."""
    # Was the full live ML pipeline per request; predictions are now
    # precomputed nightly and locked (POST /api/unlock).
    raise A.not_ready("analysis (use POST /api/unlock)")
