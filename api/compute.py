"""Cached wrappers around the existing ML/data pipeline in src/. This is a
near 1:1 port of the caching layer that lived in app.py — same functions,
same TTLs, just keyed by plain args instead of st.cache_data."""

import logging
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import src.utils.numpy_compat  # noqa: F401  (must run before any model unpickling)

import pandas as pd

from src.data.nifty50 import NIFTY_50
from src.data.nse_stocks import ALL_NSE_STOCKS
from src.data.prices import load_prices
from src.domain.fundamentals import load_fundamentals
from src.data.news import get_news_signal
from src.data.providers.yahoo import YahooProvider
from src.backtest.engine import run_backtest
from src.backtest.metrics import calculate_metrics
from src.domain.setup_engine import build_intraday_setup, build_swing_setup, _daily_atr
from src.domain.support_resistance import get_support_resistance
from src.domain.news_price_model import predict_news_price_impact

from api.cache import ttl_cache

# Full NSE universe first, then overlay NIFTY_50's curated display names
# (e.g. "HDFC Bank" instead of NSE's official "HDFC Bank Limited") so the
# well-known large-caps keep their nicer names while every other listed
# stock is still valid/searchable.
TICKER_TO_COMPANY = {v: k for k, v in ALL_NSE_STOCKS.items()}
TICKER_TO_COMPANY.update({v: k for k, v in NIFTY_50.items()})


def company_for(ticker: str) -> str:
    return TICKER_TO_COMPANY.get(ticker, ticker)


@ttl_cache(300)
def prices(ticker: str, timeframe: str) -> pd.DataFrame:
    return load_prices(ticker, timeframe)


@ttl_cache(300, should_cache=lambda v: v.get("current_price", 0) > 0)
def fundamentals(ticker: str) -> dict:
    return load_fundamentals(ticker)


@ttl_cache(300)
def news(ticker: str) -> dict:
    return get_news_signal(company_for(ticker), ticker=ticker, max_items=10)


@ttl_cache(300)
def intraday(ticker: str) -> pd.DataFrame:
    try:
        return YahooProvider().fetch_intraday_ohlcv(ticker, interval="15m", lookback_days=5)
    except Exception:
        return pd.DataFrame()


@ttl_cache(300)
def support_resistance(ticker: str, timeframe: str) -> dict:
    return get_support_resistance(prices(ticker, timeframe))


@ttl_cache(300)
def signal_pipeline(ticker: str, timeframe: str) -> dict:
    """Per-horizon LightGBM snapshot (src/horizon/live.py). `timeframe` is
    kept for API compatibility; the models need ~2 years of history, so 5y
    of daily bars is always loaded. No model is refitted per request."""
    from src.horizon.live import ticker_snapshot

    return ticker_snapshot(ticker, prices(ticker, "5y"), prices("^NSEI", "5y"), reference=_universe_reference())


@ttl_cache(3600)
def _universe_reference():
    """Latest stored universe features (features_daily), so one ticker's
    rank features are ranked against the whole universe. None if the nightly
    job has not run here."""
    try:
        from api import horizon_service
        from src.etl import serving_store

        path = horizon_service.serving_db()
        if not path.exists():
            return None
        con = serving_store.connect(path)
        try:
            start = str((pd.Timestamp.today() - pd.Timedelta(days=30)).date())
            return serving_store.read_features(con, start=start)
        finally:
            con.close()
    except Exception:
        logging.getLogger("sensei").warning("feature store unavailable for universe ranks", exc_info=True)
        return None


@ttl_cache(300)
def decision(ticker: str, timeframe: str) -> dict:
    """The 1-month call from the calibrated per-horizon model. News is shown
    in the narrative as context only; it does not change the signal."""
    from src.horizon.live import PRIMARY_HORIZON, narrative
    from src.ml.shap_explain import rank_features_by_impact

    snap = signal_pipeline(ticker, timeframe)
    p = next(r for r in snap["horizons"] if r["horizon"] == PRIMARY_HORIZON)
    try:
        sentiment = news(ticker)["sentiment_score"]
    except Exception:
        sentiment = None
    calls = " | ".join(f"{r['label']}: {r['signal']} ({r['probability']:.0%})" for r in snap["horizons"])
    result = {
        "action": p["signal"],
        "confidence": p["probability"],  # calibrated P(1-month return > +0.5%)
        "score": p["probability"],
        "horizon": PRIMARY_HORIZON,
        "explanation": calls,
        "shap_ranked": rank_features_by_impact(snap["shap_values"]),
        "narrative": narrative(company_for(ticker), snap, sentiment),
    }
    _log_signal(ticker, timeframe, result)
    return result


def _log_signal(ticker: str, timeframe: str, result: dict) -> None:
    """Best effort: record the served decision in data/signals.duckdb (one row
    per bar/ticker/model version). Never fails the request."""
    if os.environ.get("SENSEI_SIGNAL_LOG", "1") != "1":
        return
    try:
        from src.etl import signal_log

        df = prices(ticker, timeframe)
        if df is None or df.empty:
            return
        con = signal_log.connect()
        try:
            signal_log.record_signal(
                con, ticker=ticker, as_of_date=df["date"].iloc[-1], signal=result.get("action", "HOLD"),
                confidence=result.get("confidence"), score=result.get("score"),
                price=float(df["close"].iloc[-1]), version=signal_log.model_version())
        finally:
            con.close()
    except Exception:
        logging.getLogger("sensei.signal_log").warning("signal log write failed", exc_info=True)


@ttl_cache(1800, should_cache=lambda v: v.get("current_price", 0) > 0)
def prediction_at_horizon(ticker: str, horizon: str = "7d") -> dict:
    """News+ATR heuristic price prediction at a given horizon (1d/3d/5d/7d/30d).
    Cheap (no torch/sklearn inference), used for the gainers/losers, by-cap,
    and AI Prediction tab sections — feasible to run across a few dozen
    curated tickers per request. Cached 30 minutes per (ticker, horizon)."""
    price_df = prices(ticker, "1y")
    if price_df.empty:
        return {"ticker": ticker, "company": company_for(ticker), "current_price": 0}
    try:
        atr_val = _daily_atr(price_df)
    except Exception:
        atr_val = float(price_df["close"].std()) * 0.1
    fund = fundamentals(ticker)
    current_price = fund.get("current_price") or float(price_df["close"].iloc[-1])
    forecast = predict_news_price_impact(
        current_price=current_price,
        news_result=news(ticker),
        atr=atr_val,
        horizon=horizon,
    )
    quote = stock_quote(ticker)
    return {
        "ticker": ticker,
        "company": company_for(ticker),
        "current_price": current_price,
        "today_change_pct": quote["pct"] if quote else 0.0,
        "predicted_price": forecast["predicted_price"],
        "expected_move_pct": forecast["expected_move_pct"],
        "confidence": forecast["confidence"],
        "direction": forecast["direction"],
        "horizon_label": forecast["horizon_label"],
    }


def prediction_7d(ticker: str) -> dict:
    """Back-compat alias — gainers/losers/by-cap sections default to 7d."""
    return prediction_at_horizon(ticker, "7d")


# Horizons the news+ATR heuristic can honestly price a target for. Beyond
# this, sentiment/technical signals have no real predictive grounding, so
# outlook() switches to a qualitative narrative instead of fabricating a
# price number that scales indefinitely with time.
_QUANTITATIVE_HORIZONS = {"1d", "7d", "30d"}

_OUTLOOK_HORIZON_LABELS = {
    "1d": "Tomorrow", "7d": "1 Week", "30d": "1 Month", "90d": "3 Months",
    "180d": "6 Months", "365d": "1 Year", "730d": "2 Years",
}


@ttl_cache(600)
def outlook(ticker: str, horizon: str) -> dict:
    """Powers the Predict-a-Stock tab. For horizons the news+ATR model can
    support (<=1 month), returns a real price target. Beyond that, returns
    a qualitative directional narrative (decision + SHAP drivers + regime +
    news) with no price number — the underlying models (LSTM/TCN: 5-day,
    news heuristic: up to ~1 month) have no basis for a multi-month price,
    and showing one would misrepresent what the AI actually knows."""
    horizon_label = _OUTLOOK_HORIZON_LABELS.get(horizon, horizon)
    signals = signal_pipeline(ticker, "1y")
    dec = decision(ticker, "1y")
    fund = fundamentals(ticker)
    news_result = news(ticker)

    base = {
        "ticker": ticker,
        "company": company_for(ticker),
        "horizon": horizon,
        "horizon_label": horizon_label,
        "current_price": fund.get("current_price", 0),
        "decision": {
            "action": dec["action"],
            "confidence": dec["confidence"],
            "narrative": dec.get("narrative"),
        },
        "shap_ranked": dec.get("shap_ranked", []),
        "regime": signals.get("regime"),
        "fundamentals": fund,
        "news_summary": {
            "sentiment_score": news_result.get("sentiment_score"),
            "bull_count": news_result.get("bull_count"),
            "bear_count": news_result.get("bear_count"),
            "top_bullish": news_result.get("top_bullish"),
            "top_bearish": news_result.get("top_bearish"),
        },
    }

    if horizon in _QUANTITATIVE_HORIZONS:
        forecast = prediction_at_horizon(ticker, horizon)
        return {
            **base,
            "mode": "quantitative",
            "predicted_price": forecast["predicted_price"],
            "expected_move_pct": forecast["expected_move_pct"],
            "direction": forecast["direction"],
            "price_confidence": forecast["confidence"],
        }

    return {
        **base,
        "mode": "qualitative",
        "disclaimer": (
            f"Sensei AI's models forecast up to ~1 month out — there is no "
            f"price target for {horizon_label}. What follows is the current "
            f"technical and fundamental picture with relevant news themes, "
            f"as directional context only, not a price forecast."
        ),
    }


@ttl_cache(300)
def news_price_forecast(ticker: str, timeframe: str) -> dict:
    price_df = prices(ticker, timeframe)
    try:
        atr_val = _daily_atr(price_df)
    except Exception:
        atr_val = float(price_df["close"].std()) * 0.1
    fund = fundamentals(ticker)
    return predict_news_price_impact(
        current_price=fund.get("current_price", float(price_df["close"].iloc[-1])),
        news_result=news(ticker),
        atr=atr_val,
        horizon="3d",
    )


@ttl_cache(300)
def trade_setup(ticker: str, timeframe: str, mode: str) -> dict:
    price_df = prices(ticker, timeframe)
    if mode == "intraday":
        intraday_df = intraday(ticker)
        if intraday_df.empty:
            return {
                "error": "Intraday data unavailable", "mode": "Intraday",
                "bias": "NEUTRAL", "entry_zone": (0, 0), "stop_loss": 0,
                "target_1": 0, "target_2": 0, "risk_reward": 0,
                "pattern": "—", "key_levels": {}, "validity": "—",
                "plan": "Intraday data could not be loaded.",
            }
        return build_intraday_setup(intraday_df, price_df, ticker)
    return build_swing_setup(price_df, ticker)


@ttl_cache(300)
def backtest(ticker: str, timeframe: str) -> dict:
    price_df = prices(ticker, timeframe)
    signals_series = pd.Series(
        ["BUY" if x > 0 else "SELL" for x in price_df["close"].pct_change().fillna(0)]
    )
    backtest_df = run_backtest(price_df, signals_series)
    metrics = calculate_metrics(backtest_df["equity"])
    return {
        "equity_curve": backtest_df["equity"].tolist(),
        "metrics": metrics,
    }


@ttl_cache(120)
def index_quote(symbol: str) -> dict | None:
    try:
        df = YahooProvider().fetch_daily_ohlcv(symbol)
        if df.empty or len(df) < 2:
            return None
        last = float(df["close"].iloc[-1])
        prev = float(df["close"].iloc[-2])
        change = last - prev
        pct = (change / prev * 100) if prev else 0.0
        return {"value": last, "change": change, "pct": pct}
    except Exception:
        return None


stock_quote = index_quote  # same shape — last close vs prior close
