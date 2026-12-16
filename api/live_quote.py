"""Delayed "live" price for one stock, for display only (the predictions stay end-of-day).

Source: Yahoo Finance's public chart endpoint (unofficial; NSE quotes there are typically about
15 minutes late). Each ticker is fetched at most once every CACHE_S seconds, whatever the traffic,
and the whole server makes at most MAX_UPSTREAM_PER_MIN upstream calls a minute, so a busy page
cannot get the host blocked. Any failure returns None and the page simply hides the line.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone

import requests

CACHE_S = 120
MAX_UPSTREAM_PER_MIN = 30
TIMEOUT_S = 6
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}"
IST = timezone(timedelta(hours=5, minutes=30))

_cache: dict[str, tuple[float, dict | None]] = {}
_calls: list[float] = []
_lock = threading.Lock()


def _budget_ok(now: float) -> bool:
    while _calls and now - _calls[0] > 60:
        _calls.pop(0)
    if len(_calls) >= MAX_UPSTREAM_PER_MIN:
        return False
    _calls.append(now)
    return True


def _fetch(ticker: str) -> dict | None:
    r = requests.get(
        URL.format(t=ticker),
        params={"range": "1d", "interval": "5m"},
        headers={"User-Agent": "Mozilla/5.0 (sensei research app)"},
        timeout=TIMEOUT_S,
    )
    r.raise_for_status()
    meta = (r.json().get("chart", {}).get("result") or [{}])[0].get("meta") or {}
    price, prev, ts = meta.get("regularMarketPrice"), meta.get("chartPreviousClose") or meta.get("previousClose"), meta.get("regularMarketTime")
    if not isinstance(price, (int, float)) or not isinstance(ts, (int, float)):
        return None
    change = price - prev if isinstance(prev, (int, float)) and prev else None
    return {
        "ticker": ticker,
        "price": round(float(price), 2),
        "change": round(change, 2) if change is not None else None,
        "change_pct": round(change / prev, 5) if change is not None else None,  # fraction, like the rest of /api/app
        "as_of": datetime.fromtimestamp(ts, IST).isoformat(timespec="minutes"),
        "delayed": True,
        "source": "Yahoo Finance (unofficial, about 15 min delayed)",
    }


def live_quote(ticker: str) -> dict | None:
    """Cached quote for a ticker already checked to be in the universe; None when unavailable."""
    now = time.time()
    with _lock:
        hit = _cache.get(ticker)
        if hit and now - hit[0] < CACHE_S:
            return hit[1]
        if not _budget_ok(now):
            return hit[1] if hit else None
    try:
        q = _fetch(ticker)
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError):
        # network, HTTP or malformed JSON: hide the line, keep serving the page
        q = None
    with _lock:
        _cache[ticker] = (time.time(), q)
    return q
