"""In-process response cache + HTTP caching headers for read-only endpoints.

- Key = (endpoint, params..., version). `version` is the data version the
  response depends on (signals: generated_at + model bundle; backtest: run
  id), so a new nightly file or a new model gets new keys and old entries
  simply age out of the LRU. No explicit invalidation is needed.
- Each cached entry stores the serialised JSON and its ETag (hash of the
  body). A request with a matching If-None-Match gets 304 with no body.
- Cache-Control max-age runs until the next 16:00 IST on a weekday, when the
  nightly job produces new signals.
- SENSEI_HTTP_CACHE=0 disables all of it (used for before/after benchmarks).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import threading
from collections import OrderedDict
from typing import Callable

from fastapi import Request
from fastapi.responses import JSONResponse, Response

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
MAXSIZE = 512


def seconds_until(hour: int, minute: int, weekday: int | None = None, now: dt.datetime | None = None) -> int:
    """Seconds until the next weekday hour:minute IST (or the next given weekday)."""
    now = now or dt.datetime.now(IST)
    t = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    while t.weekday() >= 5 or (weekday is not None and t.weekday() != weekday):
        t += dt.timedelta(days=1)
    return max(60, int((t - now).total_seconds()))


# The daily job publishes new data at 16:30 IST on weekdays (scripts/daily_forward.cmd);
# long-term ranges change on Fridays only.
def seconds_until_next_refresh(now: dt.datetime | None = None) -> int:
    return seconds_until(16, 30, now=now)


def seconds_until_weekly_refresh(now: dt.datetime | None = None) -> int:
    return seconds_until(16, 30, weekday=4, now=now)


SWR = 3600  # stale-while-revalidate: serve the old copy for up to 1 h while refreshing


def seconds_until_next_close(now: dt.datetime | None = None) -> int:
    now = now or dt.datetime.now(IST)
    t = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    while t.weekday() >= 5:
        t += dt.timedelta(days=1)
    return max(60, int((t - now).total_seconds()))


class ResponseCache:
    def __init__(self, maxsize: int = MAXSIZE):
        self.maxsize = maxsize
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get_or_build(self, key: tuple, build: Callable[[], object]) -> tuple[bytes, str]:
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
        body = json.dumps(_safe(build()), separators=(",", ":"), default=str, allow_nan=False).encode()
        etag = '"' + hashlib.sha256(body).hexdigest()[:20] + '"'
        with self._lock:
            self.misses += 1
            self._d[key] = (body, etag)
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)
        return body, etag

    def clear(self):
        with self._lock:
            self._d.clear()
            self.hits = self.misses = 0


CACHE = ResponseCache()


def _safe(obj):
    from api.horizon_service import json_safe
    return json_safe(obj)


def enabled() -> bool:
    return os.environ.get("SENSEI_HTTP_CACHE", "1") == "1"


def cached(request: Request, key: tuple, build: Callable[[], object], max_age: int | None = None) -> Response:
    """Public, cacheable JSON: LRU + ETag/If-None-Match + Cache-Control.
    max_age defaults to the time left until the next daily data refresh."""
    if not enabled():
        return JSONResponse(_safe(build()))
    body, etag = CACHE.get_or_build(key, build)
    age = seconds_until_next_close() if max_age is None else max_age
    headers = {"ETag": etag, "Cache-Control": f"public, max-age={age}, stale-while-revalidate={SWR}"}
    inm = request.headers.get("if-none-match")
    if inm and etag in [t.strip() for t in inm.split(",")]:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


def private(obj) -> Response:
    """User-specific or locked data: never stored by a browser, CDN or proxy."""
    return JSONResponse(_safe(obj), headers={"Cache-Control": "private, no-store", "Vary": "Authorization"})
