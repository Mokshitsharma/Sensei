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


def cached(request: Request, key: tuple, build: Callable[[], object]) -> Response:
    if not enabled():
        return JSONResponse(_safe(build()))
    body, etag = CACHE.get_or_build(key, build)
    headers = {"ETag": etag, "Cache-Control": f"public, max-age={seconds_until_next_close()}"}
    inm = request.headers.get("if-none-match")
    if inm and etag in [t.strip() for t in inm.split(",")]:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)
