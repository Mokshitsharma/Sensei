"""JSON request logs with a request id, and Prometheus-format /api/metrics.

Logs never include headers, tokens, query values or user ids: only method,
route template, status, duration and the request id.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

log = logging.getLogger("sensei.access")

_LOCK = threading.Lock()
REQUESTS: dict[tuple[str, str, int], int] = defaultdict(int)
DURATION_SUM: dict[str, float] = defaultdict(float)
DURATION_COUNT: dict[str, int] = defaultdict(int)
BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
DURATION_BUCKETS: dict[str, list[int]] = defaultdict(lambda: [0] * len(BUCKETS))


def _route(request: Request) -> str:
    r = request.scope.get("route")
    return getattr(r, "path", None) or "unmatched"


class RequestLogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id", "")
        if not (0 < len(rid) <= 64 and rid.replace("-", "").isalnum()):
            rid = uuid.uuid4().hex
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            dt = time.perf_counter() - t0
            route = _route(request)
            with _LOCK:
                REQUESTS[(request.method, route, status)] += 1
                DURATION_SUM[route] += dt
                DURATION_COUNT[route] += 1
                b = DURATION_BUCKETS[route]
                for i, le in enumerate(BUCKETS):
                    if dt <= le:
                        b[i] += 1
            log.info(json.dumps({"request_id": rid, "method": request.method, "route": route,
                                 "status": status, "duration_ms": round(dt * 1000, 1)}))


def metrics_text() -> str:
    from api import cache, jobs
    from src.security.outbound import BREAKERS

    lines = ["# TYPE sensei_http_requests_total counter"]
    with _LOCK:
        for (m, r, s), n in sorted(REQUESTS.items()):
            lines.append(f'sensei_http_requests_total{{method="{m}",route="{r}",status="{s}"}} {n}')
        lines.append("# TYPE sensei_http_request_duration_seconds histogram")
        for r in sorted(DURATION_COUNT):
            for le, c in zip(BUCKETS, DURATION_BUCKETS[r]):
                lines.append(f'sensei_http_request_duration_seconds_bucket{{route="{r}",le="{le}"}} {c}')
            lines.append(f'sensei_http_request_duration_seconds_bucket{{route="{r}",le="+Inf"}} {DURATION_COUNT[r]}')
            lines.append(f'sensei_http_request_duration_seconds_sum{{route="{r}"}} {DURATION_SUM[r]:.6f}')
            lines.append(f'sensei_http_request_duration_seconds_count{{route="{r}"}} {DURATION_COUNT[r]}')
    lines.append("# TYPE sensei_cache_lookups_total counter")
    for name, s in sorted(cache.STATS.items()):
        for kind, n in sorted(s.items()):
            lines.append(f'sensei_cache_lookups_total{{cache="{name}",result="{kind}"}} {n}')
    ratio = cache.hit_ratio()
    lines.append("# TYPE sensei_cache_hit_ratio gauge")
    lines.append(f"sensei_cache_hit_ratio {ratio if ratio is not None else 'NaN'}")
    lines.append("# TYPE sensei_job_queue_depth gauge")
    try:
        for status, n in jobs.queue_depth().items():
            lines.append(f'sensei_job_queue_depth{{status="{status}"}} {n}')
    except Exception:
        pass
    lines.append("# TYPE sensei_circuit_open gauge")
    for name, b in BREAKERS.items():
        lines.append(f'sensei_circuit_open{{dependency="{name}"}} {int(b.state == "open")}')
    return "\n".join(lines) + "\n"
