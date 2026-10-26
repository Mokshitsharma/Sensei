"""Guarded outbound HTTP: host allowlist, timeout, response-size cap,
per-provider token-bucket rate limit and circuit breaker.

URLs are always built by the server from fixed templates; user input only
ever reaches them as a URL-encoded query value, never as host or path.
"""

from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

import requests

DEFAULT_TIMEOUT = (3.05, 10)  # connect, read seconds
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
ALLOWED_HOSTS = {"news.google.com"}


class OutboundError(RuntimeError):
    pass


class CircuitOpenError(OutboundError):
    pass


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int, clock=time.monotonic):
        self.rate, self.burst, self.clock = rate_per_s, burst, clock
        self.tokens, self.updated = float(burst), clock()
        self.lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self.lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate)
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True
            return False


class CircuitBreaker:
    """closed -> open after `threshold` consecutive failures; after
    `reset_after` seconds one trial call is allowed (half-open)."""

    def __init__(self, threshold: int = 5, reset_after: float = 60.0, clock=time.monotonic):
        self.threshold, self.reset_after, self.clock = threshold, reset_after, clock
        self.failures, self.opened_at = 0, None
        self.lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.reset_after else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record(self, ok: bool) -> None:
        with self.lock:
            if ok:
                self.failures, self.opened_at = 0, None
            else:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.opened_at = self.clock()

    def call(self, fn, *args, **kwargs):
        if not self.allow():
            raise CircuitOpenError("circuit open")
        try:
            out = fn(*args, **kwargs)
        except Exception:
            self.record(False)
            raise
        self.record(True)
        return out


# One breaker + bucket per external dependency.
BREAKERS = {name: CircuitBreaker() for name in ("google_news", "yahoo", "nse", "clerk_jwks")}
BUCKETS = {
    "google_news": TokenBucket(rate_per_s=1.0, burst=5),
    "yahoo": TokenBucket(rate_per_s=2.0, burst=10),
    "nse": TokenBucket(rate_per_s=1.0, burst=3),
    "clerk_jwks": TokenBucket(rate_per_s=0.2, burst=2),
}


def guard(provider: str, fn, *args, **kwargs):
    """Run fn under the provider's rate limit and circuit breaker."""
    if not BUCKETS[provider].try_acquire():
        raise OutboundError(f"outbound rate limit for {provider}")
    return BREAKERS[provider].call(fn, *args, **kwargs)


def fetch_bytes(url: str, *, timeout=DEFAULT_TIMEOUT, max_bytes: int = DEFAULT_MAX_BYTES,
                allowed_hosts=ALLOWED_HOSTS, session=None) -> bytes:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
        raise OutboundError(f"host not allowed: {parsed.hostname}")
    s = session or requests
    with s.get(url, timeout=timeout, stream=True, allow_redirects=False,
               headers={"User-Agent": "SenseiAI/1.0 (+education)"}) as r:
        r.raise_for_status()
        if int(r.headers.get("Content-Length") or 0) > max_bytes:
            raise OutboundError("response too large")
        buf = bytearray()
        for chunk in r.iter_content(64 * 1024):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise OutboundError("response too large")
    return bytes(buf)
