"""In-process TTL cache with stale-while-revalidate and single-flight.

Same role as st.cache_data played in app.py, so repeated requests for the
same ticker don't re-run the ML pipeline or reload models on every call.

Per key:
- fresh (age < ttl): served from memory ("hit").
- stale (ttl <= age < ttl + stale_ttl): served from memory immediately
  ("stale") and ONE background refresh is started; concurrent callers
  never start a second one.
- missing or older than ttl + stale_ttl ("miss"): exactly one caller
  computes; concurrent callers for the same key wait for that result
  ("coalesced") instead of starting their own computation. This is what
  stops the 240-second pre-warm loop and user requests from stampeding the
  ML pipeline.

Keys are the function arguments only. Nothing user-private is cached here
(per-user paper-trading data is always read from the database).
"""

from __future__ import annotations

import functools
import threading
import time
from collections import defaultdict

# cache name -> {"hit", "stale", "miss", "coalesced", "refresh_error"}
STATS: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
_STATS_LOCK = threading.Lock()
_CACHES: dict[str, dict] = {}


def _count(name: str, kind: str) -> None:
    with _STATS_LOCK:
        STATS[name][kind] += 1


def _lookups(s) -> int:
    return s.get("hit", 0) + s.get("stale", 0) + s.get("coalesced", 0) + s.get("miss", 0)


def hit_ratio(name: str | None = None) -> float | None:
    """(hit + stale + coalesced) / all lookups, for one cache or all caches."""
    names = [name] if name else list(STATS)
    served = total = 0
    for n in names:
        s = STATS.get(n, {})
        served += s.get("hit", 0) + s.get("stale", 0) + s.get("coalesced", 0)
        total += _lookups(s)
    return None if total == 0 else served / total


def clear_all() -> None:
    for store in _CACHES.values():
        store.clear()
    STATS.clear()


class _Flight:
    __slots__ = ("event", "value", "error")

    def __init__(self):
        self.event = threading.Event()
        self.value = None
        self.error: BaseException | None = None


def ttl_cache(ttl_seconds: float, should_cache=lambda value: True, stale_ttl: float | None = None,
              clock=time.monotonic):
    """should_cache lets a call opt out of being cached — e.g. a transient
    upstream failure that returned empty/zeroed data shouldn't get stuck
    for the full TTL; better to let the next request retry.

    stale_ttl defaults to ttl_seconds: an entry may be served stale for at
    most one extra TTL while it is refreshed in the background."""
    stale_window = ttl_seconds if stale_ttl is None else stale_ttl

    def decorator(func):
        name = f"{func.__module__}.{func.__qualname__}"
        store: dict = {}
        flights: dict = {}
        lock = threading.Lock()
        _CACHES[name] = store

        def _compute(key, args, kwargs, flight: _Flight):
            try:
                value = func(*args, **kwargs)
                if should_cache(value):
                    with lock:
                        store[key] = (value, clock())
                flight.value = value
            except Exception as e:  # handed to every waiter
                flight.error = e
            finally:
                with lock:
                    flights.pop(key, None)
                flight.event.set()

        def _refresh_in_background(key, args, kwargs, flight):
            def run():
                _compute(key, args, kwargs, flight)
                if flight.error is not None:
                    _count(name, "refresh_error")  # stale value stays served

            threading.Thread(target=run, daemon=True, name=f"swr:{func.__name__}").start()

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            owner = False
            with lock:
                cached = store.get(key)
                age = None if cached is None else clock() - cached[1]
                if age is not None and age < ttl_seconds:
                    kind = "hit"
                elif age is not None and age < ttl_seconds + stale_window:
                    kind = "stale"
                    if key not in flights:
                        flight = flights[key] = _Flight()
                        _refresh_in_background(key, args, kwargs, flight)
                else:
                    flight = flights.get(key)
                    if flight is None:
                        flight = flights[key] = _Flight()
                        owner, kind = True, "miss"
                    else:
                        kind = "coalesced"
            _count(name, kind)
            if kind in ("hit", "stale"):
                return cached[0]
            if owner:
                _compute(key, args, kwargs, flight)
            else:
                flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value

        def cache_clear():
            with lock:
                store.clear()

        wrapper.cache_clear = cache_clear
        wrapper.cache_name = name
        return wrapper

    return decorator
