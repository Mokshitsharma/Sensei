"""Stale-while-revalidate + single-flight cache, circuit breaker, token
bucket, guarded fetches, model-hash checks, job retries / dead letter."""

import hashlib
import json
import threading
import time

import pytest

from api import cache


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_single_flight_on_cold_miss():
    calls = []
    gate = threading.Event()

    @cache.ttl_cache(60)
    def slow(x):
        calls.append(x)
        gate.wait(2)
        return x * 2

    results = []
    threads = [threading.Thread(target=lambda: results.append(slow(3))) for _ in range(20)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in threads:
        t.join()
    assert calls == [3]  # 20 concurrent callers, one computation
    assert results == [6] * 20
    s = cache.STATS[slow.cache_name]
    assert s["miss"] == 1 and s["coalesced"] == 19


def test_stale_served_while_one_background_refresh_runs():
    clock = Clock()
    n = {"calls": 0}
    gate = threading.Event()

    @cache.ttl_cache(10, clock=clock)
    def f():
        n["calls"] += 1
        if n["calls"] > 1:
            gate.wait(2)
        return n["calls"]

    assert f() == 1
    clock.t += 11  # stale (10 <= age < 20)
    assert [f() for _ in range(10)] == [1] * 10  # stale value served immediately, no blocking
    assert n["calls"] == 2  # exactly one refresh started
    gate.set()
    for _ in range(100):
        if f() == 2:
            break
        time.sleep(0.01)
    assert f() == 2
    clock.t += 25  # beyond the stale window: a real miss
    gate.set()
    assert f() == 3


def test_failed_refresh_keeps_stale_value_and_errors_propagate_on_miss():
    clock = Clock()
    state = {"fail": False}

    @cache.ttl_cache(10, clock=clock)
    def f():
        if state["fail"]:
            raise RuntimeError("upstream down")
        return "ok"

    assert f() == "ok"
    state["fail"] = True
    clock.t += 11
    assert f() == "ok"
    time.sleep(0.1)
    assert f() == "ok"
    clock.t += 30
    with pytest.raises(RuntimeError):
        f()


def test_should_cache_and_keys_are_isolated():
    calls = []

    @cache.ttl_cache(60, should_cache=lambda v: v is not None)
    def f(x):
        calls.append(x)
        return None if x == "bad" else x

    f("a"), f("a"), f("b"), f("bad"), f("bad")
    assert calls == ["a", "b", "bad", "bad"]
    assert f("a") == "a" and f("b") == "b"


def test_hit_ratio_metric():
    cache.STATS.clear()

    @cache.ttl_cache(60)
    def f(x):
        return x

    f(1), f(1), f(1), f(2)
    assert cache.hit_ratio(f.cache_name) == pytest.approx(0.5)


# ---- outbound guards ---------------------------------------------------------

def test_circuit_breaker_states():
    from src.security.outbound import CircuitBreaker, CircuitOpenError
    clock = Clock()
    b = CircuitBreaker(threshold=2, reset_after=30, clock=clock)

    def boom():
        raise TimeoutError

    for _ in range(2):
        with pytest.raises(TimeoutError):
            b.call(boom)
    assert b.state == "open"
    with pytest.raises(CircuitOpenError):
        b.call(lambda: 1)
    clock.t += 31
    assert b.state == "half_open"
    assert b.call(lambda: 1) == 1
    assert b.state == "closed"


def test_token_bucket():
    from src.security.outbound import TokenBucket
    clock = Clock()
    tb = TokenBucket(rate_per_s=1, burst=2, clock=clock)
    assert [tb.try_acquire() for _ in range(3)] == [True, True, False]
    clock.t += 1
    assert tb.try_acquire() and not tb.try_acquire()


def test_guard_enforces_outbound_rate_limit(monkeypatch):
    from src.security import outbound
    monkeypatch.setitem(outbound.BUCKETS, "nse", outbound.TokenBucket(rate_per_s=0.0001, burst=1))
    assert outbound.guard("nse", lambda: 5) == 5
    with pytest.raises(outbound.OutboundError):
        outbound.guard("nse", lambda: 5)


class FakeResp:
    def __init__(self, chunks, headers=None):
        self.chunks, self.headers = chunks, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        yield from self.chunks


class FakeSession:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def get(self, url, **kw):
        self.kwargs = kw
        return self.resp


def test_fetch_bytes_host_allowlist_size_cap_and_timeouts():
    from src.security.outbound import OutboundError, fetch_bytes
    for url in ("http://news.google.com/rss", "https://evil.example/x", "https://news.google.com.evil.io/",
                "file:///etc/passwd", "https://169.254.169.254/latest/meta-data"):
        with pytest.raises(OutboundError):
            fetch_bytes(url, session=FakeSession(FakeResp([b"x"])))
    s = FakeSession(FakeResp([b"a" * 10, b"b" * 10]))
    assert fetch_bytes("https://news.google.com/rss?q=x", session=s) == b"a" * 10 + b"b" * 10
    assert s.kwargs["timeout"] and s.kwargs["allow_redirects"] is False
    with pytest.raises(OutboundError):
        fetch_bytes("https://news.google.com/rss", max_bytes=15, session=FakeSession(FakeResp([b"a" * 10, b"b" * 10])))
    with pytest.raises(OutboundError):
        fetch_bytes("https://news.google.com/rss", max_bytes=15,
                    session=FakeSession(FakeResp([b""], {"Content-Length": "999"})))


def test_ticker_validation():
    from src.security.validation import is_valid_ticker
    allow = {"HDFCBANK.NS", "M&M.NS", "BAJAJ-AUTO.NS", "^NSEI"}
    for t in allow:
        assert is_valid_ticker(t, allow)
    for t in ("hdfcbank.ns", "HDFCBANK.NS ", "../x", "A" * 30, None, 5, "TCS.NS", "HDFCBANK.NS;DROP"):
        assert not is_valid_ticker(t, allow)


# ---- model integrity --------------------------------------------------------

def test_model_hash_verification(tmp_path, monkeypatch):
    from src.security import model_integrity as mi
    f = tmp_path / "m.pkl"
    f.write_bytes(b"model-bytes")
    manifest = tmp_path / "SHA256SUMS.json"
    manifest.write_text(json.dumps({"m.pkl": hashlib.sha256(b"model-bytes").hexdigest()}))
    monkeypatch.setattr(mi, "MANIFEST", manifest)
    monkeypatch.delenv("SENSEI_SKIP_MODEL_HASH", raising=False)
    mi._manifest.cache_clear()
    try:
        mi.verify_model_file(f)  # ok
        f.write_bytes(b"tampered")
        with pytest.raises(mi.ModelIntegrityError):
            mi.verify_model_file(f)
        other = tmp_path / "unknown.pt"
        other.write_bytes(b"x")
        with pytest.raises(mi.ModelIntegrityError):
            mi.verify_model_file(other)
    finally:
        mi._manifest.cache_clear()


def test_repo_model_files_match_manifest():
    from src.security.model_integrity import ROOT, sha256_file
    manifest = json.loads((ROOT / "models" / "SHA256SUMS.json").read_text())
    assert manifest
    for rel, digest in manifest.items():
        assert sha256_file(ROOT / rel) == digest, rel


# ---- jobs: retries with backoff, then dead letter ------------------------------

def test_job_retries_then_dead_letters(tmp_path, monkeypatch):
    from api import db, jobs
    db.reset_for_tests(str(tmp_path / "j.db"))
    db.init_db()
    attempts = []

    def flaky(ticker, timeframe):
        attempts.append(1)
        raise ValueError("boom")

    monkeypatch.setitem(jobs.HANDLERS, "analysis", flaky)
    job = jobs.submit("analysis", {"ticker": "X", "timeframe": "1y"}, now=0)
    now = 0.0
    for _ in range(jobs.MAX_ATTEMPTS):
        j = jobs.run_one("w", now=now)
        assert j is not None
        if j["status"] == "queued":
            assert j["run_after"] > now  # backoff
            assert jobs.run_one("w", now=now) is None  # not runnable yet
            now = j["run_after"] + 0.01
    final = jobs.get(job["id"])
    assert final["status"] == "dead" and "boom" in final["error"]
    assert len(attempts) == jobs.MAX_ATTEMPTS
    assert jobs.queue_depth()["dead"] == 1


def test_stuck_running_job_is_reclaimed(tmp_path, monkeypatch):
    from api import db, jobs
    db.reset_for_tests(str(tmp_path / "k.db"))
    db.init_db()
    monkeypatch.setitem(jobs.HANDLERS, "analysis", lambda ticker, timeframe: {"ok": 1})
    job = jobs.submit("analysis", {"ticker": "X", "timeframe": "1y"}, now=0)
    assert jobs.claim("crashed-worker", now=1)["id"] == job["id"]
    assert jobs.claim("w2", now=2) is None  # lease still held
    j = jobs.run_one("w2", now=1 + jobs.LEASE_S + 1)
    assert j["status"] == "done" and j["attempts"] == 2
