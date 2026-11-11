"""API tests: Clerk-JWT auth, per-user isolation on paper trading, input
validation, rate limits, headers, jobs and metrics. Offline: the JWKS client
and price quotes are replaced with local fakes; tokens are signed with a
throwaway RSA key generated per test session."""

import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from jwt.exceptions import PyJWKClientConnectionError

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeJWKS:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def get_signing_key_from_jwt(self, token):
        self.calls += 1
        if self.fail:
            raise PyJWKClientConnectionError("down")
        jwt.get_unverified_header(token)  # malformed tokens fail like the real client

        class K:
            key = KEY.public_key()
        return K()


def token(sub="user_a", exp_in=300, key=KEY, alg="RS256", **extra):
    payload = {"sub": sub, "exp": int(time.time()) + exp_in, **extra}
    return jwt.encode(payload, key, algorithm=alg)


def auth(sub="user_a", **kw):
    return {"Authorization": f"Bearer {token(sub, **kw)}"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    from api import auth as auth_mod, cache, compute, db
    from api.main import app
    from src.security import outbound

    db.reset_for_tests(str(tmp_path / "t.db"))
    db.init_db()
    fake = FakeJWKS()
    monkeypatch.setattr(auth_mod, "_jwks_client", lambda: fake)
    monkeypatch.setattr(compute, "stock_quote", lambda t: {"value": 100.0, "change": 0.0, "pct": 0.0})
    monkeypatch.setenv("SENSEI_SIGNAL_LOG", "0")
    for b in outbound.BREAKERS.values():
        b.record(True)
    cache.clear_all()
    c = TestClient(app)  # no context manager: lifespan loops (network) do not start
    c.get("/api/live")  # builds the middleware stack
    _reset_rate_limits(app)
    c.fake_jwks = fake
    yield c
    db.reset_for_tests(str(tmp_path / "unused.db"))


def _reset_rate_limits(app):
    from api.rate_limit import RateLimitMiddleware
    node = app.middleware_stack
    while node is not None:
        if isinstance(node, RateLimitMiddleware):
            node._hits.clear()
        node = getattr(node, "app", None)


def trade(c, sub="user_a", **body):
    payload = {"ticker": "HDFCBANK.NS", "side": "BUY", "quantity": 10, **body}
    return c.post("/api/portfolio/trade", json=payload, headers=auth(sub))


# ---- authentication -------------------------------------------------------

@pytest.mark.parametrize("headers", [
    {}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer "}, {"Authorization": "Bearer not.a.jwt"},
])
def test_portfolio_requires_valid_bearer(client, headers):
    for path in ("/api/portfolio", "/api/portfolio/history"):
        assert client.get(path, headers=headers).status_code == 401
    assert client.post("/api/portfolio/trade", json={}, headers=headers).status_code == 401


def test_expired_wrong_key_and_hs256_tokens_rejected(client):
    assert client.get("/api/portfolio", headers=auth(exp_in=-10)).status_code == 401
    assert client.get("/api/portfolio", headers=auth(key=OTHER_KEY)).status_code == 401
    hs = jwt.encode({"sub": "user_a", "exp": int(time.time()) + 60}, "secret" * 6, algorithm="HS256")
    assert client.get("/api/portfolio", headers={"Authorization": f"Bearer {hs}"}).status_code == 401
    no_sub = jwt.encode({"exp": int(time.time()) + 60}, KEY, algorithm="RS256")
    assert client.get("/api/portfolio", headers={"Authorization": f"Bearer {no_sub}"}).status_code == 401


def test_clerk_outage_returns_503_and_opens_circuit(client):
    client.fake_jwks.fail = True
    for _ in range(5):
        r = client.get("/api/portfolio", headers=auth())
        assert r.status_code == 503 and "Retry-After" in r.headers
    calls = client.fake_jwks.calls
    r = client.get("/api/portfolio", headers=auth())
    assert r.status_code == 503
    assert client.fake_jwks.calls == calls  # circuit open: Clerk not called again


# ---- authorization: a user only sees and changes their own data ------------

def test_users_are_isolated(client):
    r = trade(client, "user_a", quantity=10)
    assert r.status_code == 200, r.text
    a = client.get("/api/portfolio", headers=auth("user_a")).json()
    b = client.get("/api/portfolio", headers=auth("user_b")).json()
    assert a["cash_balance"] == pytest.approx(100_000 - 1000)
    assert [p["ticker"] for p in a["positions"]] == ["HDFCBANK.NS"]
    assert b["cash_balance"] == 100_000 and b["positions"] == []
    assert len(client.get("/api/portfolio/history", headers=auth("user_a")).json()) == 1
    assert client.get("/api/portfolio/history", headers=auth("user_b")).json() == []
    # B cannot sell A's shares
    r = trade(client, "user_b", side="SELL", quantity=5)
    assert r.status_code == 400
    assert client.get("/api/portfolio", headers=auth("user_a")).json()["positions"][0]["quantity"] == 10


def test_user_id_in_body_or_query_is_ignored(client):
    trade(client, "user_a", quantity=1, user_id="user_b")
    assert client.get("/api/portfolio/history?user_id=user_a", headers=auth("user_b")).json() == []
    assert len(client.get("/api/portfolio/history", headers=auth("user_a")).json()) == 1


@pytest.mark.parametrize("body,status", [
    ({"ticker": "../../etc"}, 404), ({"ticker": "hdfcbank.ns"}, 404), ({"ticker": "NOTREAL.NS"}, 404),
    ({"ticker": "A" * 100}, 404), ({"ticker": 5}, 404), ({"side": "SHORT"}, 400), ({"quantity": -1}, 400),
    ({"quantity": 0}, 400), ({"quantity": True}, 400), ({"quantity": "10"}, 400), ({"quantity": 10**9}, 400),
])
def test_trade_input_validation(client, body, status):
    assert trade(client, **body).status_code == status


def test_insufficient_cash(client):
    assert trade(client, quantity=1001).status_code == 400  # 1001 * 100 > 100k


def test_idempotency_key_prevents_double_execution(client):
    h = {**auth("user_a"), "Idempotency-Key": "abc-123"}
    body = {"ticker": "HDFCBANK.NS", "side": "BUY", "quantity": 3}
    r1 = client.post("/api/portfolio/trade", json=body, headers=h)
    r2 = client.post("/api/portfolio/trade", json=body, headers=h)
    assert r1.status_code == r2.status_code == 200 and r1.json() == r2.json()
    assert len(client.get("/api/portfolio/history", headers=auth("user_a")).json()) == 1
    # The same key from another user is a different key.
    h_b = {**auth("user_b"), "Idempotency-Key": "abc-123"}
    assert client.post("/api/portfolio/trade", json=body, headers=h_b).json()["id"] != r1.json()["id"]
    bad = {**auth("user_a"), "Idempotency-Key": "x" * 100}
    assert client.post("/api/portfolio/trade", json=body, headers=bad).status_code == 400


def test_quote_outage_returns_502(client, monkeypatch):
    from api import compute
    monkeypatch.setattr(compute, "stock_quote", lambda t: None)
    assert trade(client).status_code == 502


# ---- public routes ----------------------------------------------------------

def test_stock_routes_validate_ticker_and_timeframe(client):
    assert client.get("/api/stocks/NOTREAL.NS/quote").status_code == 404
    assert client.get("/api/stocks/http:%2F%2Fevil/quote").status_code == 404
    assert client.get("/api/stocks/HDFCBANK.NS/price?timeframe=10y").status_code == 400


def test_live_compute_routes_answer_503_not_ready(client):
    # Requests read precomputed data only; nothing runs the ML pipeline per request.
    for path in ("/api/stocks/HDFCBANK.NS/outlook", "/api/stocks/HDFCBANK.NS/setup", "/api/stocks/HDFCBANK.NS/analysis",
                 "/api/stocks/HDFCBANK.NS/news", "/api/stocks/HDFCBANK.NS/fundamentals", "/api/stocks/by-cap?segment=large",
                 "/api/screener?filter=rsi_oversold", "/api/predictions?horizon=7d"):
        r = client.get(path)
        assert r.status_code == 503 and "not ready" in r.json()["detail"], path
    assert client.post("/api/jobs/analysis?ticker=HDFCBANK.NS").status_code == 503


def test_rate_limit_returns_429_with_retry_after(client):
    codes = [client.post("/api/portfolio/trade", json={}).status_code for _ in range(21)]
    assert codes[:20] == [401] * 20
    assert codes[20] == 429
    r = client.post("/api/portfolio/trade", json={})
    assert int(r.headers["Retry-After"]) >= 1


def test_health_disclaimer_and_security_headers(client):
    r = client.get("/api/health")
    assert "not investment advice" in r.json()["disclaimer"]
    for h in ("X-Content-Type-Options", "X-Frame-Options", "Content-Security-Policy", "X-Request-ID"):
        assert h in r.headers
    assert "Not investment advice" in r.headers["X-Disclaimer"]


def test_cors_allowlist(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:3000"})
    bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers


# ---- background jobs ----------------------------------------------------------

def test_analysis_job_lifecycle(client, monkeypatch):
    # The HTTP submit route is closed (503 above); the queue itself still works
    # for jobs enqueued in-process.
    from api import jobs
    monkeypatch.setitem(jobs.HANDLERS, "analysis", lambda ticker, timeframe: {"ticker": ticker, "ok": True})
    job = jobs.submit("analysis", {"ticker": "HDFCBANK.NS", "timeframe": "1y"})
    assert jobs.submit("analysis", {"ticker": "HDFCBANK.NS", "timeframe": "1y"})["id"] == job["id"]  # single-flight
    assert client.get(f"/api/jobs/{job['id']}").json()["status"] == "queued"
    jobs.run_one("test")
    body = client.get(f"/api/jobs/{job['id']}").json()
    assert body["status"] == "done" and body["result"] == {"ticker": "HDFCBANK.NS", "ok": True}
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404
    assert client.get("/api/jobs/not-hex").status_code == 404


def test_job_queue_full(client, monkeypatch):
    from api import jobs
    monkeypatch.setattr(jobs, "MAX_QUEUED", 1)
    jobs.submit("analysis", {"ticker": "HDFCBANK.NS", "timeframe": "1y"})
    with pytest.raises(jobs.QueueFull):
        jobs.submit("analysis", {"ticker": "TCS.NS", "timeframe": "1y"})


def test_metrics_exposes_cache_and_queue(client):
    text = client.get("/api/metrics").text
    assert "sensei_cache_hit_ratio" in text
    assert 'sensei_job_queue_depth{status="queued"}' in text
    assert "sensei_http_requests_total" in text
    assert 'sensei_circuit_open{dependency="yahoo"}' in text


def test_scheduler_trigger_requires_token(client, monkeypatch):
    monkeypatch.delenv("SENSEI_SCHEDULER_TOKEN", raising=False)
    assert client.post("/api/internal/scheduler-tick").status_code == 404
    monkeypatch.setenv("SENSEI_SCHEDULER_TOKEN", "s3cret-token-for-tests")
    assert client.post("/api/internal/scheduler-tick").status_code == 401
    assert client.post("/api/internal/scheduler-tick", headers={"X-Scheduler-Token": "wrong"}).status_code == 401
    r = client.post("/api/internal/scheduler-tick", headers={"X-Scheduler-Token": "s3cret-token-for-tests"})
    assert r.status_code == 202
    from api import jobs
    assert jobs.get(r.json()["job_id"])["kind"] == "scheduler_tick"
