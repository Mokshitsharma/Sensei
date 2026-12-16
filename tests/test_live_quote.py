"""Delayed live price: unknown tickers never reach the upstream, failures hide the line, cache holds."""

from fastapi.testclient import TestClient

import api.live_quote as L
from api.main import app

client = TestClient(app)


def test_unknown_ticker_is_404_without_upstream_call(monkeypatch):
    called = []
    monkeypatch.setattr(L, "_fetch", lambda t: called.append(t))
    assert client.get("/api/app/live/NOTREAL.NS").status_code == 404
    assert called == []


def test_failure_returns_503_and_cache_limits_calls(monkeypatch):
    from api import appdata as A

    t = next(iter(A.rows_by_ticker()))
    L._cache.clear()
    calls = []

    def boom(x):
        calls.append(x)
        raise L.requests.ConnectionError("upstream down")

    monkeypatch.setattr(L, "_fetch", boom)
    r = client.get(f"/api/app/live/{t}")
    assert r.status_code == 503 and r.json() == {"available": False}
    client.get(f"/api/app/live/{t}")
    assert len(calls) == 1  # the failure is cached too, so a dead upstream is not hammered

    L._cache.clear()
    monkeypatch.setattr(L, "_fetch", lambda x: {"ticker": x, "price": 100.0, "change": 1.0, "change_pct": 1.01, "as_of": "2026-12-16T15:30+05:30", "delayed": True, "source": "test"})
    r = client.get(f"/api/app/live/{t}")
    assert r.status_code == 200 and r.json()["price"] == 100.0 and r.json()["available"] is True
