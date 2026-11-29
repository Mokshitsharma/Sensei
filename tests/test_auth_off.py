"""Sign-in off (the default deployment): no token needed, predictions open, paper-trade writes refused."""

import pytest
from fastapi.testclient import TestClient

from api import appdata as A
from api.main import app

TICKER = next((r["ticker"] for r in A.market()["stocks"] if r["has_intraday"]), "SBILIFE.NS")


@pytest.fixture()
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("SENSEI_AUTH", "off")
    monkeypatch.setenv("SENSEI_UNLOCK_DB", str(tmp_path / "unlock.db"))
    app.dependency_overrides.clear()
    return TestClient(app)


def test_predictions_open_without_token(client):
    r = client.get(f"/api/predictions/{TICKER}")
    assert r.status_code == 200
    j = r.json()
    assert j["locked"] == [] and "intraday" in j["unlocked"] and j["remaining_today"] is None
    assert j["unlocked"]["intraday"]["prediction"] == A.locked(TICKER)["intraday"]


def test_unlock_needs_no_token_and_counts_nothing(client):
    r = client.post("/api/unlock", json={"ticker": TICKER, "horizon": "long_term"})
    assert r.status_code == 200 and r.json()["remaining_today"] is None
    assert client.get("/api/unlocks").json()["unlocks"] == []


def test_paper_trade_refused(client):
    r = client.post("/api/portfolio/trade", json={"ticker": TICKER, "side": "BUY", "quantity": 1})
    assert r.status_code == 403 and "sign-in" in r.json()["detail"]
