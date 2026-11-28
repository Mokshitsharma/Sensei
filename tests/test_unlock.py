"""Prediction lock/unlock: nothing leaks while locked, the free quota holds,
unlocks expire with their prediction, and every predictions route needs a JWT."""

import datetime as dt
import json

import pytest
from fastapi.testclient import TestClient

from api import appdata as A
from api import unlocks as U
from api.auth import get_current_user_id
from api.main import app

# A stock with a published next-session target in the committed data (changes daily).
TICKER = next((r["ticker"] for r in A.market()["stocks"] if r["has_intraday"]), "SBILIFE.NS")
SLUG = A.slug_for(TICKER)
# Frozen clock: one hour before the committed data's next-session expiry (the earliest one), so the tests do not
# depend on the day they run. test_unlock_expires_with_the_prediction moves it past the expiry itself.
FROZEN_NOW = dt.datetime.fromisoformat(A.locked(TICKER)["intraday"]["expires_at"]) - dt.timedelta(hours=1)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "now", lambda: FROZEN_NOW)
    monkeypatch.setenv("SENSEI_UNLOCK_DB", str(tmp_path / "unlock.db"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    U.reset_engine()
    from api.routes import unlock as R
    R._user_hits.clear()  # per-user rate limit is in-process; start each test clean
    user = {"id": "user_a"}
    app.dependency_overrides[get_current_user_id] = lambda: user["id"]
    c = TestClient(app)
    c.user = user
    yield c
    app.dependency_overrides.clear()
    U.reset_engine()


def _locked_numbers(ticker: str) -> set[str]:
    """Every prediction number in the locked file, formatted as the API would print it."""
    L = A.locked(ticker)
    vals = []
    t = L["intraday"].get("target") or {}
    vals += [t.get("price"), t.get("probability")]
    r = L["intraday"].get("range80") or {}
    vals += [r.get("low"), r.get("high")]
    for s in L["swing"]:
        st = s.get("setup") or {}
        vals += [*(st.get("entry_zone") or []), st.get("target"), st.get("stop")]
    for lt in L["long_term"]:
        for k in ("range80", "range50"):
            vals += list((lt.get(k) or {}).values())
    return {json.dumps(v) for v in vals if isinstance(v, (int, float))}


PUBLIC = ["/api/app/market", "/api/app/meta", "/api/app/accuracy", f"/api/app/stocks/{TICKER}", "/api/indices",
          "/api/stocks", "/api/stocks/popular", f"/api/stocks/{TICKER}/quote", f"/api/stocks/{TICKER}/support-resistance",
          "/api/v2/market", "/api/v2/track", f"/api/v2/stocks/{SLUG}"]


def test_no_prediction_numbers_in_public_responses(client):
    secret = _locked_numbers(TICKER)
    if not secret:
        pytest.skip("no published prediction in today's data")
    for path in PUBLIC:
        r = client.get(path)
        assert r.status_code == 200, path
        body = r.text
        leaked = [v for v in secret if v in body]
        assert not leaked, f"{path} leaks {leaked}"


def test_jwt_required():
    app.dependency_overrides.clear()
    c = TestClient(app)
    assert c.post("/api/unlock", json={"ticker": TICKER, "horizon": "intraday"}).status_code == 401
    assert c.get(f"/api/predictions/{TICKER}").status_code == 401
    assert c.get("/api/unlocks").status_code == 401
    bad = {"Authorization": "Bearer not-a-jwt"}
    assert c.post("/api/unlock", json={"ticker": TICKER, "horizon": "intraday"}, headers=bad).status_code in (401, 503)


def test_locked_until_unlocked_then_returned(client):
    r = client.get(f"/api/predictions/{TICKER}")
    assert r.status_code == 200 and r.json()["unlocked"] == {} and "intraday" in r.json()["locked"]
    assert r.headers["cache-control"] == "private, no-store"
    r = client.post("/api/unlock", json={"ticker": TICKER, "horizon": "intraday"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["experimental"] and j["prediction"]["target"]["price"] == A.locked(TICKER)["intraday"]["target"]["price"]
    assert j["remaining_today"] == U.CONFIG["free_unlocks_per_day"] - 1
    assert r.headers["cache-control"] == "private, no-store"
    got = client.get(f"/api/predictions/{TICKER}").json()
    assert set(got["unlocked"]) == {"intraday"} and "1W" in got["locked"]
    client.user["id"] = "user_b"  # another user sees nothing
    assert client.get(f"/api/predictions/{TICKER}").json()["unlocked"] == {}


def test_quota_and_reunlock_is_free(client):
    tickers = [r["ticker"] for r in A.market()["stocks"]][:5]
    limit = U.CONFIG["free_unlocks_per_day"]
    for t in tickers[:limit]:
        assert client.post("/api/unlock", json={"ticker": t, "horizon": "long_term"}).status_code == 200
    again = client.post("/api/unlock", json={"ticker": tickers[0], "horizon": "long_term"})
    assert again.status_code == 200 and again.json()["remaining_today"] == 0  # same prediction: no extra cost
    over = client.post("/api/unlock", json={"ticker": tickers[limit], "horizon": "long_term"})
    assert over.status_code == 429 and "free unlocks" in over.json()["detail"]
    assert client.get("/api/unlocks").json()["remaining_today"] == 0


def test_unlock_expires_with_the_prediction(client, monkeypatch):
    assert client.post("/api/unlock", json={"ticker": TICKER, "horizon": "intraday"}).status_code == 200
    exp = dt.datetime.fromisoformat(A.locked(TICKER)["intraday"]["expires_at"])
    monkeypatch.setattr(U, "now", lambda: exp + dt.timedelta(minutes=1))
    got = client.get(f"/api/predictions/{TICKER}").json()
    assert "intraday" not in got["unlocked"] and "intraday" in got["locked"]
    r = client.post("/api/unlock", json={"ticker": TICKER, "horizon": "intraday"})
    assert r.status_code == 410  # expired; the next one is not published yet


def test_bad_input(client):
    assert client.post("/api/unlock", json={"ticker": TICKER, "horizon": "10Y"}).status_code == 400
    assert client.post("/api/unlock", json={"ticker": "NOPE.NS", "horizon": "1W"}).status_code == 404


def test_nothing_to_unlock_costs_nothing(client):
    rows = A.market()["stocks"]
    t = next((r["ticker"] for r in rows if not r["has_intraday"]), None)
    if t is None:
        pytest.skip("every stock has a target today")
    r = client.post("/api/unlock", json={"ticker": t, "horizon": "intraday"})
    assert r.status_code == 409 and "no unlock used" in r.json()["detail"]
    assert "probability" not in r.text
    assert client.get("/api/unlocks").json()["remaining_today"] == U.CONFIG["free_unlocks_per_day"]
