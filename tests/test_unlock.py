"""Prediction lock/unlock: nothing leaks while locked, the free quota holds,
unlocks expire with their prediction, and every predictions route needs a JWT."""

import datetime as dt
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import appdata as A
from api import unlocks as U
from api.auth import get_current_user_id
from api.main import app
from api.routes import webdata as W

# Frozen copy of the app data published for 2026-11-11 (commit 76fdf0f), cut to seven stocks. The committed
# deploy/data changes every day and some days publish no next-session target (2026-12-21: 0 of 58), so tests that
# need an open target, an unexpired long-term range and a stock without a target cannot rely on it.
SNAPSHOT = Path(__file__).parent / "fixtures" / "app_data_2026-11-11"
TICKER = "SBILIFE.NS"  # has a next-session target in the snapshot
# Frozen clock: one hour before the snapshot's next-session expiry (the earliest one), so the tests do not
# depend on the day they run. test_unlock_expires_with_the_prediction moves it past the expiry itself.
FROZEN_NOW = dt.datetime.fromisoformat("2026-11-12T16:30:00+05:30") - dt.timedelta(hours=1)


@pytest.fixture()
def snapshot(monkeypatch):
    monkeypatch.setattr(A, "DATA", SNAPSHOT / "v3")
    monkeypatch.setattr(W, "DATA", SNAPSHOT / "v2")


@pytest.fixture()
def client(tmp_path, monkeypatch, snapshot):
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


def _without_resolved_probabilities(track: dict) -> str:
    """The track body to search. Resolved trades are public, and an old one can share today's
    calibrated probability, so only their probability is left out; pending rows stay complete."""
    for arm in track["arms"].values():
        for row in arm["pending"]:
            assert row["target"] is None and row["probability"] is None, f"pending trade shows its prediction: {row}"
        for row in arm["trades"]:
            if row.get("hit") is not None:
                row.pop("probability", None)
    return json.dumps(track)


def _assert_no_leak(client, ticker: str) -> None:
    secret = _locked_numbers(ticker)
    assert secret, "the locked file holds no prediction numbers: nothing was checked"
    for path in ["/api/app/market", "/api/app/meta", "/api/app/accuracy", f"/api/app/stocks/{ticker}", "/api/indices",
                 "/api/stocks", "/api/stocks/popular", f"/api/stocks/{ticker}/quote",
                 f"/api/stocks/{ticker}/support-resistance", "/api/v2/market", "/api/v2/track",
                 f"/api/v2/stocks/{A.slug_for(ticker)}"]:
        r = client.get(path)
        assert r.status_code == 200, path
        body = _without_resolved_probabilities(r.json()) if path == "/api/v2/track" else r.text
        leaked = [v for v in secret if v in body]
        assert not leaked, f"{path} leaks {leaked}"


def test_no_prediction_numbers_in_public_responses(client):
    assert A.locked(TICKER)["intraday"]["available"]  # a next-session target exists, so it is checked too
    _assert_no_leak(client, TICKER)


def test_no_prediction_numbers_in_the_committed_data():
    """The same check on the data that is really served today (deploy/data, changes daily)."""
    rows = A.market()["stocks"]
    _assert_no_leak(TestClient(app), next((r["ticker"] for r in rows if r["has_intraday"]), rows[0]["ticker"]))


def test_jwt_required(snapshot):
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
    t = next(r["ticker"] for r in rows if not r["has_intraday"])
    r = client.post("/api/unlock", json={"ticker": t, "horizon": "intraday"})
    assert r.status_code == 409 and "no unlock used" in r.json()["detail"]
    assert "probability" not in r.text
    assert client.get("/api/unlocks").json()["remaining_today"] == U.CONFIG["free_unlocks_per_day"]
