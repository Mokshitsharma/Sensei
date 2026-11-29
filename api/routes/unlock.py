"""Prediction lock / unlock. Predictions never leave the server unless the
signed-in user has an active unlock for that (ticker, horizon): gating is
server-side, there is nothing to unblur in the page.

POST /api/unlock              {ticker, horizon}  Clerk JWT required. Uses one free unlock
                              (config/unlock.json, per IST day) unless this prediction is
                              already unlocked; returns the prediction.
GET  /api/predictions/{ticker}   Clerk JWT required. Only this user's unlocked horizons.
GET  /api/unlocks                Clerk JWT required. Active unlocks + free unlocks left today.

Every response here is private, no-store.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections import defaultdict, deque

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api import appdata as A
from api import unlocks as U
from api.auth import auth_enabled, get_current_user_id
from api.http_cache import private

router = APIRouter()
HORIZONS = U.CONFIG["horizons"]

_user_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def _user_rate_limit(clerk_id: str) -> None:
    limit, now = int(U.CONFIG.get("per_user_per_minute", 10)), time.monotonic()
    with _hits_lock:
        q = _user_hits[clerk_id]
        while q and q[0] < now - 60:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(429, "Too many unlock requests. Wait a minute.", headers={"Retry-After": "60"})
        q.append(now)


def section(ticker: str, horizon: str) -> tuple[object, str, str | None, dt.datetime]:
    """(payload, data_date, model_version, expires_at) of one locked prediction."""
    if horizon not in HORIZONS:
        raise HTTPException(400, f"horizon must be one of {list(HORIZONS)}")
    L = A.locked(ticker)
    if horizon == "intraday":
        p = L["intraday"]
        return p, p["data_date"], p.get("model_version"), dt.datetime.fromisoformat(p["expires_at"])
    if horizon == "long_term":
        p = L["long_term"]
        if not p:
            raise A.not_ready("long-term ranges")
        return p, L.get("long_term_as_of") or p[0]["data_date"], p[0].get("model_version"), dt.datetime.fromisoformat(p[0]["expires_at"])
    p = next((x for x in L["swing"] if x["horizon"] == horizon), None)
    if p is None:
        raise A.not_ready(f"{horizon} setup")
    return p, p["data_date"], p.get("model_version"), dt.datetime.fromisoformat(p["expires_at"])


def _envelope(ticker: str, horizon: str, payload, row: dict) -> dict:
    return {"ticker": ticker, "horizon": horizon, "label": HORIZONS[horizon]["label"], "experimental": True,
            "expires_at": row.get("expires_at"), "source": row.get("source"), "prediction": payload,
            "disclaimer": "Research tool. Not investment advice. Past performance doesn't guarantee future results."}


def _open_row(expires_at) -> dict:
    return {"expires_at": expires_at.isoformat() if hasattr(expires_at, "isoformat") else expires_at, "source": "open"}


class UnlockIn(BaseModel):
    ticker: str = Field(min_length=1, max_length=32)
    horizon: str = Field(min_length=1, max_length=16)


@router.post("/unlock")
def unlock(body: UnlockIn, clerk_id: str = Depends(get_current_user_id)):
    _user_rate_limit(clerk_id)
    payload, data_date, version, expires_at = section(body.ticker, body.horizon)
    if not auth_enabled():  # sign-in off: everything is open, nothing is recorded or counted
        return private({**_envelope(body.ticker, body.horizon, payload, _open_row(expires_at)), "remaining_today": None})
    if body.horizon == "intraday" and not payload.get("available"):
        raise HTTPException(409, "No target was published for the next session. Nothing to unlock; no unlock used.")
    if body.horizon in ("1W", "2W", "1M") and not payload.get("setup"):
        raise HTTPException(409, "No high-confidence setup today. Nothing to unlock; no unlock used.")
    at = U.now()
    if expires_at <= at:
        raise HTTPException(410, "This prediction has expired and the next one is not published yet.")
    uid = U.user_id(clerk_id)
    try:
        row = U.record(uid, body.ticker, body.horizon, data_date, version, expires_at, "free", at)
    except U.QuotaExceeded:
        raise HTTPException(429, f"You have used today's {U.CONFIG['free_unlocks_per_day']} free unlocks. "
                                 "They reset at midnight IST.") from None
    if not row:
        raise HTTPException(410, "This prediction has expired and the next one is not published yet.")
    return private({**_envelope(body.ticker, body.horizon, payload, row), "remaining_today": U.remaining(uid, at)})


@router.get("/predictions/{ticker}")
def predictions_for(ticker: str, clerk_id: str = Depends(get_current_user_id)):
    A.slug_for(ticker)
    if not auth_enabled():  # sign-in off: every published prediction is open
        out = {}
        for h in HORIZONS:
            try:
                payload, _, _, expires_at = section(ticker, h)
            except HTTPException:
                continue
            out[h] = _envelope(ticker, h, payload, _open_row(expires_at))
        return private({"ticker": ticker, "unlocked": out, "locked": [], "remaining_today": None, "free_per_day": None})
    uid = U.user_id(clerk_id)
    out, locked = {}, []
    for h in HORIZONS:
        try:
            payload, data_date, _, _ = section(ticker, h)
        except HTTPException:
            continue
        row = U.find_active(uid, ticker, h, data_date)
        if row:
            out[h] = _envelope(ticker, h, payload, row)
        else:
            locked.append(h)
    return private({"ticker": ticker, "unlocked": out, "locked": locked, "remaining_today": U.remaining(uid),
                    "free_per_day": U.CONFIG["free_unlocks_per_day"]})


@router.get("/unlocks")
def my_unlocks(clerk_id: str = Depends(get_current_user_id)):
    if not auth_enabled():
        return private({"unlocks": [], "remaining_today": None, "free_per_day": None,
                        "horizons": {k: v["label"] for k, v in HORIZONS.items()}})
    uid = U.user_id(clerk_id)
    rows = [{k: r[k] for k in ("ticker", "horizon", "data_date", "expires_at", "source")} for r in U.active(uid)]
    return private({"unlocks": rows, "remaining_today": U.remaining(uid), "free_per_day": U.CONFIG["free_unlocks_per_day"],
                    "horizons": {k: v["label"] for k, v in HORIZONS.items()}})
