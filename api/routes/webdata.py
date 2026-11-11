"""Read-only JSON written by scripts/export_web.py (deploy/data/v2).

GET /api/v2/market            as-of date, NIFTY 50, India VIX, market regime, one row per stock
GET /api/v2/track             forward test: arms, resolved trades, equity, weekly hit rate
GET /api/v2/accuracy          price-target, direction and trading results
GET /api/v2/stocks/{slug}     one stock: bars, support/resistance, today's log row, its trades

The files are refreshed by the daily "data: <date>" commit; the API serves
them as they are and never writes them.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

router = APIRouter()

DATA = Path(os.getenv("SENSEI_APP_DATA", Path(__file__).resolve().parents[2] / "deploy" / "data" / "v2"))
NAMES = {"market", "track", "accuracy"}
SLUG = re.compile(r"^[a-z0-9_-]{1,40}$")


# Today's targets and ranges are predictions: locked (POST /api/unlock).
# These public files keep only what is already resolved or factual.
_LOCKED_KEYS = {"target", "range80", "range_mid", "today", "median_price", "probability"}


def _strip(o):
    if isinstance(o, dict):
        return {k: (None if k in _LOCKED_KEYS else _strip(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _public_track(t: dict) -> dict:
    # Pending (unresolved) forward-test rows: keep that a target exists and its
    # direction, drop its price until it resolves.
    for arm in (t.get("arms") or {}).values():
        arm["pending"] = [{"date": p.get("date"), "ticker": p.get("ticker"), "direction": p.get("direction"),
                           "target": None, "close": p.get("close"), "probability": None} for p in arm.get("pending", [])]
    return t


def _send(p: Path, name: str = "") -> Response:
    if not p.is_file():
        raise HTTPException(404, "Not available in the latest export.")
    obj = json.loads(p.read_bytes())
    if name == "track":
        obj = _public_track(obj)
    elif name in ("market", "stock"):
        obj = _strip(obj)
        if name == "stock" and isinstance(obj.get("track"), dict):
            obj["track"] = _public_track({"arms": {"A": obj["track"]}})["arms"]["A"]
    body = json.dumps(obj, separators=(",", ":")).encode()
    return Response(body, media_type="application/json", headers={"Cache-Control": "public, max-age=300"})


@router.get("/v2/stocks/{slug}")
def stock(slug: str):
    if not SLUG.match(slug):
        raise HTTPException(404, "Unknown stock.")
    return _send(DATA / "stocks" / f"{slug}.json", "stock")


@router.get("/v2/{name}")
def dataset(name: str):
    if name not in NAMES:
        raise HTTPException(404, "Unknown dataset.")
    return _send(DATA / f"{name}.json", name)
