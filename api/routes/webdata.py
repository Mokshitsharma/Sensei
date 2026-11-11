"""Read-only JSON written by scripts/export_web.py (deploy/data/v2).

GET /api/v2/market            as-of date, NIFTY 50, India VIX, market regime, one row per stock
GET /api/v2/track             forward test: arms, resolved trades, equity, weekly hit rate
GET /api/v2/accuracy          price-target, direction and trading results
GET /api/v2/stocks/{slug}     one stock: bars, support/resistance, today's log row, its trades

The files are refreshed by the daily "data: <date>" commit; the API serves
them as they are and never writes them.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

router = APIRouter()

DATA = Path(os.getenv("SENSEI_APP_DATA", Path(__file__).resolve().parents[2] / "deploy" / "data" / "v2"))
NAMES = {"market", "track", "accuracy"}
SLUG = re.compile(r"^[a-z0-9_-]{1,40}$")


def _send(p: Path) -> Response:
    if not p.is_file():
        raise HTTPException(404, "Not available in the latest export.")
    return Response(p.read_bytes(), media_type="application/json",
                    headers={"Cache-Control": "public, max-age=300"})


@router.get("/v2/stocks/{slug}")
def stock(slug: str):
    if not SLUG.match(slug):
        raise HTTPException(404, "Unknown stock.")
    return _send(DATA / "stocks" / f"{slug}.json")


@router.get("/v2/{name}")
def dataset(name: str):
    if name not in NAMES:
        raise HTTPException(404, "Unknown dataset.")
    return _send(DATA / f"{name}.json")
