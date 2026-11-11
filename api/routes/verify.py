"""Tool Verifier.

POST /api/verify   body: the CSV file itself (Content-Type text/csv), at most
                   src.targets.verify.MAX_BYTES. Returns per-row results, row
                   and column issues, a summary and a verdict sentence.

The upload and the prices fetched for it are held in memory for the request
only. Nothing is written to disk, a database or a log (the request logger
records the path and status, never the body).
"""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from api.horizon_service import json_safe
from src.targets import verify as V

router = APIRouter()


def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    from src.etl.ingest import fetch_yahoo

    return fetch_yahoo(tickers, start=start, end=end, retries=2, pause_s=0.3)


@router.get("/verify/format")
def verify_format():
    return {"required": V.REQUIRED, "optional": V.OPTIONAL, "max_bytes": V.MAX_BYTES, "max_rows": V.MAX_ROWS,
            "max_tickers": V.MAX_TICKERS, "max_horizon_days": V.MAX_H, "cost_per_side": V.COST_PER_SIDE,
            "baseline_days": V.BASELINE_DAYS}


@router.post("/verify")
async def verify(request: Request):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > V.MAX_BYTES:
        raise HTTPException(413, f"File is larger than {V.MAX_BYTES // 1000} KB.")
    raw = await request.body()
    if len(raw) > V.MAX_BYTES:
        raise HTTPException(413, f"File is larger than {V.MAX_BYTES // 1000} KB.")
    if not raw.strip():
        raise HTTPException(400, "The file is empty.")
    return json_safe(V.run(raw, fetch_prices))
