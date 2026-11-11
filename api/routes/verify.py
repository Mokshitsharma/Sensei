"""Tool Verifier.

POST /api/verify   body: the CSV file itself (Content-Type text/csv), at most
                   src.targets.verify.MAX_BYTES. Returns per-row results, row
                   and column issues, a summary and a verdict sentence.

The upload and the prices fetched for it are held in memory for the request
only. Nothing is written to disk, a database or a log (the request logger
records the path and status, never the body).

Prices come from the read-only store deploy/prices/<year>.parquet (written
by scripts/export_web.py, shipped with the API by the daily push). Yahoo is
called only for what the store lacks: tickers it does not hold, and trading
days after its last date.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from api.horizon_service import json_safe
from src.targets import verify as V

router = APIRouter()
log = logging.getLogger(__name__)

STORE = Path(os.getenv("SENSEI_VERIFY_PRICES", Path(__file__).resolve().parents[2] / "deploy" / "prices"))
COLS = ["ticker", "date", "open", "high", "low", "close"]


def yahoo(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    from src.etl.ingest import fetch_yahoo

    return fetch_yahoo(tickers, start=start, end=end, retries=2, pause_s=0.3)


def read_store(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Stored bars for `tickers` in [start, end] and the store's last date."""
    files = sorted(STORE.glob("*.parquet")) if STORE.is_dir() else []
    if not files:
        return pd.DataFrame(columns=COLS), None
    asof = pd.to_datetime(pd.read_parquet(files[-1], columns=["date"])["date"]).max()
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    use = [f for f in files if f.stem.isdigit() and y0 <= int(f.stem) <= y1]
    if not use:
        return pd.DataFrame(columns=COLS), asof
    d = pd.concat([pd.read_parquet(f, columns=COLS, filters=[("ticker", "in", tickers)]) for f in use])
    d["date"] = pd.to_datetime(d["date"])
    return d[(d["date"] >= start) & (d["date"] <= end)], asof


def last_final_day(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """Latest date whose NSE daily bar is final (16:00 IST onwards)."""
    now = now or pd.Timestamp.now(tz="Asia/Kolkata")
    day = now.normalize().tz_localize(None)
    return day if now.hour >= 16 else day - pd.Timedelta(days=1)


def fetch_prices(tickers: list[str], start: str, end: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    local, asof = read_store(tickers, start, end)
    have = set(local["ticker"].unique())
    frames = [local]
    missing = [t for t in tickers if t not in have]
    if missing:  # not in the store: whole range from Yahoo
        frames.append(yahoo(missing, start, end))
    need_to = min(pd.Timestamp(end), last_final_day(now))
    held = [t for t in tickers if t in have]
    if held and asof is not None and len(pd.bdate_range(asof + pd.Timedelta(days=1), need_to)):
        try:  # trading days after the store's last date
            frames.append(yahoo(held, (asof + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), end))
        except Exception as e:  # stored bars still score; later rows stay unresolved
            log.warning("verify: Yahoo top-up failed: %s", type(e).__name__)
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=COLS)
    # One date unit and a fresh index per frame: the store reads datetime64[us],
    # Yahoo gives [ns], and pandas cannot concat that mix with clashing labels.
    out = pd.concat([f[COLS].reset_index(drop=True).assign(
        date=pd.to_datetime(f["date"]).dt.normalize().astype("datetime64[ns]").to_numpy()) for f in frames],
        ignore_index=True)
    out = out[out["date"] <= last_final_day(now)]  # never score on a partial (intraday) bar
    return out.drop_duplicates(["ticker", "date"], keep="first").sort_values(["ticker", "date"])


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
