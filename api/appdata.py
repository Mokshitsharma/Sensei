"""Read-only access to the precomputed app data (deploy/data/v3, written by
scripts/precompute_app.py) and the chart bars (deploy/prices, written by
scripts/export_web.py). Requests only ever read these files: nothing here
runs a model or calls Yahoo. A file that is not there yet raises 503
"data not ready".

Files are parsed once and kept in memory until their mtime changes (the
Space data sync replaces them in place), so a warm request is a dict lookup.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("SENSEI_APP_DATA_V3", ROOT / "deploy" / "data" / "v3"))
PRICES = Path(os.getenv("SENSEI_VERIFY_PRICES", ROOT / "deploy" / "prices"))
CHART_YEARS = 5

_lock = threading.Lock()
_files: dict[Path, tuple[float, object]] = {}
_bars: dict[str, tuple[float, list]] = {}


def not_ready(what: str = "data") -> HTTPException:
    return HTTPException(503, f"{what} not ready: the nightly precompute has not produced it yet.",
                         headers={"Retry-After": "600"})


def load(rel: str) -> object:
    p = DATA / rel
    try:
        mtime = p.stat().st_mtime
    except FileNotFoundError:
        raise not_ready(rel) from None
    with _lock:
        hit = _files.get(p)
        if hit and hit[0] == mtime:
            return hit[1]
    obj = json.loads(p.read_text(encoding="utf-8"))
    with _lock:
        _files[p] = (mtime, obj)
    return obj


def manifest() -> dict:
    return load("manifest.json")  # type: ignore[return-value]


def version() -> str:
    """Cache-key part: changes whenever the nightly data changes."""
    m = manifest()
    return f"{m.get('data_date')}|{m.get('long_term_as_of')}|{(m.get('model_versions') or {}).get('horizon')}"


def market() -> dict:
    return load("market.json")  # type: ignore[return-value]


def rows_by_ticker() -> dict[str, dict]:
    return {r["ticker"]: r for r in market()["stocks"]}


def slug_for(ticker: str) -> str:
    r = rows_by_ticker().get(ticker)
    if r is None:
        raise HTTPException(404, "Unknown ticker")
    return r["slug"]


def stock(ticker: str) -> dict:
    return load(f"stocks/{slug_for(ticker)}.json")  # type: ignore[return-value]


def locked(ticker: str) -> dict:
    """Predictions. Only api/routes/unlock.py may call this."""
    return load(f"locked/{slug_for(ticker)}.json")  # type: ignore[return-value]


def accuracy() -> dict:
    return load("accuracy.json")  # type: ignore[return-value]


def bars(ticker: str) -> list[list]:
    """[[date, open, high, low, close], ...] for the last CHART_YEARS years."""
    files = sorted(PRICES.glob("*.parquet")) if PRICES.is_dir() else []
    if not files:
        raise not_ready("chart data")
    stamp = max(f.stat().st_mtime for f in files)
    with _lock:
        hit = _bars.get(ticker)
        if hit and hit[0] == stamp:
            return hit[1]
    last_year = int(files[-1].stem)
    use = [f for f in files if f.stem.isdigit() and int(f.stem) >= last_year - CHART_YEARS]
    d = pd.concat([pd.read_parquet(f, columns=["ticker", "date", "open", "high", "low", "close"],
                                   filters=[("ticker", "==", ticker)]) for f in use])
    if d.empty:
        raise not_ready("chart data")
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] > d["date"].max() - pd.DateOffset(years=CHART_YEARS)].sort_values("date")
    out = [[t.strftime("%Y-%m-%d"), round(o, 2), round(h, 2), round(lo, 2), round(c, 2)]
           for t, o, h, lo, c in zip(d["date"], d["open"], d["high"], d["low"], d["close"])]
    with _lock:
        _bars[ticker] = (stamp, out)
        if len(_bars) > 128:
            _bars.pop(next(iter(_bars)))
    return out


def quote(ticker: str) -> dict:
    """Old Quote shape {value, change, pct (in %)} for the landing page and search."""
    r = rows_by_ticker().get(ticker)
    if r is None:
        raise HTTPException(404, "Unknown ticker")
    pct = r.get("change_pct")
    return {"value": r.get("close"), "change": r.get("change"), "pct": None if pct is None else round(pct * 100, 2)}


def prewarm() -> int:
    """Load every file and every chart into memory (SENSEI_ENABLE_PREWARM=1)."""
    n = 0
    for rel in ("manifest.json", "market.json", "accuracy.json"):
        load(rel)
        n += 1
    for t in rows_by_ticker():
        stock(t)
        bars(t)
        n += 2
    return n
