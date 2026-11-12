"""Daily news volume and tone per stock from the GDELT DOC 2.0 API (2017 on)
-> SENSEI_HOME/data/news_gdelt.parquet.

    python scripts/news_fetch.py          # resumable; one request per 8 s, long back-off on HTTP 429
    python scripts/news_fetch.py recent   # daily: last 10 days per stock -> <ticker>_recent.json
    python scripts/news_fetch.py build

Query per stock: the company name in quotes, Indian sources only
(sourcecountry:IN). Two timelines per stock-year: timelinetone (GDELT's
average article tone) and timelinevolraw (article count). GDELT tone is used
instead of FinBERT: scoring the full headline history with FinBERT would need
the article lists, which the API caps at 250 per query.

Point in time: a day's news is only used for a signal dated that day if it
was published before the close. GDELT stamps are UTC day buckets, so the
features lag news by one trading day (value for NSE date t = news dated
strictly before t).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from src.data.nifty50 import FORMER_CONSTITUENTS, NIFTY_50  # noqa: E402
from src.utils import paths  # noqa: E402

API = "https://api.gdeltproject.org/api/v2/doc/doc"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
YEARS = range(2017, 2027)
DELAY = 8.0


def out_dir() -> Path:
    d = paths.home() / "raw" / "gdelt"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get(mode: str, name: str, year: int | None) -> dict:
    q = f'"{name}" sourcecountry:IN'
    params = {"query": q, "mode": mode, "format": "json", "timelinesmooth": 0}
    if year is None:
        params["timespan"] = "10d"
    else:
        params |= {"startdatetime": f"{year}0101000000", "enddatetime": f"{year}1231235959"}
    wait = 120
    while True:
        r = requests.get(API, params=params, headers=UA, timeout=120)
        if r.status_code == 200 and r.text.strip().startswith("{"):
            return r.json()
        if r.status_code == 200:  # empty body = no articles
            return {}
        if year is None:  # daily refresh must not block the daily job: skip this stock today
            print(f"  {r.status_code} for {name} recent {mode}; skipped", flush=True)
            return {}
        print(f"  {r.status_code} for {name} {year} {mode}; waiting {wait}s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 1800)


def fetch() -> None:
    names = {**NIFTY_50, **FORMER_CONSTITUENTS}
    for name, ticker in names.items():
        for y in YEARS:
            f = out_dir() / f"{ticker}_{y}.json"
            if f.exists():
                continue
            res = {}
            for mode in ("timelinetone", "timelinevolraw"):
                res[mode] = get(mode, name, y)
                time.sleep(DELAY)
            f.write_text(json.dumps(res))
            print(ticker, y, "ok", flush=True)


def recent() -> None:
    for name, ticker in {**NIFTY_50, **FORMER_CONSTITUENTS}.items():
        res = {}
        for mode in ("timelinetone", "timelinevolraw"):
            res[mode] = get(mode, name, None)
            time.sleep(DELAY)
        (out_dir() / f"{ticker}_recent.json").write_text(json.dumps(res))
    print("recent: done", flush=True)


def build() -> None:
    rows = []
    for f in sorted(out_dir().glob("*.json")):
        ticker = f.stem.rsplit("_", 1)[0]
        d = json.loads(f.read_text())
        series = {}
        for mode, col in (("timelinetone", "tone"), ("timelinevolraw", "articles")):
            tl = (d.get(mode) or {}).get("timeline") or []
            for p in (tl[0]["data"] if tl else []):
                day = pd.Timestamp(p["date"][:8])
                series.setdefault(day, {})[col] = float(p["value"])
        rows += [{"ticker": ticker, "date": k, **v} for k, v in series.items()]
    # yearly files and the rolling recent file overlap; keep one row per (ticker, date), recent last
    df = pd.DataFrame(rows).drop_duplicates(["ticker", "date"], keep="last")
    df.to_parquet(paths.data_dir() / "news_gdelt.parquet", index=False)
    print("wrote", df.shape)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    {"build": build, "recent": recent, "fetch": fetch}[cmd]()
