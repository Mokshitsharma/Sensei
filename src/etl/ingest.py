"""Incremental daily-OHLCV ingestion from Yahoo Finance into DuckDB.

- fetch_yahoo() is the only function that touches the network; ingest()
  takes the fetcher as an argument so tests can inject fixture data.
- Each run re-fetches a small overlap window (default 5 calendar days)
  before each ticker's last stored date, so late corrections from the
  source are picked up; the (ticker, date) upsert makes that idempotent.
- Prices are split/dividend adjusted (yfinance auto_adjust=True).
- Before 15:45 IST the source returns today's bar while the NSE session
  is still running; such rows are dropped (drop_unfinished_today), so a
  partial bar is never stored.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Callable, Iterable, Optional

import pandas as pd

from src.etl import store

Fetcher = Callable[[list[str], str, Optional[str]], pd.DataFrame]

OHLCV = ["open", "high", "low", "close", "volume"]
IST = "Asia/Kolkata"
BAR_FINAL_IST = (15, 45)  # NSE closes 15:30 IST; today's bar is final from 15:45


def drop_unfinished_today(df: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> tuple[pd.DataFrame, int]:
    """Drop rows dated today (IST) when run before 15:45 IST. Returns (rows kept, rows dropped)."""
    now_ist = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).tz_convert(IST)
    if (now_ist.hour, now_ist.minute) >= BAR_FINAL_IST or df.empty:
        return df, 0
    today = now_ist.tz_localize(None).normalize()
    m = pd.to_datetime(df["date"]).dt.normalize() >= today
    return df[~m], int(m.sum())


def normalize_ohlcv(raw: pd.DataFrame, ticker: str, source: str = "yahoo") -> pd.DataFrame:
    """Turn one ticker's yfinance frame (Date index or column, any case,
    possibly MultiIndex columns) into the prices_daily row format."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=store.PRICE_COLUMNS)
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance returns (field, ticker) or (ticker, field); keep the field level.
        lvl = 0 if {"Close", "close"} & set(map(str, df.columns.get_level_values(0))) else 1
        df.columns = df.columns.get_level_values(lvl)
    if "date" not in [str(c).lower() for c in df.columns]:
        df = df.reset_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    if "datetime" in df.columns and "date" not in df.columns:
        df = df.rename(columns={"datetime": "date"})
    missing = [c for c in ["date", *OHLCV] if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: source frame missing columns {missing}")
    out = df[["date", *OHLCV]].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for c in OHLCV:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    # Yahoo sometimes emits a placeholder row with all-NaN prices (e.g. a holiday).
    out = out.dropna(subset=["open", "high", "low", "close"], how="all")
    out.insert(0, "ticker", ticker)
    out["source"] = source
    out["ingested_at"] = datetime.now(timezone.utc).replace(tzinfo=None)
    return out[store.PRICE_COLUMNS]


def fetch_yahoo(
    tickers: list[str],
    start: str,
    end: Optional[str] = None,
    retries: int = 4,
    pause_s: float = 1.0,
) -> pd.DataFrame:
    """Download daily bars for `tickers` from Yahoo Finance (network).

    One ticker per request, sequentially, with exponential backoff: a single
    threaded multi-ticker call gets rate-limited and silently returns empty
    frames for most symbols."""
    import time

    import yfinance as yf

    frames = []
    for t in tickers:
        sub = pd.DataFrame()
        for attempt in range(retries):
            try:
                sub = yf.download(t, start=start, end=end, interval="1d", auto_adjust=True,
                                  progress=False, threads=False)
            except Exception:
                sub = pd.DataFrame()
            if sub is not None and not sub.empty:
                break
            time.sleep(pause_s * 2 ** (attempt + 1))
        if sub is not None and not sub.empty:
            frames.append(normalize_ohlcv(sub, t))
        time.sleep(pause_s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=store.PRICE_COLUMNS)


def ingest(
    con,
    tickers: Iterable[str],
    default_start: str = "2015-01-01",
    end: Optional[str] = None,
    overlap_days: int = 5,
    fetcher: Fetcher = fetch_yahoo,
    now: Optional[pd.Timestamp] = None,
) -> dict:
    """Fetch new bars for every ticker and upsert them. Returns a run summary."""
    tickers = list(tickers)
    run_id = uuid.uuid4().hex[:12]
    started = datetime.now(timezone.utc).replace(tzinfo=None)
    con.execute(
        "INSERT INTO ingest_runs (run_id, started_at, tickers, status) VALUES (?, ?, ?, 'running')",
        [run_id, started, len(tickers)],
    )
    try:
        known = store.last_dates(con)
        # Group tickers by start date so each group is one download call.
        groups: dict[str, list[str]] = {}
        for t in tickers:
            if t in known:
                s = (known[t] - pd.Timedelta(days=overlap_days)).strftime("%Y-%m-%d")
            else:
                s = default_start
            groups.setdefault(s, []).append(t)

        rows_in = dropped = 0
        for start, group in sorted(groups.items()):
            df, n = drop_unfinished_today(fetcher(group, start, end), now)
            dropped += n
            rows_in += store.upsert_prices(con, df)

        rows_after = con.execute("SELECT COUNT(*) FROM prices_daily").fetchone()[0]
        con.execute(
            "UPDATE ingest_runs SET finished_at = ?, rows_in = ?, rows_after = ?, status = 'ok' "
            "WHERE run_id = ?",
            [datetime.now(timezone.utc).replace(tzinfo=None), rows_in, rows_after, run_id],
        )
        return {"run_id": run_id, "tickers": len(tickers), "rows_in": rows_in, "rows_after": rows_after,
                "dropped_unfinished_today": dropped}
    except Exception as exc:
        con.execute(
            "UPDATE ingest_runs SET finished_at = ?, status = 'error', message = ? WHERE run_id = ?",
            [datetime.now(timezone.utc).replace(tzinfo=None), str(exc)[:500], run_id],
        )
        raise
