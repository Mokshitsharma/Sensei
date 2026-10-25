"""DuckDB storage for daily OHLCV bars.

Loads are idempotent: rows are keyed by (ticker, date) and upserted, so
re-running an ingestion over the same window leaves the table unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

DEFAULT_DB_PATH = Path("data") / "market.duckdb"

PRICE_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "volume", "source", "ingested_at"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prices_daily (
    ticker      VARCHAR   NOT NULL,
    date        DATE      NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    volume      DOUBLE,
    source      VARCHAR   NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (ticker, date)
);
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id      VARCHAR   PRIMARY KEY,
    started_at  TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    tickers     INTEGER,
    rows_in     INTEGER,
    rows_after  BIGINT,
    status      VARCHAR,
    message     VARCHAR
);
"""


def connect(db_path: Optional[str | Path] = None) -> duckdb.DuckDBPyConnection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(_SCHEMA)
    return con


def upsert_prices(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> int:
    """Insert-or-replace rows keyed by (ticker, date). Returns rows written."""
    if df.empty:
        return 0
    missing = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"upsert_prices: missing columns {missing}")
    # Drop in-batch duplicates (keep the last) so the upsert is deterministic.
    batch = df[PRICE_COLUMNS].drop_duplicates(subset=["ticker", "date"], keep="last")
    con.register("_batch", batch)
    try:
        con.execute(
            "INSERT OR REPLACE INTO prices_daily "
            "SELECT ticker, CAST(date AS DATE), open, high, low, close, volume, source, "
            "CAST(ingested_at AS TIMESTAMP) FROM _batch"
        )
    finally:
        con.unregister("_batch")
    return len(batch)


def last_dates(con: duckdb.DuckDBPyConnection) -> dict[str, pd.Timestamp]:
    rows = con.execute("SELECT ticker, MAX(date) FROM prices_daily GROUP BY ticker").fetchall()
    return {t: pd.Timestamp(d) for t, d in rows}


def read_prices(
    con: duckdb.DuckDBPyConnection,
    tickers: Optional[list[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    sql = "SELECT ticker, date, open, high, low, close, volume FROM prices_daily WHERE 1=1"
    params: list = []
    if tickers:
        sql += " AND ticker IN (SELECT * FROM UNNEST(?))"
        params.append(list(tickers))
    if start:
        sql += " AND date >= CAST(? AS DATE)"
        params.append(start)
    if end:
        sql += " AND date <= CAST(? AS DATE)"
        params.append(end)
    sql += " ORDER BY ticker, date"
    df = con.execute(sql, params).df()
    df["date"] = pd.to_datetime(df["date"])
    return df
