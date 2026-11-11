"""DuckDB storage for daily OHLCV bars.

Loads are idempotent: rows are keyed by (ticker, date) and upserted, so
re-running an ingestion over the same window leaves the table unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

import pandas as pd

from src.utils import paths

if TYPE_CHECKING:
    import duckdb

DEFAULT_DB_PATH = paths.warehouse_db()        # SENSEI_HOME/data (src/utils/paths.py)
DEFAULT_PARQUET_PATH = paths.prices_parquet()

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
    import duckdb  # lazy: parquet readers and the lean API do not need DuckDB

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


def export_parquet(con: duckdb.DuckDBPyConnection, path: str | Path = DEFAULT_PARQUET_PATH) -> int:
    """Write every stored bar to one parquet file. Returns the row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = read_prices(con)
    df.to_parquet(path, index=False)
    return len(df)


def read_prices_parquet(
    path: str | Path = DEFAULT_PARQUET_PATH,
    tickers: Optional[list[str]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Parquet twin of read_prices (same columns, same filters, same order).
    Ticker filtering is pushed down to the parquet reader; `columns` limits
    what is loaded."""
    filters = [("ticker", "in", list(tickers))] if tickers else None
    df = pd.read_parquet(path, columns=columns, filters=filters)
    df["date"] = pd.to_datetime(df["date"])
    if tickers:
        df = df[df["ticker"].isin(list(tickers))]
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)
