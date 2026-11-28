"""External data store (DuckDB, SENSEI_HOME/data/external.duckdb). Point in time: every row has collected_at (UTC).

headlines    id (sha of link+title), source, title, link, published, collected_at
broker_calls headline_id, ticker, action, target, broker, horizon_days, extractor, published, collected_at, pit_ok
nse_deals    kind (bulk|block), deal_date, symbol, security, client, side, qty, price, collected_at
collect_log  source, at, status, rows, note
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.utils import paths

PIT_DAYS = 2  # a headline is a call only if collected within 2 days of publication

SCHEMA = """
CREATE TABLE IF NOT EXISTS headlines (id VARCHAR PRIMARY KEY, source VARCHAR, title VARCHAR, link VARCHAR,
  published TIMESTAMP, collected_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS broker_calls (headline_id VARCHAR PRIMARY KEY, ticker VARCHAR, action VARCHAR, target DOUBLE,
  broker VARCHAR, horizon_days INTEGER, extractor VARCHAR, published TIMESTAMP, collected_at TIMESTAMP, pit_ok BOOLEAN);
CREATE TABLE IF NOT EXISTS nse_deals (kind VARCHAR, deal_date DATE, symbol VARCHAR, security VARCHAR, client VARCHAR,
  side VARCHAR, qty BIGINT, price DOUBLE, collected_at TIMESTAMP,
  PRIMARY KEY (kind, deal_date, symbol, client, side, qty, price));
CREATE TABLE IF NOT EXISTS collect_log (source VARCHAR, at TIMESTAMP, status VARCHAR, rows INTEGER, note VARCHAR);
"""


def connect(path: Path | None = None):
    import duckdb

    con = duckdb.connect(str(path or paths.data_dir() / "external.duckdb"))
    con.execute(SCHEMA)
    return con


def now_utc() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def hid(link: str, title: str) -> str:
    return hashlib.sha256(f"{link}|{title}".encode()).hexdigest()[:20]


def insert_new(con, table: str, df: pd.DataFrame, key: list[str]) -> int:
    """Insert rows whose key is not stored yet (first collection wins: collected_at never moves)."""
    if df.empty:
        return 0
    con.register("incoming", df)
    on = " AND ".join(f"t.{k} IS NOT DISTINCT FROM i.{k}" for k in key)
    n = con.execute(f"SELECT count(*) FROM incoming i WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE {on})").fetchone()[0]  # nosec B608
    con.execute(f"INSERT INTO {table} SELECT i.* FROM incoming i WHERE NOT EXISTS (SELECT 1 FROM {table} t WHERE {on})")  # nosec B608
    con.unregister("incoming")
    return int(n)


def log(con, source: str, status: str, rows: int = 0, note: str = "") -> None:
    con.execute("INSERT INTO collect_log VALUES (?, ?, ?, ?, ?)", [source, now_utc(), status, rows, note[:500]])
