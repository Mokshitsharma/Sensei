"""Live-signal log and backtest-result store (DuckDB).

Every decision the app serves is recorded once per (bar date, ticker, model
version): timestamp, ticker, signal, confidence, model version and the close
it was made on. `fill_outcomes` later adds the realised forward return from
the price warehouse once the horizon has passed, so live accuracy can be
measured on signals that were logged *before* their outcome existed.

Signals live in data/signals.duckdb, separate from data/market.duckdb, so the
API/worker writing signals never contends for the warehouse's single-writer
lock while the scheduled ingestion is running.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIGNALS_DB = ROOT / "data" / "signals.duckdb"
HORIZON_DAYS = 5  # trading days, same as the RF label

_SCHEMA = """
CREATE TABLE IF NOT EXISTS signal_log (
    as_of_date       DATE      NOT NULL,
    ticker           VARCHAR   NOT NULL,
    model_version    VARCHAR   NOT NULL,
    logged_at        TIMESTAMP NOT NULL,
    signal           VARCHAR   NOT NULL,
    confidence       DOUBLE,
    score            DOUBLE,
    price_at_signal  DOUBLE,
    horizon_days     INTEGER   NOT NULL,
    outcome_date     DATE,
    outcome_price    DOUBLE,
    realised_return  DOUBLE,
    correct          BOOLEAN,
    filled_at        TIMESTAMP,
    PRIMARY KEY (as_of_date, ticker, model_version)
);
CREATE TABLE IF NOT EXISTS backtest_metrics (
    run_id   VARCHAR NOT NULL,
    name     VARCHAR NOT NULL,
    value    DOUBLE,
    ci_low   DOUBLE,
    ci_high  DOUBLE,
    n        BIGINT,
    stored_at TIMESTAMP NOT NULL,
    PRIMARY KEY (run_id, name)
);
"""


def connect(path: Optional[str | Path] = None, retries: int = 5) -> duckdb.DuckDBPyConnection:
    """Short-lived connection; retries with backoff if another process holds
    the file lock (DuckDB allows one writer process per file)."""
    p = Path(path) if path is not None else DEFAULT_SIGNALS_DB
    if str(p) != ":memory:":
        p.parent.mkdir(parents=True, exist_ok=True)
    delay = 0.05
    for attempt in range(retries):
        try:
            con = duckdb.connect(str(p))
            con.execute(_SCHEMA)
            return con
        except duckdb.IOException:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def model_version(manifest: Path = ROOT / "models" / "SHA256SUMS.json") -> str:
    """Short hash of the model-hash manifest: changes whenever any model file changes."""
    try:
        return hashlib.sha256(manifest.read_bytes()).hexdigest()[:12]
    except OSError:
        return "unknown"


def record_signal(con, *, ticker: str, as_of_date, signal: str, confidence: float | None,
                  score: float | None, price: float | None, version: str,
                  horizon_days: int = HORIZON_DAYS, now: dt.datetime | None = None) -> bool:
    """Insert one signal; a repeat for the same bar/ticker/version is ignored.
    Returns True if a new row was written."""
    if signal not in ("BUY", "SELL", "HOLD"):
        raise ValueError(f"bad signal {signal!r}")
    before = con.execute("SELECT COUNT(*) FROM signal_log").fetchone()[0]
    con.execute(
        "INSERT OR IGNORE INTO signal_log (as_of_date, ticker, model_version, logged_at, signal, confidence, "
        "score, price_at_signal, horizon_days) VALUES (CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?)",
        [str(pd.Timestamp(as_of_date).date()), ticker, version, now or dt.datetime.utcnow(), signal,
         confidence, score, price, horizon_days],
    )
    return con.execute("SELECT COUNT(*) FROM signal_log").fetchone()[0] > before


def fill_outcomes(signals_con, market_con, now: dt.datetime | None = None) -> int:
    """Fill realised outcome for every unfilled signal whose horizon has
    elapsed in the price warehouse. Returns the number of rows filled."""
    pending = signals_con.execute(
        "SELECT as_of_date, ticker, model_version, signal, price_at_signal, horizon_days "
        "FROM signal_log WHERE filled_at IS NULL").df()
    if pending.empty:
        return 0
    filled = 0
    now = now or dt.datetime.utcnow()
    for t, rows in pending.groupby("ticker"):
        px = market_con.execute(
            "SELECT date, close FROM prices_daily WHERE ticker = ? AND date >= CAST(? AS DATE) ORDER BY date",
            [t, str(pd.Timestamp(rows["as_of_date"].min()).date())]).df()
        if px.empty:
            continue
        px["date"] = pd.to_datetime(px["date"])
        for r in rows.itertuples(index=False):
            d0 = pd.Timestamp(r.as_of_date)
            after = px[px["date"] > d0]
            if len(after) < r.horizon_days:
                continue  # horizon not reached yet
            base = r.price_at_signal
            if base is None or pd.isna(base):
                same = px[px["date"] == d0]
                if same.empty:
                    continue
                base = float(same["close"].iloc[0])
            out = after.iloc[r.horizon_days - 1]
            ret = float(out["close"]) / float(base) - 1.0
            correct = None if r.signal == "HOLD" else bool((ret > 0) if r.signal == "BUY" else (ret < 0))
            signals_con.execute(
                "UPDATE signal_log SET outcome_date = CAST(? AS DATE), outcome_price = ?, realised_return = ?, "
                "correct = ?, filled_at = ? WHERE as_of_date = CAST(? AS DATE) AND ticker = ? AND model_version = ?",
                [str(out["date"].date()), float(out["close"]), ret, correct, now, str(d0.date()), t,
                 r.model_version])
            filled += 1
    return filled


def store_backtest_metrics(con, run_id: str, metrics: dict) -> int:
    now = dt.datetime.utcnow()
    for name, m in metrics.items():
        con.execute("INSERT OR REPLACE INTO backtest_metrics VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [run_id, name, m.get("value"), m.get("ci_low"), m.get("ci_high"), m.get("n"), now])
    return len(metrics)


def summary(con) -> dict:
    row = con.execute(
        "SELECT COUNT(*), COUNT(filled_at), AVG(CASE WHEN correct THEN 1.0 WHEN NOT correct THEN 0.0 END) "
        "FROM signal_log").fetchone()
    return json.loads(json.dumps({"signals": row[0], "filled": row[1], "directional_hit_rate": row[2]}))
