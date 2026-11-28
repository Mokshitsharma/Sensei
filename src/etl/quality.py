"""Data-quality checks for the prices_daily table.

Each check returns a CheckResult; run_checks() runs them all. The CLI
(scripts/ingest.py) exits non-zero if any check fails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import duckdb
import pandas as pd

EXPECTED_SCHEMA = {
    "ticker": "VARCHAR",
    "date": "DATE",
    "open": "DOUBLE",
    "high": "DOUBLE",
    "low": "DOUBLE",
    "close": "DOUBLE",
    "volume": "DOUBLE",
    "source": "VARCHAR",
    "ingested_at": "TIMESTAMP",
}

NOT_NULL_COLUMNS = ["ticker", "date", "open", "high", "low", "close"]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    severity: str = "error"  # "error" fails the run; "warn" is reported only

    def to_dict(self) -> dict:
        return asdict(self)


def check_schema(con: duckdb.DuckDBPyConnection) -> CheckResult:
    rows = con.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_name = 'prices_daily'"
    ).fetchall()
    actual = {c: t for c, t in rows}
    problems = [
        f"{col}: expected {typ}, got {actual.get(col, 'MISSING')}"
        for col, typ in EXPECTED_SCHEMA.items()
        if actual.get(col) != typ
    ]
    return CheckResult("schema", not problems, "; ".join(problems) or "ok")


def check_not_empty(con: duckdb.DuckDBPyConnection) -> CheckResult:
    n = con.execute("SELECT COUNT(*) FROM prices_daily").fetchone()[0]
    return CheckResult("not_empty", n > 0, f"{n} rows")


def check_nulls(con: duckdb.DuckDBPyConnection) -> CheckResult:
    parts = ", ".join(f"SUM(CASE WHEN {c} IS NULL OR isnan(CAST({c} AS DOUBLE)) THEN 1 ELSE 0 END)"
                      if c not in ("ticker", "date") else f"SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END)"
                      for c in NOT_NULL_COLUMNS)
    counts = con.execute(f"SELECT {parts} FROM prices_daily").fetchone()  # nosec B608
    bad = {c: int(n or 0) for c, n in zip(NOT_NULL_COLUMNS, counts) if n}
    return CheckResult("nulls", not bad, str(bad) if bad else "ok")


def check_duplicates(con: duckdb.DuckDBPyConnection) -> CheckResult:
    n = con.execute(
        "SELECT COUNT(*) FROM (SELECT ticker, date FROM prices_daily "
        "GROUP BY ticker, date HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    return CheckResult("duplicates", n == 0, f"{n} duplicated (ticker, date) keys")


def check_ohlc_sanity(con: duckdb.DuckDBPyConnection) -> CheckResult:
    # Macro series (FX, futures, VIX) are used by close only and Yahoo's OHLC
    # for them is often inconsistent, so the invariants apply to equities/index.
    from src.data.nifty50 import MACRO_TICKERS

    n = con.execute(
        "SELECT COUNT(*) FROM prices_daily WHERE ticker NOT IN (SELECT * FROM UNNEST(?)) AND ("
        "close <= 0 OR open <= 0 OR low <= 0 OR high < low "
        "OR close > high * 1.0001 OR close < low * 0.9999 OR volume < 0)",
        [list(MACRO_TICKERS.values())],
    ).fetchone()[0]
    return CheckResult("ohlc_sanity", n == 0, f"{n} rows violate price/volume invariants")


def check_freshness(
    con: duckdb.DuckDBPyConnection,
    as_of: Optional[pd.Timestamp] = None,
    max_business_days: int = 4,
) -> CheckResult:
    """Every ticker's latest bar must be within `max_business_days` of as_of.

    The default tolerance of 4 business days covers weekends plus NSE holidays.
    """
    as_of = pd.Timestamp(as_of or pd.Timestamp.utcnow().tz_localize(None)).normalize()
    rows = con.execute("SELECT ticker, MAX(date) FROM prices_daily GROUP BY ticker").fetchall()
    stale = []
    for ticker, last in rows:
        lag = len(pd.bdate_range(pd.Timestamp(last), as_of)) - 1
        if lag > max_business_days:
            stale.append(f"{ticker} (last {pd.Timestamp(last).date()}, {lag} bdays)")
    return CheckResult(
        "freshness",
        bool(rows) and not stale,
        f"stale: {', '.join(stale)}" if stale else f"all {len(rows)} tickers fresh as of {as_of.date()}",
    )


def check_coverage(con: duckdb.DuckDBPyConnection, expected: list[str]) -> CheckResult:
    """Warn (not fail) when an expected ticker has no rows at all, e.g. a
    symbol that was renamed or delisted on Yahoo."""
    have = {t for (t,) in con.execute("SELECT DISTINCT ticker FROM prices_daily").fetchall()}
    missing = sorted(set(expected) - have)
    return CheckResult(
        "coverage",
        not missing,
        f"no data for: {', '.join(missing)}" if missing else f"all {len(expected)} expected tickers present",
        severity="warn",
    )


def failed(results: list[CheckResult]) -> list[CheckResult]:
    return [r for r in results if not r.passed and r.severity == "error"]


def run_checks(
    con: duckdb.DuckDBPyConnection,
    as_of: Optional[pd.Timestamp] = None,
    max_business_days: int = 4,
    expected_tickers: Optional[list[str]] = None,
) -> list[CheckResult]:
    extra = [check_coverage(con, expected_tickers)] if expected_tickers else []
    return extra + [
        check_schema(con),
        check_not_empty(con),
        check_nulls(con),
        check_duplicates(con),
        check_ohlc_sanity(con),
        check_freshness(con, as_of=as_of, max_business_days=max_business_days),
    ]
