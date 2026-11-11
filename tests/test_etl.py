import pandas as pd

from src.etl import quality, store
from src.etl.ingest import drop_unfinished_today, ingest, normalize_ohlcv

TICKERS = ["AAA.NS", "BBB.NS"]
AS_OF = pd.Timestamp("2024-01-19")  # last fixture bar


def test_normalize_handles_yfinance_multiindex(raw_fixture):
    sub = raw_fixture[raw_fixture["Ticker"] == "AAA.NS"].drop(columns="Ticker").set_index("Date")
    sub.columns = pd.MultiIndex.from_product([sub.columns, ["AAA.NS"]])
    out = normalize_ohlcv(sub, "AAA.NS")
    assert list(out.columns) == store.PRICE_COLUMNS
    assert len(out) == 15
    assert out["close"].dtype == float


def test_ingest_loads_all_rows(con, fixture_fetcher):
    summary = ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    assert summary["rows_after"] == 30
    assert con.execute("SELECT status FROM ingest_runs").fetchone()[0] == "ok"


def test_ingest_is_idempotent(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    before = store.read_prices(con)
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    after = store.read_prices(con)
    pd.testing.assert_frame_equal(before, after)
    assert con.execute("SELECT COUNT(*) FROM ingest_runs").fetchone()[0] == 3


def test_ingest_is_incremental(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", end="2024-01-10", fetcher=fixture_fetcher)
    assert store.last_dates(con)["AAA.NS"] == pd.Timestamp("2024-01-09")
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    # Second call starts from last date minus the overlap, not from scratch.
    assert fixture_fetcher.calls[-1][1] == "2024-01-04"
    assert con.execute("SELECT COUNT(*) FROM prices_daily").fetchone()[0] == 30


def test_upsert_replaces_corrected_rows(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    row = store.read_prices(con, ["AAA.NS"]).iloc[[0]].copy()
    row["close"] = row["high"]  # a source-side correction
    row["source"] = "yahoo"
    row["ingested_at"] = pd.Timestamp("2024-02-01")
    store.upsert_prices(con, row)
    df = store.read_prices(con, ["AAA.NS"])
    assert len(df) == 15
    assert df.iloc[0]["close"] == row["close"].iloc[0]


def test_quality_checks_pass_on_clean_data(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    results = {r.name: r for r in quality.run_checks(con, as_of=AS_OF)}
    assert all(r.passed for r in results.values()), results


def test_quality_empty_table_fails(con):
    results = {r.name: r for r in quality.run_checks(con, as_of=AS_OF)}
    assert results["schema"].passed
    assert not results["not_empty"].passed
    assert not results["freshness"].passed


def test_quality_detects_nulls_and_bad_ohlc(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    con.execute("UPDATE prices_daily SET close = NULL WHERE ticker='AAA.NS' AND date='2024-01-02'")
    con.execute("UPDATE prices_daily SET high = low - 1 WHERE ticker='BBB.NS' AND date='2024-01-03'")
    results = {r.name: r for r in quality.run_checks(con, as_of=AS_OF)}
    assert not results["nulls"].passed
    assert not results["ohlc_sanity"].passed


def test_quality_detects_duplicates():
    # The primary key prevents duplicates in prices_daily, so verify the check
    # itself on a table created without the constraint.
    import duckdb

    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE prices_daily (ticker VARCHAR, date DATE)")
    c.execute("INSERT INTO prices_daily VALUES ('X', '2024-01-01'), ('X', '2024-01-01')")
    assert not quality.check_duplicates(c).passed


def test_quality_detects_stale_ticker(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    r = quality.check_freshness(con, as_of=pd.Timestamp("2024-02-15"), max_business_days=4)
    assert not r.passed and "AAA.NS" in r.detail


def test_quality_detects_schema_drift():
    import duckdb

    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE prices_daily (ticker VARCHAR, date VARCHAR, close DOUBLE)")
    assert not quality.check_schema(c).passed


def test_coverage_warns_on_missing_ticker(con, fixture_fetcher):
    ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher)
    results = quality.run_checks(con, as_of=AS_OF, expected_tickers=TICKERS + ["GONE.NS"])
    cov = next(r for r in results if r.name == "coverage")
    assert not cov.passed and cov.severity == "warn" and "GONE.NS" in cov.detail
    assert quality.failed(results) == []


def test_ingest_drops_todays_partial_bar_before_1545_ist(con, fixture_fetcher):
    during = pd.Timestamp("2024-01-19 12:40", tz="Asia/Kolkata")  # session for the last fixture bar still open
    summary = ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher, now=during)
    assert summary["dropped_unfinished_today"] == 2
    assert con.execute("SELECT MAX(date) FROM prices_daily").fetchone()[0] < AS_OF.date()
    after = pd.Timestamp("2024-01-19 15:46", tz="Asia/Kolkata")
    assert ingest(con, TICKERS, default_start="2024-01-01", fetcher=fixture_fetcher, now=after)[
        "dropped_unfinished_today"] == 0
    assert con.execute("SELECT MAX(date) FROM prices_daily").fetchone()[0] == AS_OF.date()


def test_drop_unfinished_today_keeps_past_bars():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-18", "2024-01-19"])})
    kept, n = drop_unfinished_today(df, pd.Timestamp("2024-01-19 09:00", tz="Asia/Kolkata"))
    assert n == 1 and list(kept["date"]) == [pd.Timestamp("2024-01-18")]
