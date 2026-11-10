"""Price cleaning: trading calendar, gap fill, demerger back-adjustment
(SYNTHETIC data)."""

import numpy as np
import pandas as pd
import pytest

from src.data.clean import clean_prices, trading_calendar
from src.etl import store


def _bars(ticker, dates, close):
    close = np.asarray(close, dtype=float)
    return pd.DataFrame({"ticker": ticker, "date": pd.to_datetime(dates), "open": close,
                         "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": 1e6})


@pytest.fixture
def raw():
    days = pd.bdate_range("2020-01-01", periods=30)
    idx = _bars("^NSEI", days, np.linspace(100, 110, 30))
    # stock: missing day 10, a 50% demerger cliff at day 20, an extra
    # non-calendar date, and a bar before the index existed
    px = np.full(30, 200.0)
    px[20:] = 100.0
    s = _bars("AAA.NS", days, px).drop(index=10)
    extra = _bars("AAA.NS", [pd.Timestamp("2019-12-01"), pd.Timestamp("2020-01-04")], [999, 999])
    return pd.concat([idx, s, extra], ignore_index=True)


def test_calendar_is_index_dates(raw):
    cal = trading_calendar(raw)
    assert len(cal) == 30 and cal[0] == pd.Timestamp("2020-01-01")


def test_clean_drops_off_calendar_rows_and_fills_gaps(raw):
    out, _ = clean_prices(raw)
    a = out[out.ticker == "AAA.NS"].reset_index(drop=True)
    assert len(a) == 30  # gap filled, 2 off-calendar rows dropped
    assert a.loc[10, "filled"] and a.loc[10, "volume"] == 0
    assert a.loc[10, "close"] == a.loc[9, "close"]


def test_demerger_cliff_is_back_adjusted(raw):
    out, adj = clean_prices(raw)
    a = out[out.ticker == "AAA.NS"].reset_index(drop=True)
    assert len(adj) == 1 and adj[0].ratio == pytest.approx(0.5)
    assert a["close"].pct_change().abs().max() < 1e-12  # no fake -50% return left
    assert a.loc[29, "close"] == 100.0  # latest prices untouched


def test_bad_print_that_rebounds_is_not_adjusted(raw):
    px = np.full(30, 200.0)
    px[15] = 50.0  # one-day glitch
    raw = pd.concat([raw[raw.ticker == "^NSEI"],
                     _bars("BBB.NS", pd.bdate_range("2020-01-01", periods=30), px)])
    _, adj = clean_prices(raw)
    assert adj == []


def test_parquet_roundtrip_matches_duckdb(tmp_path, raw):
    con = store.connect(":memory:")
    raw = raw.assign(source="test", ingested_at=pd.Timestamp("2020-02-01"))
    store.upsert_prices(con, raw)
    p = tmp_path / "p.parquet"
    store.export_parquet(con, p)
    a = store.read_prices(con, ["AAA.NS"], start="2020-01-05", end="2020-01-20")
    b = store.read_prices_parquet(p, ["AAA.NS"], start="2020-01-05", end="2020-01-20")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b, check_dtype=False)
