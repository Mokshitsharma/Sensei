"""Live-signal log in DuckDB and the outcome-filling job (synthetic prices)."""

import datetime as dt

import pandas as pd
import pytest

from src.etl import signal_log, store


@pytest.fixture
def cons():
    s = signal_log.connect(":memory:")
    m = store.connect(":memory:")
    yield s, m
    s.close()
    m.close()


def _prices(m, ticker, closes, start="2026-01-05"):
    dates = pd.bdate_range(start, periods=len(closes))
    df = pd.DataFrame({"ticker": ticker, "date": dates, "open": closes, "high": closes, "low": closes,
                       "close": closes, "volume": 1.0, "source": "synthetic", "ingested_at": pd.Timestamp("2026-01-01")})
    store.upsert_prices(m, df)
    return dates


def test_record_is_idempotent_per_bar_and_version(cons):
    s, _ = cons
    kw = dict(ticker="HDFCBANK.NS", as_of_date="2026-01-05", signal="BUY", confidence=0.6, score=3.0, price=100.0)
    assert signal_log.record_signal(s, version="v1", **kw)
    assert not signal_log.record_signal(s, version="v1", **kw)  # same bar + model: ignored
    assert signal_log.record_signal(s, version="v2", **kw)  # new model version: new row
    assert s.execute("SELECT COUNT(*) FROM signal_log").fetchone()[0] == 2
    with pytest.raises(ValueError):
        signal_log.record_signal(s, version="v1", **{**kw, "signal": "MAYBE"})


def test_fill_outcomes_waits_for_horizon_then_fills(cons):
    s, m = cons
    dates = _prices(m, "AAA.NS", [100, 101, 102, 103, 104])  # only 4 bars after the signal
    signal_log.record_signal(s, ticker="AAA.NS", as_of_date=dates[0], signal="BUY", confidence=0.5,
                             score=2, price=100.0, version="v1")
    signal_log.record_signal(s, ticker="AAA.NS", as_of_date=dates[0], signal="SELL", confidence=0.5,
                             score=-2, price=100.0, version="v2")
    assert signal_log.fill_outcomes(s, m) == 0  # horizon (5 bars) not reached
    _prices(m, "AAA.NS", [100, 101, 102, 103, 104, 110])
    assert signal_log.fill_outcomes(s, m, now=dt.datetime(2026, 2, 1)) == 2
    rows = s.execute("SELECT model_version, outcome_date, realised_return, correct FROM signal_log "
                     "ORDER BY model_version").fetchall()
    assert rows[0][1] == dates[0].date() + dt.timedelta(days=7)  # 5th business day after Mon -> next Mon
    assert rows[0][2] == pytest.approx(0.10)
    assert rows[0][3] is True and rows[1][3] is False
    assert signal_log.fill_outcomes(s, m) == 0  # already filled
    summ = signal_log.summary(s)
    assert summ == {"signals": 2, "filled": 2, "directional_hit_rate": 0.5}


def test_hold_has_no_correctness_and_missing_ticker_skipped(cons):
    s, m = cons
    dates = _prices(m, "BBB.NS", [50, 50, 50, 50, 50, 55, 56])
    signal_log.record_signal(s, ticker="BBB.NS", as_of_date=dates[0], signal="HOLD", confidence=0.1,
                             score=0, price=None, version="v1")
    signal_log.record_signal(s, ticker="NOPE.NS", as_of_date=dates[0], signal="BUY", confidence=0.1,
                             score=2, price=1.0, version="v1")
    assert signal_log.fill_outcomes(s, m) == 1
    r = s.execute("SELECT realised_return, correct FROM signal_log WHERE ticker = 'BBB.NS'").fetchone()
    assert r[0] == pytest.approx(0.10) and r[1] is None


def test_backtest_metrics_store(cons):
    s, _ = cons
    n = signal_log.store_backtest_metrics(s, "run1", {"rf.sharpe": {"value": 0.5, "ci_low": 0.1, "ci_high": 0.9, "n": 10}})
    assert n == 1
    assert s.execute("SELECT value, n FROM backtest_metrics").fetchone() == (0.5, 10)


def test_model_version_is_stable():
    assert signal_log.model_version() == signal_log.model_version()
    assert len(signal_log.model_version()) == 12
