import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIXTURE = ROOT / "tests" / "fixtures" / "yahoo_daily_sample.csv"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Tests must never hit the network: any socket connect raises."""
    import socket

    def guard(*args, **kwargs):
        raise RuntimeError("network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture
def raw_fixture() -> pd.DataFrame:
    """Synthetic bars in yfinance's column layout (Date, Open, High, ...),
    two tickers x 15 business days starting 2024-01-01."""
    return pd.read_csv(FIXTURE)


@pytest.fixture
def fixture_fetcher(raw_fixture):
    """Offline stand-in for fetch_yahoo(): filters the fixture by ticker/date
    window the same way the real fetcher would. Records every call."""
    from src.etl.ingest import normalize_ohlcv

    calls = []

    def fetch(tickers, start, end=None):
        calls.append((tuple(tickers), start, end))
        frames = []
        for t in tickers:
            sub = raw_fixture[raw_fixture["Ticker"] == t].drop(columns="Ticker")
            sub = sub[pd.to_datetime(sub["Date"]) >= pd.Timestamp(start)]
            if end is not None:
                sub = sub[pd.to_datetime(sub["Date"]) < pd.Timestamp(end)]
            frames.append(normalize_ohlcv(sub.set_index("Date"), t))
        return pd.concat(frames, ignore_index=True)

    fetch.calls = calls
    return fetch


@pytest.fixture
def con():
    from src.etl import store

    c = store.connect(":memory:")
    yield c
    c.close()
