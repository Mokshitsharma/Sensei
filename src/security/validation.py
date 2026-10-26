"""Input validation shared by the API and the Streamlit app."""

from __future__ import annotations

import re

# NSE/BSE tickers as used in this repo: e.g. HDFCBANK.NS, M&M.NS, BAJAJ-AUTO.NS, ^NSEI
TICKER_RE = re.compile(r"^\^?[A-Z0-9][A-Z0-9&\-]{0,19}(\.(NS|BO))?$")
TIMEFRAMES = {"6mo", "1y", "2y", "5y"}
SETUP_MODES = {"swing", "intraday"}
MAX_TRADE_QTY = 1_000_000


def is_valid_ticker(ticker: object, allowlist) -> bool:
    return isinstance(ticker, str) and len(ticker) <= 24 and bool(TICKER_RE.match(ticker)) and ticker in allowlist
