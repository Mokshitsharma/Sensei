# src/data/providers/yahoo.py

import yfinance as yf
import pandas as pd

from src.data.providers.base import PriceProvider
from src.security import outbound
from src.utils.data import sanitize_ohlcv

_PERIOD_DAYS = {"6mo": 183, "1y": 366, "2y": 731, "5y": 1827}


def _warehouse_fallback(symbol: str, period: str) -> pd.DataFrame:
    try:
        from src.etl import store

        if not store.DEFAULT_DB_PATH.exists():
            return pd.DataFrame()
        start = (pd.Timestamp.today() - pd.Timedelta(days=_PERIOD_DAYS.get(period, 366))).date()
        con = store.connect(store.DEFAULT_DB_PATH)
        try:
            df = store.read_prices(con, [symbol], start=str(start))
        finally:
            con.close()
        return df.drop(columns=["ticker"], errors="ignore").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


class YahooProvider(PriceProvider):

    def fetch_daily_ohlcv(self, symbol: str, period: str = "1y") -> pd.DataFrame:
        try:
            df = outbound.guard(
                "yahoo", yf.download, symbol, period=period, progress=False, timeout=10,
            )
        except Exception:
            df = pd.DataFrame()

        if df is None or df.empty:
            # Graceful degradation: serve the last ingested bars from the
            # DuckDB warehouse (possibly stale) when Yahoo is down/limited.
            return _warehouse_fallback(symbol, period)

        df = df.reset_index()
        return sanitize_ohlcv(df)

    def fetch_intraday_ohlcv(
        self,
        symbol: str,
        interval: str = "15m",
        lookback_days: int = 5,
    ) -> pd.DataFrame:
        if lookback_days <= 5:
            period = "5d"
        elif lookback_days <= 30:
            period = "1mo"
        elif lookback_days <= 60:
            period = "2mo"
        else:
            period = "5d"

        try:
            df = outbound.guard(
                "yahoo", yf.download, symbol, interval=interval, period=period,
                progress=False, timeout=10,
            )
        except Exception:
            return pd.DataFrame()

        if df is None or df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        df = sanitize_ohlcv(df)
        return df.rename(columns={"datetime": "date"})
