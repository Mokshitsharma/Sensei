"""Clean daily bars for modelling: one trading calendar, no gaps, no
unadjusted corporate-action cliffs.

- Calendar: the dates on which the NIFTY 50 index (^NSEI) printed. Stock rows
  on other dates (special sessions, bad rows) are dropped. `extra_sessions`
  adds NSE sessions that yfinance's ^NSEI series lacks (confirmed from NSE
  bhavcopy files by audit/calendar_check.py, listed in
  src/data/nse_extra_sessions.json); without them a label that spans one of
  those days covers h+1 sessions. Old pipelines keep the index-only calendar;
  the forecast engine (src/forecast) passes the extra sessions. Bars before the
  index's first date are dropped too; Yahoo's pre-2007 NSE data has known
  glitches (e.g. a bad 2005-07-28 bar on most tickers).
- Gaps: each ticker is reindexed onto the calendar from its first to its last
  bar; a missing day carries the previous close forward (open=high=low=close,
  volume=0) and is flagged `filled=True`.
- Corporate actions: Yahoo's auto-adjust covers splits and dividends but not
  demergers (e.g. Tata Motors on 2025-10-14, Bajaj Auto in 2008). A one-day
  drop larger than `max_drop` with no rebound is treated as unadjusted, and
  all earlier OHLC are scaled by the jump ratio (the same backward
  adjustment Yahoo uses for splits). Every feature and label is a ratio, so
  this changes no model input; it only removes a fake -40% "return".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]


@dataclass(frozen=True)
class Adjustment:
    ticker: str
    date: pd.Timestamp
    ratio: float


def nse_extra_sessions() -> list[pd.Timestamp]:
    """NSE sessions missing from yfinance's ^NSEI (src/data/nse_extra_sessions.json)."""
    import json
    from pathlib import Path

    f = Path(__file__).with_name("nse_extra_sessions.json")
    return [pd.Timestamp(d) for d in json.loads(f.read_text())["sessions"]] if f.exists() else []


def trading_calendar(prices: pd.DataFrame, index_ticker: str = "^NSEI",
                     extra_sessions: list | None = None) -> pd.DatetimeIndex:
    dates = prices.loc[prices["ticker"] == index_ticker, "date"]
    if dates.empty:
        raise ValueError(f"no {index_ticker} rows: cannot build the trading calendar")
    d = pd.to_datetime(dates).unique()
    if extra_sessions:
        lo = d.min()
        d = np.union1d(d, [x for x in pd.to_datetime(extra_sessions) if x >= lo])
    return pd.DatetimeIndex(sorted(d))


def _fill_gaps(g: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    g = g.set_index("date").sort_index()
    days = cal[(cal >= g.index.min()) & (cal <= g.index.max())]
    g = g.reindex(days)
    filled = g["close"].isna()
    g["close"] = g["close"].ffill()
    for c in ("open", "high", "low"):
        g[c] = g[c].fillna(g["close"])
    g["volume"] = g["volume"].fillna(0.0)
    g["filled"] = filled.values
    return g.rename_axis("date").reset_index()


def _adjust_cliffs(g: pd.DataFrame, ticker: str, max_drop: float, rebound_days: int):
    adjustments = []
    close = g["close"].to_numpy(dtype=float).copy()
    r = close[1:] / close[:-1] - 1.0
    for i in np.where(r < -max_drop)[0]:
        j = i + 1  # first row after the cliff
        after = close[j: j + rebound_days + 1]
        if after.size and after.max() > close[i] * (1 - max_drop / 2):
            continue  # price bounced back: a bad print, not a corporate action
        ratio = close[j] / close[i]
        g.loc[: i, PRICE_COLS] = g.loc[: i, PRICE_COLS] * ratio
        close[: i + 1] *= ratio
        adjustments.append(Adjustment(ticker, pd.Timestamp(g.loc[j, "date"]), float(ratio)))
    return g, adjustments


def clean_prices(
    prices: pd.DataFrame,
    index_ticker: str = "^NSEI",
    max_drop: float = 0.30,
    rebound_days: int = 5,
    extra_sessions: list | None = None,
) -> tuple[pd.DataFrame, list[Adjustment]]:
    """Return (clean long-format bars, list of corporate-action adjustments).
    The index itself is gap-filled (previous close, filled=True) on an extra session."""
    cal = trading_calendar(prices, index_ticker, extra_sessions)
    df = prices[prices["date"].isin(cal)]
    frames, adjustments = [], []
    for t, g in df.groupby("ticker", sort=True):
        g = _fill_gaps(g.drop(columns=["ticker"]), cal)
        if t != index_ticker:
            g, adj = _adjust_cliffs(g, t, max_drop, rebound_days)
            adjustments.extend(adj)
        g.insert(0, "ticker", t)
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    return out[["ticker", "date", "open", "high", "low", "close", "volume", "filled"]], adjustments
