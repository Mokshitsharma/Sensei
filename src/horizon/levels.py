"""Support / resistance levels, built bar by bar so every level is point-in-time.

Rules (one ticker, daily bars):
- Pivot: day t is a swing high if its high is the max of highs over
  [t-w, t+w]; a swing low likewise on lows. It can only be known after day
  t+w closes, so the level's `first_seen` is the date of bar t+w.
- Clustering: a new pivot within `tol` (relative) of an active level merges
  into it: touches += 1, price = touch-weighted mean, last_touched = the
  confirmation date. Otherwise it starts a new level (touches = 1).
- Breaks: a level whose side flips by more than `brk` on a close (a level
  below the previous close is support; one above is resistance) becomes
  inactive on that date (`broken_on`). Levels untouched for `max_age`
  trading days also go inactive.
- `update(state, window)` processes exactly one new bar given the last
  2w+1 bars, so the nightly job is incremental; `build()` just calls it
  for every bar, so history and nightly updates share one code path.

Features at date t use the state after bar t: distance to the nearest active
support below / resistance above the close (as a fraction of the close) and
their touch counts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

W = 5          # pivot half-window (trading days)
TOL = 0.015    # cluster tolerance
BRK = 0.03     # close beyond level by this much = broken
MAX_AGE = 504  # trading days without a touch -> inactive

LEVEL_FEATURES = ["dist_support", "dist_resistance", "support_strength", "resistance_strength"]


@dataclass
class Level:
    level_id: int
    level: float
    origin: str            # "high" or "low" pivot that created it
    touches: int
    first_seen: pd.Timestamp
    last_touched: pd.Timestamp
    last_touched_i: int
    active: bool = True
    broken_on: pd.Timestamp | None = None


@dataclass
class LevelState:
    ticker: str
    levels: list[Level] = field(default_factory=list)
    next_id: int = 0
    n_bars: int = 0          # bars processed so far
    last_date: pd.Timestamp | None = None
    prev_close: float | None = None


def _add_pivot(st: LevelState, price: float, origin: str, seen: pd.Timestamp, i: int) -> None:
    for lv in st.levels:
        if lv.active and abs(lv.level / price - 1) <= TOL:
            lv.level = (lv.level * lv.touches + price) / (lv.touches + 1)
            lv.touches += 1
            lv.last_touched, lv.last_touched_i = seen, i
            return
    st.levels.append(Level(st.next_id, float(price), origin, 1, seen, seen, i))
    st.next_id += 1


def _step(st: LevelState, date: pd.Timestamp, close: float, hi: np.ndarray, lo: np.ndarray) -> LevelState:
    """One new bar. hi/lo: the last up-to-2W+1 highs/lows ending at this bar."""
    i = st.n_bars
    # 1) breaks and expiry, judged on today's close against the previous side
    if st.prev_close is not None:
        for lv in st.levels:
            if not lv.active:
                continue
            was_support = lv.level < st.prev_close
            if (was_support and close < lv.level * (1 - BRK)) or (not was_support and close > lv.level * (1 + BRK)):
                lv.active, lv.broken_on = False, date
            elif i - lv.last_touched_i > MAX_AGE:
                lv.active, lv.broken_on = False, date
    # 2) the pivot at t-W is confirmed today (needs W bars after it)
    if len(hi) >= 2 * W + 1:
        hi, lo = hi[-(2 * W + 1):], lo[-(2 * W + 1):]
        if hi[W] >= hi.max():
            _add_pivot(st, float(hi[W]), "high", date, i)
        if lo[W] <= lo.min():
            _add_pivot(st, float(lo[W]), "low", date, i)
    st.n_bars += 1
    st.last_date, st.prev_close = date, close
    return st


def update(st: LevelState, window: pd.DataFrame) -> LevelState:
    """Nightly incremental step: process the last row of `window` (the new
    bar). `window` = the most recent bars in date order (>= 2W+1 when available)."""
    bar = window.iloc[-1]
    return _step(st, pd.Timestamp(bar["date"]), float(bar["close"]),
                 window["high"].to_numpy(float), window["low"].to_numpy(float))


def features(st: LevelState, close: float) -> dict:
    act = [lv for lv in st.levels if lv.active]
    below = [lv for lv in act if lv.level < close]
    above = [lv for lv in act if lv.level > close]
    s = max(below, key=lambda lv: lv.level) if below else None
    r = min(above, key=lambda lv: lv.level) if above else None
    return {
        "dist_support": (close - s.level) / close if s else np.nan,
        "dist_resistance": (r.level - close) / close if r else np.nan,
        "support_strength": float(s.touches) if s else np.nan,
        "resistance_strength": float(r.touches) if r else np.nan,
        "support_level": s.level if s else np.nan,
        "resistance_level": r.level if r else np.nan,
        "next_resistance_level": (sorted(lv.level for lv in above)[1] if len(above) > 1 else np.nan),
    }


def build(bars: pd.DataFrame, ticker: str) -> tuple[LevelState, pd.DataFrame]:
    """Run update() over one ticker's whole history. Returns the final state
    and a per-date frame of point-in-time level features."""
    g = bars.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(g["date"]).tolist()
    hi, lo, cl = (g[c].to_numpy(float) for c in ("high", "low", "close"))
    st = LevelState(ticker)
    rows = []
    for k in range(len(g)):
        a = max(0, k - 2 * W)
        _step(st, dates[k], cl[k], hi[a: k + 1], lo[a: k + 1])
        rows.append(features(st, cl[k]))
    out = pd.DataFrame(rows)
    out.insert(0, "date", dates)
    out.insert(0, "ticker", ticker)
    return st, out


def build_all(bars: pd.DataFrame, index_ticker: str = "^NSEI") -> tuple[dict[str, LevelState], pd.DataFrame]:
    states, frames = {}, []
    for t, g in bars[bars["ticker"] != index_ticker].groupby("ticker"):
        st, f = build(g[["date", "high", "low", "close"]], t)
        states[t] = st
        frames.append(f)
    return states, pd.concat(frames, ignore_index=True)


def state_rows(st: LevelState) -> pd.DataFrame:
    rows = [{"ticker": st.ticker, **{k: v for k, v in asdict(lv).items() if k != "last_touched_i"},
             "last_touched_i": lv.last_touched_i} for lv in st.levels]
    return pd.DataFrame(rows)


def levels_as_of(table: pd.DataFrame, ticker: str, T) -> pd.DataFrame:
    """Point-in-time view of a stored levels table: levels first seen on or
    before T and not broken by T. (Touch counts in the table are the latest
    ones; use the build() features for exact historical strengths.)"""
    T = pd.Timestamp(T)
    t = table[(table["ticker"] == ticker) & (pd.to_datetime(table["first_seen"]) <= T)]
    broken = pd.to_datetime(t["broken_on"])
    return t[broken.isna() | (broken > T)]
