"""When was a call published, and does it count? (audit of 23 Dec 2026)

A call may only enter the headline live score if it was public before 09:15 IST on its first trading day.
Anything later is void: it stays in calls.csv and scores.csv untouched and is shown on the site, marked late,
but no headline number uses it.

`logged_at` in calls.csv is the clock of the machine that made the call, before it was public. The publish time is
kept separately in the append-only `publications` table (publications.csv on the `sensei-data` branch), one row per
signal date, written by scripts/publication.py:
    source 'push'    GitHub's server time right after the push that made the call public returned
    source 'commit'  committer time of the first commit on `sensei-data` that holds the call (dates from before the
                     push stamp existed, or a run whose second push failed)
    evidence         the Actions run URL or the commit hash, so anyone can check the time

Sessions come from the repo's own calendar: ^NSEI dates + src/data/nse_extra_sessions.json (src/data/clean.py), plus
any day on which at least half the stocks have a bar (the test audit/calendar_check.py uses, because yfinance's index
misses sessions). NSE holidays have no bar, so the deadline moves to the next real session. There is no list of
future holidays in the repo, so until that session has a bar a call is 'on_time' only if it was public before 09:15
on the very next calendar day, which no holiday can change; otherwise it is 'pending'.
"""

from __future__ import annotations

import pandas as pd

IST = "Asia/Kolkata"
OPEN_IST = pd.Timedelta(hours=9, minutes=15)
ON_TIME, LATE, PENDING, UNVERIFIED = "on_time", "late", "pending", "unverified"
RULE = ("A call counts in the headline live score only if it was public before 09:15 IST on its first trading day. "
        "Later calls are void: still shown, never counted.")


def sessions(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """NSE sessions in `bars` (ticker, date), all tickers including ^NSEI."""
    from src.data.clean import nse_extra_sessions, trading_calendar

    b = bars[["ticker", "date"]].assign(date=pd.to_datetime(bars["date"]))
    extra = [d for d in nse_extra_sessions() if d >= b["date"].min()]
    cal = trading_calendar(b, extra_sessions=extra)
    st = b[b["ticker"].str.endswith(".NS")]
    n = st.groupby("date")["ticker"].nunique()
    return cal.union(pd.DatetimeIndex(n[n >= st["ticker"].nunique() / 2].index)) if len(n) else cal


def session_open(day) -> pd.Timestamp:
    return (pd.Timestamp(day).normalize() + OPEN_IST).tz_localize(IST)


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def status(signal_date, published_at, cal: pd.DatetimeIndex) -> tuple[str, pd.Timestamp | None]:
    """(status, open of the first trading day after signal_date, None if that session is not known yet)."""
    day = pd.Timestamp(signal_date).normalize()
    i = cal.searchsorted(day, side="right")
    first = session_open(cal[i]) if i < len(cal) else None
    if published_at is None or pd.isna(published_at):
        return UNVERIFIED, first
    deadline = first if first is not None else session_open(day + pd.Timedelta(days=1))
    if _utc(published_at) < deadline:
        return ON_TIME, first
    return (LATE if first is not None else PENDING), first


def table(con, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per signal date: published_at, source, evidence, first_open, status, calls, scored."""
    d = con.execute("""SELECT c.signal_date, any_value(p.published_at) AS published_at, any_value(p.source) AS source,
                              any_value(p.evidence) AS evidence, count(*) AS calls, count(s.ticker) AS scored
                       FROM calls c LEFT JOIN publications p USING (signal_date)
                       LEFT JOIN scores s ON s.signal_date = c.signal_date AND s.ticker = c.ticker
                       GROUP BY c.signal_date ORDER BY c.signal_date""").fetchdf()
    st = [status(r.signal_date, r.published_at, cal) for r in d.itertuples()]
    d["status"] = [s for s, _ in st]
    d["first_open"] = [o for _, o in st]
    return d


def on_time_dates(tab: pd.DataFrame) -> set[pd.Timestamp]:
    return set(pd.to_datetime(tab.loc[tab["status"] == ON_TIME, "signal_date"]))


def _ist(t) -> str | None:
    return None if t is None or pd.isna(t) else _utc(t).tz_convert(IST).isoformat(timespec="seconds")


def site_rows(tab: pd.DataFrame) -> list[dict]:
    return [{"signal_date": str(pd.Timestamp(r.signal_date).date()), "published_at": _ist(r.published_at),
             "first_session_open": _ist(r.first_open), "status": r.status,
             "source": None if pd.isna(r.source) else r.source, "evidence": None if pd.isna(r.evidence) else r.evidence,
             "calls": int(r.calls), "scored": int(r.scored)} for r in tab.itertuples()]
