"""Sensei vs. analysts over the last 90 days, scored the same way for both.

A call enters at the first session open after its date (Sensei: the signal close; analysts: the headline's
publication date in IST), long for buy / bullish, short for sell / bearish (hold and neutral are left out).
Signed excess over N sessions = direction x (log(close at entry+N-1 / entry open) - the same for the
equal-weight universe). Only analyst calls collected within 2 days of publication count (pit_ok). Sensei calls that
were not public before that open (src/forecast/publication.py) are void and get their own "(void)" rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecast import publication

WINDOW_DAYS = 90
NS = (5, 21)


def _returns(bars: pd.DataFrame) -> tuple[dict, pd.DatetimeIndex]:
    o = bars.pivot(index="date", columns="ticker", values="open").sort_index()
    c = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    return {"open": o, "close": c}, o.index


def score(calls: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """calls: ticker, date (calendar date of the call), direction (+1/-1), group. Adds ex_<N> and matured_<N>."""
    px, cal = _returns(bars)
    out = calls.copy()
    for n in NS:
        ex, mat = [], []
        for _, r in calls.iterrows():
            i = cal.searchsorted(pd.Timestamp(r["date"]), side="right")  # first session after the call date
            j = i + n - 1
            if j >= len(cal) or r["ticker"] not in px["open"]:
                ex.append(np.nan)
                mat.append(False)
                continue
            o, c = px["open"].iloc[i], px["close"].iloc[j]
            uni = np.log(c / o).mean()
            s = float(np.log(c[r["ticker"]] / o[r["ticker"]]))
            ex.append(r["direction"] * (s - uni))
            mat.append(True)
        out[f"ex_{n}"], out[f"matured_{n}"] = ex, mat
    return out


def table(scored: pd.DataFrame) -> list[dict]:
    rows = []
    for g, d in scored.groupby("group"):
        r = {"group": g, "calls": int(len(d))}
        for n in NS:
            m = d[d[f"matured_{n}"]]
            r[f"matured_{n}"] = int(len(m))
            r[f"mean_excess_{n}"] = float(m[f"ex_{n}"].mean()) if len(m) else None
            r[f"hit_{n}"] = float((m[f"ex_{n}"] > 0).mean()) if len(m) else None
        rows.append(r)
    return rows


def build(ext_con, sensei_con, bars: pd.DataFrame, today: pd.Timestamp) -> dict:
    lo = (today - pd.Timedelta(days=WINDOW_DAYS)).date()
    a = ext_con.execute("""SELECT ticker, published, action FROM broker_calls
                           WHERE pit_ok AND action IN ('buy','sell') AND published >= ?""", [lo]).fetchdf()
    if len(a):
        a["date"] = (pd.to_datetime(a["published"]).dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
                     .dt.tz_localize(None).dt.normalize())
        a["direction"] = np.where(a["action"] == "buy", 1, -1)
        a["group"] = np.where(a["action"] == "buy", "Analysts: buy", "Analysts: sell")
    s = sensei_con.execute("""SELECT ticker, signal_date AS date, label FROM calls WHERE signal_date >= ?
                              AND label <> 'Neutral'""", [lo]).fetchdf()
    if len(s):
        bull = s["label"].str.contains("Bullish")
        s["direction"] = np.where(bull, 1, -1)
        s["group"] = np.where(bull, "Sensei: bullish", "Sensei: bearish")
        ok = pd.to_datetime(s["date"]).isin(publication.on_time_dates(publication.table(sensei_con, publication.sessions(bars))))
        s.loc[~ok, "group"] += " (not on time, void)"
    calls = pd.concat([x[["ticker", "date", "direction", "group"]] for x in (a, s) if len(x)], ignore_index=True) \
        if len(a) or len(s) else pd.DataFrame(columns=["ticker", "date", "direction", "group"])
    stocks = bars[bars["ticker"].str.endswith(".NS")]  # the index is only needed for the calendar
    sc = score(calls, stocks) if len(calls) else calls
    return {"window_days": WINDOW_DAYS, "from": str(lo), "to": str(today.date()), "rows": table(sc) if len(sc) else []}
