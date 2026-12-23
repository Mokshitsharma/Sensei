"""State (CSV on the `sensei-data` branch), site JSON export and message texts.

State dir = SENSEI_STATE (cloud: a checkout of the `sensei-data` branch; local default SENSEI_HOME/state):
    calls.csv, scores.csv                 Sensei calls and their scores (append-only through DuckDB)
    publications.csv                      when each day's calls became public (scripts/publication.py)
    external/<table>.csv                  external collectors
    bot/state.json                        Telegram offset + watchlist
    bot/approvals.json, bot/pending.json  pre-registration approvals (one tap) and open requests
    site/*.json                           data the site and the bot read
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import paths

DISCLAIMER = ("Educational research, not investment advice. Distributing stock recommendations in India may "
              "require SEBI Research Analyst registration.")
TABLES = {"calls": ["calls", "scores", "publications"], "external": ["headlines", "broker_calls", "nse_deals", "collect_log"]}


def state_dir() -> Path:
    d = Path(os.environ["SENSEI_STATE"]) if os.environ.get("SENSEI_STATE") else paths.home() / "state"
    for sub in ("", "external", "bot", "site"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def _csv(name: str) -> Path:
    d = state_dir()
    return d / f"{name}.csv" if name in TABLES["calls"] else d / "external" / f"{name}.csv"


def load_state(calls_con, ext_con) -> dict:
    """Fill empty DuckDB tables from the state CSVs (cloud runs start with empty databases)."""
    n = {}
    for con, names in ((calls_con, TABLES["calls"]), (ext_con, TABLES["external"])):
        for t in names:
            f = _csv(t)
            have = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # nosec B608
            if f.exists() and not have and f.stat().st_size > 0:
                con.execute(f"INSERT INTO {t} SELECT * FROM read_csv_auto(?, header=true)", [str(f)])  # nosec B608
            n[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # nosec B608
    return n


def dump_state(calls_con, ext_con) -> None:
    for con, names in ((calls_con, TABLES["calls"]), (ext_con, TABLES["external"])):
        for t in names:
            con.execute(f"COPY (SELECT * FROM {t} ORDER BY ALL) TO '{_csv(t).as_posix()}' (HEADER, DELIMITER ',')")  # nosec B608


def bot_state() -> dict:
    f = state_dir() / "bot" / "state.json"
    return json.loads(f.read_text()) if f.exists() else {"offset": None, "watchlist": []}


def save_bot_state(s: dict) -> None:
    (state_dir() / "bot" / "state.json").write_text(json.dumps(s, indent=1))


def write_site(name: str, obj) -> None:
    (state_dir() / "site" / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))


def read_site(name: str, default=None):
    f = state_dir() / "site" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else default


# ------------------------------------------------------------------ site data

def _by_label(d: pd.DataFrame) -> list[dict]:
    return [{"label": lab, "n": int(len(g)), "target_first": float((g["outcome"] == "target").mean()),
             "stop_first": float((g["outcome"] == "stop").mean()), "mean_net": float(g["net"].mean()),
             "hit_up": float(g["hit_up"].mean())} for lab, g in d.groupby("label")]


def scorecard(calls_con, pubs: pd.DataFrame) -> dict:
    """pubs: src.forecast.publication.table(). The headline (scored, by_label, by_stock, calibration) uses only calls
    that were public before their first session opened; every other scored call is reported under `excluded`."""
    from src.forecast import publication

    d = calls_con.execute("""SELECT c.signal_date, c.label, c.ticker, c.p_up, c.p_tb, s.outcome, s.net, s.hit_up
                             FROM calls c JOIN scores s USING (signal_date, ticker)""").fetchdf()
    ok = pd.to_datetime(d["signal_date"]).isin(publication.on_time_dates(pubs))
    late, d = d[~ok], d[ok]
    dates = publication.site_rows(pubs[pubs["scored"] > 0])
    out = {"scored": int(len(d)), "by_label": [], "by_stock": [], "calibration_p_up": [], "disclaimer": DISCLAIMER,
           "rule": publication.RULE, "scored_dates": len(dates),
           "on_time_dates": sum(r["status"] == publication.ON_TIME for r in dates),
           "excluded": {"scored": int(len(late)), "by_label": _by_label(late)}, "dates": dates}
    if d.empty:
        return out
    out["by_label"] = _by_label(d)
    for t, g in d.groupby("ticker"):
        out["by_stock"].append({"ticker": t, "n": int(len(g)), "target_first": float((g["outcome"] == "target").mean()),
                                "mean_net": float(g["net"].mean())})
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(d["p_up"], bins[1:-1]), 0, 9)
    for b in range(10):
        m = idx == b
        if m.any():
            out["calibration_p_up"].append({"bin": f"{bins[b]:.1f}-{bins[b + 1]:.1f}", "n": int(m.sum()),
                                            "mean_p": float(d.loc[m, "p_up"].mean()),
                                            "hit_rate": float(d.loc[m, "hit_up"].mean())})
    return out


def alerts(calls_con, day, pubs: pd.DataFrame) -> list[dict]:
    """Calls whose target or stop was hit on `day` (end-of-day data), with their publication status."""
    d = calls_con.execute("""SELECT c.ticker, c.label, c.signal_date, c.target, c.stop, s.outcome, s.net
                             FROM calls c JOIN scores s USING (signal_date, ticker)
                             WHERE s.exit_date = ? AND s.outcome IN ('target','stop')""", [day]).fetchdf()
    d["status"] = pd.to_datetime(d["signal_date"]).map(pubs.assign(k=pd.to_datetime(pubs["signal_date"])).set_index("k")["status"])
    return d.to_dict("records")


# ------------------------------------------------------------------ messages

def _name(t: str) -> str:
    return t.replace(".NS", "")


def _rs(x) -> str:
    return f"₹{x:,.2f}"


def stock_text(card: dict) -> str:
    l5 = [x for x in card.get("ladder", []) if x["h"] == 5 and x["p"] is not None]
    up = ", ".join(f"{_rs(x['price'])} ({x['p']:.0%})" for x in l5 if x["side"] == "up")
    dn = ", ".join(f"{_rs(x['price'])} ({x['p']:.0%})" for x in l5 if x["side"] == "dn")
    tr = card.get("track_record_cv") or {}
    lines = [f"{_name(card['ticker'])}: {card['label']} (strength {card['strength']}/5), close {_rs(card['close'])} on {card['signal_date']}",
             f"5-day upside: {up}", f"5-day downside: {dn}",
             f"Stop {_rs(card['stop'])}; P(target before stop) {card['p_tb']:.0%}; reward:risk {card['reward_risk']:.2f}"
             if card.get("reward_risk") else f"Stop {_rs(card['stop'])}; P(target before stop) {card['p_tb']:.0%}",
             "Why: " + "; ".join(card.get("reasons", []))]
    if tr:
        lines.append(f"Track record (CV, this stock and label): {int(tr['n'])} calls, worked {tr['worked']:.0%}, "
                     f"mean excess {tr['mean_excess']:+.2%}")
    from src.forecast.signals import label_note, rr_note

    lines.append(card.get("label_note") or label_note(card["label"]))
    note = card.get("rr_note") or rr_note(card.get("reward_risk"))
    if note:
        lines.append(note)
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def top_text(cards: list[dict], n: int = 5) -> str:
    s = sorted(cards, key=lambda c: c["S"], reverse=True)
    bull = [c for c in s if "Bullish" in c["label"]][:n]
    bear = [c for c in reversed(s) if "Bearish" in c["label"]][:n]
    f = lambda c: f"{_name(c['ticker'])} {c['label']} {c['strength']}/5, P(up 1σ) {c['p_up']:.0%}"  # noqa: E731
    from src.forecast.signals import LEGEND

    return ("Top bullish (likely to beat the others):\n" + "\n".join(f"  {f(c)}" for c in bull)
            + "\nTop bearish (likely to lag the others, not necessarily fall):\n"
            + "\n".join(f"  {f(c)}" for c in bear) + "\n" + LEGEND)


def brief_text(latest: dict, prev: dict | None, watchlist: list[str], score: dict) -> str:
    cards = latest.get("stocks", [])
    lines = [f"Sensei morning brief, calls from the close of {latest.get('asof')}", "", top_text(cards)]
    if watchlist and prev:
        old = {c["ticker"]: c["label"] for c in prev.get("stocks", [])}
        ch = [f"  {_name(c['ticker'])}: {old.get(c['ticker'], '?')} -> {c['label']}" for c in cards
              if c["ticker"] in watchlist and old.get(c["ticker"]) != c["label"]]
        lines += ["", "Watchlist changes:" if ch else "Watchlist: no label changes."] + ch
    y = score.get("yesterday") or []
    if y:
        lines += ["", f"Yesterday's scored calls: {len(y)}: " + ", ".join(
            f"{_name(r['ticker'])} {r['outcome']} {r['net']:+.2%}" for r in y[:10])]
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def alerts_text(rows: list[dict], day) -> str:
    if not rows:
        return ""
    return (f"Sensei end-of-day alerts {day}:\n" + "\n".join(
        f"  {_name(r['ticker'])} ({r['label']}, called {r['signal_date']}): {'TARGET ' + _rs(r['target']) if r['outcome'] == 'target' else 'STOP ' + _rs(r['stop'])} hit, net {r['net']:+.2%}"
        + (" (void: published after the open)" if r.get("status") == "late" else "")
        for r in rows) + "\n" + DISCLAIMER)
