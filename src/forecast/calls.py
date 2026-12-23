"""Saved calls (DuckDB), automatic scoring and the calibration monitor.

DB: SENSEI_HOME/data/forecast_calls.duckdb
  calls   one row per (signal_date, ticker): label, strength, close, stop, primary target, probabilities,
          ladder (JSON), reasons (JSON), model fingerprint, logged_at. Append-only; a second run for the
          same signal_date is refused.
  scores  one row per (signal_date, ticker, h): outcome when the horizon ends: 'target' / 'stop' / 'timeout',
          gross and net trade return (long from the next open; 0.15% per side), touch flags.
  publications  one row per signal_date: when the calls became public (src/forecast/publication.py).

Scoring uses the same rules as the labels (src/forecast/labels.py): levels fixed from the signal close,
path from the next session's open, a day touching both barriers is a stop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import paths

COST = 0.0015
DB_NAME = "forecast_calls.duckdb"

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
  signal_date DATE, ticker VARCHAR, h INTEGER, label VARCHAR, strength INTEGER, S DOUBLE,
  close DOUBLE, target DOUBLE, stop DOUBLE, down_level DOUBLE,
  p_up DOUBLE, p_dn DOUBLE, p_tb DOUBLE, reward_risk DOUBLE,
  ladder VARCHAR, reasons VARCHAR, track VARCHAR, model_id VARCHAR, logged_at TIMESTAMP,
  PRIMARY KEY (signal_date, ticker));
CREATE TABLE IF NOT EXISTS scores (
  signal_date DATE, ticker VARCHAR, h INTEGER, outcome VARCHAR, exit_date DATE,
  gross DOUBLE, net DOUBLE, hit_up BOOLEAN, hit_dn BOOLEAN, scored_at TIMESTAMP,
  PRIMARY KEY (signal_date, ticker));
CREATE TABLE IF NOT EXISTS publications (
  signal_date DATE PRIMARY KEY, published_at TIMESTAMP, source VARCHAR, evidence VARCHAR);
"""


def db_path() -> Path:
    return paths.data_dir() / DB_NAME


def connect(path: Path | None = None):
    import duckdb

    con = duckdb.connect(str(path or db_path()))
    con.execute(SCHEMA)
    return con


def save_calls(con, calls: pd.DataFrame) -> int:
    signal_date = calls["signal_date"].iloc[0]
    n = con.execute("SELECT count(*) FROM calls WHERE signal_date = ?", [signal_date]).fetchone()[0]
    if n:
        print(f"calls for {signal_date} already saved ({n}); refusing to overwrite")
        return 0
    con.register("new_calls", calls)
    con.execute("INSERT INTO calls SELECT * FROM new_calls")
    con.unregister("new_calls")
    return len(calls)


def score_trade(path: pd.DataFrame, close: float, target: float, stop: float) -> dict:
    """path: the h sessions after the signal day (open/high/low/close). Long from the first open."""
    o0 = float(path["open"].iloc[0])
    for _, b in path.iterrows():
        o, hi, lo = float(b["open"]), float(b["high"]), float(b["low"])
        if o >= target:
            return {"outcome": "target", "exit_px": o, "exit_date": b["date"]}
        if o <= stop:
            return {"outcome": "stop", "exit_px": o, "exit_date": b["date"]}
        if lo <= stop:  # both touched the same day counts as the stop
            return {"outcome": "stop", "exit_px": stop, "exit_date": b["date"]}
        if hi >= target:
            return {"outcome": "target", "exit_px": target, "exit_date": b["date"]}
    last = path.iloc[-1]
    return {"outcome": "timeout", "exit_px": float(last["close"]), "exit_date": last["date"], "entry": o0}


def score_matured(con, bars: pd.DataFrame, now: pd.Timestamp | None = None) -> int:
    """Score every saved call whose h sessions have all printed in `bars` (ticker, date, OHLC)."""
    todo = con.execute("""SELECT c.* FROM calls c LEFT JOIN scores s USING (signal_date, ticker)
                          WHERE s.signal_date IS NULL""").fetchdf()
    if todo.empty:
        return 0
    bars = bars.sort_values(["ticker", "date"])
    ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    ts = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts
    rows = []
    for _, c in todo.iterrows():
        b = bars[(bars["ticker"] == c["ticker"]) & (bars["date"] > pd.Timestamp(c["signal_date"]))].head(int(c["h"]))
        if len(b) < int(c["h"]):
            continue
        r = score_trade(b, c["close"], c["target"], c["stop"])
        entry = float(b["open"].iloc[0])
        gross = float(np.log(r["exit_px"] / entry))
        rows.append({"signal_date": c["signal_date"], "ticker": c["ticker"], "h": int(c["h"]), "outcome": r["outcome"],
                     "exit_date": pd.Timestamp(r["exit_date"]).date(), "gross": gross, "net": gross - 2 * COST,
                     "hit_up": bool(b["high"].max() >= c["target"]), "hit_dn": bool(b["low"].min() <= c["down_level"]),
                     "scored_at": ts})
    if rows:
        df = pd.DataFrame(rows)
        con.register("new_scores", df)
        con.execute("INSERT INTO scores SELECT * FROM new_scores")
        con.unregister("new_scores")
    return len(rows)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index of a probability distribution (equal-width bins on [0, 1])."""
    e = np.histogram(expected, bins=bins, range=(0, 1))[0] / max(len(expected), 1)
    a = np.histogram(actual, bins=bins, range=(0, 1))[0] / max(len(actual), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def monitor(con, cv_probs: dict[str, np.ndarray], min_n: int = 50) -> dict:
    """Live calibration check. cv_probs: CV OOF probabilities per column (reference distribution).
    Flags: ECE > 0.05 on >= min_n scored calls, or PSI > 0.25 of the live probabilities vs CV."""
    from src.forecast import calib

    d = con.execute("""SELECT c.p_up, c.p_dn, c.p_tb, s.hit_up, s.hit_dn, s.outcome
                       FROM calls c JOIN scores s USING (signal_date, ticker)""").fetchdf()
    live = con.execute("SELECT p_up, p_dn, p_tb FROM calls").fetchdf()
    out = {"scored": int(len(d)), "checks": {}}
    pairs = {"p_up": ("hit_up", None), "p_dn": ("hit_dn", None), "p_tb": ("outcome", "target")}
    for col, (ycol, val) in pairs.items():
        c = {"psi": psi(cv_probs[col], live[col].dropna().to_numpy()) if len(live) else None}
        if len(d) >= min_n:
            y = (d[ycol] == val).astype(float) if val else d[ycol].astype(float)
            c["ece"] = calib.ece(d[col].to_numpy(), y.to_numpy())
            c["mean_p"], c["hit_rate"] = float(d[col].mean()), float(y.mean())
        c["flag"] = bool((c.get("ece") or 0) > 0.05 or (c["psi"] or 0) > 0.25)
        out["checks"][col] = c
    out["drift"] = any(v["flag"] for v in out["checks"].values())
    return out


def to_json(x) -> str:
    return json.dumps(x, default=str)
