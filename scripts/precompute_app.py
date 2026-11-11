"""Precompute everything the app (frontend/ through api/main.py) serves, so no
request ever runs a model or calls Yahoo. Read-only on models, logs and
results: it only reads them and writes deploy/data/v3.

Called from scripts/export_web.py (same price panel, loaded once), which the
daily job runs after the forward-test step:

    python scripts/export_web.py

Writes deploy/data/v3/
  manifest.json          data_date, model versions, refresh dates, and every served file under
                         deploy/ (v2, v3, prices) with its sha256 (the Space syncs by this list)
  market.json            PUBLIC  index snapshot, market regime, one row per stock (quote, trend,
                                 distance to support/resistance, which predictions exist)
  accuracy.json          PUBLIC  honest held-out stats per horizon (from committed results)
  stocks/<slug>.json     PUBLIC  quote, previous session, trend, support/resistance levels
  locked/<slug>.json     LOCKED  predictions; served only through POST /api/unlock
                                 intraday  h1 touch target + next-day 80% range (from today's forward log)
                                 swing     1W / 2W / 1M setups (horizon models, results/live/signals.json)
                                 long_term 3M .. 5Y ranges, refreshed weekly (Friday) or on a model change
Chart bars are not duplicated here: the API reads them from deploy/prices.

Every prediction record carries its key: ticker, horizon, data_date,
model_version, expires_at. Nothing is estimated: a missing input is null.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.export_web as E  # noqa: E402
from src.utils import paths  # noqa: E402

OUT = ROOT / "deploy" / "data" / "v3"
HORIZON_RUN = ROOT / "results" / "horizon"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
REFRESH_HOUR, REFRESH_MIN = 16, 30  # daily job: 16:30 IST on weekdays
SWING = {5: "1W", 10: "2W", 21: "1M"}
LONG = {63: "3M", 126: "6M", 252: "1Y", 504: "2Y", 1260: "5Y"}
ATR_N = 14
ENTRY_ATR = 0.5   # entry zone: last close +- 0.5 ATR
STOP_ATR = 0.25   # stop: nearest support - 0.25 ATR
INTRADAY_NOTE = "Based on end-of-day data. Not a live intraday signal."
# A live intraday model is a later phase: it needs a broker data feed
# (Angel One SmartAPI, Upstox or Kite Connect) for intraday bars, and its own
# backtest before anything is shown. Nothing here uses intraday data.


def refresh_at(d: dt.date) -> str:
    return dt.datetime(d.year, d.month, d.day, REFRESH_HOUR, REFRESH_MIN, tzinfo=IST).isoformat()


def next_weekday(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


def next_friday(d: dt.date) -> dt.date:
    d += dt.timedelta(days=1)
    while d.weekday() != 4:
        d += dt.timedelta(days=1)
    return d


def f(x, nd: int = 4):
    """float rounded, or None for NaN/None."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else round(v, nd)


def atr(g: pd.DataFrame, n: int = ATR_N) -> float | None:
    hi, lo, cl = g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy()
    if len(cl) < n + 1:
        return None
    pc = cl[:-1]
    tr = np.maximum(hi[1:] - lo[1:], np.maximum(np.abs(hi[1:] - pc), np.abs(lo[1:] - pc)))
    return float(np.mean(tr[-n:]))


def write(path: Path, obj) -> None:
    """Like export_web.write: unchanged data is not rewritten."""
    E.write(path, obj)


# ---------------------------------------------------------------- accuracy (public)

def horizon_metrics() -> tuple[dict, str | None]:
    run = (HORIZON_RUN / "LATEST").read_text().strip() if (HORIZON_RUN / "LATEST").exists() else None
    if not run:
        return {}, None
    m = pd.read_csv(HORIZON_RUN / run / "metrics_by_horizon.csv")
    out = {}
    for r in m[m["period"] == "test"].to_dict("records"):
        out[int(r["horizon"])] = {
            "label": r["label"], "period": f"{r['start']} to {r['end']}", "n": int(r["n"]), "n_stocks": int(r["n_stocks"]),
            "buy_precision": f(r["buy_precision"]), "base_rate": f(r["base_rate"]), "n_buy": int(r["n_buy"]),
            "buy_edge": f(r["buy_edge"]), "buy_edge_lo": f(r["buy_edge_lo"]), "buy_edge_hi": f(r["buy_edge_hi"]),
            "avg_return_buy": f(r["avg_return_buy"], 5), "interval_coverage": f(r["interval_coverage"]),
            "direction_accuracy": f(r["direction_accuracy"]),
            "always_up_direction_accuracy": f(r["always_up_direction_accuracy"]),
        }
    return out, run


def accuracy_payload(hm: dict, run: str | None) -> dict:
    t = E.read_json(ROOT / "results" / "targets" / "h1" / "test_metrics.json") or {}
    a, c = (t.get("A") or {}).get("all") or {}, t.get("C") or {}

    def edge_note(m):
        lo, hi = m.get("buy_edge_lo"), m.get("buy_edge_hi")
        if lo is None or hi is None:
            return "Not available"
        return "measured edge (95% CI above zero)" if lo > 0 else "no edge distinguishable from zero"

    rows = [{"key": "intraday", "horizon": 1, "label": "Next session (h1 target)", "period": "held-out test",
             "n": a.get("n"), "hit_rate": f(a.get("win_rate")), "baseline": f(a.get("best_baseline")),
             "edge": f(a.get("edge")), "edge_lo": f(a.get("edge_lo")), "edge_hi": f(a.get("edge_hi")),
             "range80_coverage": f(c.get("win_rate")), "range80_n": c.get("n"),
             "note": "Touch rate of the published next-day target vs a same-distance baseline."}]
    for h, lab in {**SWING, **LONG}.items():
        m = hm.get(h)
        if not m:
            rows.append({"key": lab, "horizon": h, "label": lab, "note": "Not available"})
            continue
        kind = "swing" if h in SWING else "long_term"
        rows.append({"key": lab, "horizon": h, "label": lab, "kind": kind, "period": m["period"], "n": m["n"],
                     "n_buy": m["n_buy"], "hit_rate": m["buy_precision"], "baseline": m["base_rate"],
                     "edge": m["buy_edge"], "edge_lo": m["buy_edge_lo"], "edge_hi": m["buy_edge_hi"],
                     "avg_return_buy": m["avg_return_buy"], "range80_coverage": m["interval_coverage"],
                     "note": (f"BUY setups reached the up-move {m['buy_precision']:.0%} of the time vs a {m['base_rate']:.0%} base rate: "
                              f"{edge_note(m)}." if kind == "swing" and m["buy_precision"] is not None and m["base_rate"] is not None else
                              "No edge shown in the backtest. Shown as a price range, not a target.")})
    return {"source": f"results/horizon/{run} (test period) and results/targets/h1/test_metrics.json",
            "disclaimer": E.DISCLAIMER, "rows": rows}


# ---------------------------------------------------------------- predictions (locked)

def intraday_block(t: str, tr: dict | None, lv: dict, g: pd.DataFrame, data_date: dt.date, h1_version: str | None) -> dict:
    last = g.iloc[-1]
    base = {"ticker": t, "horizon": "h1", "data_date": str(data_date), "model_version": h1_version,
            "expires_at": refresh_at(next_weekday(data_date)), "note": INTRADAY_NOTE,
            "prev_day": {"high": f(last["high"], 2), "low": f(last["low"], 2), "close": f(last["close"], 2)},
            "support": lv["supports"][0] if lv["supports"] else None,
            "resistance": lv["resistances"][0] if lv["resistances"] else None}
    if not tr:
        return {**base, "available": False, "target": None, "range80": None}
    tg = tr.get("target")
    return {**base, "available": tg is not None, "model_version": tr.get("model_id") or h1_version,
            "target": None if tg is None else {"direction": tg["direction"], "price": f(tg["price"], 2),
                                               "distance_pct": f(tg["distance_pct"], 5), "probability": f(tg["probability"])},
            "range80": {"low": f(tr["range80"]["low"], 2), "high": f(tr["range80"]["high"], 2)} if tr.get("range80") else None}


def swing_block(t: str, sig: dict, close: float, a: float | None, lv: dict, hm: dict, data_date: dt.date, version: str | None) -> list[dict]:
    out = []
    for h, lab in SWING.items():
        r = sig.get(h)
        m = hm.get(h, {})
        stats = {"hit_rate": m.get("buy_precision"), "base_rate": m.get("base_rate"), "edge": m.get("buy_edge"),
                 "edge_lo": m.get("buy_edge_lo"), "edge_hi": m.get("buy_edge_hi"), "n": m.get("n_buy"), "period": m.get("period")}
        rec = {"ticker": t, "horizon": lab, "horizon_days": h, "data_date": str(data_date), "model_version": version,
               "expires_at": refresh_at(next_weekday(data_date)), "holding_days": h, "backtest": stats}
        if r is None or a is None:
            out.append({**rec, "setup": None, "reason": "Not available"})
            continue
        if r.get("signal") != "BUY":
            out.append({**rec, "setup": None, "probability": f(r.get("probability")),
                        "reason": "No high-confidence setup today." + (f" {r['held_reason']}." if r.get("held_reason") else "")})
            continue
        plan = r.get("plan") or {}
        model_t = plan.get("t1") if plan.get("valid") else r.get("price_mid")
        res_above = [x["price"] for x in lv["resistances"] if x["price"] > close]
        target = min([p for p in [model_t] + res_above[:1] if p is not None], default=None)
        sup_below = [x["price"] for x in lv["supports"] if x["price"] < close - ENTRY_ATR * a]
        stop = (sup_below[0] - STOP_ATR * a) if sup_below else plan.get("sl")
        entry_lo, entry_hi = close - ENTRY_ATR * a, close + ENTRY_ATR * a
        rr = (target - close) / (close - stop) if target is not None and stop is not None and close > stop else None
        out.append({**rec, "probability": f(r.get("probability")), "reason": None, "setup": {
            "direction": "up", "entry_zone": [f(entry_lo, 2), f(entry_hi, 2)], "target": f(target, 2), "stop": f(stop, 2),
            "risk_reward": f(rr, 2), "atr": f(a, 2),
            "target_source": "nearest resistance" if res_above and target == res_above[0] else "model target",
            "stop_source": "nearest support - 0.25 ATR" if sup_below else "model stop"}})
    return out


def long_block(t: str, sig: dict, hm: dict, data_date: dt.date, version: str | None) -> list[dict]:
    out = []
    for h, lab in LONG.items():
        r = sig.get(h)
        m = hm.get(h, {})
        out.append({"ticker": t, "horizon": lab, "horizon_days": h, "data_date": str(data_date), "model_version": version,
                    "expires_at": refresh_at(next_friday(data_date)),
                    "range80": None if r is None else {"low": f(r.get("band80_low"), 2), "high": f(r.get("band80_high"), 2)},
                    "range50": None if r is None else {"low": f(r.get("band50_low"), 2), "high": f(r.get("band50_high"), 2)},
                    "coverage": m.get("interval_coverage"), "period": m.get("period"),
                    "note": "No edge shown in the backtest. A price range, not a target."})
    return out


# ---------------------------------------------------------------- build

def build(panel: pd.DataFrame, asof: pd.Timestamp, today: dict, pq: Path, market_v2: dict) -> dict:
    data_date = asof.date()
    sig_file = paths.results_dir("live") / "signals.json"
    sig = E.read_json(sig_file) or {}
    if sig.get("as_of") and sig["as_of"] != str(data_date):
        print(f"precompute_app: signals.json is as of {sig['as_of']}, not {data_date}; swing/long-term use it as is")
    by_t: dict[str, dict[int, dict]] = {}
    for r in sig.get("rows", []):
        by_t.setdefault(r["ticker"], {})[int(r["horizon"])] = r
    hversion = sig.get("model_version")
    h1_version = next((v.get("model_id") for v in today.values() if v.get("model_id")), None)
    hm, run = horizon_metrics()

    prev_manifest = E.read_json(OUT / "manifest.json") or {}
    weekly = (data_date.weekday() == 4 or prev_manifest.get("model_versions", {}).get("horizon") != hversion
              or not prev_manifest.get("long_term_as_of"))
    long_as_of = str(data_date) if weekly else prev_manifest["long_term_as_of"]

    rows = []
    for t, g in panel.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        if g["date"].iloc[-1] != asof:
            continue
        s = E.slug(t)
        last, prev = g.iloc[-1], g.iloc[-2] if len(g) > 1 else None
        close = float(last["close"])
        lv = E.stock_levels(g, close)
        y1 = g[g["date"] > asof - pd.Timedelta(days=365)]
        a = atr(g)
        sg = by_t.get(t, {})
        intr = intraday_block(t, today.get(t), lv, g, data_date, h1_version)
        swing = swing_block(t, sg, close, a, lv, hm, data_date, hversion)
        prev_locked = E.read_json(OUT / "locked" / f"{s}.json") or {}
        long = long_block(t, sg, hm, data_date, hversion) if weekly or not prev_locked.get("long_term") else prev_locked["long_term"]
        swing_dirs = [x["setup"]["direction"] for x in swing if x.get("setup")]
        quote = {"close": f(close, 2), "prev_close": f(prev["close"], 2) if prev is not None else None,
                 "change": f(close - prev["close"], 2) if prev is not None else None,
                 "change_pct": f(close / prev["close"] - 1, 5) if prev is not None else None,
                 "open": f(last["open"], 2), "high": f(last["high"], 2), "low": f(last["low"], 2),
                 "volume": int(last["volume"]) if "volume" in g and pd.notna(last.get("volume")) else None,
                 "high_52w": f(y1["high"].max(), 2), "low_52w": f(y1["low"].min(), 2)}
        trend = {"dist_sma200": f(last.get("dist_sma200"), 5),
                 "state": None if pd.isna(last.get("dist_sma200")) else ("above" if last["dist_sma200"] > 0 else "below"),
                 "ret_63": f(last.get("ret_63"), 5)}
        flags = {"has_intraday": bool(intr["available"]),
                 "intraday_direction": intr["target"]["direction"] if intr.get("target") else None,
                 "has_swing": bool(swing_dirs), "swing_direction": swing_dirs[0] if swing_dirs else None,
                 # Which horizons have something to unlock (no numbers): the app never
                 # spends a free unlock on "no setup today".
                 "swing_horizons": [x["horizon"] for x in swing if x.get("setup")],
                 "has_long_term": any(x.get("range80") for x in long)}
        row = {"ticker": t, "symbol": t.replace(".NS", ""), "slug": s, "name": E.NAMES.get(t, t.replace(".NS", "")),
               "sector": E.TICKER_SECTOR.get(t), **quote, "trend": trend["state"], "dist_sma200": trend["dist_sma200"],
               "dist_support": -lv["supports"][0]["distance_pct"] if lv["supports"] else None,
               "dist_resistance": lv["resistances"][0]["distance_pct"] if lv["resistances"] else None, **flags}
        rows.append(row)
        write(OUT / "stocks" / f"{s}.json", {
            "ticker": t, "symbol": row["symbol"], "slug": s, "name": row["name"], "sector": row["sector"],
            "data_date": str(data_date), "quote": quote, "trend": trend, "regime": market_v2.get("regime"),
            "prev_day": intr["prev_day"], "levels": lv, "flags": flags, "disclaimer": E.DISCLAIMER})
        write(OUT / "locked" / f"{s}.json", {
            "ticker": t, "data_date": str(data_date), "intraday": intr, "swing": swing, "long_term": long,
            "long_term_as_of": long_as_of, "disclaimer": E.DISCLAIMER})

    rows.sort(key=lambda r: r["symbol"])
    nifty, vix = market_v2.get("nifty") or {}, market_v2.get("vix") or {}
    write(OUT / "market.json", {
        "data_date": str(data_date), "source": market_v2.get("source"), "disclaimer": E.DISCLAIMER,
        "indices": {"NIFTY 50": {"value": nifty.get("value"), "change_pct": nifty.get("change_pct"), "date": nifty.get("date")},
                    "INDIA VIX": {"value": vix.get("value"), "change_pct": vix.get("change_pct"), "date": vix.get("date")}},
        "regime": market_v2.get("regime"), "regime_rule": market_v2.get("regime_rule"), "stocks": rows})
    write(OUT / "accuracy.json", accuracy_payload(hm, run))

    # Every file the API serves, relative to deploy/, with its sha256: the
    # Space's data sync (api/data_sync.py) downloads only the ones that changed.
    deploy = OUT.parents[1]
    files = {}
    for p in sorted([*deploy.joinpath("data").rglob("*.json"), *deploy.joinpath("prices").glob("*.parquet")]):
        if p != OUT / "manifest.json":
            files[p.relative_to(deploy).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    write(OUT / "manifest.json", {
        "data_date": str(data_date), "long_term_as_of": long_as_of,
        "model_versions": {"h1": h1_version, "horizon": hversion},
        "next_refresh": refresh_at(next_weekday(data_date)), "files": files})
    print(f"precompute_app: {len(rows)} stocks as of {data_date} (long-term {'refreshed' if weekly else 'kept from ' + long_as_of}) -> {OUT}")
    return {"stocks": len(rows), "weekly": weekly}
