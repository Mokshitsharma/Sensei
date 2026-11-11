"""Serving layer for the per-horizon models and the horizon backtest.

Everything a request needs is precomputed:
- signals: the latest per-(ticker, horizon) signals, in <state>/signals.json.
  Produced by `refresh_signals()` (scripts/precompute_signals.py nightly, or
  the web process itself when the file is stale). Requests only read it.
- backtest: run.json + predictions.parquet of one horizon backtest run.

Environment:
  SENSEI_BUNDLE_DIR    model bundle (default models/horizon)
  SENSEI_BACKTEST_DIR  backtest run dir (default results/horizon/<LATEST>)
  SENSEI_STATE_DIR     where signals.json lives (default results/live)
  SENSEI_TICKERS       comma list to serve (default: the bundle's universe)
  SENSEI_PRICE_SOURCE  "warehouse" (data/prices.parquet) or "yahoo" (default:
                       warehouse if the file exists, else yahoo)
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import paths

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("sensei.horizon")
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
DISCLAIMER = ("Educational research tool, not investment advice. Past performance (including backtests) "
              "does not guarantee future results.")


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


def bundle_dir() -> Path:
    return _env_path("SENSEI_BUNDLE_DIR", ROOT / "models" / "horizon")


def backtest_dir() -> Path:
    d = os.environ.get("SENSEI_BACKTEST_DIR")
    if d:
        return Path(d)
    root = paths.results_dir("horizon")
    return root / (root / "LATEST").read_text().strip()


def state_dir() -> Path:
    return _env_path("SENSEI_STATE_DIR", paths.results_dir("live"))


def tickers() -> list[str]:
    env = os.environ.get("SENSEI_TICKERS")
    if env:
        return [t.strip() for t in env.split(",") if t.strip()]
    from src.data.nifty50 import NIFTY_50
    return sorted(NIFTY_50.values())


def company(ticker: str) -> str:
    from src.data.nifty50 import FORMER_CONSTITUENTS, NIFTY_50
    names = {v: k for k, v in {**NIFTY_50, **FORMER_CONSTITUENTS}.items()}
    return names.get(ticker, ticker)


# ---------------------------------------------------------------- backtest

@functools.lru_cache(maxsize=2)
def _run_json(path: str) -> dict:
    return json.loads(Path(path).read_text())


def run_summary() -> dict:
    return _run_json(str(backtest_dir() / "run.json"))


@functools.lru_cache(maxsize=2)
def _predictions(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["ticker"] = df["ticker"].astype("category")
    return df


def predictions() -> pd.DataFrame:
    d = backtest_dir()
    return _predictions(str(d / "predictions" if (d / "predictions").is_dir() else d / "predictions.parquet"))


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp, dt.date)):
        return str(pd.Timestamp(v).date())
    return v


def json_safe(obj):
    """Recursively replace NaN/inf with None and numpy scalars with Python
    ones. Browsers' JSON.parse rejects the NaN token that json.dumps writes."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def records(df: pd.DataFrame) -> list[dict]:
    return json_safe([{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")])


@functools.lru_cache(maxsize=2)
def _per_stock(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def per_stock(h: int) -> list[dict]:
    df = _per_stock(str(backtest_dir() / "metrics_by_stock.csv"))
    return records(df[df["horizon"] == h]) if len(df) else []


def results_payload() -> dict:
    run = run_summary()
    hz = {h: {k: r.get(k) for k in ("label", "split", "rule", "validation", "test", "intervals", "model_kind")}
          for h, r in run["horizons"].items()}
    return {"run_id": run["run_id"], "finished_at": run.get("finished_at"), "config": run["config"],
            "data": {k: v for k, v in run["data"].items() if k != "corporate_action_adjustments"},
            "horizons": hz, "tradeplan": tradeplan_summary(), "disclaimer": DISCLAIMER}


def result_payload(h: int) -> dict:
    r = run_summary()["horizons"][str(h)]
    return {**{k: r.get(k) for k in ("label", "split", "rule", "validation", "test", "curve_validation",
                                     "curve_test", "intervals", "model_kind", "model_selection")},
            "n_refits": len(r.get("folds", [])), "per_stock": per_stock(h),
            "tradeplan": (tradeplan_summary() or {}).get("horizons", {}).get(str(h)), "disclaimer": DISCLAIMER}


def series_payload(ticker: str, h: int) -> dict:
    return {"ticker": ticker, "horizon": h, "rows": series(ticker, h)}


@functools.lru_cache(maxsize=2)
def _tradeplan(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def tradeplan_summary() -> dict | None:
    return _tradeplan(str(backtest_dir() / "tradeplan" / "summary.json"))


@functools.lru_cache(maxsize=2)
def _track(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def track_record() -> dict:
    return _track(str(backtest_dir() / "tradeplan" / "track_record.json"))


def series(ticker: str, h: int, limit: int = 600) -> list[dict]:
    p = predictions()
    s = p[(p["ticker"] == ticker) & (p["horizon"] == h) & p["is_cutoff"]]
    cols = ["date", "period", "close", "p_cal", "signal", "price_lo", "pred_price", "price_hi", "end", "actual_price"]
    return records(s[cols].tail(limit).astype({"signal": str, "period": str}))


def replay(ticker: str, date: str) -> dict:
    from src.backtest.horizon_engine import replay as _replay
    p = predictions()
    r = _replay(p[p["ticker"] == ticker], ticker, date)
    if r.empty:
        return {"ticker": ticker, "date": None, "rows": []}
    r = r.astype({"signal": str, "period": str})
    return {"ticker": ticker, "company": company(ticker), "requested": date,
            "date": str(r["date"].iloc[0].date()), "close": float(r["close"].iloc[0]),
            "rows": records(r.drop(columns=["ticker", "date", "close"]))}


# ---------------------------------------------------------------- signals

_refresh_lock = threading.Lock()


def serving_db() -> Path:
    return _env_path("SENSEI_SERVING_DB", state_dir() / "serving.duckdb")


def _load_bars(tks: list[str], years: float = 4.5) -> pd.DataFrame:
    from src.data.clean import clean_prices
    from src.data.nifty50 import INDEX_TICKER

    start = str((pd.Timestamp.today() - pd.Timedelta(days=int(years * 365))).date())
    src_kind = os.environ.get("SENSEI_PRICE_SOURCE")
    pq = _env_path("SENSEI_PRICES_PARQUET", paths.prices_parquet())
    if src_kind == "warehouse" or (src_kind is None and pq.exists()):
        from src.etl.store import read_prices_parquet
        raw = read_prices_parquet(pq, tickers=tks + [INDEX_TICKER],
                                  columns=["ticker", "date", "open", "high", "low", "close", "volume"])
        raw = raw[raw["date"] >= raw["date"].max() - pd.Timedelta(days=int(years * 365))]
    else:
        from src.etl.ingest import fetch_yahoo
        raw = fetch_yahoo(tks + [INDEX_TICKER], start=start, pause_s=0.5)
        raw = raw.drop(columns=["source", "ingested_at"], errors="ignore")
    bars, _ = clean_prices(raw)
    return bars


def model_version(bundle: dict) -> str:
    m = bundle["meta"]
    return f"{m.get('backtest_run')}@{m.get('trained_through')}"


def refresh_signals(tks: list[str] | None = None) -> dict:
    """Nightly job (after the 16:00 IST close):
    1. load the whole universe (rank features are cross-sectional)
    2. append new rows to features_daily (incremental, last ~1100 bars)
    3. step support/resistance levels through the new bars only
    4. score the served tickers in one batched call per horizon
    5. write DuckDB `signals`, <state>/signals.json and, if SENSEI_STATIC_DIR
       is set, static JSON for the web app."""
    from src.data.nifty50 import backtest_universe
    from src.etl import serving_store as ss
    from src.horizon import feature_store as fs
    from src.horizon import levels as lvmod
    from src.horizon.live import add_regime, load_bundle, score

    tks = tks or tickers()
    with _refresh_lock:
        bundle = load_bundle(str(bundle_dir()))
        bars = _load_bars(sorted(set(backtest_universe()) | set(tks)))
        con = ss.connect(serving_db())
        try:
            fs.sync(con, bars)
            levels = {}
            for t in tks:
                ss.update_levels(con, bars, t)
                st = ss.load_state(con, t)
                last = bars[bars["ticker"] == t]
                if st is not None and len(last):
                    levels[t] = lvmod.features(st, float(last["close"].iloc[-1]))
            start = str((bars["date"].max() - pd.Timedelta(days=120)).date())
            panel = ss.read_features(con, start=start, tickers=tks)
            panel = add_regime(panel, bars, bundle)
            df = score(panel, bundle, levels)
            version = model_version(bundle)
            ss.write_signals(con, df, version)
        finally:
            con.close()
        out = {"generated_at": dt.datetime.now(IST).isoformat(timespec="seconds"),
               "as_of": df["as_of"].max() if len(df) else None, "disclaimer": DISCLAIMER,
               "bundle": bundle["meta"].get("trained_through"), "model_version": version,
               "rows": records(df)}
        d = state_dir()
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "signals.json.tmp"
        tmp.write_text(json.dumps(json_safe(out), default=str, allow_nan=False))
        tmp.replace(d / "signals.json")
        _signals_cache.clear()
        static = os.environ.get("SENSEI_STATIC_DIR")
        if static:
            export_static(Path(static), out)
        return out


def export_static(root: Path, sig: dict | None = None, series_tickers: list[str] | None = None) -> int:
    """Static JSON the web app reads first (works while the API sleeps):
    signals/index.json, signals/<ticker>.json, backtest/summary.json,
    backtest/<h>.json, series/<ticker>_<h>.json. Returns files written."""
    n = 0

    def put(rel: str, obj) -> None:
        nonlocal n
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(json_safe(obj), separators=(",", ":"), default=str, allow_nan=False))
        n += 1

    if sig is not None:
        _signals_cache.clear()
        grouped = grouped_signals()
        put("signals/index.json", grouped)
        for t in grouped["tickers"]:
            put(f"signals/{t['ticker']}.json", {**{k: grouped[k] for k in ("generated_at", "as_of", "disclaimer")},
                                                "tickers": [t]})
    try:
        run = run_summary()
    except FileNotFoundError:
        return n
    put("backtest/summary.json", results_payload())
    for h in run["horizons"]:
        put(f"backtest/{h}.json", result_payload(int(h)))
    for t in series_tickers or tickers():
        for h in run["horizons"]:
            put(f"series/{t}_{h}.json", series_payload(t, int(h)))
    return n


_signals_cache: dict = {}


def signals_payload() -> dict:
    p = state_dir() / "signals.json"
    if not p.exists():
        return {"generated_at": None, "as_of": None, "disclaimer": DISCLAIMER, "rows": []}
    mtime = p.stat().st_mtime
    if _signals_cache.get("mtime") != mtime:
        _signals_cache.update(mtime=mtime, data=json.loads(p.read_text()))
    return _signals_cache["data"]


def grouped_signals(ticker: str | None = None) -> dict:
    data = signals_payload()
    by: dict[str, dict] = {}
    for r in data["rows"]:
        if ticker and r["ticker"] != ticker:
            continue
        t = by.setdefault(r["ticker"], {"ticker": r["ticker"], "company": company(r["ticker"]),
                                       "as_of": r["as_of"], "close": r["close"], "horizons": []})
        t["horizons"].append({k: v for k, v in r.items() if k not in ("ticker", "as_of", "close")})
    return {k: data.get(k) for k in ("generated_at", "as_of", "disclaimer", "bundle", "model_version")} | {
        "tickers": sorted(by.values(), key=lambda x: x["ticker"])}


def signals_stale(now: dt.datetime | None = None) -> bool:
    """Stale when the file predates the most recent 16:00 IST on a weekday."""
    p = state_dir() / "signals.json"
    if not p.exists():
        return True
    now = now or dt.datetime.now(IST)
    cut = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if now < cut:
        cut -= dt.timedelta(days=1)
    while cut.weekday() >= 5:
        cut -= dt.timedelta(days=1)
    return dt.datetime.fromtimestamp(p.stat().st_mtime, IST) < cut


def refresh_loop(stop: threading.Event, check_every_s: int = 1800) -> None:
    """Background: refresh when stale. Never raises."""
    while not stop.is_set():
        try:
            if signals_stale():
                out = refresh_signals()
                log.info("signals refreshed: %d rows as of %s", len(out["rows"]), out["as_of"])
        except Exception:
            log.exception("signal refresh failed; serving the previous file")
        stop.wait(check_every_s)
