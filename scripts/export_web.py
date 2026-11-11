"""Write the JSON the app (frontend/, through the API's /api/v2 routes) reads. Read-only: no model
is trained or run, no log or result is changed.

    python scripts/export_web.py            # after scripts/daily_forward.cmd

Reads
  SENSEI_HOME/data/prices.parquet (through targets_run.load_panel, cached)
  SENSEI_HOME/results/targets/forward/  log.csv, arm_<A|B>_h1.csv (append-only logs)
  SENSEI_HOME/models/targets/h1/config.json  (conformal width used for today's log rows)
  results/targets/  test, CV and validation results (committed)
  deploy/data/backtest/summary.json           (direction backtest, already exported)
Writes deploy/data/v2/  (served by api/routes/webdata.py)
  market.json          as-of date, NIFTY 50, India VIX, market regime, one row per stock
  stocks/<slug>.json   one stock: ~1 year of daily bars, support/resistance, today's log row, its trades
  track.json           forward test: arms A and B, resolved trades, equity, weekly hit rate
  accuracy.json        price-target, direction and trading results for the Accuracy page
Writes deploy/prices/<year>.parquet
  daily OHLC (adjusted) of the same stocks through the as-of date, one file per
  year, read by the Tool Verifier API (api/routes/verify.py) so it does not
  have to call Yahoo. A year file is rewritten only when its data changed, so
  the daily commit touches the current year only.

Every number is copied or recomputed with the same functions the forward
scorer and the validation report use (src/targets/forward, src/targets/metrics,
scripts/targets_validate.simulate). Nothing is estimated or filled in: a
missing value is written as null and the page shows "Not available".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.targets_forward as F  # noqa: E402
import scripts.targets_run as T  # noqa: E402
from scripts.targets_validate import VIX_BUCKETS, simulate  # noqa: E402
from src.data.nifty50 import FORMER_CONSTITUENTS, INDEX_TICKER, MACRO_TICKERS, NIFTY_50, TICKER_SECTOR  # noqa: E402
from src.etl.store import read_prices_parquet  # noqa: E402
from src.horizon import levels as LV  # noqa: E402
from src.targets.forward import read_log, resolved  # noqa: E402
from src.targets.labels import KS, add_labels  # noqa: E402
from src.targets.metrics import touch_metrics  # noqa: E402
from src.utils import paths  # noqa: E402

WEB = ROOT / "deploy" / "data"
OUT = WEB / "v2"
RES = ROOT / "results" / "targets"
PRICES = ROOT / "deploy" / "prices"
BARS_KEEP = 260  # ~1 year of daily bars per stock
LEVELS_KEEP = 3
H = int(F.ARMS["horizon"])
NAMES = {t: n for n, t in {**NIFTY_50, **FORMER_CONSTITUENTS}.items()}
DISCLAIMER = "Research tool. Not investment advice. Past performance doesn't guarantee future results."


def slug(t: str) -> str:
    return t.replace(".NS", "").replace("&", "_").lower()


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 6) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    if o is pd.NaT:
        return None
    return o


def write(path: Path, obj) -> None:
    """Write JSON. A file whose data is unchanged apart from its generated_at
    stamp is left as it is, so the daily commit is skipped on a no-change day."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read_json(path)
    new = json.loads(json.dumps(clean(obj), ensure_ascii=False))
    if isinstance(old, dict) and isinstance(new, dict):
        if {k: v for k, v in old.items() if k != "generated_at"} == {k: v for k, v in new.items() if k != "generated_at"}:
            return
    path.write_text(json.dumps(clean(obj), separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_csv(p: Path) -> list[dict]:
    return pd.read_csv(p).to_dict("records") if p.exists() else []


# ---------------------------------------------------------------- market

def regime_of(row: pd.Series) -> str | None:
    """Same rule as scripts/targets_validate (NIFTY 50 vs its 200-day average and 63-day return)."""
    d, r = row.get("idx_dist_sma200"), row.get("idx_ret_63")
    if pd.isna(d) or pd.isna(r):
        return None
    return "bull" if d > 0 and r > 0 else "bear" if d < 0 and r < 0 else "mixed"


def vix_bucket(v) -> str | None:
    if v is None or pd.isna(v):
        return None
    return next((name for lo, hi, name in VIX_BUCKETS if lo <= v < hi), None)


def index_quote(pq: Path, ticker: str) -> dict:
    s = read_prices_parquet(pq, tickers=[ticker], columns=["ticker", "date", "close"]).dropna(subset=["close"])
    s = s.sort_values("date").tail(2)
    if s.empty:
        return {"value": None, "change_pct": None, "date": None}
    last = float(s["close"].iloc[-1])
    chg = float(last / s["close"].iloc[-2] - 1) if len(s) == 2 else None
    return {"value": last, "change_pct": chg, "date": str(pd.Timestamp(s["date"].iloc[-1]).date())}


def stock_levels(g: pd.DataFrame, close: float) -> dict:
    st, _ = LV.build(g[["date", "high", "low", "close"]], str(g["ticker"].iloc[0]))
    act = [lv for lv in st.levels if lv.active]
    sup = sorted([lv for lv in act if lv.level < close], key=lambda lv: -lv.level)[:LEVELS_KEEP]
    res = sorted([lv for lv in act if lv.level > close], key=lambda lv: lv.level)[:LEVELS_KEEP]
    f = lambda lv: {"price": lv.level, "touches": lv.touches, "distance_pct": lv.level / close - 1,  # noqa: E731
                    "first_seen": lv.first_seen, "last_touched": lv.last_touched}
    return {"supports": [f(x) for x in sup], "resistances": [f(x) for x in res],
            "rules": {"pivot_half_window": LV.W, "cluster_tol": LV.TOL, "break": LV.BRK, "max_age": LV.MAX_AGE}}


def today_rows(log: pd.DataFrame, asof: pd.Timestamp, e: float | None) -> dict[str, dict]:
    lg = log[(log["h"] == H) & (pd.to_datetime(log["date"]) == asof)]
    out = {}
    for r in lg.to_dict("records"):
        pub = r["pub_side"] if r["pub_side"] in ("up", "dn") else None
        close = float(r["close"])
        mid = None
        if e is not None and np.isfinite(r["lo"]) and np.isfinite(r["hi"]):
            mid = {"low": close * np.exp(r["lo"] + e), "high": close * np.exp(r["hi"] - e)}
        out[r["ticker"]] = {
            "logged_at": str(r["logged_at"]), "model_id": r["model_id"],
            "range80": {"low": r["range_lo_price"], "high": r["range_hi_price"]},
            "range_mid": mid, "median_price": r["median_price"],
            "target": None if pub is None else {
                "direction": "up" if pub == "up" else "down", "price": r["target_price"],
                "distance_pct": r["target_price"] / close - 1, "probability": r["pub_p"], "k_sigma": r["pub_k"]},
        }
    return out


# ---------------------------------------------------------------- forward

def _resolved(log: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """src.targets.forward.resolved, keeping the logged (signal-day) India VIX
    under the name `vix` (the label panel carries its own copy)."""
    r = resolved(log, labels, H)
    if "vix_x" in r:
        r = r.rename(columns={"vix_x": "vix"}).drop(columns=["vix_y"], errors="ignore")
    return r


def forward(panel: pd.DataFrame) -> dict:
    log = read_log(F.LOG)
    h1 = log[log["h"] == H] if len(log) else log
    out = {"registered": F.ARMS["registered"], "horizon": H, "cost_per_side": F.ARMS["trade"]["cost_per_side"],
           "primary_entry": F.ARMS["trade"]["primary_entry"], "exit_rule": F.ARMS["trade"]["exit"],
           "start": str(pd.to_datetime(h1["date"]).min().date()) if len(h1) else None,
           "last_logged": str(pd.to_datetime(h1["date"]).max().date()) if len(h1) else None,
           "trading_days_logged": int(pd.to_datetime(h1["date"]).nunique()) if len(h1) else 0,
           "arms": {}}
    bars = panel[["ticker", "date", "open", "high", "low", "close"]].sort_values(["ticker", "date"])
    bars = bars.reset_index(drop=True).assign(bi=lambda d: np.arange(len(d)))
    labels = add_labels(panel, H)
    all_rows = _resolved(h1, labels) if len(h1) else pd.DataFrame()
    if len(all_rows):
        all_rows = all_rows[all_rows["logged_before_outcome"]].reset_index(drop=True)
    for name, arm in F.ARMS["arms"].items():
        issued = read_log(F.arm_log(name))
        r = _resolved(issued, labels) if len(issued) else pd.DataFrame()
        late = int((~r["logged_before_outcome"]).sum()) if len(r) else 0
        r = r[r["logged_before_outcome"]].reset_index(drop=True) if len(r) else r
        a = {"rule": arm["description"], "vix_min": arm["vix_min"], "issued": int(len(issued)),
             "resolved": int(len(r)), "excluded_logged_late": late, "trades": [], "pending": [],
             "touch": None, "pnl": None, "weekly": [], "equity": []}
        # pending: issued but not resolved yet
        if len(issued):
            done = set(zip(r["ticker"], pd.to_datetime(r["date"]))) if len(r) else set()
            for x in issued.to_dict("records"):
                if (x["ticker"], pd.Timestamp(x["date"])) not in done:
                    a["pending"].append({"date": pd.Timestamp(x["date"]), "ticker": x["ticker"],
                                         "direction": "up" if x["pub_side"] == "up" else "down",
                                         "target": x["target_price"], "close": x["close"], "probability": x["pub_p"]})
        if len(r) and len(all_rows):
            # touch hit rate vs the same-distance baseline over every logged stock-day of the period
            rows = all_rows.copy()
            if arm["vix_min"] is not None:
                keep = pd.to_numeric(rows["vix"], errors="coerce") >= arm["vix_min"]
                rows.loc[~keep, ["pub_side", "pub_k"]] = [None, np.nan]
            a["touch"] = touch_metrics(rows, KS, H)
            for wk, g in rows.groupby(pd.to_datetime(rows["date"]).dt.to_period("W-FRI")):
                m = touch_metrics(g, KS, H)
                if m.get("n"):
                    a["weekly"].append({"week_end": str(wk.end_time.date()), "n": m["n"], "hit_rate": m["win_rate"],
                                        "baseline": m["best_baseline"]})
            # trades with the pre-registered primary entry
            rr = r.merge(bars[["ticker", "date", "bi"]], on=["ticker", "date"], how="inner")
            hit = [rr.at[i, f"{s}_{float(k)}"] for i, (s, k) in enumerate(zip(rr["pub_side"], rr["pub_k"]))]
            rr["hit"] = hit
            entry = F.ARMS["trade"]["primary_entry"]
            t = simulate(rr, bars, H, rr["pub_k"].to_numpy(float), out["cost_per_side"], F.ARMS["trade"]["stop"], entry)
            t = t.merge(rr[["ticker", "date", "hit", "pub_p", "vix"]], on=["ticker", "date"], how="left")
            skipped = rr.merge(t[["ticker", "date"]], on=["ticker", "date"], how="left", indicator=True)
            skipped = skipped[skipped["_merge"] == "left_only"]
            for x in t.sort_values("date").to_dict("records"):
                a["trades"].append({"date": x["date"], "ticker": x["ticker"], "direction": "up" if x["side"] == "up" else "down",
                                    "target": x["target"], "entry": x["entry"], "exit": x["exit"], "exit_date": x["exit_date"],
                                    "exit_reason": x["reason"], "hit": bool(x["hit"]) if pd.notna(x["hit"]) else None,
                                    "net": x["net"], "probability": x["pub_p"], "vix": x["vix"]})
            for x in skipped.to_dict("records"):
                a["trades"].append({"date": x["date"], "ticker": x["ticker"],
                                    "direction": "up" if x["pub_side"] == "up" else "down",
                                    "target": x["target_price"], "hit": bool(x["hit"]) if pd.notna(x["hit"]) else None,
                                    "net": None, "exit_reason": "not_traded_open_beyond_target",
                                    "probability": x["pub_p"], "vix": x["vix"]})
            a["trades"].sort(key=lambda x: (pd.Timestamp(x["date"]), x["ticker"]))
            if len(t):
                eq = t.groupby("exit_date")["net"].sum().sort_index().cumsum()
                a["equity"] = [{"date": pd.Timestamp(d), "cum_net": v} for d, v in eq.items()]
                w, lz = t[t["net"] > 0]["net"], t[t["net"] <= 0]["net"]
                a["pnl"] = {"trades": int(len(t)), "sum_net": float(t["net"].sum()), "avg_net": float(t["net"].mean()),
                            "win_rate": float((t["net"] > 0).mean()),
                            "profit_factor": float(w.sum() / -lz.sum()) if lz.sum() < 0 else None,
                            "skipped_open_beyond_target": int(len(skipped)), "entry": entry}
        out["arms"][name] = a
    out["score_file"] = read_json(F.FWD / "arms_score.json")
    return out


# ---------------------------------------------------------------- accuracy

def accuracy() -> dict:
    tg = {}
    for h in (1, 5, 10, 21):
        test, cv = read_json(RES / f"h{h}" / "test_metrics.json"), read_json(RES / f"h{h}" / "cv_metrics.json")
        if test is None:
            tg[str(h)] = None
            continue
        b = lambda m: {x: v.get("all") for x, v in (m or {}).get("B", {}).items()}  # noqa: E731
        tg[str(h)] = {"test": {"A": test["A"].get("all"), "B": b(test), "C": test.get("C")},
                      "cv": {"A": (cv or {}).get("A", {}).get("all"), "B": b(cv), "C": (cv or {}).get("C")},
                      "test_window": test.get("test_window")}
    val = read_json(RES / "validation" / "validation.json") or {}
    trading = {}
    for h, v in (val.get("tradeability") or {}).items():
        trading[h] = {k: {kk: vv for kk, vv in x.items() if kk != "reasons"} for k, x in v.items()
                      if isinstance(x, dict) and "/" in k}
        trading[h].update({k: v[k] for k in ("signals", "stocks", "signal_days", "test_days", "up", "dn") if k in v})
    summ = read_json(WEB / "backtest" / "summary.json") or {}
    direction = []
    for hk, r in (summ.get("horizons") or {}).items():
        m = r["test"] if r["split"]["mode"] == "held_out_test" else {}
        direction.append({"h": int(hk), "label": r["label"], "mode": r["split"]["mode"],
                          "test_start": r["split"].get("test_start"), "test_end": r["split"].get("test_end"),
                          **{k: m.get(k) for k in ("n", "buy_precision", "buy_precision_lo", "buy_precision_hi",
                                                    "base_rate", "buy_edge", "buy_edge_lo", "buy_edge_hi",
                                                    "buy_coverage", "n_buy")}})
    return {"price_targets": tg, "config": val.get("config"),
            "trading": trading, "concentration": (val.get("stability") or {}).get("concentration"),
            "stability": {k: read_csv(RES / "validation" / f"h1_by_{k}.csv") for k in ("year", "sector", "vix_bucket", "regime")},
            "direction": sorted(direction, key=lambda x: x["h"]),
            "direction_run": {"run_id": summ.get("run_id"), "data": summ.get("data"),
                              "cost": (summ.get("config") or {}).get("cost")}}


def export_prices(pq: Path, tickers: list[str], asof: pd.Timestamp) -> list[str]:
    """Write deploy/prices/<year>.parquet; return the years whose file changed."""
    import io

    d = read_prices_parquet(pq, tickers=tickers, columns=["ticker", "date", "open", "high", "low", "close"])
    d = d[d["date"] <= asof].dropna(subset=["close"]).sort_values(["ticker", "date"])
    PRICES.mkdir(parents=True, exist_ok=True)
    changed = []
    for y, g in d.groupby(d["date"].dt.year):
        buf = io.BytesIO()
        g.reset_index(drop=True).to_parquet(buf, index=False, compression="zstd")
        f = PRICES / f"{y}.parquet"
        if f.exists() and f.read_bytes() == buf.getvalue():
            continue
        f.write_bytes(buf.getvalue())
        changed.append(str(y))
    return changed


# ---------------------------------------------------------------- main

def main() -> int:
    pq = paths.prices_parquet()
    panel = T.load_panel()
    asof = panel["date"].max()
    if not F.bar_is_final(asof, pd.Timestamp.now(tz="UTC")):
        prev = panel.loc[panel["date"] < asof, "date"].max()
        print(f"latest bar {asof.date()} may be partial; exporting as of {prev.date()}")
        panel = panel[panel["date"] <= prev]
        asof = prev
    log = read_log(F.LOG)
    cfg = read_json(paths.home() / "models" / "targets" / f"h{H}" / "config.json") or {}
    e = ((cfg.get("calib") or {}).get("conformal") or {}).get("e")
    today = today_rows(log, asof, e) if len(log) else {}
    fwd = forward(panel)

    snap = panel[panel["date"] == asof].set_index("ticker")
    any_row = snap.iloc[0] if len(snap) else pd.Series(dtype=float)
    nifty = index_quote(pq, INDEX_TICKER)
    vix = index_quote(pq, MACRO_TICKERS["india_vix"])
    c80 = ((read_json(RES / f"h{H}" / "test_metrics.json") or {}).get("C") or {})
    market = {"as_of": asof, "generated_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(timespec="seconds"),
              "source": "Yahoo Finance via yfinance (daily bars, adjusted)", "disclaimer": DISCLAIMER,
              "nifty": nifty, "vix": {**vix, "bucket": vix_bucket(vix["value"])},
              "regime": regime_of(any_row), "regime_rule": "NIFTY 50 above its 200-day average with a positive 63-day return = bull; both negative = bear; otherwise mixed",
              "forward_logged_for_asof": bool(today), "range80_test_coverage": c80.get("win_rate"),
              "range80_test_n": c80.get("n"), "stocks": []}
    trades_by = {}
    for x in fwd["arms"].get("A", {}).get("trades", []):
        trades_by.setdefault(x["ticker"], []).append(x)
    pend_by = {}
    for x in fwd["arms"].get("A", {}).get("pending", []):
        pend_by.setdefault(x["ticker"], []).append(x)

    for t, g in panel.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        if g["date"].iloc[-1] != asof:
            continue  # no bar on the as-of date (suspended, delisted)
        last = g.iloc[-1]
        close = float(last["close"])
        prev = float(g["close"].iloc[-2]) if len(g) > 1 else np.nan
        lv = stock_levels(g, close)
        tr = today.get(t)
        row = {"ticker": t, "symbol": t.replace(".NS", ""), "slug": slug(t), "name": NAMES.get(t, t.replace(".NS", "")),
               "sector": TICKER_SECTOR.get(t), "close": close, "day_pct": close / prev - 1,
               "dist_sma200": last.get("dist_sma200"),
               "dist_support": -lv["supports"][0]["distance_pct"] if lv["supports"] else None,
               "dist_resistance": lv["resistances"][0]["distance_pct"] if lv["resistances"] else None,
               "range80": tr["range80"] if tr else None, "range_mid": tr["range_mid"] if tr else None,
               "target": tr["target"] if tr else None, "logged": tr is not None}
        market["stocks"].append(row)
        tail = g.tail(BARS_KEEP)
        trades = trades_by.get(t, [])
        resolved_t = [x for x in trades if x.get("hit") is not None]
        write(OUT / "stocks" / f"{slug(t)}.json", {
            **row, "as_of": asof, "disclaimer": DISCLAIMER, "regime": market["regime"], "vix": market["vix"],
            "bars": [[d.strftime("%Y-%m-%d"), o, hi, lo, c] for d, o, hi, lo, c in
                     zip(tail["date"], tail["open"], tail["high"], tail["low"], tail["close"])],
            "levels": lv, "today": tr, "range80_test_coverage": market["range80_test_coverage"],
            "range80_test_n": market["range80_test_n"],
            "track": {"arm": "A", "issued": len(trades) + len(pend_by.get(t, [])), "resolved": len(resolved_t),
                      "hits": sum(bool(x["hit"]) for x in resolved_t), "trades": trades[-10:][::-1],
                      "pending": pend_by.get(t, [])},
        })
    market["stocks"].sort(key=lambda r: r["symbol"])
    write(OUT / "market.json", market)
    write(OUT / "track.json", fwd)
    write(OUT / "accuracy.json", accuracy())
    years = export_prices(pq, [r["ticker"] for r in market["stocks"]], asof)
    print(f"verifier prices: {len(market['stocks'])} stocks -> {PRICES} (changed: {', '.join(years) or 'none'})")
    import scripts.precompute_app as P  # app data (deploy/data/v3), same panel; manifest last

    P.build(panel, asof, today, pq, market)
    print(f"as of {asof.date()}: {len(market['stocks'])} stocks, {sum(r['target'] is not None for r in market['stocks'])} "
          f"targets today, forward days logged {fwd['trading_days_logged']} -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
