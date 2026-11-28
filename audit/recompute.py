"""Independent re-computation of saved rebalance returns from NSE bhavcopy files.

Deliberately simple and separate: this file imports nothing from Sensei (no src/, no
scripts/). It reads a saved rebalance ledger (written by scripts/rank_sim.py), picks N
random rebalances, downloads the NSE cash-market bhavcopy for each trading day of each
holding window (a different price source from Sensei's yfinance data), and recomputes:

    stock return   sum over days of log(close_j / close_j-1), with the previous close restated
                   on split/bonus/dividend ex-dates (auto-adjusted convention)
    newly bought   pays the gap: return from the next open, not from the signal close
    market average equal-weight mean of the same universe, close to close
    costs          itemised Indian delivery costs (below), per replaced slot

and compares the net excess return per rebalance with the ledger. FAIL if any
|difference| > 0.05 percentage points.

Dividends: Sensei's prices are yfinance auto-adjusted, which folds dividends into the
return. Bhavcopy has no dividend field, so dividend ex-dates and amounts are taken from
yfinance's corporate-action list (dividends only; no prices). Results are also shown
without that term so its size is visible.

    python audit/recompute.py                       # 3 random rebalances of the default ledger
    python audit/recompute.py --n 5 --seed 7 --ledger path/to/h5_rank_ext_V2.csv
Writes audit/out/recompute.json (and prints a table). Exit code 1 on FAIL.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
TOL = 0.0005  # 0.05 percentage points
UA = {"User-Agent": "Mozilla/5.0 (research audit; low volume)", "Accept": "*/*"}
UDIFF_FROM = date(2024, 7, 8)

# Itemised delivery (CNC) costs per side, discount broker, Rs 1,00,000 position (2026 rates).
POSITION = 100_000.0
COSTS = {
    "stt": 0.001,                    # 0.1% buy and sell (delivery)
    "stamp_buy": 0.00015,            # 0.015% on the buy only
    "exchange": 0.0000297,           # NSE transaction charge
    "sebi": 0.000001,                # Rs 10 per crore
    "gst_rate": 0.18,                # on exchange + SEBI (+ brokerage, which is zero)
    "dp_per_sell": 15.93,            # Rs per scrip per sell day (CDSL Rs 13.5 + GST)
    "slippage": 0.0003,              # Nifty 50 names
}
# Former NSE symbols of today's names (renames, mergers). Matched after the symbol and before the ISIN.
ALIASES = {"ETERNAL": ["ZOMATO"], "LTM": ["LTIM", "LTI"], "TMPV": ["TATAMOTORS"], "SHRIRAMFIN": ["SRTRANSFIN"],
           "UPL": ["UNIPHOS"], "TATACONSUM": ["TATAGLOBAL", "TATATEA"], "ADANIPORTS": ["MUNDRAPORT"],
           "HEROMOTOCO": ["HEROHONDA"], "BAJFINANCE": ["BAJAUTOFIN"], "INFY": ["INFOSYSTCH"],
           "AXISBANK": ["UTIBANK"], "HINDUNILVR": ["HINDLEVER"], "BHARTIARTL": ["BHARTI"]}


def cost_per_side() -> float:
    """Average per-side cost: buys and sells are equally frequent in a turnover count."""
    c = COSTS
    common = c["stt"] + c["exchange"] + c["sebi"] + c["gst_rate"] * (c["exchange"] + c["sebi"]) + c["slippage"]
    buy = common + c["stamp_buy"]
    sell = common + c["dp_per_sell"] / POSITION
    return (buy + sell) / 2


# ------------------------------------------------------------------ bhavcopy

def cache_dir() -> Path:
    base = Path(os.environ.get("SENSEI_HOME") or ("E:/sensei" if os.name == "nt" and Path("E:/").exists() else HERE / ".cache"))
    d = base / "raw" / "bhav_cm"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bhav_url(d: date) -> str:
    if d >= UDIFF_FROM:
        return f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip"


def _missing_file() -> Path:
    return cache_dir() / "missing.json"


def fetch(d: date) -> pd.DataFrame | None:
    """Bhavcopy for day d as columns symbol, series, isin, open, close, prev; None if no session."""
    f = cache_dir() / f"{d:%Y%m%d}.csv"
    miss = json.loads(_missing_file().read_text()) if _missing_file().exists() else []
    if not f.exists():
        if str(d) in miss:
            return None
        raw = None
        for attempt in range(4):
            try:
                r = requests.get(bhav_url(d), headers=UA, timeout=30)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (403, 404):  # 404 = no session that day
                break
            if r.status_code == 200 and r.content[:2] == b"PK":
                raw = r.content
                break
            time.sleep(2 ** attempt)
        time.sleep(0.4)  # polite
        if raw is None:
            if d < date.today() - timedelta(days=3):
                miss.append(str(d))
                _missing_file().write_text(json.dumps(sorted(set(miss))))
            return None
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        df.columns = [c.strip() for c in df.columns]
        if "TckrSymb" in df.columns:
            df = df.rename(columns={"TckrSymb": "symbol", "SctySrs": "series", "ISIN": "isin", "OpnPric": "open",
                                    "ClsPric": "close", "PrvsClsgPric": "prev"})
        else:
            df = df.rename(columns={"SYMBOL": "symbol", "SERIES": "series", "ISIN": "isin", "OPEN": "open",
                                    "CLOSE": "close", "PREVCLOSE": "prev"})
            if "isin" not in df:
                df["isin"] = ""
        df = df[df["series"].astype(str).str.strip().isin(["EQ", "BE", "BZ"])]
        df = df[["symbol", "series", "isin", "open", "close", "prev"]]
        df.to_csv(f, index=False)
    df = pd.read_csv(f)
    df["symbol"] = df["symbol"].astype(str).str.strip()
    return df


def trading_days_after(t: date, h: int, max_gap: int = 30) -> list[tuple[date, pd.DataFrame]]:
    out, d = [], t
    while len(out) < h:
        d += timedelta(days=1)
        if (d - t).days > h * 3 + max_gap:
            raise RuntimeError(f"could not find {h} sessions after {t}")
        b = fetch(d)
        if b is not None and len(b):
            out.append((d, b))
    return out


def isin_map() -> dict[str, str]:
    """Current symbol -> ISIN, from the newest available bhavcopy."""
    d = date.today()
    for _ in range(15):
        d -= timedelta(days=1)
        b = fetch(d)
        if b is not None and len(b):
            return dict(zip(b["symbol"], b["isin"]))
    return {}


def row_for(b: pd.DataFrame, sym: str, isin: str) -> pd.Series | None:
    for cand in [sym] + ALIASES.get(sym, []):
        m = b[b["symbol"] == cand]
        if len(m):
            return m.sort_values("series").iloc[0]
    if isin:
        m = b[b["isin"] == isin]
        if len(m):
            return m.iloc[0]
    return None


# ------------------------------------------------------------------ dividends (calendar only)

_DIV: dict[str, tuple] = {}


def corporate_actions(sym: str) -> tuple[pd.Series, pd.Series]:
    """(dividends in rupees per share of the ex-date, split/bonus ratios), indexed by ex-date."""
    if sym not in _DIV:
        try:
            import yfinance as yf
            t = yf.Ticker(f"{sym}.NS")
            dv, sp = t.dividends.copy(), t.splits.copy()
            for x in (dv, sp):
                x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
            sp = sp[sp > 0]
            # yfinance restates past dividends for later splits/bonus issues: undo that
            later = np.array([float(sp[sp.index > d].prod()) if len(sp) else 1.0 for d in dv.index])
            _DIV[sym] = (dv * later, sp)
        except Exception as e:  # noqa: BLE001
            print(f"  corporate actions for {sym} unavailable: {e}")
            _DIV[sym] = (pd.Series(dtype=float), pd.Series(dtype=float))
    return _DIV[sym]


# ------------------------------------------------------------------ recompute

def stock_window(sym: str, isin: str, days: list[tuple[date, pd.DataFrame]], use_ca: bool = True) -> dict:
    """days[0] is the signal day t, days[1..h] the holding window. Close-to-close chain;
    on an ex-date the previous close is restated in today's share units (split/bonus ratio)
    and net of the dividend, the same convention as an auto-adjusted series."""
    divs, splits = corporate_actions(sym) if use_ca else (pd.Series(dtype=float), pd.Series(dtype=float))
    rows = []
    for d, b in days:
        r = row_for(b, sym, isin)
        if r is None:
            return {"ok": False, "why": f"no row on {d}"}
        rows.append((d, float(r["open"]), float(r["close"])))
    lr, ca = [], []
    for j in range(1, len(rows)):
        d, _, c = rows[j]
        prev = rows[j - 1][2]
        ts = pd.Timestamp(d)
        sr = float(splits[splits.index == ts].prod()) if len(splits) and (splits.index == ts).any() else 1.0
        dv = float(divs[divs.index == ts].sum()) if len(divs) else 0.0
        base = prev / sr
        lr.append(math.log(c / prev))
        ca.append(math.log(sr) + (-math.log(1 - dv / base) if dv > 0 else 0.0))
    fwd = sum(lr) + sum(ca)
    gap = math.log(rows[1][1] / rows[0][2]) + ca[0]
    return {"ok": True, "fwd": fwd, "gap": gap, "div_term": sum(ca)}


def sensei_calendar() -> set:
    """Session dates in Sensei's own ^NSEI series, read straight from its parquet (no Sensei code)."""
    f = Path(os.environ.get("SENSEI_HOME") or "E:/sensei") / "data" / "prices.parquet"
    if not f.exists():
        return set()
    px = pd.read_parquet(f, columns=["ticker", "date"])
    return set(pd.to_datetime(px.loc[px["ticker"] == "^NSEI", "date"]).dt.date)


_CAL: list = []


def missing_sessions(days) -> list[str]:
    if not _CAL:
        _CAL.append(sensei_calendar())
    cal = _CAL[0]
    return [str(d) for d, _ in days[1:] if cal and d not in cal]


def recompute_row(row: pd.Series, h: int, isins: dict, use_div: bool = True) -> dict:
    t = pd.Timestamp(row["date"]).date()
    b0 = fetch(t)
    if b0 is None:
        return {"date": str(t), "status": "ERROR", "why": "no bhavcopy on the signal day"}
    days = [(t, b0)] + trading_days_after(t, h)
    held = [s for s in str(row["held"]).split("|") if s]
    new = set(s for s in str(row["new"]).split("|") if s) if isinstance(row["new"], str) else set()
    universe = [s for s in str(row["universe"]).split("|") if s]
    win = {}
    for tk in universe:
        sym = tk.replace(".NS", "")
        win[tk] = stock_window(sym, isins.get(sym, ""), days, use_div)
    bad = {k: v["why"] for k, v in win.items() if not v["ok"]}
    if bad:  # every stock must be found, or the market average is not the backtest's
        return {"date": str(t), "status": "ERROR", "why": bad}
    uni = universe
    pick_ret = np.mean([win[tk]["fwd"] - (win[tk]["gap"] if tk in new else 0.0) for tk in held])
    mkt = np.mean([win[tk]["fwd"] for tk in uni])
    cps = cost_per_side()
    n_trades = len(new) + int(row["sells"]) + (len(held) if str(row.get("exit_after", "")).lower() == "true" else 0)
    cost = n_trades * cps / len(held)
    net = pick_ret - mkt - cost
    return {"date": str(t), "exit_date": str(days[-1][0]), "held": held, "new": sorted(new),
            "universe_n": len(universe), "universe_missing": bad, "pick_ret": pick_ret, "market": mkt,
            "cost": cost, "net_audit": net, "net_ledger": float(row["net"]),
            "diff_pp": (net - float(row["net"])) * 100, "cost_ledger": float(row["cost"]),
            "div_term_picks": float(np.mean([win[tk]["div_term"] for tk in held])),
            "sessions_missing_in_sensei_calendar": missing_sessions(days)}


def main() -> int:
    ap = argparse.ArgumentParser()
    base = Path(os.environ.get("SENSEI_HOME") or "E:/sensei") / "results" / "acc" / "ledgers" / "h5_rank_ext_V2.csv"
    ap.add_argument("--ledger", default=str(base if base.exists() else HERE / "fixtures" / "h5_rank_ext_V2.csv"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "out" / "recompute.json"))
    a = ap.parse_args()
    seed = a.seed if a.seed is not None else int(datetime.now().strftime("%Y%m%d"))
    led = pd.read_csv(a.ledger)
    h = int(led["h"].iloc[0])
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(led)), a.n))
    if fetch(date(2025, 11, 3)) is None:  # a known session: NSE refuses this machine (e.g. a cloud runner)
        print("SKIPPED: NSE archive not reachable from this machine")
        return 3
    isins = isin_map()
    print(f"ledger {Path(a.ledger).name}: {len(led)} rebalances, h={h}, seed={seed}, picked rows {idx}")
    print(f"itemised cost per side {cost_per_side():.5%} (Sensei base 0.15000%)")
    res = []
    for i in idx:
        r = recompute_row(led.iloc[i], h, isins)
        if r.get("status") != "ERROR":
            r["status"] = "PASS" if abs(r["diff_pp"]) <= TOL * 100 else "FAIL"
            if r["status"] == "FAIL" and r["sessions_missing_in_sensei_calendar"]:
                r["cause"] = ("data defect: NSE session " + ", ".join(r["sessions_missing_in_sensei_calendar"])
                              + " is missing from Sensei's ^NSEI calendar, so the backtest window is h+1 sessions")
        res.append(r)
        if r["status"] == "ERROR":
            print(f"  {r['date']}: ERROR {r['why']}")
        else:
            print(f"  {r['date']}..{r['exit_date']}  picks {','.join(t.replace('.NS', '') for t in r['held'])}  "
                  f"ledger {r['net_ledger']:+.4%}  audit {r['net_audit']:+.4%}  diff {r['diff_pp']:+.4f} pp  "
                  f"(corp. actions {r['div_term_picks']:+.4%})  {r['status']}"
                  + (f"  [{r['cause']}]" if r.get("cause") else ""))
    ok = all(r["status"] == "PASS" for r in res)
    out = {"check": "independent_recompute", "ledger": Path(a.ledger).name, "seed": seed, "tolerance_pp": TOL * 100,
           "cost_per_side_itemised": cost_per_side(), "rows": res, "pass": ok,
           "ran_at": datetime.now().isoformat(timespec="seconds")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
