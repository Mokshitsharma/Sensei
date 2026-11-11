"""Tool Verifier: score another tool's past price targets the way Sensei scores its own.

Input: a CSV with one prediction per row.
  date          YYYY-MM-DD, the trading day the prediction was made (after its close)
  ticker        Yahoo symbol, e.g. RELIANCE.NS (".NS" is added when missing)
  direction     up | down
  target_price  the price the tool said would be reached
  horizon_days  optional, 1..21 trading days (default 1)

Scoring (same rules as the price-target label A, src/targets/labels.py):
  hit       the target is touched within bars t+1..t+h (high for up, low for down)
  baseline  for the same ticker and direction, the share of the previous
            BASELINE_DAYS signal days whose next h bars touched a target at
            the same log distance from that day's close (no model, same
            distance), so a tool cannot look good by setting near targets
  edge      hit rate - mean baseline; 95% CI by stationary bootstrap of
            prediction dates (src/targets/metrics._boot, block ~ h)
  P&L       entry at the signal-day close, exit at the target when a bar
            reaches it (at the open if it gaps through), else the close of
            bar t+h; COST_PER_SIDE per side. This is the entry='close',
            no-stop path of scripts/targets_validate.simulate (tested equal).
Rows whose h bars have not happened yet are "unresolved" and not scored.
Nothing is written to disk: the CSV and the prices live only in memory.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from src.targets.metrics import _boot

MAX_BYTES = 1_000_000
MAX_ROWS = 5000
MAX_TICKERS = 25
MAX_H = 21
BASELINE_DAYS = 504
MIN_BASELINE_DAYS = 60
COST_PER_SIDE = 0.001
REQUIRED = ["date", "ticker", "direction", "target_price"]
OPTIONAL = ["horizon_days"]
_TICKER = re.compile(r"^[A-Z0-9&\-^.]{1,20}$")

PriceFetcher = Callable[[list[str], str, str], pd.DataFrame]


@dataclass
class Parsed:
    rows: pd.DataFrame
    errors: list[dict] = field(default_factory=list)


def _err(row: int | None, column: str | None, message: str) -> dict:
    return {"row": row, "column": column, "message": message}


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def parse_csv(raw: bytes) -> Parsed:
    """Validate the upload. Row numbers are 1-based data rows (header excluded)."""
    if len(raw) > MAX_BYTES:
        return Parsed(pd.DataFrame(), [_err(None, None, f"File is larger than {MAX_BYTES // 1000} KB.")])
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return Parsed(pd.DataFrame(), [_err(None, None, "File is not UTF-8 text. Save it as CSV (UTF-8).")])
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, skip_blank_lines=True)
    except Exception:
        return Parsed(pd.DataFrame(), [_err(None, None, "File could not be read as CSV.")])
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return Parsed(pd.DataFrame(), [_err(None, c, f"Missing required column '{c}'.") for c in missing])
    if df.empty:
        return Parsed(pd.DataFrame(), [_err(None, None, "File has a header but no rows.")])
    if len(df) > MAX_ROWS:
        return Parsed(pd.DataFrame(), [_err(None, None, f"File has {len(df)} rows; the limit is {MAX_ROWS}.")])

    errors: list[dict] = []
    out = []
    for i, r in enumerate(df.to_dict("records"), start=1):
        bad = False
        d = pd.to_datetime(_s(r.get("date")), format="%Y-%m-%d", errors="coerce")
        if pd.isna(d):
            errors.append(_err(i, "date", "Use YYYY-MM-DD."))
            bad = True
        t = _s(r.get("ticker")).upper()
        if t and "." not in t and not t.startswith("^"):
            t += ".NS"
        if not _TICKER.match(t):
            errors.append(_err(i, "ticker", "Use a Yahoo symbol such as RELIANCE.NS."))
            bad = True
        side = _s(r.get("direction")).lower()
        side = {"up": "up", "buy": "up", "long": "up", "down": "dn", "dn": "dn", "sell": "dn", "short": "dn"}.get(side)
        if side is None:
            errors.append(_err(i, "direction", "Use up or down."))
            bad = True
        tp = pd.to_numeric(_s(r.get("target_price")).replace(",", ""), errors="coerce")
        if pd.isna(tp) or tp <= 0:
            errors.append(_err(i, "target_price", "Use a positive number."))
            bad = True
        hraw = _s(r.get("horizon_days"))
        h = 1
        if hraw:
            hv = pd.to_numeric(hraw, errors="coerce")
            if pd.isna(hv) or hv != int(hv) or not 1 <= int(hv) <= MAX_H:
                errors.append(_err(i, "horizon_days", f"Use a whole number from 1 to {MAX_H}."))
                bad = True
            else:
                h = int(hv)
        if not bad:
            out.append({"row": i, "date": d.normalize(), "ticker": t, "side": side, "target_price": float(tp), "h": h})
    rows = pd.DataFrame(out, columns=["row", "date", "ticker", "side", "target_price", "h"])
    if rows["ticker"].nunique() > MAX_TICKERS:
        return Parsed(pd.DataFrame(), errors + [_err(None, "ticker", f"At most {MAX_TICKERS} different tickers per file.")])
    return Parsed(rows, errors)


def _baseline(close: np.ndarray, hi: np.ndarray, lo: np.ndarray, i: int, h: int, side: str, dist: float) -> float:
    """Touch rate of a target `dist` (log) away in direction `side`, over the
    BASELINE_DAYS signal days before i whose h-bar window ends by bar i."""
    a, b = max(0, i - BASELINE_DAYS - h), i - h + 1  # signal days j with j + h <= i
    if b - a < MIN_BASELINE_DAYS:
        return np.nan
    js = np.arange(a, b)
    win = np.lib.stride_tricks.sliding_window_view(hi if side == "up" else lo, h)  # win[m] = x[m .. m+h-1]
    ext = win[js + 1].max(axis=1) if side == "up" else win[js + 1].min(axis=1)
    lev = np.log(ext / close[js])
    return float(np.mean(lev >= dist) if side == "up" else np.mean(lev <= -dist))


def _trade(o: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, i: int, h: int, sgn: float,
           tgt: float, cost: float) -> tuple[float, float, str]:
    """entry='close', no stop: mirrors scripts/targets_validate.simulate."""
    px_in = cl[i]
    for j in range(1, h + 1):
        if sgn * (o[i + j] - tgt) >= 0:
            px_out, why = o[i + j], "target_gap"
            break
        fav = hi[i + j] if sgn > 0 else lo[i + j]
        if sgn * (fav - tgt) >= 0:
            px_out, why = tgt, "target"
            break
    else:
        px_out, why = cl[i + h], "horizon"
    gross = sgn * (px_out / px_in - 1)
    return float(gross), float(gross - 2 * cost), why


def score(rows: pd.DataFrame, bars: pd.DataFrame, cost: float = COST_PER_SIDE) -> dict:
    """rows from parse_csv; bars: ticker, date, open, high, low, close (daily)."""
    per_row: list[dict] = []
    issues: list[dict] = []
    by_t = {t: g.sort_values("date").reset_index(drop=True) for t, g in bars.groupby("ticker")} if len(bars) else {}
    for r in rows.itertuples(index=False):
        g = by_t.get(r.ticker)
        base = {"row": r.row, "date": str(r.date.date()), "ticker": r.ticker,
                "direction": "up" if r.side == "up" else "down", "target_price": r.target_price, "h": r.h}
        if g is None or g.empty:
            issues.append(_err(r.row, "ticker", f"No price data found for {r.ticker}."))
            per_row.append({**base, "status": "no_data"})
            continue
        dates = g["date"].to_numpy()
        pos = np.searchsorted(dates, np.datetime64(r.date))
        if pos >= len(dates) or dates[pos] != np.datetime64(r.date):
            issues.append(_err(r.row, "date", f"{base['date']} is not a trading day for {r.ticker}."))
            per_row.append({**base, "status": "no_data"})
            continue
        o, hi, lo, cl = (g[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        c0 = cl[pos]
        sgn = 1.0 if r.side == "up" else -1.0
        dist = sgn * np.log(r.target_price / c0)
        if dist <= 0:
            issues.append(_err(r.row, "target_price", "Target is not beyond the close in the stated direction."))
            per_row.append({**base, "status": "invalid", "close": c0})
            continue
        if pos + r.h >= len(dates):
            per_row.append({**base, "status": "unresolved", "close": c0, "distance_pct": float(np.expm1(dist))})
            continue
        path = hi[pos + 1: pos + r.h + 1] if r.side == "up" else lo[pos + 1: pos + r.h + 1]
        hit = bool(path.max() >= r.target_price) if r.side == "up" else bool(path.min() <= r.target_price)
        gross, net, why = _trade(o, hi, lo, cl, pos, r.h, sgn, r.target_price, cost)
        per_row.append({**base, "status": "scored", "close": c0, "distance_pct": float(np.expm1(dist)),
                        "hit": hit, "baseline": _baseline(cl, hi, lo, pos, r.h, r.side, dist),
                        "gross": gross, "net": net, "exit": why})
    return {"rows": per_row, "issues": issues, "summary": summarize(per_row, len(rows), cost)}


def summarize(per_row: list[dict], n_valid: int, cost: float = COST_PER_SIDE) -> dict:
    s = pd.DataFrame([r for r in per_row if r.get("status") == "scored"])
    out = {"n_uploaded_valid": n_valid, "n_scored": int(len(s)), "coverage": (len(s) / n_valid) if n_valid else 0.0,
           "n_unresolved": sum(r.get("status") == "unresolved" for r in per_row),
           "cost_per_side": cost, "baseline_days": BASELINE_DAYS}
    if s.empty:
        return out
    hit = s["hit"].astype(float).to_numpy()
    b = s["baseline"].astype(float).to_numpy()
    ok = np.isfinite(b)
    h = int(round(float(s["h"].median())))
    out.update({
        "hit_rate": float(hit.mean()),
        "avg_distance_pct": float(s["distance_pct"].mean()),
        "pnl_avg_net": float(s["net"].mean()), "pnl_sum_net": float(s["net"].sum()),
        "pnl_avg_gross": float(s["gross"].mean()), "trade_win_rate": float((s["net"] > 0).mean()),
        "dates": [str(s["date"].min()), str(s["date"].max())], "median_h": h,
        "n_baseline": int(ok.sum()),
    })
    if ok.any():
        hb, bb, dd = hit[ok], b[ok], s.loc[ok, "date"]
        out["baseline"] = float(bb.mean())
        out["edge"] = float(hb.mean() - bb.mean())
        lo, hi = _boot(dd, lambda w: (w * (hb - bb)).sum() / w.sum() if w.sum() > 0 else np.nan, h)
        out["edge_lo"], out["edge_hi"] = lo, hi
    return out


def verdict(summary: dict) -> str:
    """One plain sentence built only from the numbers in `summary`."""
    n = summary.get("n_scored", 0)
    if n == 0:
        return "No prediction could be scored yet, so there is no verdict."
    hr = summary["hit_rate"]
    parts = [f"{n} predictions scored: targets were reached {hr:.0%} of the time"]
    if summary.get("baseline") is not None:
        parts.append(f"against {summary['baseline']:.0%} for targets at the same distance with no tool")
    s = ", ".join(parts) + "."
    lo, hi = summary.get("edge_lo"), summary.get("edge_hi")
    if lo is None or hi is None:
        s += " The sample is too small for a confidence interval on the edge."
    elif lo > 0:
        s += " The edge over the baseline is positive at 95% confidence."
    elif hi < 0:
        s += " The tool did worse than the baseline at 95% confidence."
    else:
        s += " The edge is not distinguishable from zero at 95% confidence."
    net = summary.get("pnl_avg_net")
    if net is not None:
        s += (f" After {summary['cost_per_side']:.1%} costs per side, the average trade "
              f"{'made' if net > 0 else 'lost'} {abs(net):.2%}.")
    if n < 100:
        s += " Fewer than 100 scored predictions: treat this as early evidence."
    return s


def run(raw: bytes, fetch: PriceFetcher) -> dict:
    """Parse, fetch prices for the tickers and date span needed, score."""
    p = parse_csv(raw)
    if p.rows.empty:
        return {"ok": False, "errors": p.errors, "rows": [], "summary": None, "verdict": None}
    start = (p.rows["date"].min() - pd.Timedelta(days=int(BASELINE_DAYS * 1.6) + 40)).strftime("%Y-%m-%d")
    end = (p.rows["date"].max() + pd.Timedelta(days=int(MAX_H * 1.6) + 10)).strftime("%Y-%m-%d")
    bars = fetch(sorted(p.rows["ticker"].unique()), start, end)
    bars = bars[["ticker", "date", "open", "high", "low", "close"]].dropna() if len(bars) else bars
    if len(bars):
        bars = bars.assign(date=pd.to_datetime(bars["date"]).dt.normalize())
    res = score(p.rows, bars)
    return {"ok": True, "errors": p.errors + res["issues"], "rows": res["rows"], "summary": res["summary"],
            "verdict": verdict(res["summary"])}
