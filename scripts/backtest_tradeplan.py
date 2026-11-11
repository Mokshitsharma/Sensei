"""Path-dependent backtest of the trade plan, confidence bands and reliability.

    python scripts/backtest_tradeplan.py            # uses results/horizon/LATEST

For every BUY/SELL the walk-forward backtest issued at a metric cutoff:
plan levels from that day only (src/horizon/tradeplan.py): quantile prices
from the walk-forward model, ATR and support/resistance as known that day
(src/horizon/levels.py builds levels bar by bar). Then the next h daily bars
decide T1 / T2 / SL / expiry.

Tuned on validation only, then applied unchanged to test:
- minimum R:R (grid 1.0-2.5): best average return per trade with >= 30 trades
- confidence: P(signal correct) = calibrated P(beat +cost) for BUY; for SELL
  an isotonic fit of P(return < -cost) on the raw score. Band edges: the
  lowest probability at which validation signals were right >= 75% (High)
  and >= 60% (Medium); defaults 0.75 / 0.60 when no edge reaches it.
- reliability: all predictions bucketed by calibrated probability
  (50-60 ... 90+), predicted vs realised rate, flagged when off by > 5 pts.
  Test miscalibration is reported, never re-fitted on test.

Writes results/horizon/<run>/tradeplan/{summary.json, trades.parquet,
track_record.json} and TRADEPLAN.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.clean import clean_prices  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import HORIZON_LABELS  # noqa: E402
from src.horizon.levels import build_all  # noqa: E402
from src.horizon.signal import Calibrator  # noqa: E402
from src.horizon.tradeplan import make_plan, simulate, summarize  # noqa: E402
from src.utils import paths  # noqa: E402

RR_GRID = [1.0, 1.25, 1.5, 2.0, 2.5]
BUCKETS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)]


def band_edges(conf: np.ndarray, correct: np.ndarray, target: float, default: float, min_n: int = 30) -> float:
    for t in np.round(np.arange(0.5, 0.96, 0.01), 2):
        sel = conf >= t
        if sel.sum() >= min_n and correct[sel].mean() >= target:
            return float(t)
    return default


def band(conf, hi, lo):
    return np.where(conf >= hi, "High", np.where(conf >= lo, "Medium", "Low"))


def reliability(p: np.ndarray, y: np.ndarray) -> list[dict]:
    out = []
    for a, b in BUCKETS:
        sel = (p >= a) & (p < b)
        n = int(sel.sum())
        row = {"bucket": f"{int(a * 100)}-{min(100, int(b * 100))}", "n": n}
        if n:
            row.update(predicted=float(p[sel].mean()), actual=float(y[sel].mean()))
            row["gap_pts"] = round((row["actual"] - row["predicted"]) * 100, 1)
            row["miscalibrated"] = abs(row["gap_pts"]) > 5
        out.append(row)
    return out


def main() -> int:
    paths.setup_env()  # temp files -> SENSEI_HOME/tmp
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--cost", type=float, default=0.005)
    args = ap.parse_args()
    runs = paths.results_dir("horizon")
    run_dir = runs / (args.run or (runs / "LATEST").read_text().strip())
    run = json.loads((run_dir / "run.json").read_text())
    out_dir = run_dir / "tradeplan"
    out_dir.mkdir(exist_ok=True)

    bars, _ = clean_prices(read_prices_parquet(paths.prices_parquet(), tickers=backtest_universe() + [INDEX_TICKER],
                                               columns=["ticker", "date", "open", "high", "low", "close", "volume"]))
    _, lvl = build_all(bars)
    stocks = bars[bars.ticker != INDEX_TICKER].sort_values(["ticker", "date"]).reset_index(drop=True)
    tr = pd.concat([stocks["high"] - stocks["low"], (stocks["high"] - stocks.groupby("ticker")["close"].shift()).abs(),
                    (stocks["low"] - stocks.groupby("ticker")["close"].shift()).abs()], axis=1).max(axis=1)
    stocks["atr"] = tr.groupby(stocks["ticker"]).transform(lambda s: s.rolling(14).mean())
    stocks = stocks.merge(lvl, on=["ticker", "date"], how="left")
    by_t = {t: g.reset_index(drop=True) for t, g in stocks.groupby("ticker")}
    pos = {t: {d: i for i, d in enumerate(g["date"])} for t, g in by_t.items()}

    summary, track, all_trades = {"run_id": run["run_id"], "cost": args.cost, "horizons": {}}, {}, []
    lc = np.log1p(args.cost)
    for h_str, rec in sorted(run["horizons"].items(), key=lambda kv: int(kv[0])):
        h = int(h_str)
        p = pd.read_parquet(run_dir / "predictions" / f"h{h}.parquet")
        p["period"] = p["period"].astype(str)
        p["signal"] = p["signal"].astype(str)
        val_all = p[p["period"] == "validation"]
        # SELL confidence: calibrated P(return < -cost), fitted on validation only
        sell_cal = Calibrator.fit(1 - val_all["p_raw"].to_numpy(), (val_all["fwd"] < -lc).to_numpy())
        p["conf"] = np.where(p["signal"] == "SELL", sell_cal(1 - p["p_raw"]), p["p_cal"])
        rel = {per: reliability(p.loc[p.period == per, "p_cal"].to_numpy(),
                                (p.loc[p.period == per, "fwd"] > lc).to_numpy())
               for per in ("validation", "test") if (p.period == per).any()}

        sig = p[p["is_cutoff"] & p["signal"].isin(["BUY", "SELL"]) & p["period"].isin(["validation", "test"])]
        rows = []
        for r in sig.itertuples(index=False):
            g = by_t.get(r.ticker)
            i = pos.get(r.ticker, {}).get(r.date)
            if g is None or i is None:
                continue
            x = g.iloc[i]
            plan = make_plan(r.signal, float(x["close"]), float(x["atr"]), float(r.price_lo), float(r.pred_price),
                             float(r.price_hi), float(x["support_level"]), float(x["resistance_level"]),
                             float(x["next_resistance_level"]))
            fut = g.iloc[i + 1: i + 1 + h]
            res = simulate(plan, fut["open"].to_numpy(float), fut["high"].to_numpy(float),
                           fut["low"].to_numpy(float), fut["close"].to_numpy(float), args.cost)
            hold = float(np.expm1(r.fwd)) if r.signal == "BUY" else float(-np.expm1(r.fwd))
            rows.append({"ticker": r.ticker, "date": r.date, "horizon": h, "period": r.period, "side": r.signal,
                         "conf": float(r.conf), "correct": bool((r.fwd > lc) if r.signal == "BUY" else (r.fwd < -lc)),
                         "rr": plan.rr, "valid": plan.valid, "t1": plan.t1, "t2": plan.t2, "sl": plan.sl,
                         "hold_return": hold - args.cost, "resolved": len(fut) == h, **res})
        trades = pd.DataFrame(rows)
        if trades.empty:
            continue
        trades = trades[trades["resolved"] & trades["valid"]]
        v = trades[trades.period == "validation"]
        # tune minimum R:R on validation
        best_rr, best = 1.5, -np.inf
        for k in RR_GRID:
            s = v[(v.rr >= k) & v.filled]
            if len(s) >= 30 and s["ret"].mean() > best:
                best_rr, best = k, s["ret"].mean()
        vb = v[v.side == "BUY"]
        hi_e = band_edges(vb["conf"].to_numpy(), vb["correct"].to_numpy(), 0.75, 0.75)
        lo_e = band_edges(vb["conf"].to_numpy(), vb["correct"].to_numpy(), 0.60, 0.60)
        lo_e = min(lo_e, hi_e)
        trades["band"] = band(trades["conf"].to_numpy(), hi_e, lo_e)
        trades["passes_rr"] = trades["rr"] >= best_rr
        all_trades.append(trades)

        hs = {"label": HORIZON_LABELS[h], "rr_min": best_rr, "band_edges": {"high": hi_e, "medium": lo_e},
              "sell_calibrator": {"x": sell_cal.x, "y": sell_cal.y},
              "reliability": rel, "periods": {}}
        test_all = p[p["is_cutoff"] & (p["period"] == "test")]
        for per in ("validation", "test"):
            t = trades[(trades.period == per) & trades.passes_rr]
            if t.empty:
                continue
            block = {"all": summarize(t)}
            for side in ("BUY", "SELL"):
                ts = t[t.side == side]
                if len(ts):
                    block[side] = summarize(ts)
                    block[side]["by_band"] = {b: summarize(ts[ts.band == b]) for b in ("High", "Medium", "Low")
                                              if (ts.band == b).any()}
                    block[side]["signal_hold_return"] = float(ts["hold_return"].mean())
            grid = test_all if per == "test" else p[p["is_cutoff"] & (p["period"] == "validation")]
            block["buy_and_hold_avg_return"] = float(np.expm1(grid["fwd"].dropna()).mean())
            block["rr_filtered_out"] = float(1 - len(t) / max(1, len(trades[trades.period == per])))
            hs["periods"][per] = block
        summary["horizons"][h_str] = hs
        tt = trades[(trades.period == "test") & trades.passes_rr & trades.filled]
        track[h_str] = {f"{s}|{b}": {"n": int(len(g)), "t1_hit": float(g.t1_hit.mean()), "sl_hit": float(g.sl_hit.mean()),
                                     "avg_return": float(g.ret.mean()), "period": "test"}
                        for (s, b), g in tt.groupby(["side", "band"])}
        print(f"h={h}: rr_min={best_rr} bands={hi_e}/{lo_e} test trades={len(tt)}")
        del p

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "track_record.json").write_text(json.dumps(track, indent=2))
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_parquet(out_dir / "trades.parquet", index=False)
    (run_dir / "TRADEPLAN.md").write_text(report(summary), encoding="utf-8")
    print(f"wrote {out_dir}")
    return 0


def _p(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.1f}%"


def report(s: dict) -> str:
    L = ["# Trade-plan backtest\n",
         "**Not investment advice. Past performance does not guarantee future results.**\n",
         f"Every BUY/SELL from the walk-forward run `{s['run_id']}` at 2-week cutoffs got a plan from that day's data. "
         "The plan was entry ±0.5 ATR, T1 = min(median forecast, nearest resistance), T2 = min(90th percentile, next "
         "resistance), and SL = max(10th percentile, nearest support − 0.5 ATR); SELL mirrors it. Fills happen at the "
         "next open if it is inside the entry zone. When a target and the stop are both inside one day's range, the "
         f"stop counts. Returns are after a {s['cost']:.1%} round trip. The minimum R:R and the confidence band edges "
         "were chosen on validation and applied unchanged to test.\n",
         "## Test period, signals passing the R:R filter\n",
         "| Horizon | Side | Trades | T1 hit | T2 hit | SL hit | Expired (no target) | Avg days to T1 | Avg return/trade | Win rate | Profit factor | Max DD (all signals) | Hold signal to horizon | Buy-and-hold avg | Min R:R |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h, hs in s["horizons"].items():
        blk = hs["periods"].get("test")
        if not blk:
            continue
        for side in ("BUY", "SELL"):
            m = blk.get(side)
            if not m or not m.get("n_trades"):
                continue
            d = m.get("avg_days_to_t1")
            pf = m.get("profit_factor")
            L.append(f"| {hs['label']} | {side} | {m['n_trades']} | {_p(m['t1_hit'])} | {_p(m['t2_hit'])} | "
                     f"{_p(m['sl_hit'])} | {_p(m['expired_no_target'])} | {'–' if d is None else f'{d:.0f}'} | "
                     f"{_p(m['avg_return'])} | {_p(m['win_rate'])} | {'–' if pf is None else f'{pf:.2f}'} | "
                     f"{_p(m['max_drawdown'])} | {_p(m.get('signal_hold_return'))} | {_p(blk['buy_and_hold_avg_return'])} | "
                     f"{hs['rr_min']} |")
    L.append("\n## By confidence band (test, BUY)\n")
    L.append("| Horizon | Band edges (High / Medium) | Band | Trades | T1 hit | SL hit | Avg return/trade |")
    L.append("|---|---|---|---|---|---|---|")
    for h, hs in s["horizons"].items():
        b = ((hs["periods"].get("test") or {}).get("BUY") or {}).get("by_band", {})
        for name in ("High", "Medium", "Low"):
            m = b.get(name)
            if m and m.get("n_trades"):
                L.append(f"| {hs['label']} | {hs['band_edges']['high']:.2f} / {hs['band_edges']['medium']:.2f} | {name} | "
                         f"{m['n_trades']} | {_p(m['t1_hit'])} | {_p(m['sl_hit'])} | {_p(m['avg_return'])} |")
    L.append("\n## Reliability (all predictions, calibrated P(beat +cost))\n")
    L.append("| Horizon | Period | Bucket | n | Predicted | Actual | Gap (pts) |")
    L.append("|---|---|---|---|---|---|---|")
    for h, hs in s["horizons"].items():
        for per, rows in hs["reliability"].items():
            for r in rows:
                if r["n"]:
                    flag = " ⚠" if r.get("miscalibrated") else ""
                    L.append(f"| {hs['label']} | {per} | {r['bucket']} | {r['n']} | {_p(r['predicted'])} | "
                             f"{_p(r['actual'])} | {r['gap_pts']:+.1f}{flag} |")
    L.append("\n⚠ = off by more than 5 points. Calibration is fitted on validation, so validation rows are in-sample. "
             "A test gap shows drift since the validation window. It is reported, not re-fitted on test.\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
