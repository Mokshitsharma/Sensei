"""Swing ranking re-simulation on existing CV OOF scores (no retraining).

Registered in brain/ACCURACY-PREREG.md (amendment 2026-11-15) before any result:
- entry at the next open for newly bought names; held names keep close-to-close
- costs by turnover: each replaced slot pays one sell + one buy (0.15% per side)
- V0 full rebalance, V1 hysteresis top-10, V2 hysteresis top-15, V3 V1 + cost gate
- portfolio lx: long TOP_N vs. the same-day equal-weight universe (close to close)

Usage: python scripts/rank_sim.py            # all 12 registered trials
       python scripts/rank_sim.py --regime   # amendment (b): one trial, V2R
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.acc import mlog  # noqa: E402
from src.acc.costs import COST_PER_SIDE  # noqa: E402
from src.utils import paths  # noqa: E402

TOP_N = 5
HOLD_START = pd.Timestamp("2026-05-11")
OUT = paths.results_dir("acc")
LEDGERS = paths.results_dir("acc", "ledgers")  # per-rebalance picks + returns, read by audit/recompute.py
SETS = [(5, "rank"), (5, "rank_ext"), (10, "rank")]
VARIANTS = {"V0": dict(buffer=TOP_N, gate=None), "V1": dict(buffer=10, gate=None),
            "V2": dict(buffer=15, gate=None), "V3": dict(buffer=10, gate=2 * COST_PER_SIDE)}
T_MIN = 2.5


def load(h: int, name: str) -> pd.DataFrame:
    caches = sorted((paths.home() / "cache").glob(f"acc_h{h}_*.parquet"))
    if len(caches) != 1:
        raise SystemExit(f"expected one frame cache for h={h}, found {len(caches)}")
    f = pd.read_parquet(caches[0], columns=["rid", "date", "ticker", "end", "fwd", "open", "close"])
    f = f.sort_values(["ticker", "date"])
    f["gap"] = np.log(f.groupby("ticker")["open"].shift(-1) / f["close"])
    f = f[(f["date"] < HOLD_START) & (f["end"] < HOLD_START) & f["fwd"].notna()]
    oof = pd.read_parquet(OUT / f"h{h}" / name / "oof.parquet", columns=["rid", "score"])
    d = f.merge(oof, on="rid", how="inner")
    if len(d) != len(oof):
        raise SystemExit(f"h={h} {name}: {len(oof) - len(d)} OOF rows did not match the frame cache")
    return d[["date", "ticker", "fwd", "gap", "score"]]


def simulate(d: pd.DataFrame, h: int, buffer: int, gate: float | None, skip: set | None = None) -> pd.DataFrame:
    days = np.array(sorted(d["date"].unique()))[::h]
    by_day = {dt: g.set_index("ticker") for dt, g in d[d["date"].isin(set(days))].groupby("date")}
    held: list[str] = []
    rows = []
    for dt in days:
        g = by_day.get(dt)
        if g is None or len(g) < 2 * TOP_N:
            continue
        if skip is not None and dt in skip:  # regime off: sell all, sells charged to the last traded period
            if held and rows:
                rows[-1]["net"] -= len(held) * COST_PER_SIDE / TOP_N
                rows[-1]["cost"] += len(held) * COST_PER_SIDE / TOP_N
                rows[-1]["exit_after"] = True
            held = []
            continue
        g = g[g["gap"].notna()]
        order = list(g.sort_values("score", ascending=False).index)
        rank = {t: i + 1 for i, t in enumerate(order)}
        keep = [t for t in held if t in rank and rank[t] <= buffer]
        sells = len(held) - len(keep)
        if gate is not None:
            keep.sort(key=lambda t: g.at[t, "score"])  # weakest first
            for cand in [t for t in order if t not in keep]:
                if not keep or len(keep) < TOP_N:
                    break
                if g.at[cand, "score"] - g.at[keep[0], "score"] > gate:
                    keep.pop(0)
                    sells += 1
                    keep.append(cand)  # bought below, counted as new
                    keep.sort(key=lambda t: g.at[t, "score"])
                else:
                    break
        new = [t for t in keep if t not in held]
        for t in order:
            if len(keep) >= TOP_N:
                break
            if t not in keep:
                keep.append(t)
                new.append(t)
        ret = np.mean([g.at[t, "fwd"] - (g.at[t, "gap"] if t in new else 0.0) for t in keep])
        ex = ret - g["fwd"].mean()
        cost = (len(new) + sells) * COST_PER_SIDE / TOP_N
        rows.append({"date": dt, "net": ex - cost, "gross": ex, "turnover": len(new) / TOP_N,
                     "cost": cost, "held": "|".join(keep), "new": "|".join(new), "sells": sells,
                     "universe": "|".join(g.index)})
        held = keep
    return pd.DataFrame(rows)


def save_ledger(pr: pd.DataFrame, h: int, name: str, variant: str) -> Path:
    f = LEDGERS / f"h{h}_{name}_{variant}.csv"
    out = pr.copy()
    out.insert(0, "h", h)
    out.to_csv(f, index=False)
    return f


def log_trial(r: dict, f: Path) -> None:
    mlog.log_run("swing_rank", f"h{r['h']}|rank_sim|{r['set']}|{r['variant']}",
                 {k: r.get(k) for k in ("h", "set", "variant", "buffer", "gate")} | {"top_n": TOP_N, "cost_per_side": COST_PER_SIDE},
                 {k: r.get(k) for k in ("n", "mean", "t_stat", "share_positive", "top3_months_share", "ann_return",
                                        "mean_gross", "avg_turnover", "ic_mean")} | {"eligible": float(not r["fails"])},
                 data=[f], source="rank_sim.py")


def stats(pr: pd.DataFrame, h: int) -> dict:
    x = pr["net"].to_numpy()
    m = pr.groupby(pr["date"].dt.to_period("M"))["net"].sum()
    tot = x.sum()
    return {"n": int(len(x)), "mean": float(x.mean()),
            "t_stat": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
            "share_positive": float((x > 0).mean()),
            "top3_months_share": float(m.nlargest(3).sum() / tot) if tot > 0 else None,
            "ann_return": float(x.mean() * 252 / h), "mean_gross": float(pr["gross"].mean()),
            "avg_turnover": float(pr["turnover"].mean())}


def eligible(s: dict, ic: float | None) -> list[str]:
    fails = []
    if not (s["mean"] > 0 and s["t_stat"] > T_MIN):
        fails.append(f"t>{T_MIN}")
    if s["share_positive"] < 0.55:
        fails.append("pos>=55%")
    if s["top3_months_share"] is None or s["top3_months_share"] >= 0.50:
        fails.append("top3<50%")
    if not (ic and ic > 0):
        fails.append("IC>0")
    return fails


def regime_off_dates() -> set:
    """Dates where the ^NSEI close is below its 200-session SMA (known at that close)."""
    from src.data.nifty50 import INDEX_TICKER
    from src.etl.store import read_prices_parquet

    ix = read_prices_parquet(paths.prices_parquet(), tickers=[INDEX_TICKER], columns=["date", "ticker", "close"])
    ix = ix.sort_values("date")
    sma = ix["close"].rolling(200, min_periods=200).mean()
    return set(ix.loc[sma.notna() & (ix["close"] < sma), "date"])


def main_regime() -> int:
    """Amendment 2026-11-15 (b): one trial, V2R = h5 rank_ext V2 + regime filter."""
    h, name = 5, "rank_ext"
    d = load(h, name)
    ic = json.loads((OUT / f"h{h}" / name / "cv.json").read_text()).get("ic_mean")
    pr = simulate(d, h, **VARIANTS["V2"], skip=regime_off_dates())
    s = stats(pr, h)
    fails = eligible(s, ic) + ([] if s["n"] >= 300 else ["n>=300"])
    r = {"h": h, "set": name, "variant": "V2R", "ic_mean": ic, **s, "fails": fails}
    log_trial(r, save_ledger(pr, h, name, "V2R"))
    (OUT / "rank_sim_regime.json").write_text(json.dumps(r, indent=2, default=str))
    with open(OUT / "experiments.csv", "a", newline="") as fh:
        csv.writer(fh).writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), h, "rank_sim", f"{name}|V2R",
                                 json.dumps({k: r[k] for k in ("mean", "t_stat", "share_positive",
                                                               "top3_months_share", "avg_turnover", "fails")}),
                                 s["n"], "", s["share_positive"], "", "", s["mean"]])
    print(f"h={h} {name} V2R: n={s['n']} net={s['mean']:.4%} gross={s['mean_gross']:.4%} t={s['t_stat']:.2f} "
          f"pos={s['share_positive']:.1%} top3={s['top3_months_share']} turn={s['avg_turnover']:.2f} "
          f"ann={s['ann_return']:.1%} -> {'ELIGIBLE' if not fails else 'fails ' + ','.join(fails)}")
    return 0


def main() -> int:
    results = []
    for h, name in SETS:
        d = load(h, name)
        ic = json.loads((OUT / f"h{h}" / name / "cv.json").read_text()).get("ic_mean")
        for v, cfg in VARIANTS.items():
            pr = simulate(d, h, **cfg)
            s = stats(pr, h)
            fails = eligible(s, ic)
            r = {"h": h, "set": name, "variant": v, **cfg, "ic_mean": ic, **s, "fails": fails}
            results.append(r)
            log_trial(r, save_ledger(pr, h, name, v))
            print(f"h={h} {name:8s} {v}: n={s['n']} net={s['mean']:.4%} gross={s['mean_gross']:.4%} "
                  f"t={s['t_stat']:.2f} pos={s['share_positive']:.1%} top3={s['top3_months_share']} "
                  f"turn={s['avg_turnover']:.2f} -> {'ELIGIBLE' if not fails else 'fails ' + ','.join(fails)}",
                  flush=True)
    ok = [r for r in results if not r["fails"]]
    pick = max(ok, key=lambda r: r["t_stat"]) if ok else None
    (OUT / "rank_sim.json").write_text(json.dumps({"trials": results, "pick": pick}, indent=2, default=str))
    with open(OUT / "experiments.csv", "a", newline="") as fh:
        w = csv.writer(fh)
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        for r in results:
            w.writerow([ts, r["h"], "rank_sim", f"{r['set']}|{r['variant']}",
                        json.dumps({k: r[k] for k in ("buffer", "gate", "mean", "t_stat", "share_positive",
                                                      "top3_months_share", "avg_turnover", "fails")}),
                        r["n"], "", r["share_positive"], "", "", r["mean"]])
    print("PICK:", f"h={pick['h']} {pick['set']} {pick['variant']} t={pick['t_stat']:.2f}" if pick else "none eligible")
    return 0


if __name__ == "__main__":
    raise SystemExit(main_regime() if "--regime" in sys.argv else main())
