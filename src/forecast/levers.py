"""Profit-lever trials L1..L8 (brain/PREREG/2026-11-28-forecast-engine.md, section 4). CV OOF only.

Portfolio: long TOP_N names vs. the same-day equal-weight universe (close to close). Newly bought
names pay the gap from the signal close to the next open. Costs: COST per side times traded weight.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.acc import dsr, mlog
from src.data.nifty50 import TICKER_SECTOR

TOP_N = 5
COST, STRESS = 0.0015, 0.003
T_MIN = 2.5
TRIALS = {
    "L1_R5_B15": dict(h=5, buffer=15),
    "L2_R5_B20": dict(h=5, buffer=20),
    "L3_R10_B15": dict(h=10, buffer=15),
    "L4_R10_B20": dict(h=10, buffer=20),
    "L5_VOL": dict(h=5, buffer=15, weights="invvol"),
    "L6_SLTP": dict(h=5, buffer=15, sltp=True),
    "L7_SEC2": dict(h=5, buffer=15, sector_cap=2),
    "L8_COMB": dict(h=5, buffer=15, filter_h=126),
}


def simulate(d: pd.DataFrame, h: int, buffer: int, weights: str = "eq", sltp: bool = False,
             sector_cap: int | None = None, allowed: dict | None = None, cost: float = COST) -> pd.DataFrame:
    """d: date, ticker, fwd, gap_next, score, sigma (+ tbo_1.0, sigma, stop_dist when sltp).
    allowed: date -> set of tickers (L8); dates missing from it are skipped."""
    days = np.array(sorted(d["date"].unique()))[::h]
    by_day = {dt: g.set_index("ticker") for dt, g in d[d["date"].isin(set(days))].groupby("date")}
    held: dict[str, float] = {}
    rows = []
    for dt in days:
        g = by_day.get(dt)
        if g is None or len(g) < 2 * TOP_N:
            continue
        g = g[g["gap_next"].notna() & g["fwd"].notna()]
        cand = g
        if allowed is not None:
            if dt not in allowed:
                continue
            cand = g[g.index.isin(allowed[dt])]
            if len(cand) < TOP_N:
                continue
        order = list(cand.sort_values("score", ascending=False).index)
        rank = {t: i + 1 for i, t in enumerate(order)}
        keep = [t for t in held if t in rank and rank[t] <= buffer]
        sec_n: dict[str, int] = {}
        for t in keep:
            sec_n[TICKER_SECTOR.get(t, "?")] = sec_n.get(TICKER_SECTOR.get(t, "?"), 0) + 1
        for t in order:
            if len(keep) >= TOP_N:
                break
            if t in keep:
                continue
            s = TICKER_SECTOR.get(t, "?")
            if sector_cap is not None and sec_n.get(s, 0) >= sector_cap:
                continue
            keep.append(t)
            sec_n[s] = sec_n.get(s, 0) + 1
        if weights == "invvol":
            iv = 1 / g.loc[keep, "sigma"].astype(float)
            w = (iv / iv.sum()).to_dict()
        else:
            w = {t: 1 / len(keep) for t in keep}
        traded = sum(abs(w.get(t, 0) - held.get(t, 0)) for t in set(w) | set(held))
        new = [t for t in keep if t not in held]
        ret, exit_w = 0.0, 0.0
        for t in keep:
            r = float(g.at[t, "fwd"])
            if sltp:
                o = g.at[t, "tbo_1.0"]
                d_t = 1.0 * float(g.at[t, "sigma"]) * np.sqrt(h)
                gap = float(g.at[t, "gap_next"])
                if o == 1:
                    r, exit_w = (max(gap, d_t), exit_w + w[t])
                elif o == -1:
                    s = float(g.at[t, "stop_dist"])
                    r, exit_w = (min(gap, -s), exit_w + w[t])
            if t in new:
                r -= float(g.at[t, "gap_next"])
            ret += w[t] * r
        mkt = float(g["fwd"].mean())
        c = (traded + exit_w) * cost
        rows.append({"date": dt, "net": ret - mkt - c, "gross": ret - mkt, "abs_gross": ret, "mkt": mkt,
                     "turnover": traded / 2, "held": "|".join(keep), "new": "|".join(new)})
        # names exited by SLTP are sold: they are not held into the next period
        held = {} if sltp and exit_w else w
        if sltp and exit_w:
            for t in keep:
                o = g.at[t, "tbo_1.0"]
                if o not in (1, -1):
                    held[t] = w[t]
    return pd.DataFrame(rows)


def stats(pr: pd.DataFrame, h: int) -> dict:
    x = pr["net"].to_numpy()
    m = pr.groupby(pr["date"].dt.to_period("M"))["net"].sum()
    tot = x.sum()
    return {"n": int(len(x)), "mean": float(x.mean()), "t_stat": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))),
            "share_positive": float((x > 0).mean()),
            "top3_months_share": float(m.nlargest(3).sum() / tot) if tot > 0 else None,
            "ann_excess": float(x.mean() * 252 / h), "mean_gross": float(pr["gross"].mean()),
            "abs_mean": float(pr["abs_gross"].mean()), "mkt_mean": float(pr["mkt"].mean()),
            "avg_turnover": float(pr["turnover"].mean())}


def run_all(out: Path) -> int:
    from src.forecast import frame as F

    frames, ics = {}, {}
    for h in (5, 10):
        f = F.dev_rows(F.frame(h))
        oof = pd.read_parquet(out / f"h{h}" / "rank_oof.parquet", columns=["rid", "score"])
        frames[h] = f[["rid", "date", "ticker", "fwd", "gap_next", "sigma", "stop_dist", "tbo_1.0"]].merge(oof, on="rid")
        ics[h] = json.loads((out / f"h{h}" / "rank_cv.json").read_text()).get("ic_mean")
    f126 = F.dev_rows(F.frame(126))[["rid", "date", "ticker"]].merge(
        pd.read_parquet(out / "h126" / "rank_oof.parquet", columns=["rid", "score"]), on="rid")
    allowed = {dt: set(g.loc[g["score"] >= g["score"].median(), "ticker"]) for dt, g in f126.groupby("date")}
    led = out / "ledgers"
    led.mkdir(parents=True, exist_ok=True)
    res = []
    for name, cfg in TRIALS.items():
        h = cfg["h"]
        kw = {k: v for k, v in cfg.items() if k not in ("h", "filter_h")}
        al = allowed if cfg.get("filter_h") else None
        pr = simulate(frames[h], h, allowed=al, **kw)
        pr_s = simulate(frames[h], h, allowed=al, cost=STRESS, **kw)
        pr.assign(h=h).to_csv(led / f"{name}.csv", index=False)
        s = stats(pr, h)
        s["stress_mean"] = float(pr_s["net"].mean())
        res.append({"trial": name, "h": h, **cfg, "ic_mean": ics[h], **s})
        mlog.log_run("swing_rank", f"fc1|{name}", {**cfg, "top_n": TOP_N, "cost": COST},
                     {k: s[k] for k in ("n", "mean", "t_stat", "share_positive", "stress_mean")},
                     data=[led / f"{name}.csv"], source="forecast_run.py levers")
    # deflated Sharpe over every swing_rank trial: the 21 earlier series (fixture) + these 8
    old = pd.read_csv(Path(__file__).resolve().parents[2] / "audit" / "fixtures" / "trial_series.csv")
    old = old[old["question"] == "swing_rank"]
    srs = [dsr.moments(g["net"])["sr"] * np.sqrt(252 / int(g["h"].iloc[0])) for _, g in old.groupby("trial")]
    series = {r["trial"]: pd.read_csv(led / f"{r['trial']}.csv")["net"].to_numpy() for r in res}
    srs += [dsr.moments(x)["sr"] * np.sqrt(252 / r["h"]) for r, x in zip(res, series.values())]
    n_trials = max(mlog.n_trials("swing_rank"), len(srs))
    for r in res:
        dd = dsr.dsr(series[r["trial"]], 252 / r["h"], n_trials, srs)
        r.update({"dsr": dd["dsr"], "sr_annual": dd["sr_annual"], "sr0_annual": dd["sr0_annual"], "n_trials": n_trials})
        fails = []
        if not (r["mean"] > 0 and r["t_stat"] > T_MIN):
            fails.append(f"t>{T_MIN}")
        if r["share_positive"] < 0.55:
            fails.append("pos>=55%")
        if r["top3_months_share"] is None or r["top3_months_share"] >= 0.50:
            fails.append("top3<50%")
        if not (r["ic_mean"] and r["ic_mean"] > 0):
            fails.append("IC>0")
        if r["n"] < 300:
            fails.append("n>=300")
        if r["dsr"] < 0.95:
            fails.append("DSR>=0.95")
        r["fails"] = fails
    ok = [r for r in res if not r["fails"]]
    pick = max(ok, key=lambda r: r["dsr"]) if ok else None
    (out / "levers.json").write_text(json.dumps({"trials": res, "pick": pick}, indent=1, default=str))
    for r in res:
        print(f"{r['trial']:12s} n={r['n']} net={r['mean']:.4%} t={r['t_stat']:.2f} pos={r['share_positive']:.1%} "
              f"DSR={r['dsr']:.3f} stress={r['stress_mean']:.4%} -> {'ELIGIBLE' if not r['fails'] else ','.join(r['fails'])}")
    print("PICK:", pick["trial"] if pick else "none eligible")
    return 0
