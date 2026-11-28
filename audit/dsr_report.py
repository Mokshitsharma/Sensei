"""Deflated Sharpe Ratio, applied retroactively to the swing (h <= 21) and long (h >= 63) ranking results.

For every trial in the trial counter (src/acc/mlog.py, seeded by audit/seed_trials.py) the
per-rebalance net return series is rebuilt from saved outputs only (no retraining):
- rank_sim trials: SENSEI_HOME/results/acc/ledgers/*.csv (written by scripts/rank_sim.py)
- ranking CV portfolios (ls, lx): saved OOF scores + the frame cache, through acc_run.rank_series;
  each rebuilt series is checked against the saved cv.json mean (must match to 1e-9).

    python audit/dsr_report.py      # writes audit/out/dsr.json and audit/fixtures/trial_series.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.acc_run as A  # noqa: E402
from src.acc import dsr, mlog  # noqa: E402
from src.utils import paths  # noqa: E402

OUT = ROOT / "audit" / "out"
FIX = ROOT / "audit" / "fixtures"
RES = paths.results_dir("acc")
HOLD_START = pd.Timestamp("2026-05-11")


def cv_series(h: int, name: str) -> dict[str, pd.DataFrame]:
    caches = sorted((paths.home() / "cache").glob(f"acc_h{h}_*.parquet"))
    if len(caches) != 1:
        raise SystemExit(f"expected one frame cache for h={h}, found {len(caches)}")
    f = pd.read_parquet(caches[0], columns=["rid", "date", "end", "ticker", "fwd"])
    f["ex"] = f["fwd"] - f.groupby("date")["fwd"].transform("mean")
    dev = f[(f["date"] < HOLD_START) & (f["end"] < HOLD_START) & f["fwd"].notna()]
    oof = pd.read_parquet(RES / f"h{h}" / name / "oof.parquet", columns=["rid", "score"])
    d = dev[["rid", "date", "ticker", "ex"]].merge(oof, on="rid")
    days = np.array(sorted(d["date"].unique()))
    d = d[d["date"].isin(set(days[::h])) & d["ex"].notna()]
    pr = A.rank_series(d)
    saved = json.loads((RES / f"h{h}" / name / "cv.json").read_text())
    out = {}
    for c in ("ls", "lx"):
        s = pr[["date", c]].rename(columns={c: "net"})
        ok = abs(float(s["net"].mean()) - saved[c]["mean"]) < 1e-9 and len(s) == saved[c]["n"]
        out[c] = (s, ok)
    return out


def build_series() -> pd.DataFrame:
    rows = []
    for f in sorted((RES / "ledgers").glob("*.csv")):
        led = pd.read_csv(f, usecols=["h", "date", "net"])
        h = int(led["h"].iloc[0])
        st, var = f.stem.split("_", 1)[1].rsplit("_", 1)
        trial = f"h{h}|rank_sim|{st}|{var}"
        rows.append(led.assign(question="swing_rank", trial=trial, reproduced=True))
    for h in (5, 10, 21, 63, 126, 252):
        for name in ("rank", "rank_ext"):
            if not (RES / f"h{h}" / name / "oof.parquet").exists():
                continue
            q = "swing_rank" if h <= 21 else "long_rank"
            tag = "ext" if name == "rank_ext" else "base"
            for c, (s, ok) in cv_series(h, name).items():
                rows.append(s.assign(h=h, question=q, trial=f"h{h}|rank|{tag}|{c}", reproduced=ok))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    ser = build_series()
    FIX.mkdir(parents=True, exist_ok=True)
    ser.to_csv(FIX / "trial_series.csv", index=False)  # small, committed: lets CI recompute the DSR
    return report(ser)


def report(ser: pd.DataFrame) -> int:
    out = {"questions": {}}
    for q, g in ser.groupby("question"):
        registered = mlog.trials(q)
        have = sorted(g["trial"].unique())
        srs = {}
        for t, gt in g.groupby("trial"):
            h = int(gt["h"].iloc[0])
            srs[t] = dsr.moments(gt["net"])["sr"] * np.sqrt(252 / h)
        n = max(len(registered), len(have))
        res = []
        for t, gt in g.groupby("trial"):
            h = int(gt["h"].iloc[0])
            r = dsr.dsr(gt["net"].to_numpy(), 252 / h, n, list(srs.values()))
            r.update({"trial": t, "h": h, "mean": float(gt["net"].mean()),
                      "t_stat": float(gt["net"].mean() / gt["net"].std(ddof=1) * np.sqrt(len(gt))),
                      "reproduced_from_saved": bool(gt["reproduced"].all())})
            res.append(r)
        res.sort(key=lambda r: -r["sr_annual"])
        out["questions"][q] = {"n_trials_registered": len(registered), "n_trials_used": n,
                               "trials_without_series": sorted(set(registered) - set(have)), "trials": res}
        print(f"{q}: {n} trials (registered {len(registered)}, series {len(have)})")
        for r in res[:5]:
            print(f"  {r['trial']:28s} n={r['n']:4d} t={r['t_stat']:5.2f} SR_ann={r['sr_annual']:5.2f} "
                  f"SR0_ann={r['sr0_annual']:4.2f} PSR(0)={r['psr0']:.3f} DSR={r['dsr']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    A.write_json(OUT / "dsr.json", out)
    reg = json.loads(mlog.trials_file().read_text()) if mlog.trials_file().exists() else {}
    if reg:
        A.write_json(OUT / "trials_snapshot.json", {q: len(t) for q, t in reg.items()})
    for q, v in out["questions"].items():
        b = v["trials"][0]
        mlog.log_run("audit", f"dsr_{q}", {"question": q, "n_trials": v["n_trials_used"], "best": b["trial"]},
                     {"best_dsr": b["dsr"], "best_sr_annual": b["sr_annual"], "sr0_annual": b["sr0_annual"]},
                     source="audit/dsr_report.py", is_trial=False)
    return 0


if __name__ == "__main__":
    if "--from-fixture" in sys.argv:  # CI: no SENSEI_HOME data; use the committed series
        raise SystemExit(report(pd.read_csv(FIX / "trial_series.csv")))
    raise SystemExit(main())
