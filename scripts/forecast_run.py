"""Forecast engine runs (pre-registered: brain/PREREG/2026-11-28-forecast-engine.md). Development rows only.

    python scripts/forecast_run.py frames               # build fc1 frames for every horizon
    python scripts/forecast_run.py cv --h 5             # ladder + triple-barrier models, calibrated in-fold
    python scripts/forecast_run.py rank --h 5           # ranking OOF on fc1 frames (for the levers)
    python scripts/forecast_run.py levers               # the 8 pre-registered lever trials
    python scripts/forecast_run.py smoke                # code check on 3 tickers; results are discarded

Outputs: SENSEI_HOME/results/forecast/h<h>/{oof.parquet, cv.json}, rank_oof.parquet, levers.json, ledgers/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.acc import mlog  # noqa: E402
from src.forecast import calib  # noqa: E402
from src.forecast import frame as F  # noqa: E402
from src.forecast.labels import KS  # noqa: E402
from src.utils import paths  # noqa: E402

HORIZONS = (1, 5, 21, 63, 126)
STRIDE = {1: 1, 4: 2, 5: 2, 10: 3, 21: 5, 63: 10, 126: 20}
N_SEL = 40
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 500,
          "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1,
          "seed": 42, "num_threads": 3}
CAL_SHARE = 0.25
OUT = paths.results_dir("forecast")


def pool() -> list[str]:
    from src.acc.alpha import ALPHA
    from src.targets.features import CANDIDATES

    return list(dict.fromkeys(CANDIDATES + ALPHA))


def labels() -> list[str]:
    return [f"{s}_{k}" for k in KS for s in ("up", "dn", "tb")]


def folds(df: pd.DataFrame, dev: pd.DataFrame, h: int):
    from src.targets.cv import covering_splits, cpcv_splits

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    return covering_splits(cpcv_splits(dev["date"], dev["end"], cal, n_groups=6, k_test=2, embargo=h))


def strided(d: pd.DataFrame, h: int) -> pd.DataFrame:
    days = np.array(sorted(d["date"].unique()))[:: STRIDE[h]]
    return d[d["date"].isin(set(days))]


def fit_one(tr: pd.DataFrame, y: str, feats: list[str]):
    import lightgbm as lgb

    t = tr.dropna(subset=[y])
    b0 = lgb.train(PARAMS, lgb.Dataset(t[feats], t[y], categorical_feature=["sector"]), num_boost_round=150)
    g = pd.Series(b0.feature_importance("gain"), index=feats).sort_values(ascending=False)
    sel = list(dict.fromkeys(list(g.index[:N_SEL]) + ["sector"]))
    b = lgb.train(PARAMS, lgb.Dataset(t[sel], t[y], categorical_feature=["sector"]), num_boost_round=300)
    return b, sel


def split_fit_cal(tr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latest CAL_SHARE of the fold's training dates = calibration; fit rows must end before it starts."""
    days = np.array(sorted(tr["date"].unique()))
    cut = days[int(len(days) * (1 - CAL_SHARE))]
    return tr[(tr["date"] < cut) & (tr["end"] < cut)], tr[tr["date"] >= cut]


def run_cv(df: pd.DataFrame, h: int, out: Path | None) -> dict:
    dev = F.dev_rows(df)
    fl = folds(df, dev, h)
    feats = pool()
    parts, meta = [], {}
    t0 = time.time()
    for i, s in enumerate(fl):
        tr, te = dev.iloc[s.train], dev.iloc[s.test]
        fit, cal = split_fit_cal(tr)
        fit = strided(fit, h)
        part = pd.DataFrame({"rid": te["rid"].to_numpy(), "fold": i})
        for y in labels():
            b, sel = fit_one(fit, y, feats)
            c = cal.dropna(subset=[y])
            cb = calib.fit(b.predict(c[sel]), c[y].to_numpy())
            raw = b.predict(te[sel])
            part[f"raw_{y}"] = raw.astype("float32")
            part[f"p_{y}"] = cb.predict(raw).astype("float32")
            meta[f"{i}|{y}"] = {"calibrator": cb.kind, "base_rate_train": float(tr[y].mean()),
                                "features": sel, "fit_rows": int(fit[y].notna().sum()), "cal_rows": int(len(c))}
        parts.append(part)
        print(f"h={h} fold {i + 1}/{len(fl)} ({time.time() - t0:.0f}s)", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    d = dev.merge(oof, on="rid")
    res = {"h": h, "rows": int(len(d)), "labels": {}}
    for y in labels():
        m = d[y].notna()
        yy, p, r = d.loc[m, y].to_numpy(), d.loc[m, f"p_{y}"].to_numpy(), d.loc[m, f"raw_{y}"].to_numpy()
        base = np.concatenate([np.full(int((m & (d["fold"] == i)).sum()), meta[f"{i}|{y}"]["base_rate_train"])
                               for i in sorted(d["fold"].unique())])
        yb = np.concatenate([d.loc[m & (d["fold"] == i), y].to_numpy() for i in sorted(d["fold"].unique())])
        bs, bb = calib.brier(p, yy), calib.brier(base, yb)
        res["labels"][y] = {"n": int(m.sum()), "hit_rate": float(yy.mean()), "brier": bs, "brier_raw": calib.brier(r, yy),
                            "brier_base": bb, "bss": 1 - bs / bb if bb > 0 else None, "ece": calib.ece(p, yy),
                            "ece_raw": calib.ece(r, yy), "reliability": calib.reliability(p, yy),
                            "calibrators": [meta[f"{i}|{y}"]["calibrator"] for i in range(len(fl))]}
        res["labels"][y]["calibrated"] = bool(res["labels"][y]["ece"] <= 0.03 and (res["labels"][y]["bss"] or 0) > 0)
    res["seconds"] = round(time.time() - t0)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(out / "oof.parquet", index=False)
        (out / "cv.json").write_text(json.dumps(res, indent=1))
        (out / "cv_meta.json").write_text(json.dumps(meta, indent=1))
        for y, v in res["labels"].items():
            mlog.log_run("forecast_calibration", f"h{h}|{y}", {"h": h, "label": y, "params": PARAMS, "n_sel": N_SEL},
                         {k: v[k] for k in ("n", "hit_rate", "brier", "brier_base", "bss", "ece", "ece_raw")},
                         data=[paths.prices_parquet()], source="forecast_run.py cv")
    return res


def cmd_frames(_a) -> int:
    for h in sorted(set(HORIZONS) | {10}):
        f = F.frame(h)
        print(f"h={h}: {f.shape}", flush=True)
        del f
    return 0


def cmd_cv(a) -> int:
    df = F.frame(a.h)
    res = run_cv(df, a.h, OUT / f"h{a.h}")
    for y, v in res["labels"].items():
        print(f"h={a.h} {y}: hit {v['hit_rate']:.3f} brier {v['brier']:.4f} (base {v['brier_base']:.4f}) "
              f"BSS {v['bss']:.3f} ECE {v['ece']:.4f} (raw {v['ece_raw']:.4f})")
    return 0


def cmd_rank(a) -> int:
    import scripts.acc_run as A

    df = F.frame(a.h)
    dev = F.dev_rows(df)
    A.STRIDE.setdefault(a.h, STRIDE[a.h])
    oof, _ = A.rank_cv(dev, folds(df, dev, a.h), a.h, pool())
    out = OUT / f"h{a.h}"
    out.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(out / "rank_oof.parquet", index=False)
    d = dev[["rid", "date", "ticker", "ex"]].merge(oof, on="rid")
    res = A.rank_portfolios(d, a.h)
    (out / "rank_cv.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"h={a.h} rank: IC {res.get('ic_mean')}")
    return 0


def cmd_levers(_a) -> int:
    from src.forecast.levers import run_all

    return run_all(OUT)


def cmd_smoke(_a) -> int:
    df = F.frame(5)
    keep = sorted(df["ticker"].unique())[:3]
    small = df[df["ticker"].isin(keep)].reset_index(drop=True)
    global PARAMS
    PARAMS = {**PARAMS, "min_child_samples": 50}
    run_cv(small, 5, None)  # out=None: nothing written, nothing printed
    print("smoke ok")
    return 0


def main() -> int:
    paths.setup_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["frames", "cv", "rank", "levers", "smoke"])
    ap.add_argument("--h", type=int, default=5)
    a = ap.parse_args()
    return {"frames": cmd_frames, "cv": cmd_cv, "rank": cmd_rank, "levers": cmd_levers, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
