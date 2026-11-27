"""Live forward test of the 6-month ranking (h=126, rank_ext): the one research lead left
(CV: long top-5 vs the universe mean +3.59% a rebalance, t=1.88, 34 rebalances; not eligible).

    python scripts/rank_forward.py log     # daily after the close; logs once per calendar month
    python scripts/rank_forward.py score   # daily; scores months whose 126-day outcome resolved

Same model as acc_run.py stage_rank --exp ext (features, params, top-5, costs), trained once on
dev rows only, so the holdout stays unused. The model file and its sha256 are kept; a changed
file is never loaded. Picks count only if logged after the bar is final and before the next open.

Files (SENSEI_HOME/results/acc/forward/):
    rank126_model.txt + rank126_model.json   model, features, sha256, trained_at
    rank126_log.csv                          every stock's score per logged month (append-only)
    rank126_score.json                       resolved months: top-5 excess return after costs, IC
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.acc_run as A  # noqa: E402
from src.targets.forward import NSE_OPEN_UTC, bar_is_final  # noqa: E402
from src.utils import paths  # noqa: E402

H = 126
FWD = paths.results_dir("acc", "forward")
MODEL, META = FWD / "rank126_model.txt", FWD / "rank126_model.json"
LOG, SCORE = FWD / "rank126_log.csv", FWD / "rank126_score.json"
MAX_STALE_DAYS = 4      # refuse picks from old prices
MIN_EXT_COVERAGE = 0.5  # refuse picks when the extra data (NSE, news) is mostly missing
PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 1000,
          "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1,
          "seed": 42, "num_threads": 3}  # = acc_run.stage_rank


def train(df: pd.DataFrame) -> tuple:
    """Fit on all dev rows the way each CV fold did: rank features by gain, keep N_SEL + sector."""
    import lightgbm as lgb

    dev = A.dev_rows(df)
    tr = A.strided(dev, H).dropna(subset=["ex"])
    pool = A.CANDIDATES + A.ALPHA + A.EXT
    b0 = lgb.train(PARAMS, lgb.Dataset(tr[pool], tr["ex"], categorical_feature=["sector"]), num_boost_round=150)
    g = pd.Series(b0.feature_importance("gain"), index=pool).sort_values(ascending=False)
    feats = list(dict.fromkeys(list(g.index[:A.N_SEL]) + ["sector"]))
    b = lgb.train(PARAMS, lgb.Dataset(tr[feats], tr["ex"], categorical_feature=["sector"]), num_boost_round=300)
    b.save_model(str(MODEL))
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    META.write_text(json.dumps({"features": feats, "sha256": sha, "trained_at": str(pd.Timestamp.now(tz="UTC")),
                                "train_rows": int(len(tr)), "train_until": str(dev["date"].max().date()),
                                "top_n": A.TOP_N}, indent=1))
    print(f"trained on {len(tr)} dev rows up to {dev['date'].max().date()}, {len(feats)} features")
    return b, feats, sha


def model(df: pd.DataFrame) -> tuple:
    import lightgbm as lgb

    if not (MODEL.exists() and META.exists()):
        return train(df)
    meta = json.loads(META.read_text())
    sha = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if sha != meta["sha256"]:
        raise SystemExit("rank126_model.txt does not match its recorded sha256; refusing to load")
    return lgb.Booster(model_file=str(MODEL)), meta["features"], sha


def frame() -> pd.DataFrame:
    df = A.load(H)
    df["ex"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")
    return df


def cmd_log() -> int:
    now = pd.Timestamp.now(tz="UTC")
    old = pd.read_csv(LOG, parse_dates=["date"]) if LOG.exists() else pd.DataFrame()
    month = now.tz_convert("Asia/Kolkata").strftime("%Y-%m")
    if not old.empty and (old["month"] == month).any():
        print(f"rank126: {month} already logged")
        return 0
    df = frame()
    asof = df["date"].max()
    if not bar_is_final(asof, now):
        print(f"rank126: latest bar {asof.date()} may be partial; not logging")
        return 1
    if (now.tz_localize(None) - asof).days > MAX_STALE_DAYS:
        print(f"rank126: newest prices are from {asof.date()}, more than {MAX_STALE_DAYS} days old; not logging")
        return 1
    today = df[df["date"] == asof].reset_index(drop=True)
    cover = float(today[A.EXT].notna().mean().mean())
    if cover < MIN_EXT_COVERAGE:
        print(f"rank126: only {cover:.0%} of the NSE/news inputs exist for {asof.date()}; not logging")
        return 1
    b, feats, sha = model(df)
    d = today[["ticker", "date", "close"]].copy()
    d["score"] = b.predict(today[feats])
    d["rank"] = d["score"].rank(ascending=False, method="first").astype(int)
    d["top"] = d["rank"] <= A.TOP_N
    d["month"], d["logged_at"], d["model_id"], d["ext_coverage"] = month, now, sha[:12], round(cover, 3)
    d.sort_values("rank").to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    picks = ", ".join(d.sort_values("rank")["ticker"].head(A.TOP_N))
    print(f"rank126: {month} logged as of {asof.date()}: top {A.TOP_N} = {picks}")
    return 0


def cmd_score() -> int:
    if not LOG.exists():
        print("rank126: nothing logged yet")
        return 0
    lg = pd.read_csv(LOG, parse_dates=["date", "logged_at"])
    open_next = lg["date"] + pd.Timedelta(days=1) + NSE_OPEN_UTC
    lg["on_time"] = lg["logged_at"].dt.tz_convert("UTC").dt.tz_localize(None) < open_next
    df = frame()
    got = lg.merge(df[["ticker", "date", "ex"]], on=["ticker", "date"], how="left")
    rows = []
    for (month, dt), g in got.groupby(["month", "date"]):
        if g["ex"].isna().all():
            continue
        top = g[g["top"]]
        rows.append({"month": month, "date": str(dt.date()), "on_time": bool(g["on_time"].all()),
                     "picks": list(top["ticker"]),
                     "lx": float(top["ex"].mean() - 2 * A.COST_PER_SIDE),
                     "ic": float(g["score"].rank().corr(g["ex"].rank()))})
    ok = [r for r in rows if r["on_time"]]
    x = np.array([r["lx"] for r in ok])
    res = {"logged_months": int(lg["month"].nunique()), "resolved": len(rows), "counted": len(ok), "months": rows,
           "lx_mean": float(x.mean()) if len(x) else None,
           "share_positive": float((x > 0).mean()) if len(x) else None,
           "t_stat": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else None,
           "cv_reference": {"lx_mean": 0.03587, "share_positive": 0.588, "t_stat": 1.88, "rebalances": 34}}
    A.write_json(SCORE, res)
    print(f"rank126: {res['logged_months']} months logged, {len(ok)} resolved and on time, "
          f"mean top-5 excess after costs = {res['lx_mean']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["log", "score"])
    return {"log": cmd_log, "score": cmd_score}[ap.parse_args().cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
