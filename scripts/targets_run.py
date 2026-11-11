"""Price-target models: tuning on pre-test data with CPCV, one-shot test.

    python scripts/targets_run.py --h 1 --stage select
    python scripts/targets_run.py --h 1 --stage tune --max-trials 25  # repeat until done (<= 50)
    python scripts/targets_run.py --h 1 --stage oof                   # repeat until all 15 splits are done
    python scripts/targets_run.py --h 1 --stage calibrate
    python scripts/targets_run.py --h 1 --stage test                  # ONCE; refuses to rerun
    python scripts/targets_run.py --h 1 --stage refit                 # final models for the forward test

Every stage is resumable and stops cleanly after --max-seconds (default
480), so each call fits in a foreground run on an 8 GB machine; on Colab
pass a large --max-seconds. Outputs: SENSEI_HOME/results/targets/h<h>/,
the shared experiments.csv (every config tried + its CV result) and the
Optuna study in SENSEI_HOME/optuna.db.

Rules: everything before `test` uses only rows whose label resolved before
TEST_START (2024-09-25; that window was already seen in earlier work) and
CPCV with purge + embargo = h. `test` evaluates the frozen configuration on
TEST_START.. once and writes test_done.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

paths.setup_env()

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.clean import clean_prices  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, MACRO_TICKERS, backtest_universe  # noqa: E402
from src.etl.store import read_prices_parquet  # noqa: E402
from src.horizon.conformal import _conformal_quantile  # noqa: E402
from src.horizon.levels import build_all  # noqa: E402
from src.horizon.signal import Calibrator  # noqa: E402
from src.targets.cv import covering_splits, cpcv_splits  # noqa: E402
from src.targets.features import CANDIDATES, CATEGORICAL, build_target_panel  # noqa: E402
from src.targets.labels import KS, LABEL_NAMES, add_labels  # noqa: E402
from src.targets.metrics import near_metrics, range_metrics, touch_metrics  # noqa: E402

TEST_START = pd.Timestamp("2024-09-25")
SIDES = ("up", "dn")
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
STRIDE = {1: 1, 5: 2, 10: 3, 21: 5}
MAX_FEATURES = 30
TARGET_WIN = 0.80
MAX_TRIALS = 50  # experiment budget per horizon, every trial counted
XS = (0.005, 0.01, 0.02)
BASE = dict(objective="binary", learning_rate=0.05, n_estimators=300, num_leaves=15, min_child_samples=500,
            feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
            n_jobs=max(1, (os.cpu_count() or 2) - 1), seed=42, deterministic=True, force_row_wise=True)
OUT = paths.results_dir("targets")
EXP = OUT / "experiments.csv"


# ------------------------------------------------------------------ data

def load_panel() -> pd.DataFrame:
    pq = paths.prices_parquet()
    key = hashlib.sha256(f"{pq.stat().st_size}-{pq.stat().st_mtime}-v1".encode()).hexdigest()[:12]
    cache = paths.home() / "cache" / f"target_panel_{key}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    bars, _ = clean_prices(read_prices_parquet(pq, tickers=backtest_universe() + [INDEX_TICKER], columns=cols))
    macro = read_prices_parquet(pq, tickers=list(MACRO_TICKERS.values()), columns=["ticker", "date", "close"])
    _, lv = build_all(bars)
    panel = build_target_panel(bars, macro, lv)
    cache.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache, index=False)
    return panel


def horizon_frame(h: int) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    lab = add_labels(load_panel(), h)
    lab = lab[lab["sigma"] > 0].reset_index(drop=True)
    lab["rid"] = np.arange(len(lab))
    cal = pd.DatetimeIndex(sorted(lab["date"].unique()))
    return lab, cal


def pre_test(lab: pd.DataFrame) -> pd.DataFrame:
    return lab[(lab["date"] < TEST_START) & (lab["end"] < TEST_START) & lab["fwd"].notna()].reset_index(drop=True)


def test_rows(lab: pd.DataFrame) -> pd.DataFrame:
    return lab[(lab["date"] >= TEST_START) & lab["fwd"].notna()].reset_index(drop=True)


def hdir(h: int) -> Path:
    d = OUT / f"h{h}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_exp(h: int, stage: str, config: dict, metric: str, value, notes: str = "") -> None:
    row = pd.DataFrame([{"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "horizon": h, "stage": stage,
                         "config": json.dumps(config, sort_keys=True, default=str), "metric": metric,
                         "value": value, "notes": notes}])
    row.to_csv(EXP, mode="a", header=not EXP.exists(), index=False)


def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, default=str))


# ------------------------------------------------------------------ models

def params_for(h: int) -> dict:
    tuned = read_json(hdir(h) / "params.json", {}) or {}
    return {**BASE, **tuned.get("params", {})}


def features_for(h: int) -> list[str]:
    f = read_json(hdir(h) / "features.json")
    return f["features"] if f else CANDIDATES


def strided(df: pd.DataFrame, h: int) -> pd.DataFrame:
    s = STRIDE[h]
    if s == 1:
        return df
    day = pd.factorize(df["date"], sort=True)[0]
    return df[day % s == 0]


def fit_clf(train: pd.DataFrame, y_col: str, feats: list[str], params: dict) -> lgb.Booster:
    t = train.dropna(subset=[y_col])
    ds = lgb.Dataset(t[feats], t[y_col].astype(int), categorical_feature=[c for c in CATEGORICAL if c in feats],
                     free_raw_data=True)
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    return lgb.train(p, ds, num_boost_round=int(params["n_estimators"]))


def fit_q(train: pd.DataFrame, q: float, feats: list[str], params: dict) -> lgb.Booster:
    ds = lgb.Dataset(train[feats], train["fwd"], categorical_feature=[c for c in CATEGORICAL if c in feats])
    p = {k: v for k, v in params.items() if k != "n_estimators"} | {"objective": "quantile", "alpha": q}
    return lgb.train(p, ds, num_boost_round=int(params["n_estimators"]))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def splits_for(pre: pd.DataFrame, cal: pd.DatetimeIndex, h: int):
    return cpcv_splits(pre["date"], pre["end"], cal, n_groups=6, k_test=2, embargo=h)


# ------------------------------------------------------------------ stages

def stage_select(h: int, args) -> None:
    lab, cal = horizon_frame(h)
    pre = pre_test(lab)
    cov = covering_splits(splits_for(pre, cal, h))
    feats = CANDIDATES
    imp, losses = [], []
    for s in cov:
        tr = strided(pre.iloc[s.train], h)
        te = pre.iloc[s.test]
        for side in SIDES:
            col = f"{side}_1.0"
            b = fit_clf(tr, col, feats, BASE)
            g = pd.Series(b.feature_importance("gain"), index=feats)
            imp.append(g / g.sum())
            losses.append(logloss(te[col].to_numpy(), b.predict(te[feats])))
    imp = pd.DataFrame(imp)
    stable = imp.columns[(imp > 0).all()]
    ranked = imp[stable].mean().sort_values(ascending=False)
    keep = list(ranked.index[:MAX_FEATURES])
    if "sector" in feats and "sector" not in keep and (imp["sector"] > 0).all():
        keep = keep[:-1] + ["sector"]
    dropped_unstable = sorted(set(feats) - set(stable))
    write_json(hdir(h) / "features.json", {"features": keep, "dropped_unstable": dropped_unstable,
                                          "mean_importance": ranked.round(5).to_dict(),
                                          "cv_logloss_all_features": float(np.mean(losses))})
    log_exp(h, "select", {"candidates": len(feats), "kept": len(keep)}, "cv_logloss_k1", float(np.mean(losses)),
            f"dropped unstable: {dropped_unstable}")
    print(f"h={h}: kept {len(keep)} features; unstable dropped: {dropped_unstable}")


def stage_tune(h: int, args) -> None:
    import optuna

    from src.targets.tuning import duplicate_of, n_unique, open_study

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lab, cal = horizon_frame(h)
    pre = pre_test(lab)
    cov = covering_splits(splits_for(pre, cal, h))
    feats = features_for(h)
    study, stale = open_study(f"targets_h{h}", paths.optuna_url())
    if stale:
        print(f"h={h}: trials {stale} were left RUNNING by an interrupted run; marked FAIL")
    t0 = time.time()

    def objective(trial):
        p = {**BASE,
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
             "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
             "min_child_samples": trial.suggest_int("min_child_samples", 100, 3000, log=True),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 0.9),
             "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 0.95),
             "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
             "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True)}
        dup = duplicate_of(study, trial)
        if dup is not None:
            trial.set_user_attr("duplicate_of", dup)
            log_exp(h, "tune", dict(trial.params), "cv_logloss_k1", None, f"trial {trial.number} duplicate of {dup}; skipped")
            raise optuna.TrialPruned()
        losses = []
        for s in cov:
            tr, te = strided(pre.iloc[s.train], h), pre.iloc[s.test]
            for side in SIDES:
                col = f"{side}_1.0"
                losses.append(logloss(te[col].to_numpy(), fit_clf(tr, col, feats, p).predict(te[feats])))
        v = float(np.mean(losses))
        log_exp(h, "tune", {k: p[k] for k in trial.params}, "cv_logloss_k1", v, f"trial {trial.number}")
        return v

    while (n_unique(study) < args.max_trials and len(study.trials) < MAX_TRIALS
           and time.time() - t0 < args.max_seconds):
        study.optimize(objective, n_trials=1)
    best = study.best_trial
    write_json(hdir(h) / "params.json", {"params": best.params, "cv_logloss": best.value,
                                        "best_trial": best.number, "n_trials": n_unique(study),
                                        "n_trials_total": len(study.trials)})
    print(f"h={h}: {n_unique(study)}/{args.max_trials} unique trials ({len(study.trials)} total), "
          f"best CV logloss {best.value:.5f} (trial {best.number})")


def stage_oof(h: int, args) -> None:
    lab, cal = horizon_frame(h)
    pre = pre_test(lab)
    splits = splits_for(pre, cal, h)
    cov = {s.test_groups for s in covering_splits(splits)}
    feats, params = features_for(h), params_for(h)
    parts = hdir(h) / "oof_parts"
    parts.mkdir(exist_ok=True)
    t0 = time.time()
    for i, s in enumerate(splits):
        f = parts / f"split_{i:02d}.parquet"
        if f.exists():
            continue
        if time.time() - t0 > args.max_seconds:
            break
        tr, te = strided(pre.iloc[s.train], h), pre.iloc[s.test]
        out = pd.DataFrame({"rid": te["rid"].to_numpy()})
        for side in SIDES:
            for k in KS:
                out[f"p_{side}_{k}"] = fit_clf(tr, f"{side}_{k}", feats, params).predict(te[feats])
        if s.test_groups in cov:
            for q in QS:
                out[f"q{int(q * 100)}"] = fit_q(tr, q, feats, params).predict(te[feats])
        out.to_parquet(f, index=False)
        print(f"h={h}: split {i + 1}/{len(splits)} done ({time.time() - t0:.0f}s)", flush=True)
    done = len(list(parts.glob("split_*.parquet")))
    if done == len(splits):
        allp = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("split_*.parquet"))])
        cls = allp.groupby("rid")[[c for c in allp.columns if c.startswith("p_")]].mean()
        qs = allp.dropna(subset=["q50"]).groupby("rid")[[f"q{int(q * 100)}" for q in QS]].mean()
        oof = cls.join(qs, how="left").reset_index()
        oof.to_parquet(hdir(h) / "oof.parquet", index=False)
        log_exp(h, "oof", {"splits": len(splits), "features": len(feats)}, "rows", int(len(oof)))
    print(f"h={h}: {done}/{len(splits)} CPCV splits done")


def publish(df: pd.DataFrame, calib: dict) -> pd.DataFrame:
    """Per row: among (side, k) whose calibrated P >= its threshold, publish
    the largest k (ties: higher P). Adds pub_side, pub_k, pub_p."""
    best_k = np.full(len(df), np.nan)
    best_p = np.full(len(df), -1.0)
    best_s = np.full(len(df), None, dtype=object)
    for side in SIDES:
        for k in KS:
            key = f"{side}_{k}"
            thr = calib["thresholds"].get(key)
            if thr is None:
                continue
            p = Calibrator(**calib["iso"][key])(df[f"p_{key}"].to_numpy())
            ok = p >= thr
            better = ok & ((np.nan_to_num(best_k, nan=-1) < k) | ((best_k == k) & (p > best_p)))
            best_k[better], best_p[better], best_s[better] = k, p[better], side
    out = df.copy()
    out["pub_side"], out["pub_k"], out["pub_p"] = best_s, best_k, np.where(best_p >= 0, best_p, np.nan)
    return out


def stage_calibrate(h: int, args) -> None:
    lab, _ = horizon_frame(h)
    pre = pre_test(lab)
    oof = pd.read_parquet(hdir(h) / "oof.parquet")
    d = pre.merge(oof, on="rid", how="inner")
    calib = {"iso": {}, "thresholds": {}, "threshold_stats": {}}
    for side in SIDES:
        for k in KS:
            key = f"{side}_{k}"
            m = d[f"{side}_{k}"].notna()
            y, p = d.loc[m, key].to_numpy(), d.loc[m, f"p_{key}"].to_numpy()
            iso = Calibrator.fit(p, y)
            calib["iso"][key] = {"x": iso.x, "y": iso.y}
            pc = iso(p)
            chosen = None
            for t in np.round(np.arange(0.5, 0.991, 0.01), 2):
                sel = pc >= t
                if sel.sum() >= max(200, int(0.001 * len(pc))) and y[sel].mean() >= TARGET_WIN:
                    chosen = (float(t), float(y[sel].mean()), float(sel.mean()), int(sel.sum()))
                    break
            calib["thresholds"][key] = chosen[0] if chosen else None
            calib["threshold_stats"][key] = (
                {"cv_win": chosen[1], "cv_coverage": chosen[2], "n": chosen[3], "base_rate": float(y.mean())}
                if chosen else {"cv_win": None, "base_rate": float(y.mean()),
                                "max_p_cal": float(pc.max()), "note": "80% not reachable on CV"})
    # conformal C: narrowest of (q10,q90) and (q25,q75) after CQR to 80% on CV
    dq = d.dropna(subset=["q50"])
    best = None
    for lo_c, hi_c in (("q10", "q90"), ("q25", "q75")):
        s = np.maximum(dq[lo_c] - dq["fwd"], dq["fwd"] - dq[hi_c]).to_numpy()
        e = _conformal_quantile(s, 0.8)
        width = float(np.mean(np.exp(dq[hi_c] + e) - np.exp(dq[lo_c] - e)))
        if best is None or width < best["cv_width_pct"]:
            best = {"lo": lo_c, "hi": hi_c, "e": float(e), "cv_width_pct": width}
    calib["conformal"] = best
    write_json(hdir(h) / "calib.json", calib)
    cv = evaluate(publish(d, calib), d, h, calib)
    write_json(hdir(h) / "cv_metrics.json", cv)
    log_exp(h, "calibrate", {"thresholds": calib["thresholds"], "conformal": best},
            "cv_A_win_rate", cv["A"]["all"].get("win_rate"), f"coverage {cv['A']['all'].get('coverage')}")
    print(json.dumps({"thresholds": calib["thresholds"], "cv_A": cv["A"]["all"]}, indent=1, default=str))


def evaluate(pub: pd.DataFrame, rows: pd.DataFrame, h: int, calib: dict) -> dict:
    """A by k-bucket, B per X and distance bucket, C with conformal band."""
    pub = pub.copy()
    res = {"A": {"all": touch_metrics(pub, KS, h)}}
    for k in KS:
        sub = pub.copy()
        sub.loc[sub["pub_k"] != k, ["pub_side", "pub_k"]] = [None, np.nan]
        res["A"][f"k={k}"] = touch_metrics(sub, KS, h)
    if "q50" in pub and pub["q50"].notna().any():
        rq = pub.dropna(subset=["q50"])
        dist = np.abs(rq["q50"]) / (rq["sigma"] * np.sqrt(h))
        res["B"] = {}
        for x in XS:
            res["B"][f"x={x}"] = {"all": near_metrics(rq, x, h)}
            far = (dist >= 0.5).to_numpy()  # anti-gaming: <0.5σ targets never count toward a headline
            if far.sum() >= 50:
                res["B"][f"x={x}"]["headline_≥0.5σ"] = near_metrics(rq[far], x, h)
            for lo, hi, name in ((0, 0.5, "<0.5σ"), (0.5, 1, "0.5–1σ"), (1, 2, "1–2σ"), (2, np.inf, "≥2σ")):
                m = (dist >= lo) & (dist < hi)
                if m.sum() >= 50:
                    res["B"][f"x={x}"][name] = near_metrics(rq[m.to_numpy()], x, h)
        c = calib["conformal"]
        rq = rq.assign(lo=rq[c["lo"]] - c["e"], hi=rq[c["hi"]] + c["e"])
        res["C"] = range_metrics(rq, "lo", "hi", h)
    return res


def final_models(train: pd.DataFrame, h: int, calib: dict | None) -> dict:
    feats, params = features_for(h), params_for(h)
    tr = strided(train, h)
    m = {f"{s}_{k}": fit_clf(tr, f"{s}_{k}", feats, params) for s in SIDES for k in KS}
    qs = {"q50"} | ({calib["conformal"]["lo"], calib["conformal"]["hi"]} if calib else {"q10", "q90"})
    for q in sorted(qs):
        m[q] = fit_q(tr, int(q[1:]) / 100, feats, params)
    return m


def predict(models: dict, df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    out = df.copy()
    for name, b in models.items():
        out[f"p_{name}" if not name.startswith("q") else name] = b.predict(df[feats])
    return out


def stage_test(h: int, args) -> None:
    done = hdir(h) / "test_done.json"
    if done.exists() and not args.force_retest:
        print(f"h={h}: test already evaluated at {read_json(done)['at']}; refusing to rerun (one-shot rule)")
        return
    lab, _ = horizon_frame(h)
    pre, te = pre_test(lab), test_rows(lab)
    calib = read_json(hdir(h) / "calib.json")
    models = final_models(pre, h, calib)
    pred = predict(models, te, features_for(h))
    res = evaluate(publish(pred, calib), pred, h, calib)
    res["test_window"] = {"start": str(te["date"].min().date()), "end": str(te["date"].max().date()),
                          "rows": int(len(te)), "stocks": int(te["ticker"].nunique())}
    write_json(hdir(h) / "test_metrics.json", res)
    write_json(done, {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "forced": bool(args.force_retest),
                      "config_sha256": {f: hashlib.sha256((hdir(h) / f).read_bytes()).hexdigest()
                                        for f in ("features.json", "params.json", "calib.json")}})
    publish(pred, calib)[["ticker", "date", "close", "sigma", "pub_side", "pub_k", "pub_p", "fwd", "q50"]] \
        .to_parquet(hdir(h) / "test_predictions.parquet", index=False)
    log_exp(h, "test", {"one_shot": True, "forced": bool(args.force_retest)}, "test_A_win_rate",
            res["A"]["all"].get("win_rate"), f"edge {res['A']['all'].get('edge')}")
    print(json.dumps({"A": res["A"]["all"], "C": res.get("C")}, indent=1, default=str))


def stage_refit(h: int, args) -> None:
    """Final models on every resolved row (pre-test + test) with the frozen
    configuration, for the forward-test logger."""
    lab, _ = horizon_frame(h)
    allrows = lab[lab["fwd"].notna()]
    calib = read_json(hdir(h) / "calib.json")
    models = final_models(allrows, h, calib)
    d = paths.models_dir("targets", f"h{h}")
    for name, b in models.items():
        b.save_model(str(d / f"{name}.txt"))
    write_json(d / "config.json", {"horizon": h, "features": features_for(h), "calib": calib,
                                   "trained_through": str(allrows["date"].max().date()),
                                   "params": params_for(h)})
    print(f"h={h}: forward models -> {d}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True, choices=[1, 5, 10, 21])
    ap.add_argument("--stage", required=True, choices=["select", "tune", "oof", "calibrate", "test", "refit"])
    ap.add_argument("--max-trials", type=int, default=25)
    ap.add_argument("--max-seconds", type=float, default=480)
    ap.add_argument("--force-retest", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=BASE["n_jobs"], help="LightGBM threads (split when running horizons in parallel)")
    args = ap.parse_args()
    BASE["n_jobs"] = args.n_jobs
    if args.max_trials > MAX_TRIALS:
        raise SystemExit("experiment budget: at most 50 Optuna trials per horizon")
    {"select": stage_select, "tune": stage_tune, "oof": stage_oof, "calibrate": stage_calibrate,
     "test": stage_test, "refit": stage_refit}[args.stage](args.h, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
