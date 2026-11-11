"""Multi-horizon walk-forward backtest of Sensei's per-horizon LightGBM signal.

    python scripts/backtest_horizons.py --horizons 5,10,21 --out results/horizon/run-a
    python scripts/backtest_horizons.py --horizons 42,63,126 --out results/horizon/run-b
    python scripts/backtest_horizons.py --horizons 252,504,1260 --out results/horizon/run-c
    python scripts/backtest_horizons.py --merge results/horizon/run-a results/horizon/run-b results/horizon/run-c
    python scripts/backtest_horizons.py --replay RELIANCE.NS 2025-11-10      # from results/horizon/LATEST

Memory-lean and resumable: each horizon's outputs are written as soon as it
finishes (horizons/h<h>.json, predictions/h<h>.parquet, per_stock/h<h>.csv)
and freed; a horizon whose horizons/h<h>.json already exists is skipped.
After each batch (and after --merge) the run-level files are assembled from
whatever horizons are present: run.json, metrics_by_horizon.csv,
metrics_by_stock.csv, REPORT.md, manifest.json. --merge writes a new run
folder and points results/horizon/LATEST at it.

Reads data/prices.parquet (python scripts/ingest.py writes it).
Method: src/backtest/horizon_engine.py.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.backtest.horizon_engine import (  # noqa: E402
    EngineConfig, RegimeCache, assign_periods, calibrate_and_tune, folds_to_records, replay, walk_forward,
)
from src.backtest.horizon_metrics import horizon_metrics, per_stock, precision_coverage_curve  # noqa: E402
from src.backtest.horizon_report import build_report  # noqa: E402
from src.data.clean import clean_prices, trading_calendar  # noqa: E402
from src.data.nifty50 import FORMER_CONSTITUENTS, INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import HORIZON_LABELS, build_panel  # noqa: E402
from src.horizon.regime import index_log_returns  # noqa: E402
from src.utils.memory import PeakMemory, current_rss_bytes  # noqa: E402
from src.utils import paths  # noqa: E402

OUT_ROOT = paths.results_dir("horizon")
PRED_COLS = ["ticker", "date", "horizon", "period", "is_cutoff", "close", "p_raw", "p_cal", "signal",
             "q10", "q50", "q90", "price_lo", "pred_price", "price_hi", "fwd", "end", "actual_price",
             "refit_date", "p_calm", "idx_ret_63", "sma_cross_up"]
FLOAT32 = ["close", "p_raw", "p_cal", "q10", "q50", "q90", "price_lo", "pred_price", "price_hi", "fwd",
           "actual_price", "p_calm", "idx_ret_63"]


def git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def predictions_path(run_dir: Path) -> Path:
    """predictions/ (one parquet per horizon) or a legacy single file."""
    d = run_dir / "predictions"
    return d if d.is_dir() else run_dir / "predictions.parquet"


# ------------------------------------------------------------------ run one batch

def run_batch(args) -> int:
    cfg = EngineConfig(cost=args.cost, refit_every=args.refit_every, cutoff_every=args.cutoff_every)
    if args.horizons:
        cfg.horizons = [int(x) for x in args.horizons.split(",")]
    if args.tcn_horizons:
        cfg.tcn_horizons = [int(x) for x in args.tcn_horizons.split(",")]
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = Path(args.out or OUT_ROOT / run_id)
    for sub in ("horizons", "predictions", "per_stock"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    todo = [h for h in cfg.horizons if not (out / "horizons" / f"h{h}.json").exists()]
    skipped = [h for h in cfg.horizons if h not in todo]
    if skipped:
        print(f"resume: skipping finished horizons {skipped}")
    t0 = time.time()

    raw = read_prices_parquet(args.parquet, tickers=backtest_universe() + [INDEX_TICKER],
                              columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    bars, adjustments = clean_prices(raw)
    del raw
    cal = trading_calendar(bars)
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(
        bars[["ticker", "date", "close"]], index=False).values.tobytes()).hexdigest()[:16]
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {
        "run_id": out.name, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
        "config": dataclasses.asdict(cfg),
        "data": {
            "source": "Yahoo Finance via yfinance (auto_adjust=True), data/prices.parquet",
            "n_stocks": int(bars.loc[bars.ticker != INDEX_TICKER, "ticker"].nunique()),
            "n_former": len(set(FORMER_CONSTITUENTS.values()) & set(bars.ticker)),
            "start": str(cal[0].date()), "end": str(cal[-1].date()), "sha256_16": data_hash,
            "corporate_action_adjustments": [
                {"ticker": a.ticker, "date": str(a.date.date()), "ratio": round(a.ratio, 4)} for a in adjustments],
        },
        "environment": {"python": platform.python_version(), "lightgbm": lightgbm.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
    }
    if meta["data"]["sha256_16"] != data_hash:
        print("WARNING: price data changed since this run folder was started", file=sys.stderr)
    meta_path.write_text(json.dumps(meta, indent=2))

    if todo:
        if args.from_store:
            from src.horizon.feature_store import training_panel
            panel = training_panel(bars, todo, args.from_store)
        else:
            panel = build_panel(bars, horizons=todo)  # labels only for this batch
        regimes = RegimeCache(index_log_returns(bars[bars.ticker == INDEX_TICKER].set_index("date")["close"]))
        del bars
        gc.collect()
        print(f"panel {panel.shape}, {panel.ticker.nunique()} stocks, rss {current_rss_bytes() / 1e6:.0f} MB")
        for h in todo:
            run_horizon(panel, cal, regimes, h, cfg, out)
            gc.collect()
    assemble(out)
    print(f"batch done in {time.time() - t0:.0f}s -> {out}")
    return 0


def run_horizon(panel, cal, regimes, h: int, cfg: EngineConfig, out: Path) -> None:
    th = time.time()
    with PeakMemory() as pm:
        preds, folds = walk_forward(panel, cal, regimes, h, cfg)
        preds, split = assign_periods(preds, cal, h, cfg)
        preds, calibrator, rule = calibrate_and_tune(preds, h, cfg)
        grid = preds[preds["is_cutoff"]]
        val = grid[grid.period == "validation"]
        test = grid[grid.period == "test"]
        m_val = horizon_metrics(val, h, cfg.cost, cfg.cutoff_every)
        m_test = horizon_metrics(test, h, cfg.cost, cfg.cutoff_every) if len(test) else {}
        rec = {
            "horizon": h, "label": HORIZON_LABELS[h], "split": dataclasses.asdict(split), "rule": rule.to_dict(),
            "calibrator": dataclasses.asdict(calibrator), "validation": m_val, "test": m_test,
            "curve_validation": precision_coverage_curve(val, cfg.cost),
            "curve_test": precision_coverage_curve(test, cfg.cost) if len(test) else [],
            "folds": folds_to_records(folds),
            "model_kind": "tcn" if h in cfg.tcn_horizons else "lgbm",
        }
        if len(test):
            ps = per_stock(test, h, cfg.cost, cfg.cutoff_every)
            ps.insert(0, "horizon", h)
            ps.to_csv(out / "per_stock" / f"h{h}.csv", index=False)
        p = preds[PRED_COLS].copy()
        p[FLOAT32] = p[FLOAT32].astype("float32")
        p["signal"] = p["signal"].astype("category")
        p["period"] = p["period"].astype("category")
        p.to_parquet(out / "predictions" / f"h{h}.parquet", index=False, compression="zstd")
        del preds, grid, val, test, p
    rec["seconds"] = round(time.time() - th, 1)
    rec["peak_memory_mb"] = pm.peak_mb
    # written last: its presence marks the horizon as finished (resume key)
    (out / "horizons" / f"h{h}.json").write_text(json.dumps(rec, indent=2, default=str))
    print(f"h={h}: {split.mode} test BUY prec={m_test.get('buy_precision')} cov={m_test.get('buy_coverage')} "
          f"base={m_test.get('base_rate')} ({rec['seconds']:.0f}s, peak {pm.peak_mb:.0f} MB)", flush=True)


# ------------------------------------------------------------------ assemble / merge

def add_intervals(out: Path, rec: dict) -> dict:
    """Conformal 50%/80% bands fitted on validation days; hit rate + width
    on validation and test cutoffs (src/horizon/conformal.py)."""
    from src.horizon.conformal import ConformalBands, band_metrics

    h = rec["horizon"]
    p = pd.read_parquet(out / "predictions" / f"h{h}.parquet",
                        columns=["period", "is_cutoff", "q10", "q50", "q90", "fwd"])
    p["period"] = p["period"].astype(str)
    val = p[p["period"] == "validation"]
    cb = ConformalBands.fit(val["q10"], val["q50"], val["q90"], val["fwd"])
    grid = p[p["is_cutoff"]]
    rec["intervals"] = {"conformal": cb.to_dict(),
                        "validation": band_metrics(grid[grid["period"] == "validation"], cb),
                        "test": band_metrics(grid[grid["period"] == "test"], cb)}
    return rec


def assemble(out: Path) -> dict:
    meta = json.loads((out / "meta.json").read_text())
    for f in (out / "horizons").glob("h*.json"):
        rec = json.loads(f.read_text())
        if "intervals" not in rec and (out / "predictions" / f"h{rec['horizon']}.parquet").exists():
            f.write_text(json.dumps(add_intervals(out, rec), indent=2, default=str))
    recs = sorted((json.loads(p.read_text()) for p in (out / "horizons").glob("h*.json")),
                  key=lambda r: r["horizon"])
    run = {**meta, "horizons": {str(r["horizon"]): r for r in recs}}
    run["config"] = {**meta["config"], "horizons": [r["horizon"] for r in recs]}
    run["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run["runtime_seconds"] = round(sum(r.get("seconds", 0) for r in recs), 1)
    (out / "run.json").write_text(json.dumps(run, indent=2, default=str))
    rows = []
    for r in recs:
        for period in ("validation", "test"):
            m = r[period]
            if m:
                rows.append({"horizon": r["horizon"], "label": r["label"], "period": period, "mode": r["split"]["mode"],
                             "peak_memory_mb": r.get("peak_memory_mb"),
                             **{k: v for k, v in m.items() if not isinstance(v, list)}})
    pd.DataFrame(rows).to_csv(out / "metrics_by_horizon.csv", index=False)
    stock_files = sorted((out / "per_stock").glob("h*.csv"))
    if stock_files:
        pd.concat([pd.read_csv(f) for f in stock_files], ignore_index=True) \
            .sort_values(["horizon", "ticker"]).to_csv(out / "metrics_by_stock.csv", index=False)
    (out / "REPORT.md").write_text(build_report(run), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "run_id": run["run_id"], "git_sha": run["git_sha"], "git_dirty": run["git_dirty"],
        "dataset_hash": run["data"]["sha256_16"], "horizons": run["config"]["horizons"],
        "config_hash": hashlib.sha256(json.dumps({k: v for k, v in run["config"].items() if k != "horizons"},
                                                 sort_keys=True).encode()).hexdigest()[:16],
        "seconds": run["runtime_seconds"],
        "peak_memory_mb": {r["horizon"]: r.get("peak_memory_mb") for r in recs}}, indent=2))
    return run


def validation_auc(run_dir: Path, h: int) -> float:
    """AUC of the raw probability on the horizon's validation days. All
    validation labels resolve before the test window, so choosing a model
    on it does not touch the test period."""
    from sklearn.metrics import roc_auc_score

    p = pd.read_parquet(run_dir / "predictions" / f"h{h}.parquet", columns=["period", "p_raw", "fwd"])
    p = p[p["period"].astype(str) == "validation"]
    cost = json.loads((run_dir / "meta.json").read_text())["config"]["cost"]
    return float(roc_auc_score(p["fwd"] > np.log1p(cost), p["p_raw"]))


IGNORE_CFG = {"horizons", "tcn_horizons"}


def merge(args) -> int:
    """Combine batch folders. When several folders hold the same horizon
    (e.g. a LightGBM and a TCN classifier), keep the one with the higher
    validation AUC and record every candidate's numbers."""
    compare = [Path(s) for s in (args.compare_only or [])]
    srcs = [Path(s) for s in args.merge] + compare
    metas = [json.loads((s / "meta.json").read_text()) for s in srcs]
    hashes = {m["data"]["sha256_16"] for m in metas}
    cfgs = {json.dumps({k: v for k, v in m["config"].items() if k not in IGNORE_CFG}, sort_keys=True)
            for m in metas}
    if len(hashes) > 1 or len(cfgs) > 1:
        print("refusing to merge: batches used different price data or settings", file=sys.stderr)
        return 1
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    out = Path(args.out or OUT_ROOT / run_id)
    for sub in ("horizons", "predictions", "per_stock"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cands: dict[int, list[Path]] = {}
    for s in srcs:
        for f in (s / "horizons").glob("h*.json"):
            cands.setdefault(int(f.stem[1:]), []).append(s)
    tcn_final = []
    for h, dirs in sorted(cands.items()):
        scored = []
        for d in dirs:
            rec = json.loads((d / "horizons" / f"h{h}.json").read_text())
            kind = rec.get("model_kind") or ("tcn" if h in json.loads((d / "meta.json").read_text())["config"]
                                             .get("tcn_horizons", []) else "lgbm")
            scored.append({"dir": d, "kind": kind, "val_auc": validation_auc(d, h), "test": rec["test"]})
        eligible = [c for c in scored if c["dir"] not in compare] or scored
        best = max(eligible, key=lambda c: c["val_auc"])
        rec = json.loads((best["dir"] / "horizons" / f"h{h}.json").read_text())
        rec["model_kind"] = best["kind"]
        rec["model_selection"] = [{"kind": c["kind"], "run": c["dir"].name, "compare_only": c["dir"] in compare,
                                   "validation_auc": round(c["val_auc"], 4), "test": c["test"]} for c in scored]
        (out / "horizons" / f"h{h}.json").write_text(json.dumps(rec, indent=2, default=str))
        shutil.copy2(best["dir"] / "predictions" / f"h{h}.parquet", out / "predictions" / f"h{h}.parquet")
        ps = best["dir"] / "per_stock" / f"h{h}.csv"
        if ps.exists():
            shutil.copy2(ps, out / "per_stock" / ps.name)
        if best["kind"] == "tcn":
            tcn_final.append(h)
        if len(scored) > 1:
            print(f"h={h}: " + ", ".join(f"{c['kind']} val AUC {c['val_auc']:.4f}" for c in scored)
                  + f" -> {best['kind']}")
    meta = {**metas[0], "run_id": out.name, "merged_from": [s.name for s in srcs]}
    meta["config"] = {**meta["config"], "tcn_horizons": tcn_final}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    run = assemble(out)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "LATEST").write_text(out.name)
    print(f"merged {len(run['horizons'])} horizons {run['config']['horizons']} -> {out} (LATEST)")
    return 0


def do_replay(args) -> int:
    run_dir = Path(args.out) if args.out else OUT_ROOT / (OUT_ROOT / "LATEST").read_text().strip()
    preds = pd.read_parquet(predictions_path(run_dir), filters=[("ticker", "==", args.replay[0])])
    r = replay(preds, args.replay[0], args.replay[1])
    if r.empty:
        print("no prediction for that ticker on or before that date")
        return 1
    pd.set_option("display.width", 200)
    r["horizon"] = r["horizon"].map(lambda h: f"{HORIZON_LABELS[h]} ({h}d)")
    print(f"{args.replay[0]} as of {r['date'].iloc[0].date()} (close {r['close'].iloc[0]:.2f}), run {run_dir.name}")
    print(r[["horizon", "period", "signal", "p_cal", "price_lo", "pred_price", "price_hi", "end",
             "actual_price", "inside_band"]].round(3).to_string(index=False))
    return 0


def main() -> int:
    paths.setup_env()  # temp files -> SENSEI_HOME/tmp
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", default=str(paths.prices_parquet()))
    p.add_argument("--horizons", default=None, help="comma list, default all 9")
    p.add_argument("--cost", type=float, default=0.005)
    p.add_argument("--refit-every", type=int, default=63)
    p.add_argument("--cutoff-every", type=int, default=10)
    p.add_argument("--out", default=None)
    p.add_argument("--tcn-horizons", default=None, help="horizons whose classifier is the TCN")
    p.add_argument("--from-store", default=None, metavar="DUCKDB",
                   help="build the panel from features_daily in this serving DB (synced first)")
    p.add_argument("--replay", nargs=2, metavar=("TICKER", "DATE"))
    p.add_argument("--merge", nargs="+", metavar="RUN_DIR")
    p.add_argument("--compare-only", nargs="+", metavar="RUN_DIR",
                   help="with --merge: include these runs' numbers in the report but never select them")
    args = p.parse_args()
    if args.replay:
        return do_replay(args)
    if args.merge:
        return merge(args)
    return run_batch(args)


if __name__ == "__main__":
    sys.exit(main())
