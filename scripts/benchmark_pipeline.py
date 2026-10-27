"""Time run_signal_pipeline (RF + LSTM + TCN + HMM + PPO + SHAP) with the
in-process model cache cleared ("cold") vs populated ("warm").

Offline: prices come from the DuckDB warehouse (run scripts/ingest.py
first), so network latency (yfinance, news, fundamentals) is NOT included.
This measures only the effect of the model-loading cache.

    python scripts/benchmark_pipeline.py --ticker HDFCBANK.NS --repeats 20

Writes results/runs/<UTC ts>-latency-benchmark/ (manifest.json, metrics.json
with n/p50/p95 per path, report.md, raw timings in benchmark.json) and points
results/latest.json["latency"] at it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # model paths in src/ are relative to the repo root
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import src.utils.numpy_compat  # noqa: E402,F401

from src.dl import lstm, temporal_cnn  # noqa: E402
from src.etl import store  # noqa: E402
from src.ml import model as ml_model  # noqa: E402
from src.pipeline.signal_pipeline import run_signal_pipeline  # noqa: E402
from src.rl import agent  # noqa: E402


def clear_caches() -> None:
    lstm.load_model.cache_clear()
    temporal_cnn.load_model.cache_clear()
    ml_model.load_model.cache_clear()
    agent._load_ppo_cached.cache_clear()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=str(store.DEFAULT_DB_PATH))
    p.add_argument("--ticker", default="HDFCBANK.NS")
    p.add_argument("--start", default="2024-09-30")
    p.add_argument("--end", default="2026-09-30")
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_dir = ROOT / "results" / "runs" / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-latency-benchmark")

    con = store.connect(args.db)
    df = store.read_prices(con, [args.ticker], start=args.start, end=args.end).drop(columns="ticker")
    con.close()
    if df.empty:
        print("No data. Run: python scripts/ingest.py", file=sys.stderr)
        return 1

    def once() -> float:
        t = time.perf_counter()
        run_signal_pipeline(
            price_df=df, fundamentals={}, company=args.ticker,
            lstm_model_path="models/lstm_general.pt",
            tcn_model_path="models/tcn_general.pt",
            ppo_model_path="models/ppo_general.zip",
        )
        return time.perf_counter() - t

    once()  # first call pays Python import / torch init costs; excluded from both
    cold, warm = [], []
    for _ in range(args.repeats):
        clear_caches()
        cold.append(once())
        warm.append(once())

    def summary(xs):
        a = np.asarray(xs)
        # p50/p95 by linear interpolation; with small n, p95 is close to the max.
        return {"n": len(xs), "p50_s": float(np.percentile(a, 50)), "p95_s": float(np.percentile(a, 95)),
                "mean_s": float(a.mean()), "min_s": float(a.min()), "max_s": float(a.max())}

    cold_s, warm_s = summary(cold), summary(warm)
    speedup = [c / w for c, w in zip(cold, warm)]
    out = {
        "generated_by": "scripts/benchmark_pipeline.py",
        "ticker": args.ticker, "rows": int(len(df)), "repeats": args.repeats,
        "cold": cold_s, "warm": warm_s,
        "cold_seconds": cold, "warm_seconds": warm,
        "cold_median_s": statistics.median(cold), "warm_median_s": statistics.median(warm),
        "speedup_median": statistics.median(speedup),
        "scope": "run_signal_pipeline only; excludes network fetches, FinBERT news, fundamentals",
        "machine": {"python": platform.python_version(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count(), "os": platform.platform()},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "benchmark.json").write_text(json.dumps(out, indent=2))
    metrics = {}
    for path, sm in (("cold", cold_s), ("warm", warm_s)):
        for q in ("p50", "p95"):
            metrics[f"pipeline_{path}_{q}_seconds"] = {"value": sm[f"{q}_s"], "ci_low": None, "ci_high": None,
                                                      "n": sm["n"]}
    metrics["speedup_median_cold_over_warm"] = {"value": out["speedup_median"], "ci_low": None, "ci_high": None,
                                                "n": len(speedup)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    import pandas as pd
    import sklearn
    import torch
    manifest = {
        "run_id": run_dir.name, "project": "sensei", "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_sha": sha, "git_dirty": dirty,
        "config_hash": hashlib.sha256(json.dumps(vars(args), sort_keys=True).encode()).hexdigest()[:16],
        "dataset_hash": hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16],
        "seed": None, "versions": {"python": platform.python_version(), "torch": torch.__version__,
                                   "sklearn": sklearn.__version__, "numpy": np.__version__},
        "command": "python " + " ".join(sys.argv),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = "".join(
        f"| {k} (model cache {'empty' if k == 'cold' else 'populated'}) | {v['n']} | {v['p50_s']:.2f} | "
        f"{v['p95_s']:.2f} | {v['min_s']:.2f} | {v['max_s']:.2f} |\n" for k, v in (("cold", cold_s), ("warm", warm_s)))
    (run_dir / "report.md").write_text(
        "# Signal-pipeline latency benchmark\n\n"
        f"Ticker {args.ticker}, {len(df)} daily rows, {args.repeats} repeats, {platform.processor()} "
        f"({os.cpu_count()} logical CPUs). Scope: {out['scope']}.\n\n"
        "| Path | n | p50 (s) | p95 (s) | min (s) | max (s) |\n|---|---|---|---|---|---|\n"
        + rows + f"\nMedian per-repeat speed-up (cold / warm): {out['speedup_median']:.1f}x.\n", encoding="utf-8")
    latest = ROOT / "results" / "latest.json"
    cur = json.loads(latest.read_text()) if latest.exists() else {}
    cur["latency"] = run_dir.relative_to(ROOT).as_posix()
    latest.write_text(json.dumps(cur, indent=2) + "\n")
    print(json.dumps({"cold": cold_s, "warm": warm_s, "speedup_median": out["speedup_median"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
