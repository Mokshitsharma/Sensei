"""Time run_signal_pipeline (RF + LSTM + TCN + HMM + PPO + SHAP) with the
in-process model cache cleared ("cold") vs populated ("warm").

Offline: prices come from the DuckDB warehouse (run scripts/ingest.py
first), so network latency (yfinance, news, fundamentals) is NOT included.
This measures only the effect of the model-loading cache.

    python scripts/benchmark_pipeline.py --ticker HDFCBANK.NS --repeats 5
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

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
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default=str(ROOT / "results" / "benchmark_pipeline.json"))
    args = p.parse_args()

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

    out = {
        "generated_by": "scripts/benchmark_pipeline.py",
        "ticker": args.ticker, "rows": int(len(df)), "repeats": args.repeats,
        "cold_seconds": cold, "warm_seconds": warm,
        "cold_median_s": statistics.median(cold), "warm_median_s": statistics.median(warm),
        "scope": "run_signal_pipeline only; excludes network fetches, FinBERT news, fundamentals",
        "machine": {"python": platform.python_version(), "processor": platform.processor(),
                    "cpu_count": os.cpu_count()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
