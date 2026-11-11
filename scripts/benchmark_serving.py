"""Before/after benchmark of the lean API's serving path.

Each mode runs in a fresh subprocess against the demo bundle
(deploy/demo + models/horizon):
  before: SENSEI_HTTP_CACHE=0 SENSEI_GZIP=0 SENSEI_LGBM_RUNTIME=native
  after:  defaults (LRU + ETag, gzip, ONNX Runtime)
Measures: cold start (process start -> first /api/health 200, includes
imports), RAM after start and after one pass over every endpoint, p50/p95
latency per endpoint over 100 in-process requests, response size on the
wire, and scoring time for the 5 demo tickers (9 horizons, batched).
Also: model bundle size on disk. Writes results/benchmark_serving.json.

    python scripts/benchmark_serving.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATHS = ["/api/health", "/api/v2/signals", "/api/v2/signals/RELIANCE.NS", "/api/backtest/results",
         "/api/backtest/results/21", "/api/backtest/series?ticker=RELIANCE.NS&horizon=252",
         "/api/backtest/replay?ticker=RELIANCE.NS&date=2025-11-10"]
MODES = {
    "before": {"SENSEI_HTTP_CACHE": "0", "SENSEI_GZIP": "0", "SENSEI_LGBM_RUNTIME": "native"},
    "after": {"SENSEI_HTTP_CACHE": "1", "SENSEI_GZIP": "1", "SENSEI_LGBM_RUNTIME": "onnx"},
}
BASE_ENV = {"SENSEI_LIVE_REFRESH": "0", "SENSEI_BACKTEST_DIR": str(ROOT / "deploy" / "demo" / "backtest"),
            "SENSEI_STATE_DIR": str(ROOT / "deploy" / "demo" / "state"), "SENSEI_BUNDLE_DIR": str(ROOT / "models" / "horizon"),
            "SENSEI_TICKERS": "RELIANCE.NS,HDFCBANK.NS,ICICIBANK.NS,INFY.NS,TCS.NS"}


def child() -> None:
    t0 = time.perf_counter()
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from fastapi.testclient import TestClient

    from api.lean import app
    from src.utils.memory import current_rss_bytes

    out = {}
    with TestClient(app) as c:
        assert c.get("/api/health").status_code == 200
        out["cold_start_s"] = round(time.perf_counter() - t0, 3)
        out["rss_after_start_mb"] = round(current_rss_bytes() / 1e6, 1)
        sizes = {}
        for p in PATHS:
            r = c.get(p, headers={"Accept-Encoding": "gzip"})
            assert r.status_code == 200, (p, r.status_code)
            sizes[p] = int(r.num_bytes_downloaded)  # on the wire (compressed if gzip)
        out["rss_after_warm_mb"] = round(current_rss_bytes() / 1e6, 1)
        lat = {}
        for p in PATHS:
            xs = []
            for _ in range(100):
                t = time.perf_counter()
                c.get(p, headers={"Accept-Encoding": "gzip"})
                xs.append((time.perf_counter() - t) * 1000)
            lat[p] = {"p50_ms": round(float(np.percentile(xs, 50)), 2), "p95_ms": round(float(np.percentile(xs, 95)), 2),
                      "bytes": sizes[p]}
        out["endpoints"] = lat

    # scoring the demo tickers (what the nightly job does), models already loaded
    import pandas as pd

    from src.data.clean import clean_prices
    from src.data.nifty50 import INDEX_TICKER, backtest_universe
    from src.etl.store import read_prices_parquet
    from src.horizon.features import build_panel
    from src.horizon.live import add_regime, load_bundle, score

    bundle = load_bundle(os.environ["SENSEI_BUNDLE_DIR"])
    from src.utils import paths

    raw = read_prices_parquet(paths.prices_parquet(), tickers=backtest_universe() + [INDEX_TICKER],
                              columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    raw = raw[raw["date"] >= raw["date"].max() - pd.Timedelta(days=500)]
    bars, _ = clean_prices(raw)
    panel = add_regime(build_panel(bars, horizons=[]), bars, bundle)
    demo = panel[panel["ticker"].isin(BASE_ENV["SENSEI_TICKERS"].split(","))]
    xs = []
    for _ in range(20):
        t = time.perf_counter()
        score(demo, bundle)
        xs.append((time.perf_counter() - t) * 1000)
    out["score_5_tickers_9_horizons_ms"] = {"p50": round(float(np.percentile(xs, 50)), 1),
                                            "p95": round(float(np.percentile(xs, 95)), 1)}
    print("RESULT " + json.dumps(out))


def main() -> int:
    if "--child" in sys.argv:
        child()
        return 0
    res = {}
    for mode, env in MODES.items():
        e = {**os.environ, **BASE_ENV, **env}
        t = time.perf_counter()
        p = subprocess.run([sys.executable, __file__, "--child"], env=e, capture_output=True, text=True, cwd=ROOT)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if line is None:
            print(p.stdout[-2000:], p.stderr[-4000:])
            return 1
        res[mode] = json.loads(line[7:])
        res[mode]["wall_s"] = round(time.perf_counter() - t, 1)
    d = ROOT / "models" / "horizon"
    res["bundle_mb"] = {
        "native_lightgbm_gz": round(sum(f.stat().st_size for f in d.glob("*.txt.gz")) / 1e6, 2),
        "onnx_gz": round(sum(f.stat().st_size for f in d.glob("*.onnx.gz")) / 1e6, 2),
        "tcn_onnx": round(sum(f.stat().st_size for f in d.glob("*_tcn.onnx")) / 1e6, 2),
        "total": round(sum(f.stat().st_size for f in d.iterdir()) / 1e6, 2),
    }
    (ROOT / "results" / "benchmark_serving.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
