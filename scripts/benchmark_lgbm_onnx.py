"""LightGBM native vs ONNX Runtime for live scoring: latency and size.

Trains one horizon's four boosters (classifier + 3 quantiles) on recent real
data, converts them with onnxmltools, checks the outputs agree, then times
batch sizes 1 / 5 / 58 (one ticker, the demo, the universe). Writes
results/benchmark_lgbm_onnx.json; keep whichever is faster for live.

    python scripts/benchmark_lgbm_onnx.py
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

import numpy as np  # noqa: E402

from src.data.clean import clean_prices  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import read_prices_parquet  # noqa: E402
from src.horizon.features import FEATURES, build_panel  # noqa: E402
from src.horizon.model import HorizonModel  # noqa: E402


def timeit(fn, n=200):
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        xs.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": round(statistics.median(xs), 3), "p95_ms": round(float(np.percentile(xs, 95)), 3)}


def main() -> int:
    import onnxmltools
    import onnxruntime as ort
    from onnxmltools.convert.common.data_types import FloatTensorType

    raw = read_prices_parquet(paths.prices_parquet(), tickers=backtest_universe() + [INDEX_TICKER],
                              start="2016-01-01", columns=["ticker", "date", "open", "high", "low", "close", "volume"])
    bars, _ = clean_prices(raw)
    panel = build_panel(bars, horizons=[21]).assign(p_calm=0.5)
    train = panel.dropna(subset=["fwd_21"]).iloc[::5]
    m = HorizonModel(horizon=21, cost=0.005).fit(train)
    X = panel.groupby("ticker").tail(1)[FEATURES].astype("float32")

    boosters = {"clf": m.clf, **{f"q{int(q * 100)}": b for q, b in m.quantiles.items()}}
    sessions, sizes = {}, {"native_gz_kb": 0, "onnx_kb": 0}
    for name, b in boosters.items():
        sizes["native_gz_kb"] += len(gzip.compress(b.model_to_string().encode())) / 1024
        onx = onnxmltools.convert_lightgbm(b, initial_types=[("x", FloatTensorType([None, len(FEATURES)]))],
                                           target_opset=15, zipmap=False)
        data = onx.SerializeToString()
        sizes["onnx_kb"] += len(data) / 1024
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        sessions[name] = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])

    def native(x):
        return [b.predict(x, num_threads=1) for b in boosters.values()]

    def onnx(x):
        xx = x.to_numpy(np.float32)
        out = []
        for name, s in sessions.items():
            r = s.run(None, {"x": xx})
            out.append(r[1][:, 1] if name == "clf" else r[0].ravel())
        return out

    a, b = native(X), onnx(X)
    max_diff = max(float(np.max(np.abs(np.asarray(u) - np.asarray(v)))) for u, v in zip(a, b))
    res = {"max_abs_diff": max_diff, "sizes_kb": {k: round(v, 1) for k, v in sizes.items()}, "latency": {}}
    for n in (1, 5, len(X)):
        x = X.iloc[:n]
        res["latency"][f"batch_{n}"] = {"native": timeit(lambda: native(x)), "onnx": timeit(lambda: onnx(x))}
    res["faster"] = "onnx" if res["latency"][f"batch_{len(X)}"]["onnx"]["p50_ms"] < \
        res["latency"][f"batch_{len(X)}"]["native"]["p50_ms"] else "native"
    (ROOT / "results" / "benchmark_lgbm_onnx.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
