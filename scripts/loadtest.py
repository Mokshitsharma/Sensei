"""Load test of the cold and warm API paths (Python fallback for k6/load-test.js).

Start the API first, e.g.
    SENSEI_ROLE=api SENSEI_RATE_LIMIT_MULTIPLIER=1000 uvicorn api.main:app --port 8000
then
    python scripts/loadtest.py --base http://127.0.0.1:8000

Phases
1. cold:      /api/stocks/<t>/analysis once per not-yet-cached ticker (sequential).
2. stampede:  N concurrent requests for ONE cold ticker; /api/metrics before and
              after shows how many pipeline computations actually ran.
3. warm:      closed-loop load at increasing concurrency on cached routes;
              reports RPS, p50/p95/p99, error rate per step and the highest
              concurrency whose p95 stays within --slo-ms.

Writes results/runs/<UTC ts>-loadtest/ (manifest.json, metrics.json, report.md,
loadtest.json) and results/latest.json["loadtest"].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def pct(xs, q):
    return float(np.percentile(np.asarray(xs), q)) if xs else None


def timed(client, url):
    t = time.perf_counter()
    try:
        r = client.get(url)
        code = r.status_code
    except Exception:
        code = 0
    return (time.perf_counter() - t) * 1000, code


def cache_counts(client, base):
    text = client.get(f"{base}/api/metrics").text
    out = {}
    for m in re.finditer(r'sensei_cache_lookups_total\{cache="([^"]+)",result="(\w+)"\} (\d+)', text):
        out[(m.group(1), m.group(2))] = int(m.group(3))
    return out


def closed_loop(base, paths, concurrency, seconds):
    lat, codes = [], []
    deadline = time.perf_counter() + seconds

    def worker(i):
        with httpx.Client(timeout=60) as c:
            k = i
            while time.perf_counter() < deadline:
                ms, code = timed(c, base + paths[k % len(paths)])
                lat.append(ms)
                codes.append(code)
                k += 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(worker, range(concurrency)))
    elapsed = time.perf_counter() - t0
    errors = sum(1 for c in codes if c != 200)
    return {"concurrency": concurrency, "requests": len(lat), "rps": len(lat) / elapsed,
            "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "p99_ms": pct(lat, 99),
            "error_rate": errors / max(1, len(codes)), "non_200": errors}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--cold-tickers", default="TCS.NS,INFY.NS,RELIANCE.NS")
    ap.add_argument("--stampede-ticker", default="ITC.NS")
    ap.add_argument("--stampede-n", type=int, default=10)
    ap.add_argument("--warm-ticker", default="HDFCBANK.NS")
    ap.add_argument("--steps", default="1,5,10,25,50")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--slo-ms", type=float, default=500, help="warm-path p95 SLO")
    ap.add_argument("--label", default="loadtest")
    args = ap.parse_args()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    run_dir = ROOT / "results" / "runs" / (time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{args.label}")
    base = args.base.rstrip("/")
    out: dict = {"base": base, "slo_ms": args.slo_ms}

    with httpx.Client(timeout=600) as c:
        assert c.get(f"{base}/api/ready").status_code == 200, "API not ready"
        cold = []
        for t in args.cold_tickers.split(","):
            ms, code = timed(c, f"{base}/api/stocks/{t}/analysis")
            cold.append({"ticker": t, "ms": ms, "status": code})
            print(f"cold {t}: {ms:.0f} ms ({code})", flush=True)
        out["cold"] = {"n": len(cold), "p50_ms": pct([x["ms"] for x in cold], 50),
                       "p95_ms": pct([x["ms"] for x in cold], 95), "items": cold}

        before = cache_counts(c, base)
    url = f"{base}/api/stocks/{args.stampede_ticker}/analysis"
    with ThreadPoolExecutor(args.stampede_n) as ex:
        def one(_):
            with httpx.Client(timeout=600) as cc:
                return timed(cc, url)
        res = list(ex.map(one, range(args.stampede_n)))
    with httpx.Client(timeout=60) as c:
        after = cache_counts(c, base)
    key = "api.compute.signal_pipeline"
    out["stampede"] = {
        "concurrent_requests": args.stampede_n, "statuses": sorted({code for _, code in res}),
        "p50_ms": pct([m for m, _ in res], 50), "max_ms": max(m for m, _ in res),
        "signal_pipeline_misses": after.get((key, "miss"), 0) - before.get((key, "miss"), 0),
        "signal_pipeline_coalesced": after.get((key, "coalesced"), 0) - before.get((key, "coalesced"), 0),
    }
    print("stampede", out["stampede"], flush=True)

    warm_paths = [f"/api/stocks/{args.warm_ticker}/analysis", f"/api/stocks/{args.warm_ticker}/price",
                  "/api/health"]
    with httpx.Client(timeout=600) as c:
        for p in warm_paths:
            c.get(base + p)  # populate caches
    steps = []
    for n in [int(x) for x in args.steps.split(",")]:
        s = closed_loop(base, warm_paths, n, args.seconds)
        steps.append(s)
        print(f"warm c={n}: {s['rps']:.1f} rps p50={s['p50_ms']:.1f} p95={s['p95_ms']:.1f} "
              f"err={s['error_rate']:.3f}", flush=True)
    out["warm_steps"] = steps
    ok = [s for s in steps if s["p95_ms"] <= args.slo_ms and s["error_rate"] < 0.01]
    out["max_concurrency_within_slo"] = max((s["concurrency"] for s in ok), default=None)
    out["max_rps_within_slo"] = max((s["rps"] for s in ok), default=None)
    with httpx.Client(timeout=60) as c:
        out["server_metrics_tail"] = [ln for ln in c.get(f"{base}/api/metrics").text.splitlines()
                                      if ln.startswith(("sensei_cache_hit_ratio", "sensei_job_queue_depth"))]

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "loadtest.json").write_text(json.dumps(out, indent=2))
    metrics = {
        "cold_analysis_p50_ms": {"value": out["cold"]["p50_ms"], "ci_low": None, "ci_high": None, "n": len(cold)},
        "cold_analysis_p95_ms": {"value": out["cold"]["p95_ms"], "ci_low": None, "ci_high": None, "n": len(cold)},
        "stampede_pipeline_computations": {"value": out["stampede"]["signal_pipeline_misses"], "ci_low": None,
                                           "ci_high": None, "n": args.stampede_n},
        "warm_max_rps_within_slo": {"value": out["max_rps_within_slo"], "ci_low": None, "ci_high": None,
                                    "n": sum(s["requests"] for s in steps)},
    }
    for s in steps:
        metrics[f"warm_c{s['concurrency']}_p95_ms"] = {"value": s["p95_ms"], "ci_low": None, "ci_high": None,
                                                       "n": s["requests"]}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_dir.name, "project": "sensei", "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git_sha": sha, "git_dirty": dirty,
        "config_hash": hashlib.sha256(json.dumps(vars(args), sort_keys=True).encode()).hexdigest()[:16],
        "dataset_hash": None, "seed": None,
        "versions": {"python": platform.python_version(), "httpx": httpx.__version__},
        "machine": {"processor": platform.processor(), "os": platform.platform()},
        "command": "python " + " ".join(sys.argv)}, indent=2))
    rows = "".join(f"| {s['concurrency']} | {s['requests']} | {s['rps']:.1f} | {s['p50_ms']:.1f} | {s['p95_ms']:.1f} "
                   f"| {s['p99_ms']:.1f} | {100 * s['error_rate']:.2f}% |\n" for s in steps)
    st = out["stampede"]
    (run_dir / "report.md").write_text(
        f"# Load test ({args.label})\n\nTarget {base}, single client machine, closed loop, {args.seconds:g} s per step. "
        f"Warm mix: {', '.join(warm_paths)}.\n\n"
        f"Cold /analysis (first request per ticker, n = {len(cold)}): p50 {out['cold']['p50_ms']:.0f} ms, "
        f"p95 {out['cold']['p95_ms']:.0f} ms.\n\n"
        f"Stampede: {st['concurrent_requests']} concurrent cold requests for one ticker -> "
        f"{st['signal_pipeline_misses']} signal-pipeline computation(s), {st['signal_pipeline_coalesced']} coalesced; "
        f"statuses {st['statuses']}.\n\n"
        "| Concurrency | Requests | RPS | p50 ms | p95 ms | p99 ms | Errors |\n|---|---|---|---|---|---|---|\n" + rows +
        f"\nHighest concurrency with warm p95 <= {args.slo_ms:g} ms and < 1% errors: "
        f"{out['max_concurrency_within_slo']} ({(out['max_rps_within_slo'] or 0):.1f} RPS).\n", encoding="utf-8")
    latest = ROOT / "results" / "latest.json"
    cur = json.loads(latest.read_text()) if latest.exists() else {}
    cur[args.label] = run_dir.relative_to(ROOT).as_posix()
    latest.write_text(json.dumps(cur, indent=2) + "\n")
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
