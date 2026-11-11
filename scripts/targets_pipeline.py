"""Run the pre-test stages of scripts/targets_run.py for one or more horizons
until each is done: select -> tune (--max-trials unique trials) -> oof (all
15 CPCV splits) -> calibrate. Stops before `test` on purpose: CV results are
reviewed and frozen first.

    python scripts/targets_pipeline.py --h 1 5 --n-jobs 8

Resumable: every stage skips work whose output already exists, so a killed
run continues where it stopped. Horizons run one after the other; start two
processes with half the threads each to run horizons in parallel.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402


def _json(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def done(h: int, stage: str, max_trials: int) -> bool:
    d = paths.results_dir("targets", f"h{h}")
    if stage == "select":
        return (d / "features.json").exists()
    if stage == "tune":
        p = _json(d / "params.json")
        return bool(p) and "n_trials_total" in p and p["n_trials"] >= max_trials
    if stage == "oof":
        return (d / "oof.parquet").exists()
    return (d / "calib.json").exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, nargs="+", required=True)
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--max-trials", type=int, default=25)
    args = ap.parse_args()
    for h in args.h:
        for stage in ("select", "tune", "oof", "calibrate"):
            last = None
            while not done(h, stage, args.max_trials):
                cmd = [sys.executable, str(ROOT / "scripts" / "targets_run.py"), "--h", str(h), "--stage", stage,
                       "--max-trials", str(args.max_trials), "--max-seconds", "1800"]
                if args.n_jobs:
                    cmd += ["--n-jobs", str(args.n_jobs)]
                print(f"[h={h}] {stage}", flush=True)
                subprocess.run(cmd, check=True)
                state = _json(paths.results_dir("targets", f"h{h}") / "params.json") if stage == "tune" else None
                if stage == "tune" and state == last:
                    print(f"[h={h}] tune made no progress (50-trial hard cap reached?); stopping")
                    return 1
                last = state
    return 0


if __name__ == "__main__":
    sys.exit(main())
