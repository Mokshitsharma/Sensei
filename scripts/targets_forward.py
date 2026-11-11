"""Forward test of the price-target models (see src/targets/forward.py).

    python scripts/ingest.py ...                      # refresh prices first
    python scripts/targets_forward.py log             # daily, after the close, before the next open
    python scripts/targets_forward.py score           # any time; scores rows whose labels resolved

Needs `targets_run.py --stage refit` outputs in SENSEI_HOME/models/targets/h<h>/.
Log: SENSEI_HOME/results/targets/forward/log.csv (append-only).
Score: SENSEI_HOME/results/targets/forward/score.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.targets_run as T  # noqa: E402
from src.targets.forward import append_log, bar_is_final, make_records, read_log, resolved  # noqa: E402
from src.targets.labels import HORIZONS, KS, add_labels  # noqa: E402
from src.targets.metrics import near_metrics, range_metrics, touch_metrics  # noqa: E402
from src.utils import paths  # noqa: E402

FWD = paths.results_dir("targets", "forward")
LOG = FWD / "log.csv"


def load_models(h: int) -> tuple[dict, dict, str] | None:
    d = paths.home() / "models" / "targets" / f"h{h}"
    if not (d / "config.json").exists():
        return None
    cfg = json.loads((d / "config.json").read_text())
    models = {f.stem: lgb.Booster(model_file=str(f)) for f in sorted(d.glob("*.txt"))}
    mid = hashlib.sha256(b"".join((d / f"{n}.txt").read_bytes() for n in sorted(models))).hexdigest()[:12]
    return models, cfg, mid


def cmd_log() -> int:
    panel = T.load_panel()
    asof = panel["date"].max()
    today = panel[(panel["date"] == asof) & (panel["vol_21"] > 0)].assign(sigma=lambda d: d["vol_21"].astype(float))
    now = pd.Timestamp.now(tz="UTC")
    if not bar_is_final(asof, now):
        print(f"latest bar {asof.date()} may be partial (NSE session not closed + 30 min); not logging")
        return 1
    for h in HORIZONS:
        m = load_models(h)
        if m is None:
            print(f"h={h}: no refit models; skipped")
            continue
        models, cfg, mid = m
        pred = T.publish(T.predict(models, today, cfg["features"]), cfg["calib"])
        added = append_log(LOG, make_records(pred, h, cfg["calib"]["conformal"], mid, now))
        print(f"h={h}: as of {asof.date()} logged {added} rows ({int(pred['pub_side'].notna().sum())} published)")
    return 0


def cmd_score() -> int:
    log = read_log(LOG)
    if log.empty:
        print("forward log is empty")
        return 0
    panel = T.load_panel()
    out = {}
    for h in sorted(log["h"].unique()):
        r = resolved(log, add_labels(panel, int(h)), int(h))
        late = int((~r["logged_before_outcome"]).sum())
        r = r[r["logged_before_outcome"]]
        res = {"resolved_rows": int(len(r)), "excluded_logged_late": late,
               "dates": [str(r["date"].min().date()), str(r["date"].max().date())] if len(r) else None}
        if len(r):
            res["A"] = touch_metrics(r, KS, int(h))
            far = (np.abs(r["q50"]) / (r["sigma"] * np.sqrt(h)) >= 0.5).to_numpy()
            res["B"] = {f"x={x}": {"all": near_metrics(r, x, int(h)),
                                   **({"headline_≥0.5σ": near_metrics(r[far], x, int(h))} if far.sum() >= 50 else {})}
                        for x in T.XS}
            res["C"] = range_metrics(r, "lo", "hi", int(h))
        out[f"h{h}"] = res
    (FWD / "score.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: {"resolved": v["resolved_rows"], "A": v.get("A")} for k, v in out.items()}, indent=1,
                     default=str))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["log", "score"])
    return {"log": cmd_log, "score": cmd_score}[ap.parse_args().cmd]()


if __name__ == "__main__":
    sys.exit(main())
