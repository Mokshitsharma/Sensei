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
from src.targets.forward import append_log, arm_rows, bar_is_final, make_records, read_log, resolved  # noqa: E402
from src.targets.labels import HORIZONS, KS, add_labels  # noqa: E402
from src.targets.metrics import near_metrics, range_metrics, touch_metrics  # noqa: E402
from src.utils import paths  # noqa: E402

FWD = paths.results_dir("targets", "forward")
LOG = FWD / "log.csv"
ARMS = json.loads((ROOT / "config" / "forward_arms.json").read_text())  # pre-registered 2026-11-11


def arm_log(name: str) -> Path:
    return FWD / f"arm_{name}_h{ARMS['horizon']}.csv"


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
        rec = make_records(pred, h, cfg["calib"]["conformal"], mid, now)
        added = append_log(LOG, rec)
        print(f"h={h}: as of {asof.date()} logged {added} rows ({int(pred['pub_side'].notna().sum())} published)")
        if h == ARMS["horizon"]:
            for name, arm in ARMS["arms"].items():
                n = append_log(arm_log(name), arm_rows(rec, h, arm["vix_min"]))
                print(f"  arm {name}: logged {n} trades")
    return 0


def score_arms(panel: pd.DataFrame) -> dict:
    """Per arm: resolved trades logged before the outcome, touch hit rate and
    trade P&L after costs (entry at the signal close and at the next open)."""
    from scripts.targets_validate import simulate, trade_stats

    h, cost = int(ARMS["horizon"]), float(ARMS["trade"]["cost_per_side"])
    bars = panel[["ticker", "date", "open", "high", "low", "close"]].sort_values(["ticker", "date"])
    bars = bars.reset_index(drop=True).assign(bi=lambda d: np.arange(len(d)))
    labels = add_labels(panel, h)
    out = {"registered": ARMS["registered"], "cost_per_side": cost, "primary_entry": ARMS["trade"]["primary_entry"]}
    for name, arm in ARMS["arms"].items():
        r = resolved(read_log(arm_log(name)), labels, h)
        late = int((~r["logged_before_outcome"]).sum()) if len(r) else 0
        r = r[r["logged_before_outcome"]] if len(r) else r
        res = {"rule": arm["description"], "resolved_trades": int(len(r)), "excluded_logged_late": late}
        if len(r):
            r = r.merge(bars[["ticker", "date", "bi"]], on=["ticker", "date"], how="inner")
            hit = [r.at[i, f"{s}_{float(k)}"] for i, (s, k) in enumerate(zip(r["pub_side"], r["pub_k"]))]
            res["touch_hit_rate"] = float(np.nanmean(np.asarray(hit, float)))
            res["dates"] = [str(r["date"].min().date()), str(r["date"].max().date())]
            for entry in ARMS["trade"]["entry"]:
                t = simulate(r, bars, h, r["pub_k"].to_numpy(float), cost, ARMS["trade"]["stop"], entry)
                res[f"entry_{entry}"] = {**trade_stats(t), "sum_net": float(t["net"].sum()) if len(t) else 0.0,
                                         "skipped_open_beyond_target": int(len(r) - len(t))}
        out[f"arm_{name}"] = res
    (FWD / "arms_score.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def cmd_score() -> int:
    log = read_log(LOG)
    if log.empty:
        print("forward log is empty")
        return 0
    panel = T.load_panel()
    arms = score_arms(panel)
    for name in ARMS["arms"]:
        a = arms[f"arm_{name}"]
        pe = a.get(f"entry_{ARMS['trade']['primary_entry']}", {})
        print(f"arm {name}: {a['resolved_trades']} resolved, hit {a.get('touch_hit_rate')}, "
              f"expectancy/trade {pe.get('expectancy')} (entry {ARMS['trade']['primary_entry']}, after costs)")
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
