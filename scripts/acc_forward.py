"""Forward test of the accuracy-v2 models (scripts/acc_run.py refit).

    python scripts/acc_forward.py log     # daily, after the close (bar final), before the next open
    python scripts/acc_forward.py score   # any time; scores rows whose outcome resolved

Log: SENSEI_HOME/results/acc/forward/log_h<h>.csv, append-only, one row per
(ticker, date) with the primary signal (side, k, calibrated P, target price)
and the meta decision (P, kept). A row only counts in the score if it was
logged before the next session opened.
Score: the same touch metrics and next-open trade expectancy after costs as
CV and the holdout -> SENSEI_HOME/results/acc/forward/score_h<h>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.acc_run as A  # noqa: E402
from src.targets.forward import NSE_OPEN_UTC, bar_is_final  # noqa: E402
from src.utils import paths  # noqa: E402

FWD = paths.results_dir("acc", "forward")
HS = (1, 5, 10, 21)
COLS = ["h", "ticker", "date", "logged_at", "model_id", "close", "sigma", "pub_side", "pub_k", "pub_p",
        "target_price", "meta_p", "kept"]


def load(h: int):
    d = A.models_dir(h)
    cfg_p, blob_p = d / "config.json", d / "models.pkl"
    if not (cfg_p.exists() and blob_p.exists()):
        return None
    cfg = json.loads(cfg_p.read_text())
    blob = blob_p.read_bytes()
    if hashlib.sha256(blob).hexdigest() != cfg["models_sha256"]:  # never unpickle a file that changed
        raise SystemExit(f"h={h}: models.pkl does not match the recorded sha256; refusing to load")
    return cfg, pickle.loads(blob)  # nosec B301  # noqa: S301 - integrity checked above


def cmd_log() -> int:
    now = pd.Timestamp.now(tz="UTC")
    for h in HS:
        m = load(h)
        if m is None:
            print(f"h={h}: no production models; skipped")
            continue
        cfg, models = m
        df = A.load(h)
        asof = df["date"].max()
        if not bar_is_final(asof, now):
            print(f"latest bar {asof.date()} may be partial; not logging")
            return 1
        today = df[df["date"] == asof].reset_index(drop=True)
        pred = pd.DataFrame({"rid": today["rid"]})
        for key, mod in models["primary"].items():
            pred[f"p_{key}"] = mod.predict(today)
        if "ev_maps" in cfg:  # profit-first rule (acc_run.py refit_ev): pub_p = expected net return
            pub = A.publish_ev(pred, cfg["ev_maps"], cfg["ev_margin"])
            d = today.merge(pub, on="rid")
            d["meta_p"] = np.nan
            d["kept"] = d["pub_side"].notna() & bool(cfg.get("goes_live"))
        else:
            pub = A.publish(pred, cfg["calib"], cfg["config"]["ks"])
            d = today.merge(pub, on="rid")
            d["is_up"] = (d["pub_side"] == "up").astype(float)
            d["meta_p"] = np.where(d["pub_side"].notna(), models["meta"].predict(d), np.nan)
            t = cfg["meta_threshold"]
            d["kept"] = d["pub_side"].notna() & (d["meta_p"] >= t if t is not None else False)
        sg = np.where(d["pub_side"] == "up", 1.0, -1.0)
        d["target_price"] = np.where(d["pub_side"].notna(),
                                     d["close"] * np.exp(sg * d["pub_k"] * d["sigma"] * np.sqrt(h)), np.nan)
        d["h"], d["logged_at"], d["model_id"] = h, now, cfg["models_sha256"][:12]
        log = FWD / f"log_h{h}.csv"
        old = pd.read_csv(log, parse_dates=["date"]) if log.exists() else pd.DataFrame(columns=COLS)
        new = d[COLS][~d["ticker"].isin(old.loc[old["date"] == asof, "ticker"])]
        new.to_csv(log, mode="a", header=not log.exists(), index=False)
        print(f"h={h}: as of {asof.date()} logged {len(new)} rows, {int(d['pub_side'].notna().sum())} published, "
              f"{int(d['kept'].sum())} kept by meta")
    return 0


def cmd_score() -> int:
    for h in HS:
        log = FWD / f"log_h{h}.csv"
        if not log.exists():
            continue
        lg = pd.read_csv(log, parse_dates=["date", "logged_at"])
        open_next = lg["date"] + pd.Timedelta(days=1) + NSE_OPEN_UTC  # conservative: next calendar day's open
        lg["on_time"] = lg["logged_at"].dt.tz_convert("UTC").dt.tz_localize(None) < open_next
        df = A.load(h)
        rows = df[df["fwd"].notna() & df["date"].isin(lg["date"])].reset_index(drop=True)
        if rows.empty:
            print(f"h={h}: nothing resolved yet ({len(lg)} rows logged)")
            continue
        ok = lg[lg["on_time"]]
        res = {"logged": int(len(lg)), "late": int((~lg["on_time"]).sum()),
               "dates": [str(rows["date"].min().date()), str(rows["date"].max().date())]}
        for name, sel in (("primary", ok["pub_side"].notna()), ("meta", ok["kept"].astype(bool))):
            p = ok[sel][["ticker", "date", "pub_side", "pub_k"]]
            pub = rows[["rid", "ticker", "date"]].merge(p, on=["ticker", "date"], how="left")[["rid", "pub_side", "pub_k"]]
            pub["pub_p"] = np.nan
            res[name] = A.evaluate(rows, pub, h, tuple(sorted(set(pub["pub_k"].dropna()))) or (0.5,))
        A.write_json(FWD / f"score_h{h}.json", res)
        for name in ("primary", "meta"):
            a, t = res[name]["A"], res[name]["trades"]["next_open|nostop|long"]
            print(f"h={h} {name}: n={a.get('n')} win={a.get('win_rate')} edge={a.get('edge')} "
                  f"next-open long expectancy={t.get('expectancy')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["log", "score"])
    return {"log": cmd_log, "score": cmd_score}[ap.parse_args().cmd]()


if __name__ == "__main__":
    sys.exit(main())
