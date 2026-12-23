"""Forecast engine, product side (Phase 3). Rules: brain/PREREG/2026-11-28-forecast-engine.md and
brain/PREREG/2026-11-28-label-rule.md. Production models are trained on development rows only, so the
holdout stays sealed.

    python scripts/forecast_live.py evaluate     # label rule on CV OOF -> labels_cv.json, per-stock track record
    python scripts/forecast_live.py train        # production models for every calibrated (h, label) + h5 ranking
    python scripts/forecast_live.py precompute   # evening: today's calls for all stocks -> DuckDB + JSON
    python scripts/forecast_live.py score        # score saved calls whose horizon has ended
    python scripts/forecast_live.py monitor      # weekly live calibration / drift check

Outputs: SENSEI_HOME/models/forecast/, SENSEI_HOME/results/forecast/{labels_cv.json, track_record.parquet,
live/calls_<date>.json, live/monitor.json}, SENSEI_HOME/data/forecast_calls.duckdb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.forecast_run as R  # noqa: E402
from src.forecast import calib, calls, signals  # noqa: E402
from src.forecast import frame as F  # noqa: E402
from src.forecast.labels import KS, STOP_ATR, atr14  # noqa: E402
from src.utils import paths  # noqa: E402

RES = paths.results_dir("forecast")
LIVE = paths.results_dir("forecast", "live")
TRAIN_DIR = paths.models_dir("forecast")  # where `train` writes (local PC)
BUNDLE = ROOT / "models" / "forecast"      # committed, self-contained copy (`bundle`), used by the cloud run
MODELS = Path(os.environ["SENSEI_MODELS"]) if os.environ.get("SENSEI_MODELS") else (
    BUNDLE if (BUNDLE / "meta.json").exists() else TRAIN_DIR)
MAX_STALE_DAYS = 4
WAIT_FOR_ALL_IST = 20  # before 20:00 IST a later attempt of the same evening can still find the missing bars
DISCLAIMER = ("Educational research, not investment advice. Distributing stock recommendations in India may "
              "require SEBI Research Analyst registration.")


def model_sha(path: Path) -> str:
    """sha256 of a model text file with line endings normalised to LF, so the same model hashes the same
    on Windows (LightGBM writes CRLF) and on Linux (git checks the files out with LF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def calibrated() -> dict[int, list[str]]:
    if not (RES / "h5" / "cv.json").exists() and (MODELS / "calibrated.json").exists():
        return {int(k): v for k, v in json.loads((MODELS / "calibrated.json").read_text()).items()}
    out = {}
    for h in R.HORIZONS:
        cv = json.loads((RES / f"h{h}" / "cv.json").read_text())
        out[h] = [y for y, v in cv["labels"].items() if v["calibrated"]]
    return out


# ------------------------------------------------------------------ evaluate (CV OOF only)

def block_ci(x: np.ndarray, block: int = 20, reps: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    n = len(x)
    nb = int(np.ceil(n / block))
    m = [x[((rng.integers(0, n, nb)[:, None] + np.arange(block)) % n).ravel()[:n]].mean() for _ in range(reps)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def label_spread(d: pd.DataFrame) -> np.ndarray:
    """Daily mean excess of Strong Bullish minus Strong Bearish."""
    daily = d.groupby(["date", "label"])["ex"].mean().unstack()
    return (daily["Strong Bullish"] - daily["Strong Bearish"]).dropna().to_numpy()


def spread_by_fold(d: pd.DataFrame) -> dict:
    """The label spread in each CV test period. The covering folds train on the other two thirds of the history, so
    only the last period is tested by models that saw nothing later than it: the closest thing to live use."""
    out = []
    for i, g in d.groupby("fold"):
        s = label_spread(g)
        out.append({"fold": int(i), "from": str(g["date"].min().date()), "to": str(g["date"].max().date()),
                    "days": int(len(s)), "spread_mean": float(s.mean()), "spread_ci": block_ci(s)})
    out.sort(key=lambda r: r["from"])
    for r in out:
        r["trained_only_on_the_past"] = r is out[-1]
    return {"note": "Descriptive split of the frozen CV test (labels_cv.json) by test period; per 5 sessions, before costs. "
                    "It changes no rule and no pass bar.", "folds": out}


def cmd_evaluate(_a) -> int:
    f = F.dev_rows(F.frame(5))
    p = pd.read_parquet(RES / "h5" / "oof.parquet", columns=["rid", "fold", "p_up_1.0", "p_dn_1.0", "p_tb_1.0"])
    s = pd.read_parquet(RES / "h5" / "rank_oof.parquet", columns=["rid", "score"])
    d = f[["rid", "date", "ticker", "fwd", "ex", "up_1.0", "dn_1.0", "tbo_1.0"]].merge(p, on="rid").merge(s, on="rid")
    d = signals.apply_rule(d)
    by = []
    for lab in signals.LABELS:
        g = d[d["label"] == lab]
        by.append({"label": lab, "n": int(len(g)), "share": float(len(g) / len(d)), "mean_fwd": float(g["fwd"].mean()),
                   "mean_excess": float(g["ex"].mean()), "hit_up_1": float(g["up_1.0"].mean()),
                   "hit_dn_1": float(g["dn_1.0"].mean()), "target_first": float((g["tbo_1.0"] == 1).mean()),
                   "stop_first": float((g["tbo_1.0"] == -1).mean()), "mean_p_up": float(g["p_up_1.0"].mean())})
    ex = [b["mean_excess"] for b in by]
    monotonic = all(ex[i] < ex[i + 1] for i in range(len(ex) - 1))
    spread = label_spread(d)
    ci = block_ci(spread)
    res = {"rows": int(len(d)), "dates": int(d["date"].nunique()), "by_label": by, "monotonic_excess": monotonic,
           "spread_mean": float(spread.mean()), "spread_ci": ci, "spread_days": int(len(spread)),
           "pass": bool(monotonic and ci[0] > 0)}
    (RES / "labels_cv.json").write_text(json.dumps(res, indent=1))
    (RES / "labels_cv_by_fold.json").write_text(json.dumps(spread_by_fold(d), indent=1))
    # per-stock track record (CV): how often each label's call worked for that stock
    d["worked"] = np.where(d["label"].str.contains("Bullish"), d["up_1.0"],
                           np.where(d["label"].str.contains("Bearish"), d["dn_1.0"], np.nan))
    tr = d.groupby(["ticker", "label"]).agg(n=("ex", "size"), mean_excess=("ex", "mean"), worked=("worked", "mean"),
                                            target_first=("tbo_1.0", lambda x: (x == 1).mean())).reset_index()
    tr.to_parquet(RES / "track_record.parquet", index=False)
    for b in by:
        print(f"{b['label']:15s} n={b['n']:6d} excess={b['mean_excess']:+.4%} up1={b['hit_up_1']:.3f} dn1={b['hit_dn_1']:.3f}")
    print(f"monotonic={monotonic} spread={res['spread_mean']:+.4%} CI={ci} -> {'PASS' if res['pass'] else 'FAIL'}")
    return 0


# ------------------------------------------------------------------ train production models

def cmd_train(_a) -> int:
    import lightgbm as lgb

    import scripts.acc_run as A

    MODELS = TRAIN_DIR
    MODELS.mkdir(parents=True, exist_ok=True)
    feats = R.pool()
    meta = {"trained_at": str(pd.Timestamp.now(tz="UTC")), "models": {}}
    for h, ys in calibrated().items():
        if not ys:
            continue
        dev = F.dev_rows(F.frame(h))
        fit, cal = R.split_fit_cal(dev)
        fit = R.strided(fit, h)
        meds = dev[feats].median(numeric_only=True)
        for y in ys:
            b, sel = R.fit_one(fit, y, feats)
            c = cal.dropna(subset=[y])
            cb = calib.fit(b.predict(c[sel]), c[y].to_numpy())
            mf = MODELS / f"h{h}_{y}.txt"
            b.save_model(str(mf))
            (MODELS / f"h{h}_{y}.cal.json").write_text(json.dumps(calib.to_dict(cb)))
            meta["models"][f"h{h}|{y}"] = {"features": sel, "calibrator": cb.kind,
                                            "sha256": model_sha(mf),
                                            "train_until": str(dev["date"].max().date())}
            print(f"trained h={h} {y} ({cb.kind})", flush=True)
        if h == 5:
            meds.to_frame("median").to_parquet(MODELS / "feature_medians.parquet")
    # h5 ranking model, same recipe as acc_run.rank_cv, on all development rows
    dev = F.dev_rows(F.frame(5))
    tr = A.strided(dev, 5).dropna(subset=["ex"])
    b0 = lgb.train(A.RANK_PARAMS, lgb.Dataset(tr[feats], tr["ex"], categorical_feature=["sector"]), num_boost_round=150)
    g = pd.Series(b0.feature_importance("gain"), index=feats).sort_values(ascending=False)
    sel = list(dict.fromkeys(list(g.index[:A.N_SEL]) + ["sector"]))
    b = lgb.train(A.RANK_PARAMS, lgb.Dataset(tr[sel], tr["ex"], categorical_feature=["sector"]), num_boost_round=300)
    b.save_model(str(MODELS / "h5_rank.txt"))
    meta["models"]["h5|rank"] = {"features": sel, "sha256": model_sha(MODELS / "h5_rank.txt")}
    meta["fingerprint"] = hashlib.sha256(json.dumps({k: v["sha256"] for k, v in sorted(meta["models"].items())}).encode()).hexdigest()[:16]
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=1))
    print("fingerprint", meta["fingerprint"])
    return 0


def load_models() -> tuple[dict, dict]:
    import lightgbm as lgb

    meta = json.loads((MODELS / "meta.json").read_text())
    ms = {}
    for key, m in meta["models"].items():
        h, y = key.split("|")
        mf = MODELS / f"{h}_{y}.txt"
        if model_sha(mf) != m["sha256"]:
            raise SystemExit(f"{mf.name} does not match its recorded sha256; refusing to load")
        cal = MODELS / f"{h}_{y}.cal.json"
        ms[key] = (lgb.Booster(model_file=str(mf)), m["features"],
                   calib.from_dict(json.loads(cal.read_text())) if cal.exists() else None)
    return ms, meta


# ------------------------------------------------------------------ precompute

def wait_for_bars(tickers, asof: pd.Timestamp, now: pd.Timestamp) -> list[str]:
    """Stocks without a bar for `asof` while it is still early enough to retry the same evening. Labels compare the
    stocks of one day, and a day can be published only once, so a partial set must not win over a later full one."""
    from src.data.nifty50 import backtest_universe

    ist = pd.Timestamp(now).tz_convert("Asia/Kolkata")
    if ist.tz_localize(None).normalize() != pd.Timestamp(asof).normalize() or ist.hour >= WAIT_FOR_ALL_IST:
        return []
    return sorted(set(backtest_universe()) - set(tickers))


def cmd_precompute(a) -> int:
    from src.targets.forward import bar_is_final

    now = pd.Timestamp.now(tz="UTC")
    p = F.panel()
    asof = p["date"].max()
    if not (a.force or a.dry) and not bar_is_final(asof, now):
        print(f"latest bar {asof.date()} may be partial; not publishing")
        return 3  # 3 = nothing new to publish (not an error)
    if not a.dry and (now.tz_localize(None) - asof).days > MAX_STALE_DAYS:
        print(f"newest prices are from {asof.date()}, more than {MAX_STALE_DAYS} days old; not publishing")
        return 3
    waiting = [] if a.force or a.dry else wait_for_bars(p.loc[p["date"] == asof, "ticker"], asof, now)
    if waiting:
        print(f"{asof.date()}: no bar yet for {', '.join(waiting)}; leaving it to the next attempt this evening")
        return 3
    hist = p[p["date"] > asof - pd.Timedelta(days=40)].sort_values(["ticker", "date"])
    atr = hist.groupby("ticker", group_keys=False).apply(atr14)
    today = p[p["date"] == asof].reset_index(drop=True)
    today["atr14"] = today.set_index(["ticker"]).index.map(hist.assign(atr=atr).groupby("ticker")["atr"].last())
    ms, meta = load_models()
    for key, (b, sel, cb) in ms.items():
        raw = b.predict(today[sel])
        today[f"p|{key}"] = cb.predict(raw) if cb is not None else raw
    today["score"] = today["p|h5|rank"]
    for c in ("up_1.0", "dn_1.0", "tb_1.0"):
        today[f"p_{c}"] = today[f"p|h5|{c}"]
    lab = signals.apply_rule(today)
    b_up, sel_up, _ = ms["h5|up_1.0"]
    contrib = pd.DataFrame(b_up.predict(today[sel_up], pred_contrib=True), columns=sel_up + ["bias"])
    meds = pd.read_csv(MODELS / "feature_medians.csv", index_col=0)["median"] if (MODELS / "feature_medians.csv").exists() \
        else pd.read_parquet(MODELS / "feature_medians.parquet")["median"]
    trk = pd.read_csv(MODELS / "track_record.csv") if (MODELS / "track_record.csv").exists() \
        else pd.read_parquet(RES / "track_record.parquet")
    rows, cards = [], []
    for i, r in lab.iterrows():
        c, sig, sq5 = float(r["close"]), float(r["sigma"]), np.sqrt(5)
        stop = c - STOP_ATR * float(r["atr14"]) * sq5
        target = c * np.exp(1.0 * sig * sq5)
        down = c * np.exp(-1.0 * sig * sq5)
        ladder = []
        for h in R.HORIZONS:
            for k in KS:
                for side in ("up", "dn"):
                    key = f"h{h}|{side}_{k}"
                    px = c * np.exp((1 if side == "up" else -1) * k * sig * np.sqrt(h))
                    ladder.append({"h": h, "side": side, "k": k, "price": round(px, 2),
                                   "p": round(float(r[f"p|{key}"]), 4) if f"p|{key}" in r else None})
        tr = trk[(trk["ticker"] == r["ticker"]) & (trk["label"] == r["label"])]
        track = tr.iloc[0][["n", "mean_excess", "worked", "target_first"]].to_dict() if len(tr) else {}
        why = signals.reasons(contrib.iloc[i], r, meds)
        rr = (target - c) / (c - stop) if c > stop else None
        rows.append({"signal_date": asof.date(), "ticker": r["ticker"], "h": 5, "label": r["label"], "strength": int(r["strength"]),
                     "S": float(r["S"]), "close": c, "target": float(target), "stop": float(stop), "down_level": float(down),
                     "p_up": float(r["p_up_1.0"]), "p_dn": float(r["p_dn_1.0"]), "p_tb": float(r["p_tb_1.0"]),
                     "reward_risk": float(rr) if rr else None, "ladder": calls.to_json(ladder),
                     "reasons": calls.to_json(why), "track": calls.to_json(track), "model_id": meta["fingerprint"],
                     "logged_at": now.tz_localize(None)})
        cards.append({**{k: v for k, v in rows[-1].items() if k not in ("ladder", "reasons", "track")},
                      "label_note": signals.label_note(r["label"]), "rr_note": signals.rr_note(rows[-1]["reward_risk"]),
                      "ladder": ladder, "reasons": why, "track_record_cv": track})
    df = pd.DataFrame(rows)
    if a.dry:  # code check: nothing saved to the live DB or the live JSON
        print(f"dry: {len(df)} calls for {asof.date()}; labels {df['label'].value_counts().to_dict()}")
        top = max(cards, key=lambda c: c["S"])
        print(json.dumps({**top, "ladder": [x for x in top["ladder"] if x["h"] == 5]}, indent=1, default=str))
        return 0
    con = calls.connect()
    n = calls.save_calls(con, df)
    con.close()
    if n == 0:
        return 3  # this session was already published
    out = {"asof": str(asof.date()), "model_id": meta["fingerprint"], "disclaimer": DISCLAIMER,
           "note": "P values come from calibrated models only; ladder rows with p = null are research only.",
           "labels_legend": signals.LEGEND,
           "stocks": cards}
    (LIVE / f"calls_{asof.date()}.json").write_text(json.dumps(out, indent=1, default=str))
    (LIVE / "calls_latest.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"{asof.date()}: {n} calls saved, model {meta['fingerprint']}")
    return 0


def cmd_bundle(_a) -> int:
    """Copy the trained models into models/forecast/ (committed) with everything a fresh machine needs:
    JSON calibrators (no pickle), meta with sha256, calibrated list, track record, medians, CV reference
    probabilities for the drift monitor. No price data and no holdout rows are included."""
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True)
    meta = json.loads((TRAIN_DIR / "meta.json").read_text())
    for key in meta["models"]:
        h, y = key.split("|")
        shutil.copy2(TRAIN_DIR / f"{h}_{y}.txt", BUNDLE / f"{h}_{y}.txt")
        pk, js = TRAIN_DIR / f"{h}_{y}.cal.pkl", TRAIN_DIR / f"{h}_{y}.cal.json"
        if js.exists():
            shutil.copy2(js, BUNDLE / js.name)
        elif pk.exists():  # models trained before the JSON format: convert (own file, written by `train`)
            (BUNDLE / js.name).write_text(json.dumps(calib.to_dict(pickle.loads(pk.read_bytes()))))  # nosec B301  # noqa: S301
    for key in meta["models"]:  # hashes in the line-ending-independent form (the fingerprint is unchanged)
        h, y = key.split("|")
        meta["models"][key]["sha256"] = model_sha(BUNDLE / f"{h}_{y}.txt")
    meta["sha256_rule"] = "sha256 of the model text with CRLF normalised to LF"
    (BUNDLE / "meta.json").write_text(json.dumps(meta, indent=1))
    (BUNDLE / "calibrated.json").write_text(json.dumps({str(h): v for h, v in calibrated().items()}, indent=1))
    pd.read_parquet(RES / "track_record.parquet").to_csv(BUNDLE / "track_record.csv", index=False)
    pd.read_parquet(TRAIN_DIR / "feature_medians.parquet").to_csv(BUNDLE / "feature_medians.csv")
    ref = pd.read_parquet(RES / "h5" / "oof.parquet", columns=["p_up_1.0", "p_dn_1.0", "p_tb_1.0"])
    ref.sample(min(20000, len(ref)), random_state=0).round(5).to_csv(BUNDLE / "cv_reference_probs.csv", index=False)
    size = sum(f.stat().st_size for f in BUNDLE.iterdir()) / 1e6
    print(f"bundle: {len(meta['models'])} models, fingerprint {meta['fingerprint']}, {size:.1f} MB in {BUNDLE}")
    return 0


def cmd_score(_a) -> int:
    from src.etl.store import read_prices_parquet

    bars = read_prices_parquet(paths.prices_parquet(), columns=["ticker", "date", "open", "high", "low", "close"])
    con = calls.connect()
    n = calls.score_matured(con, bars)
    con.close()
    print(f"scored {n} calls")
    return 0


def cmd_monitor(_a) -> int:
    f = RES / "h5" / "oof.parquet"
    oof = pd.read_parquet(f, columns=["p_up_1.0", "p_dn_1.0", "p_tb_1.0"]) if f.exists() \
        else pd.read_csv(MODELS / "cv_reference_probs.csv")
    ref = {"p_up": oof["p_up_1.0"].to_numpy(), "p_dn": oof["p_dn_1.0"].to_numpy(), "p_tb": oof["p_tb_1.0"].to_numpy()}
    con = calls.connect()
    res = calls.monitor(con, ref)
    con.close()
    res["at"] = str(pd.Timestamp.now(tz="UTC"))
    (LIVE / "monitor.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 2 if res["drift"] else 0


def main() -> int:
    paths.setup_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "train", "precompute", "score", "monitor", "bundle"])
    ap.add_argument("--force", action="store_true", help="precompute even if the bar may be partial (testing only)")
    ap.add_argument("--dry", action="store_true", help="precompute without saving (ignores staleness; testing only)")
    a = ap.parse_args()
    return {"evaluate": cmd_evaluate, "train": cmd_train, "precompute": cmd_precompute, "score": cmd_score,
            "monitor": cmd_monitor, "bundle": cmd_bundle}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
