"""Accuracy v2 experiments for price targets (brain/ACCURACY-PLAN.md).

    python scripts/acc_run.py --h 1 frame            # build + cache the dataset
    python scripts/acc_run.py --h 1 cv --exp v1      # one experiment on CV
    python scripts/acc_run.py --h 1 holdout --exp X  # ONCE per horizon; refuses to rerun
    python scripts/acc_run.py --h 1 report           # markdown table of every experiment

Rules
- The 2024-09-25 test is spent. Development data = rows whose label resolves
  before HOLD_START (2026-05-11). Rows from HOLD_START on are the new
  holdout: untouched until one final config is chosen on CV.
- CV: 3 purged, embargoed time folds (src/targets/cv covering splits). The
  calibrator and threshold applied to a fold are fitted only on the other
  folds' out-of-fold predictions (nested), so the CV numbers are not
  tuned on the rows they score.
- Accuracy is measured the old way (src/targets/metrics.touch_metrics): a
  published target counts as a win if price touches it within h days; edge
  = win rate minus the best same-distance baseline, 95% CI by stationary
  bootstrap. Next to it: trade expectancy after costs (src/acc/costs) for
  entry at the close and at the next open, without a stop and with a 1σ
  stop, long and short and long-only.
- Every experiment run is appended to SENSEI_HOME/results/acc/experiments.csv
  (the trial count matters for how much the best CV number can be trusted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

paths.setup_env()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.acc import holdout_guard, mlog  # noqa: E402
from src.acc import trades as TR  # noqa: E402
from src.acc.alpha import ALPHA, alpha_features  # noqa: E402
from src.acc.costs import COST_PER_SIDE, STRESS_COST_PER_SIDE  # noqa: E402
from src.acc.models import make  # noqa: E402
from src.data.clean import clean_prices  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, TICKER_SECTOR, backtest_universe  # noqa: E402
from src.etl.store import read_prices_parquet  # noqa: E402
from src.horizon.signal import Calibrator  # noqa: E402
from src.targets.cv import covering_splits, cpcv_splits  # noqa: E402
from src.targets.features import CANDIDATES  # noqa: E402
from src.targets.metrics import touch_metrics  # noqa: E402

HOLD_START = pd.Timestamp("2026-05-11")
SIDES = ("up", "dn")
ALL_KS = (0.5, 0.75, 1.0, 1.5, 2.0)
STRIDE = {1: 1, 5: 2, 10: 3, 21: 5, 63: 10, 126: 20, 252: 20}
OUT = paths.results_dir("acc")
EXP_LOG = OUT / "experiments.csv"
V1_DIR = paths.results_dir("targets")

# Every experiment, fixed in code so a run is reproducible from its name.
EXPS: dict[str, dict] = {
    "v1": dict(model="lgbm", feats="v1", ks=(0.5, 1.0, 1.5, 2.0), target=0.80, label="touch", params="v1",
               note="frozen v1 config (features, params, 80% CV threshold)"),
    "t82": dict(model="lgbm", feats="v1", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1",
                note="v1 + 82% CV threshold + k=0.75"),
    "alpha": dict(model="lgbm", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1",
                  note="+ Alpha158-style features, top 40 per fold"),
    "xgb": dict(model="xgb", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1"),
    "cat": dict(model="cat", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1"),
    "ens": dict(model="ens", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1",
                note="mean of LightGBM, XGBoost, CatBoost"),
    "de": dict(model="de", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1",
               note="DoubleEnsemble-lite"),
    "ext": dict(model="lgbm", feats="ext", ks=(0.5, 0.75, 1.0), target=0.82, label="touch", params="v1",
                note="+ NSE delivery/OI/PCR, FII positioning, earnings, GDELT news"),
    "tb": dict(model="lgbm", feats="alpha", ks=(0.5, 0.75, 1.0), target=0.82, label="tb", params="v1",
               note="triple-barrier label (target before a 1 sigma stop)"),
}
N_SEL = 40


# ------------------------------------------------------------------ io

def hdir(h: int, *sub: str) -> Path:
    d = OUT.joinpath(f"h{h}", *sub)
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def read_json(p: Path, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def log_exp(h: int, stage: str, name: str, cfg: dict, res: dict) -> None:
    a = res.get("A", {})
    t = res.get("trades", {})
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "h": h, "stage": stage, "exp": name,
           "config": json.dumps(cfg, sort_keys=True, default=str), "n": a.get("n"), "coverage": a.get("coverage"),
           "win_rate": a.get("win_rate"), "edge": a.get("edge"), "edge_lo": a.get("edge_lo"),
           "exp_next_open_long": (t.get("next_open|nostop|long") or {}).get("expectancy")}
    pd.DataFrame([row]).to_csv(EXP_LOG, mode="a", header=not EXP_LOG.exists(), index=False)
    q = question(h, stage)
    mlog.log_run(q, f"h{h}|{stage}|{name}", {"h": h, "stage": stage, "exp": name, "config": cfg},
                 {"A": a, "trades": t, **{k: v for k, v in res.items() if isinstance(v, (int, float))}},
                 data=[paths.prices_parquet()], source="acc_run.py", is_trial=stage not in ("holdout", "final", "final_ev"))


def question(h: int, stage: str) -> str:
    """Research question a run belongs to (trial counter for the deflated Sharpe)."""
    if stage in ("rank", "rank_sim"):
        return "swing_rank" if h <= 21 else "long_rank"
    return f"touch_h{h}"


# ------------------------------------------------------------------ data

def frame(h: int, columns: list[str] | None = None) -> pd.DataFrame:
    """Target panel + alpha features + touch labels and raw trade returns
    (cost 0) for every side, k in ALL_KS, entry mode and stop."""
    pq = paths.prices_parquet()
    key = hashlib.sha256(f"{pq.stat().st_size}-{pq.stat().st_mtime}-acc1-{h}".encode()).hexdigest()[:12]
    cache = paths.home() / "cache" / f"acc_h{h}_{key}.parquet"
    if cache.exists():
        if columns is None:
            return pd.read_parquet(cache)
        import pyarrow.parquet as pq_
        have = set(pq_.read_schema(cache).names)
        return pd.read_parquet(cache, columns=[c for c in columns if c in have])
    import scripts.targets_run as T  # v1 panel (cached by the same parquet key)

    panel = T.load_panel()
    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    bars, _ = clean_prices(read_prices_parquet(pq, tickers=backtest_universe() + [INDEX_TICKER], columns=cols))
    bars = bars[bars["ticker"] != INDEX_TICKER]
    sec_codes = {t: i for i, t in enumerate(sorted(set(TICKER_SECTOR.values())))}
    al = alpha_features(bars, pd.Series({t: sec_codes[s] for t, s in TICKER_SECTOR.items()}))
    panel = panel.merge(al, on=["ticker", "date"], how="left").sort_values(["ticker", "date"]).reset_index(drop=True)
    panel = panel[panel["vol_21"] > 0].reset_index(drop=True)
    panel["sigma"] = panel["vol_21"].astype(float)
    panel["end"] = panel.groupby("ticker")["date"].shift(-h)
    if h > 21:
        _long_labels(panel, h)
        panel["rid"] = np.arange(len(panel))
        cache.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(cache, index=False)
        return panel
    fb = TR.forward_bars(panel, h)
    lc_end = fb["close"][:, -1]
    panel["fwd"] = lc_end
    ok = np.isfinite(fb["high"]).all(axis=1) & np.isfinite(fb["low"]).all(axis=1)
    panel["touch0"] = np.where(ok, ((fb["low"].min(axis=1) <= 0) & (fb["high"].max(axis=1) >= 0)).astype(float), np.nan)
    sq = np.sqrt(h)
    stop = 1.0 * panel["sigma"].to_numpy() * sq
    for k in ALL_KS:
        d = k * panel["sigma"].to_numpy() * sq
        for side in SIDES:
            panel[f"{side}_{k}"] = TR.touch(fb, side, d).astype("float32")
            for entry in ("close", "next_open"):
                for sname, s in (("nostop", None), ("stop1", stop)):
                    sim = TR.simulate(fb, side, d, entry=entry, stop=s, cost=0.0)
                    panel[f"r_{side}_{k}_{entry}_{sname}"] = sim["ret"].astype("float32").to_numpy()
            # path label: target before a 1σ stop, entry at the close
            sim = TR.simulate(fb, side, d, entry="close", stop=stop, cost=0.0)
            panel[f"tb_{side}_{k}"] = np.where(ok, sim["hit"].astype(float), np.nan).astype("float32")
    panel["rid"] = np.arange(len(panel))
    cache.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache, index=False)
    return panel


def _long_labels(panel: pd.DataFrame, h: int) -> None:
    """Memory-light labels for long horizons (h > 21): forward max(high) / min(low)
    over t+1..t+h by reversed rolling windows, no (rows x h) path arrays.
    Trades have no stop (a 1-sigma stop over months is meaningless), so the
    stop1 columns equal nostop. Entry at the next open skips a trade whose
    open is already past the target; a touch counts at the target price."""
    g = panel.groupby("ticker", sort=False)
    lc = np.log(panel["close"].astype(float))

    def fwd_ext(col, fn):
        x = np.log(panel[col].astype(float))
        rev = x.groupby(panel["ticker"]).transform(lambda s: getattr(s[::-1].rolling(h, min_periods=h), fn)()[::-1])
        return rev.groupby(panel["ticker"]).shift(-1) - lc  # window t+1 .. t+h

    hi, lo = fwd_ext("high", "max"), fwd_ext("low", "min")
    fwd = lc.groupby(panel["ticker"]).shift(-h) - lc
    o1 = np.log(panel["open"].astype(float)).groupby(panel["ticker"]).shift(-1) - lc
    ok = hi.notna() & lo.notna() & fwd.notna()
    panel["fwd"] = fwd.where(ok)
    panel["touch0"] = np.where(ok, ((lo <= 0) & (hi >= 0)).astype(float), np.nan)
    sq = np.sqrt(h)
    for k in ALL_KS:
        d = k * panel["sigma"].to_numpy() * sq
        for side, sg in (("up", 1.0), ("dn", -1.0)):
            hit = (hi >= d) if side == "up" else (lo <= -d)
            panel[f"{side}_{k}"] = np.where(ok, hit.astype(float), np.nan).astype("float32")
            panel[f"tb_{side}_{k}"] = panel[f"{side}_{k}"]
            base = np.where(hit, d, sg * fwd)  # exit at target if touched, else at the close of day h
            e = sg * o1
            for entry in ("close", "next_open"):
                if entry == "close":
                    r = np.where(sg * o1 >= d, sg * o1, base)  # gap through the target at the first open
                else:
                    r = np.where(e >= d, np.nan, base - e)
                r = np.where(ok, r, np.nan).astype("float32")
                panel[f"r_{side}_{k}_{entry}_nostop"] = r
                panel[f"r_{side}_{k}_{entry}_stop1"] = r
    del g


EXT = ["deliv_pct", "deliv_z", "fut_oi_chg_pct", "fut_oi_z", "pcr", "pcr_chg5", "fii_long_share",
       "fii_long_chg5", "client_long_share", "earn_in_2", "days_since_earn", "news_tone_1", "news_tone_5",
       "news_vol_z", "news_tone_chg"]


def with_ext(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 3 features (NaN where a source is missing or before it starts).
    NSE files for date t are published after t's close; news lags one day."""
    d = paths.data_dir()
    df = df.copy()
    g = lambda s: s.groupby(df["ticker"])  # noqa: E731
    f = d / "nse_features.parquet"
    if f.exists():
        nse = pd.read_parquet(f)
        nse["date"] = pd.to_datetime(nse["date"]).astype("datetime64[ns]")
        df = df.merge(nse, on=["ticker", "date"], how="left")
        if "deliv_pct" in df:
            df["deliv_z"] = df["deliv_pct"] - g(df["deliv_pct"]).transform(lambda s: s.rolling(20, min_periods=10).mean())
        if "fut_oi" in df:
            df["fut_oi_chg_pct"] = df["fut_oi_chg"] / df["fut_oi"].replace(0, np.nan)
            m = g(df["fut_oi"]).transform(lambda s: s.rolling(20, min_periods=10).mean())
            sd = g(df["fut_oi"]).transform(lambda s: s.rolling(20, min_periods=10).std())
            df["fut_oi_z"] = (df["fut_oi"] - m) / sd.replace(0, np.nan)
            df["pcr"] = df["put_oi"] / df["call_oi"].replace(0, np.nan)
            df["pcr_chg5"] = df["pcr"] - g(df["pcr"]).shift(5)
    f = d / "nse_participants.parquet"
    if f.exists():
        p = pd.read_parquet(f).sort_values("date")
        p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
        p["fii_long_share"] = p.get("fii_idxfut_long_share")
        p["fii_long_chg5"] = p["fii_long_share"] - p["fii_long_share"].shift(5)
        p["client_long_share"] = p.get("client_idxfut_long_share")
        df = df.merge(p[["date", "fii_long_share", "fii_long_chg5", "client_long_share"]], on="date", how="left")
    f = d / "earnings.parquet"
    if f.exists():
        e = pd.read_parquet(f)
        e["date"] = pd.to_datetime(e["date"]).astype("datetime64[ns]")
        cal = pd.DatetimeIndex(sorted(df["date"].unique()))
        e["pos"] = cal.searchsorted(e["date"])  # trading-day index of the results date (or the next session)
        pos = pd.Series(cal.searchsorted(df["date"]), index=df.index)
        nxt = np.full(len(df), np.nan)
        last = np.full(len(df), np.nan)
        for t, grp in e.groupby("ticker"):
            m = (df["ticker"] == t).to_numpy()
            ep = np.sort(grp["pos"].to_numpy())
            pp = pos[m].to_numpy()
            i = np.searchsorted(ep, pp, side="right")  # results strictly after today
            nxt[m] = np.where(i < len(ep), ep[np.minimum(i, len(ep) - 1)] - pp, np.nan)
            j = np.searchsorted(ep, pp, side="right") - 1  # results today or before
            last[m] = np.where(j >= 0, pp - ep[np.maximum(j, 0)], np.nan)
        df["earn_in_2"] = np.where(np.isfinite(nxt), (nxt <= 2).astype(float), np.nan)
        df["days_since_earn"] = np.minimum(last, 20)
    f = d / "news.parquet"  # Google News RSS + FinBERT (scripts/news_rss.py); GDELT as fallback
    if not f.exists():
        f = d / "news_gdelt.parquet"
    if f.exists():
        n = pd.read_parquet(f).sort_values(["ticker", "date"])
        n["date"] = pd.to_datetime(n["date"]).astype("datetime64[ns]")
        n["news_tone_5"] = n.groupby("ticker")["tone"].transform(lambda s: s.rolling(5, min_periods=1).mean())
        la = np.log1p(n["articles"])
        n["news_vol_z"] = la - la.groupby(n["ticker"]).transform(lambda s: s.rolling(60, min_periods=20).mean())
        n["news_tone_chg"] = n["tone"] - n.groupby("ticker")["tone"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        n = n.rename(columns={"tone": "news_tone_1"})
        cols = ["news_tone_1", "news_tone_5", "news_vol_z", "news_tone_chg"]
        out = []
        for t, grp in df.groupby("ticker", sort=False):  # as of the day before (strict)
            nn = n[n["ticker"] == t]
            left = grp[["date"]].reset_index()
            if nn.empty:
                m = left.assign(**{c: np.nan for c in cols})
            else:
                m = pd.merge_asof(left.sort_values("date"), nn[["date"] + cols].sort_values("date"), on="date",
                                  allow_exact_matches=False)
            out.append(m.set_index("index")[cols])
        df[cols] = pd.concat(out).reindex(df.index)
    for c in EXT:
        if c not in df:
            df[c] = np.nan
    df[EXT] = df[EXT].replace([np.inf, -np.inf], np.nan).astype("float32")
    return df


def load(h: int) -> pd.DataFrame:
    return with_ext(frame(h))


def dev_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["date"] < HOLD_START) & (df["end"] < HOLD_START) & df["fwd"].notna()].reset_index(drop=True)


def holdout_rows(df: pd.DataFrame) -> pd.DataFrame:
    holdout_guard.check(f"holdout rows ({len(df)} frame rows)")
    return df[(df["date"] >= HOLD_START) & df["fwd"].notna()].reset_index(drop=True)


def strided(df: pd.DataFrame, h: int) -> pd.DataFrame:
    s = STRIDE[h]
    if s == 1:
        return df
    day = pd.factorize(df["date"], sort=True)[0]
    return df[day % s == 0]


# ------------------------------------------------------------------ config

def v1_feats(h: int) -> list[str]:
    f = read_json(V1_DIR / f"h{h}" / "features.json")
    return f["features"] if f else CANDIDATES


def v1_params(h: int) -> dict:
    p = read_json(V1_DIR / f"h{h}" / "params.json", {}) or {}
    return p.get("params", {})


def select_feats(train: pd.DataFrame, pool: list[str], ks, label: str) -> list[str]:
    """Top N_SEL by mean LightGBM gain, fitted on the training fold only."""
    k = ks[len(ks) // 2]
    imp = []
    for side in SIDES:
        col = f"{label}_{side}_{k}" if label == "tb" else f"{side}_{k}"
        t = train.dropna(subset=[col])
        m = make("lgbm", pool).fit(t, t[col].astype(int).to_numpy())
        g = pd.Series(m.b.feature_importance("gain"), index=pool)
        imp.append(g / g.sum())
    rank = pd.concat(imp, axis=1).mean(axis=1).sort_values(ascending=False)
    keep = list(rank.index[:N_SEL])
    if "sector" in pool and "sector" not in keep:
        keep = keep[:-1] + ["sector"]
    return keep


def feats_for(cfg: dict, h: int, train: pd.DataFrame) -> list[str]:
    if cfg["feats"] == "v1":
        return v1_feats(h)
    if cfg["feats"] == "alpha":
        return select_feats(train, CANDIDATES + ALPHA, cfg["ks"], cfg["label"])
    if cfg["feats"] == "ext":
        return select_feats(train, CANDIDATES + ALPHA + EXT, cfg["ks"], cfg["label"])
    raise ValueError(cfg["feats"])


def ycol(cfg: dict, side: str, k: float) -> str:
    return f"tb_{side}_{k}" if cfg["label"] == "tb" else f"{side}_{k}"


def fit_predict(cfg: dict, h: int, train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    tr = strided(train, h)
    feats = feats_for(cfg, h, tr)
    params = v1_params(h) if cfg.get("params") == "v1" else {}
    out = pd.DataFrame({"rid": test["rid"].to_numpy()})
    for side in SIDES:
        for k in cfg["ks"]:
            col = ycol(cfg, side, k)
            t = tr.dropna(subset=[col])
            m = make(cfg["model"], feats, params).fit(t, t[col].astype(int).to_numpy())
            out[f"p_{side}_{k}"] = m.predict(test)
    return out, feats


# ------------------------------------------------------------------ publish + evaluate

def fit_calib(rows: pd.DataFrame, pred: pd.DataFrame, cfg: dict) -> dict:
    """Isotonic calibrator + smallest threshold whose calibrated win rate on
    these rows reaches cfg['target'] (n >= max(200, 0.1%)); win = touch."""
    d = rows[["rid"] + [f"{s}_{k}" for s in SIDES for k in cfg["ks"]]].merge(pred, on="rid")
    cal = {"iso": {}, "thr": {}}
    for side in SIDES:
        for k in cfg["ks"]:
            key = f"{side}_{k}"
            m = d[key].notna()
            y, p = d.loc[m, key].to_numpy(), d.loc[m, f"p_{key}"].to_numpy()
            iso = Calibrator.fit(p, y)
            cal["iso"][key] = {"x": iso.x, "y": iso.y}
            pc = iso(p)
            cal["thr"][key] = None
            for t in np.round(np.arange(0.5, 0.991, 0.01), 2):
                sel = pc >= t
                if sel.sum() >= max(200, int(0.001 * len(pc))) and y[sel].mean() >= cfg["target"]:
                    cal["thr"][key] = float(t)
                    break
    return cal


def publish(pred: pd.DataFrame, cal: dict, ks) -> pd.DataFrame:
    best_k = np.full(len(pred), np.nan)
    best_p = np.full(len(pred), -1.0)
    best_s = np.full(len(pred), None, dtype=object)
    for side in SIDES:
        for k in ks:
            key = f"{side}_{k}"
            thr = cal["thr"].get(key)
            if thr is None:
                continue
            p = Calibrator(**cal["iso"][key])(pred[f"p_{key}"].to_numpy())
            ok = p >= thr
            better = ok & ((np.nan_to_num(best_k, nan=-1) < k) | ((best_k == k) & (p > best_p)))
            best_k[better], best_p[better], best_s[better] = k, p[better], side
    out = pred[["rid"]].copy()
    out["pub_side"], out["pub_k"], out["pub_p"] = best_s, best_k, np.where(best_p >= 0, best_p, np.nan)
    return out


def evaluate(rows: pd.DataFrame, pub: pd.DataFrame, h: int, ks) -> dict:
    d = rows.merge(pub, on="rid", how="left")
    res = {"A": touch_metrics(d, ks, h)}
    m = d["pub_side"].notna().to_numpy()
    trades = {}
    for entry in ("close", "next_open"):
        for sname in ("nostop", "stop1"):
            r = np.full(len(d), np.nan)
            for side in SIDES:
                for k in ks:
                    sel = m & (d["pub_side"].to_numpy() == side) & (d["pub_k"].to_numpy() == k)
                    r[sel] = d.loc[sel, f"r_{side}_{k}_{entry}_{sname}"].to_numpy()
            long = d["pub_side"].to_numpy() == "up"
            for cname, c in (("", COST_PER_SIDE), ("|stress", STRESS_COST_PER_SIDE)):
                trades[f"{entry}|{sname}|all{cname}"] = TR.trade_stats(r[m] - 2 * c)
                trades[f"{entry}|{sname}|long{cname}"] = TR.trade_stats(r[m & long] - 2 * c)
    res["trades"] = trades
    res["long_share"] = float((d.loc[m, "pub_side"] == "up").mean()) if m.any() else None
    res["by_k"] = d.loc[m].groupby("pub_k").size().to_dict()
    res["window"] = {"start": str(d["date"].min().date()), "end": str(d["date"].max().date()), "rows": int(len(d))}
    return res


# ------------------------------------------------------------------ stages

def stage_frame(h: int, args) -> None:
    t0 = time.time()
    df = frame(h)
    dv = dev_rows(df)
    hd = df.loc[df["date"] >= HOLD_START, "date"]  # dates only: no holdout labels are read
    print(f"h={h}: {len(df)} rows, dev {len(dv)} ({dv['date'].min().date()}..{dv['date'].max().date()}), "
          f"holdout {len(hd)} rows ({hd.min().date()}..{hd.max().date()}), {time.time() - t0:.0f}s")


def stage_cv(h: int, args) -> None:
    cfg = EXPS[args.exp]
    out = hdir(h, args.exp)
    df = load(h)
    dev = dev_rows(df)
    cal_days = pd.DatetimeIndex(sorted(df["date"].unique()))
    folds = covering_splits(cpcv_splits(dev["date"], dev["end"], cal_days, n_groups=6, k_test=2, embargo=h))
    t0 = time.time()
    parts, feats_used = [], {}
    for i, s in enumerate(folds):
        f = out / f"fold_{i}.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f))
            continue
        pred, feats = fit_predict(cfg, h, dev.iloc[s.train], dev.iloc[s.test])
        pred["fold"] = i
        pred.to_parquet(f, index=False)
        feats_used[i] = feats
        parts.append(pred)
        print(f"h={h} {args.exp}: fold {i + 1}/{len(folds)} ({time.time() - t0:.0f}s)", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    oof.to_parquet(out / "oof.parquet", index=False)
    pubs = []
    for i in range(len(folds)):
        cal = fit_calib(dev, oof[oof["fold"] != i], cfg)
        pubs.append(publish(oof[oof["fold"] == i], cal, cfg["ks"]))
    res = evaluate(dev, pd.concat(pubs, ignore_index=True), h, cfg["ks"])
    res["config"] = cfg
    res["features"] = feats_used or read_json(out / "cv.json", {}).get("features")
    res["seconds"] = round(time.time() - t0)
    write_json(out / "cv.json", res)
    log_exp(h, "cv", args.exp, cfg, res)
    print(json.dumps({"A": res["A"], "next_open_long": res["trades"]["next_open|nostop|long"],
                      "close_all": res["trades"]["close|nostop|all"]}, indent=1, default=str))


def stage_holdout(h: int, args) -> None:
    cfg = EXPS[args.exp]
    done = hdir(h) / "holdout_done.json"
    if done.exists():
        print(f"h={h}: holdout already used ({read_json(done)}); refusing to rerun")
        return
    out = hdir(h, args.exp)
    df = load(h)
    dev, ho = dev_rows(df), holdout_rows(df)
    oof = pd.read_parquet(out / "oof.parquet")
    cal = fit_calib(dev, oof, cfg)
    pred, feats = fit_predict(cfg, h, dev, ho)
    res = evaluate(ho, publish(pred, cal, cfg["ks"]), h, cfg["ks"])
    res["config"], res["features"], res["calib_thresholds"] = cfg, feats, cal["thr"]
    write_json(out / "holdout.json", res)
    write_json(done, {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exp": args.exp})
    log_exp(h, "holdout", args.exp, cfg, res)
    print(json.dumps({"A": res["A"], "trades": res["trades"]}, indent=1, default=str))


# ------------------------------------------------------------------ meta-labeling (phase 2) + gating (phase 4)

META_EXTRA = ["gap", "ret_1", "range_pct", "close_loc", "vix", "vix_chg_5", "idx_dist_sma200", "idx_ret_21",
              "dist_support", "dist_resistance", "kup", "klow", "vol_ratio", "atr_pct", "sp500_ret_1",
              "deliv_z", "fut_oi_chg_pct", "pcr", "fii_long_share", "earn_in_2", "days_since_earn", "news_vol_z",
              "news_tone_1"]
META_PARAMS = dict(n_estimators=200, num_leaves=7, min_child_samples=150, learning_rate=0.03)


def nested_publish(dev: pd.DataFrame, oof: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Published signals for every fold, each with a calibrator fitted on the other folds."""
    out = []
    for i in sorted(oof["fold"].unique()):
        cal = fit_calib(dev, oof[oof["fold"] != i], cfg)
        p = publish(oof[oof["fold"] == i], cal, cfg["ks"])
        p["fold"] = i
        out.append(p)
    return pd.concat(out, ignore_index=True)


def _meta_frame(dev: pd.DataFrame, pub: pd.DataFrame, entry: str) -> pd.DataFrame:
    d = dev.merge(pub[pub["pub_side"].notna()], on="rid")
    r = np.full(len(d), np.nan)
    for side in SIDES:
        for k in d["pub_k"].unique():
            sel = (d["pub_side"] == side).to_numpy() & (d["pub_k"] == k).to_numpy()
            r[sel] = d.loc[sel, f"r_{side}_{k}_{entry}_nostop"].to_numpy()
    d["r_trade"] = r - 2 * COST_PER_SIDE
    d["is_up"] = (d["pub_side"] == "up").astype(float)
    return d


def _pick_threshold(p: np.ndarray, r: np.ndarray, min_n: int = 100) -> float | None:
    """Meta threshold maximising total return after costs (n >= min_n)."""
    best, best_t = 0.0, None
    for t in np.round(np.arange(0.3, 0.9, 0.02), 2):
        sel = (p >= t) & np.isfinite(r)
        if sel.sum() >= min_n and r[sel].sum() > best:
            best, best_t = r[sel].sum(), float(t)
    return best_t


def stage_meta(h: int, args) -> None:
    """Second model on the primary's published signals: P(trade profitable
    after costs, entry at the next open). Nested: for fold i the meta model
    and its threshold use only the other folds (threshold from an inner
    2-fold over those)."""
    cfg = EXPS[args.exp]
    out = hdir(h, args.exp)
    dev = dev_rows(load(h))
    oof = pd.read_parquet(out / "oof.parquet")
    pub = nested_publish(dev, oof, cfg)
    entry = "next_open"
    d = _meta_frame(dev, pub, entry)
    feats = list(dict.fromkeys([f for f in (read_json(out / "cv.json", {}).get("features") or {}).get("0", v1_feats(h))]
                               + META_EXTRA + ["pub_p", "pub_k", "is_up"]))
    feats = [f for f in feats if f in d.columns]
    y = (d["r_trade"] > 0).astype(float).where(d["r_trade"].notna())
    keep = np.zeros(len(d), bool)
    pm = np.full(len(d), np.nan)
    for i in sorted(d["fold"].unique()):
        tr = d[(d["fold"] != i) & y.notna()]
        te_m = (d["fold"] == i).to_numpy()
        inner = []
        others = sorted(tr["fold"].unique())
        for j in others:  # inner OOF over the training folds
            a, b = tr[tr["fold"] != j], tr[tr["fold"] == j]
            m = make("lgbm", feats, META_PARAMS).fit(a, (a["r_trade"] > 0).astype(int).to_numpy())
            inner.append((m.predict(b), b["r_trade"].to_numpy()))
        t = _pick_threshold(np.concatenate([x[0] for x in inner]), np.concatenate([x[1] for x in inner]))
        m = make("lgbm", feats, META_PARAMS).fit(tr, (tr["r_trade"] > 0).astype(int).to_numpy())
        p = m.predict(d[te_m])
        pm[te_m] = p
        keep[te_m] = (p >= t) if t is not None else False
        print(f"h={h} meta fold {i}: threshold {t}, kept {int(keep[te_m].sum())}/{int(te_m.sum())}", flush=True)
    filt = pub.copy()
    drop_rids = set(d.loc[~keep, "rid"])
    filt.loc[filt["rid"].isin(drop_rids), ["pub_side", "pub_k", "pub_p"]] = [None, np.nan, np.nan]
    res = {"primary": evaluate(dev, pub, h, cfg["ks"]), "meta": evaluate(dev, filt, h, cfg["ks"])}
    # phase 4: regime gate on the primary signals (high VIX or index below its 200-day average)
    dv = dev.set_index("rid")
    gate_ok = set(dv.index[((dv["vix"] >= 20) | (dv["idx_dist_sma200"] < 0)).to_numpy()])
    gated = pub.copy()
    gated.loc[~gated["rid"].isin(gate_ok), ["pub_side", "pub_k", "pub_p"]] = [None, np.nan, np.nan]
    res["gated"] = evaluate(dev, gated, h, cfg["ks"])
    # portfolio (vol sizing) for the meta-filtered set, next-open entry
    from src.acc.portfolio import portfolio
    dk = d[keep]
    pf = portfolio(dk["date"], dk["r_trade"].to_numpy(), dk["sigma"].to_numpy(), h)
    pf.pop("daily", None)
    res["meta_portfolio_next_open"] = pf
    res["meta_features"] = feats
    write_json(out / "meta.json", res)
    log_exp(h, "meta", args.exp, cfg, res["meta"])
    for name in ("primary", "meta", "gated"):
        a, t = res[name]["A"], res[name]["trades"]
        print(f"{name}: n={a.get('n')} win={_fmt(a.get('win_rate'))} edge={_fmt(a.get('edge'))} "
              f"exp next-open long={_fmt(t['next_open|nostop|long'].get('expectancy'), nd=3)} "
              f"exp close all={_fmt(t['close|nostop|all'].get('expectancy'), nd=3)}")
    print("portfolio:", pf)


def _concentration(d: pd.DataFrame) -> dict:
    """d: kept trades with date, ticker, r_trade."""
    if d.empty:
        return {}
    m = d.groupby(d["date"].dt.to_period("M"))["r_trade"].sum()
    s = d.groupby("ticker")["r_trade"].sum()
    y = d.groupby(d["date"].dt.year)["r_trade"].agg(["size", "mean", "sum"])
    tot = d["r_trade"].sum()
    return {"months_active": int(len(m)), "months_positive": int((m > 0).sum()),
            "top3_months_share_of_pnl": float(m.nlargest(3).sum() / tot) if tot > 0 else None,
            "stocks": int(len(s)), "stocks_positive": int((s > 0).sum()),
            "top5_stocks_share_of_pnl": float(s.nlargest(5).sum() / tot) if tot > 0 else None,
            "by_year": {int(k): {"n": int(v["size"]), "mean": float(v["mean"]), "sum": float(v["sum"])}
                        for k, v in y.iterrows()}}


def stage_final(h: int, args) -> None:
    """ONE SHOT on the holdout: primary (cfg --exp) + meta filter, both
    fitted on all development rows. Writes final.json and FINAL.md."""
    from src.acc.portfolio import deflated_sharpe, portfolio

    cfg = EXPS[args.exp]
    done = hdir(h) / "holdout_done.json"
    if done.exists():
        print(f"h={h}: holdout already used ({read_json(done)}); refusing to rerun")
        return
    out = hdir(h, args.exp)
    df = load(h)
    dev, ho = dev_rows(df), holdout_rows(df)
    oof = pd.read_parquet(out / "oof.parquet")
    # primary: calibrate on all dev OOF, models on all dev rows
    cal = fit_calib(dev, oof, cfg)
    pred, feats = fit_predict(cfg, h, dev, ho)
    pub_ho = publish(pred, cal, cfg["ks"])
    # meta: trained on every dev published signal (nested OOF), threshold from an inner fold pass
    pub_dev = nested_publish(dev, oof, cfg)
    entry = "next_open"
    md = _meta_frame(dev, pub_dev, entry)
    mfeats = read_json(out / "meta.json", {}).get("meta_features")
    tr = md[md["r_trade"].notna()]
    inner = []
    for j in sorted(tr["fold"].unique()):
        a, b = tr[tr["fold"] != j], tr[tr["fold"] == j]
        m = make("lgbm", mfeats, META_PARAMS).fit(a, (a["r_trade"] > 0).astype(int).to_numpy())
        inner.append((m.predict(b), b["r_trade"].to_numpy()))
    t_meta = _pick_threshold(np.concatenate([x[0] for x in inner]), np.concatenate([x[1] for x in inner]))
    meta = make("lgbm", mfeats, META_PARAMS).fit(tr, (tr["r_trade"] > 0).astype(int).to_numpy())
    mh = _meta_frame(ho, pub_ho, entry)
    keep = (meta.predict(mh) >= t_meta) if (t_meta is not None and len(mh)) else np.zeros(len(mh), bool)
    filt = pub_ho.copy()
    filt.loc[filt["rid"].isin(set(mh.loc[~keep, "rid"])), ["pub_side", "pub_k", "pub_p"]] = [None, np.nan, np.nan]
    res = {"exp": args.exp, "config": cfg, "features": feats, "meta_features": mfeats, "meta_threshold": t_meta,
           "thresholds": cal["thr"], "primary": evaluate(ho, pub_ho, h, cfg["ks"]),
           "meta": evaluate(ho, filt, h, cfg["ks"])}
    kept = mh[keep]
    pf = portfolio(kept["date"], kept["r_trade"].to_numpy(), kept["sigma"].to_numpy(), h)
    daily = pf.pop("daily", None)
    res["meta_portfolio_next_open"] = pf
    res["meta_concentration"] = _concentration(kept)
    # deflated Sharpe: per-trade Sharpe of the kept trades vs every configuration tried so far
    log = pd.read_csv(EXP_LOG) if EXP_LOG.exists() else pd.DataFrame()
    n_trials = int(log[(log["h"] == h)]["exp"].nunique() + (log["stage"] == "meta").sum()) if len(log) else 1
    r = kept["r_trade"].to_numpy()
    if len(r) > 3 and r.std() > 0:
        sr = r.mean() / r.std()
        ev = log[(log["h"] == h) & log["exp_next_open_long"].notna()]["exp_next_open_long"] if len(log) else pd.Series()
        res["deflated_sharpe"] = {"per_trade_sharpe": float(sr), "n_trades": int(len(r)), "n_trials": n_trials,
                                  "p_true_sharpe_above_0": deflated_sharpe(
                                      sr, len(r), max(n_trials, 2), float(np.var(ev / r.std())) if len(ev) > 1 else 0.01,
                                      float(pd.Series(r).skew()), float(pd.Series(r).kurt() + 3))}
    write_json(out / "final.json", res)
    if daily is not None:
        daily.rename("ret").to_frame().to_csv(out / "final_daily.csv")
    write_json(done, {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exp": args.exp, "stage": "final"})
    log_exp(h, "final", args.exp, cfg, res["meta"])
    for name in ("primary", "meta"):
        a, t = res[name]["A"], res[name]["trades"]
        print(f"HOLDOUT {name}: n={a.get('n')} win={_fmt(a.get('win_rate'))} base={_fmt(a.get('best_baseline'))} "
              f"edge={_fmt(a.get('edge'))} ({_fmt(a.get('edge_lo'))}, {_fmt(a.get('edge_hi'))}) "
              f"exp next-open long={_fmt(t['next_open|nostop|long'].get('expectancy'), nd=3)} "
              f"stress={_fmt(t['next_open|nostop|long|stress'].get('expectancy'), nd=3)}")
    print(json.dumps({k: res[k] for k in ("meta_portfolio_next_open", "meta_concentration", "deflated_sharpe")
                      if k in res}, indent=1, default=str))


# ------------------------------------------------------------------ profit-first selection

EV_MARGIN = 0.001  # publish only when expected net return per trade > 0.1% (fixed, not tuned)


def fit_ev(rows: pd.DataFrame, pred: pd.DataFrame, ks, entry: str, sides=SIDES) -> dict:
    """Per (side, k): isotonic map raw model P -> mean trade return after base
    costs (entry mode, no stop), fitted on these rows."""
    from sklearn.isotonic import IsotonicRegression

    d = rows.merge(pred, on="rid")
    out = {}
    for side in sides:
        for k in ks:
            r = d[f"r_{side}_{k}_{entry}_nostop"].to_numpy(float) - 2 * COST_PER_SIDE
            p = d[f"p_{side}_{k}"].to_numpy(float)
            m = np.isfinite(r) & np.isfinite(p)
            iso = IsotonicRegression(out_of_bounds="clip").fit(p[m], r[m])
            out[f"{side}_{k}"] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    return out


def publish_ev(pred: pd.DataFrame, ev: dict, margin: float = EV_MARGIN) -> pd.DataFrame:
    best_ev = np.full(len(pred), -np.inf)
    best_k = np.full(len(pred), np.nan)
    best_s = np.full(len(pred), None, dtype=object)
    for key, f in ev.items():
        side, k = key.split("_")
        e = np.interp(pred[f"p_{key}"].to_numpy(float), f["x"], f["y"])
        better = e > best_ev
        best_ev[better], best_k[better], best_s[better] = e[better], float(k), side
    ok = best_ev > margin
    out = pred[["rid"]].copy()
    out["pub_side"] = np.where(ok, best_s, None)
    out["pub_k"] = np.where(ok, best_k, np.nan)
    out["pub_p"] = np.where(ok, best_ev, np.nan)
    return out


def market_bh(rows: pd.DataFrame, h: int) -> pd.Series:
    """Per date: mean net return of buying every stock at the next open and
    selling at the close of day h (the same-day buy-and-hold alternative)."""
    r = rows.sort_values(["ticker", "date"])
    o1 = r.groupby("ticker")["open"].shift(-1)
    bh = r["fwd"] - np.log(o1 / r["close"]) - 2 * COST_PER_SIDE
    return bh.groupby(r["date"]).mean()


def excess_stats(dk: pd.DataFrame, bh: pd.Series) -> dict:
    """dk: trades with date, pub_side, r_trade. Long trades are compared with
    the same-day market buy-and-hold, short trades with selling it."""
    m = dk["date"].map(bh)
    sg = np.where(dk["pub_side"] == "up", 1.0, -1.0)
    ex = (dk["r_trade"] - sg * m).dropna().to_numpy()
    if len(ex) < 3:
        return {"n": int(len(ex))}
    return {"n": int(len(ex)), "mean": float(ex.mean()), "t_stat": float(ex.mean() / ex.std(ddof=1) * np.sqrt(len(ex)))}


def stage_ev(h: int, args) -> None:
    """Nested CV of the profit-first rule on an experiment's OOF predictions:
    for fold i the EV maps are fitted on the other folds only."""
    cfg = EXPS[args.exp]
    out = hdir(h, args.exp)
    need = ["rid", "ticker", "date", "end", "fwd", "sigma", "touch0", "open", "close"] + [
        f"{p}{s}_{k}{suf}" for s in SIDES for k in cfg["ks"]
        for p, suf in (("", ""), ("r_", "_next_open_nostop"), ("r_", "_close_nostop"),
                       ("r_", "_next_open_stop1"), ("r_", "_close_stop1"))]
    full = frame(h, need)  # labels and trade returns only: no features needed
    bh = market_bh(full, h)
    dev = dev_rows(full)
    del full
    oof = pd.read_parquet(out / "oof.parquet")
    res = {}
    for entry in ("next_open", "close"):
        for sides, sname in ((("up",), "long"), (SIDES, "both")):
            pubs = []
            for i in sorted(oof["fold"].unique()):
                ev = fit_ev(dev, oof[oof["fold"] != i], cfg["ks"], entry, sides)
                pubs.append(publish_ev(oof[oof["fold"] == i], ev))
            pub = pd.concat(pubs, ignore_index=True)
            r = evaluate(dev, pub, h, cfg["ks"])
            dk = dev.merge(pub[pub["pub_side"].notna()], on="rid")
            rr = np.full(len(dk), np.nan)
            for side in SIDES:
                for k in cfg["ks"]:
                    sel = ((dk["pub_side"] == side) & (dk["pub_k"] == k)).to_numpy()
                    rr[sel] = dk.loc[sel, f"r_{side}_{k}_{entry}_nostop"].to_numpy() - 2 * COST_PER_SIDE
            dk["r_trade"] = rr
            r["concentration"] = _concentration(dk[["date", "ticker", "r_trade"]].dropna())
            r["excess_vs_market"] = excess_stats(dk.dropna(subset=["r_trade"]), bh)
            res[f"{entry}|{sname}"] = r
            t = r["trades"][f"{entry}|nostop|{'long' if sname == 'long' else 'all'}"]
            a = r["A"]
            print(f"h={h} {args.exp} EV {entry} {sname}: n={a.get('n')} win={_fmt(a.get('win_rate'))} "
                  f"edge={_fmt(a.get('edge'))} trades={t.get('trades')} exp={_fmt(t.get('expectancy'), nd=3)} "
                  f"PF={t.get('profit_factor')} months+={r['concentration'].get('months_positive')}/"
                  f"{r['concentration'].get('months_active')} excess={_fmt(r['excess_vs_market'].get('mean'), nd=3)}", flush=True)
    write_json(out / "ev.json", res)


# ------------------------------------------------------------------ ranking product (brain/ACCURACY-PREREG.md)

TOP_N = 5


def rank_series(d: pd.DataFrame, score: str = "score") -> pd.DataFrame:
    """Per-rebalance returns (ls, lx, ls_gross) of rows already thinned to rebalance dates."""
    rows = []
    for dt, g in d.groupby("date"):
        if len(g) < 2 * TOP_N:
            continue
        g = g.sort_values(score)
        top, bot = g["ex"].iloc[-TOP_N:].mean(), g["ex"].iloc[:TOP_N].mean()
        rows.append({"date": dt, "ls": top - bot - 4 * COST_PER_SIDE, "lx": top - 2 * COST_PER_SIDE,
                     "ls_gross": top - bot})
    return pd.DataFrame(rows)


def rank_portfolios(d: pd.DataFrame, h: int, score: str = "score") -> dict:
    """d: rows with date, ticker, ex (h-day excess log return), score.
    Non-overlapping rebalances every h trading days."""
    days = np.array(sorted(d["date"].unique()))
    keep = set(days[::h])
    d = d[d["date"].isin(keep) & d["ex"].notna()]
    ic = d.groupby("date").apply(lambda g: g[score].rank().corr(g["ex"].rank()) if len(g) > 10 else np.nan).dropna()
    out = {"rebalances": int(d["date"].nunique()), "ic_mean": float(ic.mean()) if len(ic) else None,
           "ic_ir": float(ic.mean() / ic.std()) if len(ic) > 2 and ic.std() > 0 else None}
    pr = rank_series(d, score)
    for col in ("ls", "lx", "ls_gross"):
        if pr.empty:
            break
        x = pr[col].to_numpy()
        m = pr.groupby(pr["date"].dt.to_period("M"))[col].sum()
        tot = x.sum()
        out[col] = {"n": int(len(x)), "mean": float(x.mean()),
                    "t_stat": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else None,
                    "share_positive": float((x > 0).mean()),
                    "top3_months_share": float(m.nlargest(3).sum() / tot) if tot > 0 else None,
                    "ann_return": float(x.mean() * 252 / h)}
    return out


RANK_PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 1000,
               "feature_fraction": 0.7, "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1,
               "seed": 42, "num_threads": 3}


def rank_cv(dev: pd.DataFrame, folds, h: int, pool: list[str], label: str = "ex",
            train_label=None) -> tuple[pd.DataFrame, list[pd.Series]]:
    """Nested CV of the ranking regressor. Per fold: rank `pool` by gain on the training rows,
    keep the top N_SEL + sector, refit, score the test rows. train_label(tr) may replace the
    training target (leak tests); scoring is always against the real rows.
    Returns OOF (rid, score, fold) and each fold's selection-model gain table."""
    import lightgbm as lgb

    p = RANK_PARAMS
    parts, gains = [], []
    for i, s in enumerate(folds):
        tr = strided(dev.iloc[s.train], h).dropna(subset=[label])
        y = tr[label] if train_label is None else train_label(tr)
        te = dev.iloc[s.test]
        b0 = lgb.train(p, lgb.Dataset(tr[pool], y, categorical_feature=["sector"]), num_boost_round=150)
        g = pd.Series(b0.feature_importance("gain"), index=pool).sort_values(ascending=False)
        gains.append(g)
        feats = list(dict.fromkeys(list(g.index[:N_SEL]) + ["sector"]))
        b = lgb.train(p, lgb.Dataset(tr[feats], y, categorical_feature=["sector"]), num_boost_round=300)
        parts.append(pd.DataFrame({"rid": te["rid"].to_numpy(), "score": b.predict(te[feats]), "fold": i}))
        print(f"h={h} rank fold {i + 1}/{len(folds)}", flush=True)
    return pd.concat(parts, ignore_index=True), gains


def stage_rank(h: int, args) -> None:
    """Cross-sectional ranking: LightGBM regressor on h-day excess return; nested CV."""
    ext = args.exp == "ext"
    out = hdir(h, "rank_ext" if ext else "rank")
    df = load(h)
    df["ex"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")
    dev = dev_rows(df)
    cal_days = pd.DatetimeIndex(sorted(df["date"].unique()))
    folds = covering_splits(cpcv_splits(dev["date"], dev["end"], cal_days, n_groups=6, k_test=2, embargo=h))
    pool = CANDIDATES + ALPHA + (EXT if ext else [])
    p = RANK_PARAMS
    oof, _ = rank_cv(dev, folds, h, pool)
    oof.to_parquet(out / "oof.parquet", index=False)
    d = dev[["rid", "date", "ticker", "ex"]].merge(oof, on="rid")
    res = rank_portfolios(d, h)
    write_json(out / "cv.json", res)
    for c in ("ls", "lx"):
        mlog.log_run(question(h, "rank"), f"h{h}|rank|{'ext' if ext else 'base'}|{c}", {"h": h, "exp": args.exp, "portfolio": c,
                     "params": p, "top_n": TOP_N}, {**res.get(c, {}), "ic_mean": res.get("ic_mean")},
                     data=[paths.prices_parquet()], source="acc_run.py rank")
    for c in ("ls", "lx"):
        r = res.get(c, {})
        print(f"h={h} RANK {c}: rebal={r.get('n')} mean={_fmt(r.get('mean'), nd=3)} t={r.get('t_stat') and round(r['t_stat'], 2)} "
              f"pos={_fmt(r.get('share_positive'))} ann={_fmt(r.get('ann_return'))} IC={res.get('ic_mean') and round(res['ic_mean'], 4)}",
              flush=True)


PREREG = {"min_trades": 300, "min_months_pos": 0.55, "max_top3": 0.50}


def stage_select(h: int, args) -> None:
    """brain/ACCURACY-PREREG.md: pick one (exp, rule) per horizon on CV only."""
    rows = []
    for name in EXPS:
        ev = read_json(OUT / f"h{h}" / name / "ev.json")
        if not ev:
            continue
        for rule, tkey in (("next_open|both", "next_open|nostop|all"), ("next_open|long", "next_open|nostop|long")):
            r = ev.get(rule)
            if not r:
                continue
            a, t, c = r["A"], r["trades"].get(tkey, {}), r.get("concentration", {})
            mp = (c.get("months_positive") or 0) / max(c.get("months_active") or 1, 1)
            top3 = c.get("top3_months_share_of_pnl")
            checks = {"trades>=300": (t.get("trades") or 0) >= PREREG["min_trades"],
                      "expectancy>0": (t.get("expectancy") or -1) > 0,
                      "edge_lo>0": (a.get("edge_lo") if a.get("edge_lo") is not None else -1) > 0,
                      "months_pos>=55%": mp >= PREREG["min_months_pos"],
                      "top3<50%": top3 is not None and top3 < PREREG["max_top3"],
                      # amendment 2026-11-12 19:05 (stricter only): must beat same-day market buy-and-hold
                      "beats_market": (r.get("excess_vs_market") or {}).get("t_stat") is not None
                                      and r["excess_vs_market"]["t_stat"] > 2.0}
            rows.append({"exp": name, "rule": rule, "trades": t.get("trades"), "expectancy": t.get("expectancy"),
                         "t_stat": t.get("t_stat"), "win_rate": a.get("win_rate"), "edge": a.get("edge"),
                         "edge_lo": a.get("edge_lo"), "months_pos": mp, "top3": top3, "checks": checks,
                         "eligible": all(checks.values())})
    elig = [r for r in rows if r["eligible"] and r["t_stat"] is not None]
    pick = max(elig, key=lambda r: r["t_stat"]) if elig else None
    write_json(hdir(h) / "selection.json", {"rule": PREREG, "candidates": rows, "pick": pick})
    for r in sorted(rows, key=lambda r: -(r["t_stat"] or -99)):
        print(f"h={h} {r['exp']:6s} {r['rule']:15s} n={r['trades']} exp={_fmt(r['expectancy'], nd=3)} "
              f"t={r['t_stat'] and round(r['t_stat'], 2)} win={_fmt(r['win_rate'])} eligible={r['eligible']} "
              f"{[k for k, v in r['checks'].items() if not v]}")
    print(f"h={h} PICK: {pick and (pick['exp'], pick['rule'])}")


def stage_final_ev(h: int, args) -> None:
    """ONE SHOT on the holdout for the pre-registered pick."""
    from src.acc.portfolio import deflated_sharpe, portfolio

    sel = read_json(hdir(h) / "selection.json", {}).get("pick")
    if args.dry and args.force_pick:  # code rehearsal only; never used for a real holdout
        e_, r_ = args.force_pick.split(",")
        sel = {"exp": e_, "rule": r_}
    if not sel:
        print(f"h={h}: no eligible candidate on CV; holdout not used, no product for this horizon")
        return
    done = hdir(h) / "holdout_done.json"
    if done.exists() and not args.dry:
        print(f"h={h}: holdout already used ({read_json(done)}); refusing to rerun")
        return
    name, rule = sel["exp"], sel["rule"]
    cfg = EXPS[name]
    entry, sname = rule.split("|")
    sides = ("up",) if sname == "long" else SIDES
    out = hdir(h, name)
    df = load(h)
    dev = dev_rows(df)
    oof = pd.read_parquet(out / "oof.parquet")
    if not args.dry:
        with holdout_guard.unseal(f"final_ev h={h} {name} {rule} (pre-registered one-shot test)"):
            ho = holdout_rows(df)
    else:  # rehearsal: last 6 dev months act as the holdout; the real one is untouched
        cut = HOLD_START - pd.DateOffset(months=6)
        ho = dev[dev["date"] >= cut].reset_index(drop=True)
        dev = dev[dev["end"] < cut].reset_index(drop=True)
        oof = oof[oof["rid"].isin(dev["rid"])]
    ev = fit_ev(dev, oof, cfg["ks"], entry, sides)
    pred, feats = fit_predict(cfg, h, dev, ho)
    pub = publish_ev(pred, ev)
    res = evaluate(ho, pub, h, cfg["ks"])
    dk = ho.merge(pub[pub["pub_side"].notna()], on="rid")
    rr = np.full(len(dk), np.nan)
    for side in SIDES:
        for k in cfg["ks"]:
            m = ((dk["pub_side"] == side) & (dk["pub_k"] == k)).to_numpy()
            rr[m] = dk.loc[m, f"r_{side}_{k}_{entry}_nostop"].to_numpy() - 2 * COST_PER_SIDE
    dk["r_trade"] = rr
    kept = dk.dropna(subset=["r_trade"])
    pf = portfolio(kept["date"], kept["r_trade"].to_numpy(), kept["sigma"].to_numpy(), h)
    pf.pop("daily", None)
    log = pd.read_csv(EXP_LOG) if EXP_LOG.exists() else pd.DataFrame()
    n_trials = max(2, int(len(log[log["h"] == h])) if len(log) else 2) + 2 * len(EXPS)  # cv runs + EV rules tried
    r = kept["r_trade"].to_numpy()
    cands = [c for c in read_json(hdir(h) / "selection.json")["candidates"] if c["t_stat"] and c["trades"]]
    sr_trials = [c["t_stat"] / np.sqrt(c["trades"]) for c in cands]
    dsr = None
    if len(r) > 3 and r.std() > 0:
        dsr = {"per_trade_sharpe": float(r.mean() / r.std()), "n_trades": int(len(r)), "n_trials": n_trials,
               "p_true_sharpe_above_0": deflated_sharpe(r.mean() / r.std(), len(r), n_trials,
                                                        float(np.var(sr_trials)) if len(sr_trials) > 1 else 0.01,
                                                        float(pd.Series(r).skew()), float(pd.Series(r).kurt() + 3))}
    tkey = f"{entry}|nostop|{'long' if sname == 'long' else 'all'}"
    t, a = res["trades"][tkey], res["A"]
    exm = excess_stats(kept.assign(pub_side=kept["pub_side"]), market_bh(ho, h))
    res["excess_vs_market"] = exm
    # amendment 2026-11-12 19:05 (stricter only): live also needs a positive excess over same-day market buy-and-hold
    live = bool((t.get("expectancy") or -1) > 0 and (a.get("edge_lo") or -1) > 0 and (exm.get("mean") or -1) > 0)
    final = {"pick": sel, "features": feats, "ev_maps": ev, "holdout": res, "trade_key": tkey,
             "concentration": _concentration(kept[["date", "ticker", "r_trade"]]), "portfolio": pf,
             "deflated_sharpe": dsr, "goes_live": live}
    if args.dry:
        write_json(out / f"final_ev_{sname}_DRY.json", final)
    else:
        write_json(out / f"final_ev_{sname}.json", final)
        write_json(done, {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exp": name, "rule": rule})
        log_exp(h, "final_ev", name, {**cfg, "rule": rule}, res)
    print(f"HOLDOUT h={h} {name} {rule}: n={a.get('n')} win={_fmt(a.get('win_rate'))} base={_fmt(a.get('best_baseline'))} "
          f"edge={_fmt(a.get('edge'))} ({_fmt(a.get('edge_lo'))}, {_fmt(a.get('edge_hi'))}) trades={t.get('trades')} "
          f"exp={_fmt(t.get('expectancy'), nd=3)} stress={_fmt(res['trades'][tkey + '|stress'].get('expectancy'), nd=3)} "
          f"PF={t.get('profit_factor')} goes_live={live}")
    print(json.dumps({"concentration": final["concentration"], "portfolio": pf, "dsr": dsr}, indent=1, default=str))


def stage_refit_ev(h: int, args) -> None:
    """Production models for the picked EV rule: primary refit on every
    resolved row; EV maps frozen from development OOF."""
    import pickle

    sel = read_json(hdir(h) / "selection.json", {}).get("pick")
    if not sel:
        raise SystemExit(f"h={h}: nothing picked")
    name, rule = sel["exp"], sel["rule"]
    sname = rule.split("|")[1]
    fin = read_json(hdir(h, name) / f"final_ev_{sname}.json")
    if not fin:
        raise SystemExit("run final_ev first")
    cfg = EXPS[name]
    if not (hdir(h) / "holdout_done.json").exists():
        holdout_guard.check("holdout labels for refit_ev (final_ev not recorded)")
    df = load(h)
    tr = strided(df[df["fwd"].notna()].reset_index(drop=True), h)
    params = v1_params(h) if cfg.get("params") == "v1" else {}
    primary = {}
    for key in fin["ev_maps"]:
        side, k = key.split("_")
        col = ycol(cfg, side, float(k))
        t = tr.dropna(subset=[col])
        primary[key] = make(cfg["model"], fin["features"], params).fit(t, t[col].astype(int).to_numpy())
    d = models_dir(h)
    blob = pickle.dumps({"primary": primary})
    (d / "models.pkl").write_bytes(blob)
    write_json(d / "config.json", {"h": h, "exp": name, "rule": rule, "config": cfg, "features": fin["features"],
                                   "ev_maps": fin["ev_maps"], "ev_margin": EV_MARGIN, "goes_live": fin["goes_live"],
                                   "trained_through": str(tr["date"].max().date()),
                                   "models_sha256": hashlib.sha256(blob).hexdigest(),
                                   "holdout": {"A": fin["holdout"]["A"], "trades": fin["holdout"]["trades"][fin["trade_key"]]}})
    print(f"h={h}: production EV models -> {d} (goes_live={fin['goes_live']})")


def models_dir(h: int) -> Path:
    return paths.models_dir("acc", f"h{h}")


def stage_refit(h: int, args) -> None:
    """Production models for the forward test: the chosen primary and meta
    config refitted on every resolved row (development + holdout). The
    calibrators, thresholds and meta threshold stay as frozen on development
    data. Run only after `final`."""
    import pickle

    cfg = EXPS[args.exp]
    out = hdir(h, args.exp)
    fin = read_json(out / "final.json")
    if not fin:
        raise SystemExit("run `final` first: production models come from the evaluated config only")
    if not (hdir(h) / "holdout_done.json").exists():
        holdout_guard.check("holdout labels for refit (holdout not recorded)")
    df = load(h)
    allrows = df[df["fwd"].notna()].reset_index(drop=True)
    dev = dev_rows(df)
    oof = pd.read_parquet(out / "oof.parquet")
    cal = fit_calib(dev, oof, cfg)
    tr = strided(allrows, h)
    feats = fin["features"]
    params = v1_params(h) if cfg.get("params") == "v1" else {}
    primary = {}
    for side in SIDES:
        for k in cfg["ks"]:
            col = ycol(cfg, side, k)
            t = tr.dropna(subset=[col])
            primary[f"{side}_{k}"] = make(cfg["model"], feats, params).fit(t, t[col].astype(int).to_numpy())
    # meta on every published signal: development (nested OOF) + holdout (from the final run's models)
    pub_dev = nested_publish(dev, oof, cfg)
    md = _meta_frame(dev, pub_dev, "next_open")
    mt = md[md["r_trade"].notna()]
    meta = make("lgbm", fin["meta_features"], META_PARAMS).fit(mt, (mt["r_trade"] > 0).astype(int).to_numpy())
    d = models_dir(h)
    blob = pickle.dumps({"primary": primary, "meta": meta})
    (d / "models.pkl").write_bytes(blob)
    write_json(d / "config.json", {"h": h, "exp": args.exp, "config": cfg, "features": feats,
                                   "meta_features": fin["meta_features"], "meta_threshold": fin["meta_threshold"],
                                   "calib": cal, "trained_through": str(allrows["date"].max().date()),
                                   "models_sha256": hashlib.sha256(blob).hexdigest(),
                                   "holdout": {"primary": fin["primary"]["A"], "meta": fin["meta"]["A"],
                                               "meta_trades": fin["meta"]["trades"]["next_open|nostop|long"]}})
    print(f"h={h}: production models -> {d}")


def _fmt(x, pct=True, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.{nd}f}%" if pct else f"{x:.{nd}f}"


def stage_report(h: int, args) -> None:
    lines = [f"### h={h} CV (dev rows to {HOLD_START.date()}, nested thresholds)", "",
             "| exp | n | coverage | win rate | best baseline | edge (95% CI) | long share "
             "| exp. close (all) | exp. next open (long) | exp. next open (long, stress) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in EXPS:
        for stage in ("cv", "holdout"):
            r = read_json(OUT / f"h{h}" / name / f"{stage}.json")
            if not r:
                continue
            a, t = r["A"], r["trades"]
            if not a.get("n"):
                lines.append(f"| {name} ({stage}) | 0 | – | nothing published | | | | | | |")
                continue
            ci = f"{100 * a['edge']:+.1f} ({_fmt(a['edge_lo'])}, {_fmt(a['edge_hi'])})"
            lines.append(
                f"| {name}{' (HOLDOUT)' if stage == 'holdout' else ''} | {a['n']} | {_fmt(a['coverage'])} "
                f"| {_fmt(a['win_rate'])} | {_fmt(a['best_baseline'])} | {ci} | {_fmt(r['long_share'], nd=0)} "
                f"| {_fmt(t['close|nostop|all'].get('expectancy'), nd=3)} "
                f"| {_fmt(t['next_open|nostop|long'].get('expectancy'), nd=3)} "
                f"| {_fmt(t['next_open|nostop|long|stress'].get('expectancy'), nd=3)} |")
    lines += ["", f"Costs per side: {COST_PER_SIDE:.2%} base, {STRESS_COST_PER_SIDE:.2%} stress (src/acc/costs.py). "
              "Expectancy = mean log return per trade after costs."]
    txt = "\n".join(lines)
    (OUT / f"h{h}" / "REPORT.md").write_text(txt, encoding="utf-8")
    print(txt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True, choices=[1, 5, 10, 21, 63, 126, 252])
    ap.add_argument("stage", choices=["frame", "cv", "meta", "ev", "select", "final_ev", "refit_ev", "rank", "holdout", "final",
                                     "refit", "report"])
    ap.add_argument("--exp", default="v1", choices=list(EXPS))
    ap.add_argument("--dry", action="store_true", help="final_ev rehearsal on the last 6 dev months")
    ap.add_argument("--force-pick", default=None, help="with --dry only: 'exp,rule' to rehearse")
    args = ap.parse_args()
    {"frame": stage_frame, "cv": stage_cv, "meta": stage_meta, "holdout": stage_holdout, "final": stage_final, "refit": stage_refit, "ev": stage_ev,
     "select": stage_select, "final_ev": stage_final_ev, "refit_ev": stage_refit_ev, "rank": stage_rank,
     "report": stage_report}[args.stage](args.h, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
