"""Leak tests for the swing ranking model (h=5, `rank` feature set: CANDIDATES + ALPHA).

    python audit/leak_tests.py --quick   # timestamp checks only (minutes, no model training)
    python audit/leak_tests.py           # + shuffled labels, extra lag, random canary (4 CV runs)

Checks (results in audit/out/leak_tests.json, summarised in reports/AUDIT.md):
1. reproduce   the in-run baseline OOF scores equal the saved h5/rank/oof.parquet
2. shuffled    training labels permuted within each date -> IC and top-5 excess must collapse:
               FAIL if either 95% CI excludes 0
3. extra_lag   every feature lagged one more trading day -> edge should shrink, not vanish (REPORT)
4. canary      a N(0,1) feature added to the pool -> its gain share must be below the average
               feature's in every fold (FAIL otherwise)
5. timestamps  a) every label window starts after the feature date (end > date, fwd = close[t+h]/close[t],
               gap = open[t+1]/close[t]); b) perturbing every price after day k leaves every price and
               macro feature on days <= k unchanged (real bars, 8 stocks + index + macro); c) news
               features use only headlines dated strictly before the row date (synthetic news file);
               d) NSE and earnings sources, by their publication rule (documented, not measurable here)

Only development rows (label resolves before 2026-05-11) are used. The holdout stays sealed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import scripts.acc_run as A  # noqa: E402
from src.acc import mlog  # noqa: E402
from src.utils import paths  # noqa: E402

H = 5
OUT = ROOT / "audit" / "out"
SEED = 20261128


# ------------------------------------------------------------------ stats

def block_boot_ci(x: np.ndarray, block: int = 20, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean, circular block bootstrap (keeps serial dependence)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        means[r] = x[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def edge(dev: pd.DataFrame, oof: pd.DataFrame) -> dict:
    d = dev[["rid", "date", "ex"]].merge(oof[["rid", "score"]], on="rid")
    ic = d.groupby("date").apply(lambda g: g["score"].rank().corr(g["ex"].rank()) if len(g) > 10 else np.nan).dropna()
    days = np.array(sorted(d["date"].unique()))[::H]
    top = []
    for dt, g in d[d["date"].isin(set(days))].groupby("date"):
        if len(g) >= 2 * A.TOP_N:
            top.append(g.nlargest(A.TOP_N, "score")["ex"].mean())
    top = np.array(top)
    ic_ci = block_boot_ci(ic.to_numpy(), block=20)
    top_ci = block_boot_ci(top, block=4)
    return {"ic_mean": float(ic.mean()), "ic_ci": ic_ci, "days": int(len(ic)),
            "top5_gross_mean": float(top.mean()), "top5_ci": top_ci, "rebalances": int(len(top))}


def ci_has_zero(ci) -> bool:
    return bool(ci[0] <= 0 <= ci[1])


# ------------------------------------------------------------------ data

def load_dev() -> pd.DataFrame:
    """The acc frame cache on the development PC; on a fresh machine (GitHub Actions) the fc1 frame,
    built from freshly ingested prices (same features, corrected calendar)."""
    caches = sorted((paths.home() / "cache").glob(f"acc_h{H}_*.parquet"))
    if not caches:
        from src.forecast import frame as F

        df = F.frame(H)
        df["source_frame"] = "fc1"
        return df
    if len(caches) != 1:
        raise SystemExit(f"expected one frame cache for h={H}, found {len(caches)}")
    import pyarrow.parquet as pq

    pool = A.CANDIDATES + A.ALPHA
    have = set(pq.read_schema(caches[0]).names)
    cols = [c for c in dict.fromkeys(["rid", "date", "end", "ticker", "fwd", "open", "close"] + pool) if c in have]
    df = pd.read_parquet(caches[0], columns=cols)
    for c in pool:
        if c not in df:
            df[c] = np.nan
    df["ex"] = df["fwd"] - df.groupby("date")["fwd"].transform("mean")
    return df


def folds_for(df: pd.DataFrame, dev: pd.DataFrame):
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    return A.covering_splits(A.cpcv_splits(dev["date"], dev["end"], cal, n_groups=6, k_test=2, embargo=H))


# ------------------------------------------------------------------ timestamp checks

def check_label_windows(df: pd.DataFrame) -> dict:
    d = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker")
    end_ok = bool((d["end"].isna() | (d["end"] > d["date"])).all())
    fwd2 = np.log(g["close"].shift(-H) / d["close"])
    m = d["fwd"].notna() & fwd2.notna()
    fwd_err = float((d.loc[m, "fwd"] - fwd2[m]).abs().max())
    end2 = g["date"].shift(-H)
    mm = d["end"].notna() & end2.notna()
    end_match = bool((d.loc[mm, "end"] == end2[mm]).all())
    ok = end_ok and end_match and fwd_err < 1e-5
    return {"pass": ok, "end_after_date": end_ok, "end_is_row_t_plus_h": end_match, "fwd_max_abs_err": fwd_err,
            "rows": int(m.sum())}


def check_price_perturbation(n_stocks: int = 8, seed: int = SEED) -> dict:
    """Real bars; prices after day k are multiplied by a random walk. Features on days <= k must not move."""
    from src.acc.alpha import alpha_features
    from src.data.clean import clean_prices
    from src.data.nifty50 import INDEX_TICKER, MACRO_TICKERS, TICKER_SECTOR, backtest_universe
    from src.etl.store import read_prices_parquet
    from src.horizon.levels import build_all
    from src.targets.features import CANDIDATES, build_target_panel

    rng = np.random.default_rng(seed)
    names = list(rng.choice(backtest_universe(), n_stocks, replace=False))
    pq = paths.prices_parquet()
    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    bars, _ = clean_prices(read_prices_parquet(pq, tickers=names + [INDEX_TICKER], columns=cols))
    bars = bars[bars["date"] >= "2015-01-01"].reset_index(drop=True)
    macro = read_prices_parquet(pq, tickers=list(MACRO_TICKERS.values()), columns=["ticker", "date", "close"])
    macro = macro[macro["date"] >= "2015-01-01"].reset_index(drop=True)
    dates = np.array(sorted(bars["date"].unique()))
    ks = [dates[int(len(dates) * q)] for q in (0.4, 0.75)]
    sec_codes = {t: i for i, t in enumerate(sorted(set(TICKER_SECTOR.values())))}
    sector = pd.Series({t: sec_codes[s] for t, s in TICKER_SECTOR.items()})

    def feats(b: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
        _, lv = build_all(b)
        p = build_target_panel(b, m, lv)
        stocks = b[b["ticker"] != INDEX_TICKER]
        al = alpha_features(stocks, sector)
        p = p.merge(al, on=["ticker", "date"], how="left")
        return p.sort_values(["ticker", "date"]).reset_index(drop=True)

    def perturb(x: pd.DataFrame, k, price_cols) -> pd.DataFrame:
        x = x.copy()
        after = x["date"] > k
        f = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, after.sum()))), index=x.index[after])
        for c in price_cols:
            x.loc[after, c] = x.loc[after, c] * f
        if "volume" in x:
            x.loc[after, "volume"] = x.loc[after, "volume"] * rng.uniform(0.3, 3.0, after.sum())
        return x

    t0 = time.time()
    base = feats(bars, macro)
    fcols = [c for c in dict.fromkeys(CANDIDATES + A.ALPHA) if c in base and c != "sector"]
    out = {"stocks": [n.replace(".NS", "") for n in names], "features_checked": len(fcols), "cutoffs": [], "pass": True}
    for k in ks:
        alt = feats(perturb(bars, k, ["open", "high", "low", "close"]), perturb(macro, k, ["close"]))
        a = base[base["date"] <= k].set_index(["ticker", "date"])[fcols]
        b = alt[alt["date"] <= k].set_index(["ticker", "date"])[fcols].reindex(a.index)
        diff = (a.astype(float) - b.astype(float)).abs()
        both_nan = a.isna() & b.isna()
        bad = (diff > 1e-6) | (a.isna() != b.isna())
        bad = bad & ~both_nan
        moved = sorted(c for c in fcols if bad[c].any())
        # sanity: the perturbation must change features after k (else the test proves nothing)
        a2 = base[base["date"] > k].set_index(["ticker", "date"])[fcols]
        b2 = alt[alt["date"] > k].set_index(["ticker", "date"])[fcols].reindex(a2.index)
        changed_after = int(((a2.astype(float) - b2.astype(float)).abs() > 1e-6).any().sum())
        out["cutoffs"].append({"k": str(pd.Timestamp(k).date()), "features_moved_before_k": moved,
                               "features_changed_after_k": changed_after})
        out["pass"] = out["pass"] and not moved and changed_after > len(fcols) // 2
    out["seconds"] = round(time.time() - t0)
    return out


def check_news_strict() -> dict:
    """Synthetic news file (labelled SYNTHETIC): a row's news features must use only earlier dates."""
    dates = pd.bdate_range("2024-01-01", periods=40)
    df = pd.DataFrame({"ticker": "TEST.NS", "date": dates})
    news = pd.DataFrame({"ticker": "TEST.NS", "date": dates, "tone": np.arange(40, dtype=float), "articles": 5})
    with tempfile.TemporaryDirectory() as td:
        news.to_parquet(Path(td) / "news.parquet", index=False)
        orig = paths.data_dir
        paths.data_dir = lambda: Path(td)  # noqa: E731
        try:
            got = A.with_ext(df)
        finally:
            paths.data_dir = orig
    # tone on date i is i; the feature on date i must be the tone of date i-1
    expect = pd.Series(np.r_[np.nan, np.arange(39, dtype=float)])
    ok = bool(np.allclose(got["news_tone_1"].to_numpy(float)[1:], expect.to_numpy()[1:]) and np.isnan(got["news_tone_1"].iloc[0]))
    return {"pass": ok, "note": "SYNTHETIC news rows; news_tone_1 on day t equals the tone of day t-1"}


SOURCE_RULES = {
    "nse_features (delivery %, F&O OI, PCR)": "NSE publishes the day-t files after the close (about 18:00-20:00 IST); "
    "they are joined on date t and used for an entry at the t+1 open (09:15 IST): before the label starts.",
    "nse_participants (FII/DII/client index-futures positions)": "published after the day-t close; same rule.",
    "earnings (earn_in_2, days_since_earn)": "earn_in_2 looks up to 2 sessions ahead at the stored results date. "
    "SEBI LODR Reg. 29 requires the board-meeting date to be announced at least 2 working days ahead, so the "
    "date is public at decision time when the stored date equals the meeting date. WARN: the stored date is the "
    "results date from yfinance, not the intimation timestamp; a rescheduled meeting could leak. Not used by the "
    "`rank` set tested here (EXT only).",
    "news (Google News RSS + FinBERT)": "merged strictly as of the day before (tested above).",
}


# ------------------------------------------------------------------ model-based tests

def run_model_tests(df: pd.DataFrame) -> dict:
    dev = A.dev_rows(df)
    folds = folds_for(df, dev)
    pool = list(dict.fromkeys(A.CANDIDATES + A.ALPHA))
    res = {}
    t0 = time.time()
    oof, _ = A.rank_cv(dev, folds, H, pool)
    saved_f = A.hdir(H, "rank") / "oof.parquet"
    if "source_frame" in df.columns or not saved_f.exists():
        res["reproduce"] = {"skipped": "no saved OOF scores on this machine (fresh runner); runs on the development PC",
                            "pass": None}
    else:
        saved = pd.read_parquet(saved_f)
        m = saved.merge(oof, on="rid", suffixes=("_saved", "_new"))
        res["reproduce"] = {"rows": int(len(m)), "saved_rows": int(len(saved)),
                            "max_abs_diff": float((m["score_saved"] - m["score_new"]).abs().max()),
                            "corr": float(m["score_saved"].corr(m["score_new"]))}
        res["reproduce"]["pass"] = bool(len(m) == len(saved) and res["reproduce"]["max_abs_diff"] < 1e-9)
    res["baseline"] = edge(dev, oof)
    print("baseline", res["baseline"], f"{time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(SEED)

    def shuffled(tr: pd.DataFrame) -> pd.Series:
        return tr["ex"].groupby(tr["date"]).transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))

    oof_s, _ = A.rank_cv(dev, folds, H, pool, train_label=shuffled)
    e = edge(dev, oof_s)
    e["pass"] = ci_has_zero(e["ic_ci"]) and ci_has_zero(e["top5_ci"])
    res["shuffled"] = e
    print("shuffled", e, flush=True)

    lagged = dev.sort_values(["ticker", "date"]).copy()
    num = [c for c in pool if c != "sector"]
    lagged[num] = lagged.groupby("ticker")[num].shift(1)
    lagged = lagged.sort_index()
    oof_l, _ = A.rank_cv(lagged, folds, H, pool)
    e = edge(dev, oof_l)
    b = res["baseline"]
    e["ic_ratio_vs_baseline"] = e["ic_mean"] / b["ic_mean"] if b["ic_mean"] else None
    e["top5_ratio_vs_baseline"] = e["top5_gross_mean"] / b["top5_gross_mean"] if b["top5_gross_mean"] else None
    e["verdict"] = ("vanishes" if ci_has_zero(e["ic_ci"]) else
                    "shrinks" if e["ic_mean"] < b["ic_mean"] else "does not shrink")
    res["extra_lag"] = e
    print("extra_lag", e, flush=True)

    canary_dev = dev.copy()
    canary_dev["canary"] = np.random.default_rng(SEED + 1).normal(size=len(canary_dev)).astype("float32")
    oof_c, gains = A.rank_cv(canary_dev, folds, H, pool + ["canary"])
    per_fold = []
    for i, g in enumerate(gains):
        share = float(g["canary"] / g.sum()) if g.sum() > 0 else 0.0
        rank = int(list(g.index).index("canary")) + 1
        per_fold.append({"fold": i, "gain_share": share, "rank": rank, "of": len(g),
                         "selected_top": rank <= A.N_SEL, "avg_share": 1 / len(g)})
    res["canary"] = {"folds": per_fold, "pass": all(f["gain_share"] < f["avg_share"] for f in per_fold),
                     "edge_with_canary": edge(dev, oof_c)}
    print("canary", res["canary"]["folds"], flush=True)
    res["seconds"] = round(time.time() - t0)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="timestamp checks only")
    a = ap.parse_args()
    paths.setup_env()
    df = load_dev()
    out = {"h": H, "set": "rank (CANDIDATES + ALPHA)", "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git_commit": mlog.git_commit(), "timestamps": {}}
    out["timestamps"]["label_windows"] = check_label_windows(df)
    print("label windows", out["timestamps"]["label_windows"], flush=True)
    out["timestamps"]["news_strict"] = check_news_strict()
    print("news strict", out["timestamps"]["news_strict"], flush=True)
    out["timestamps"]["price_perturbation"] = check_price_perturbation()
    print("price perturbation", out["timestamps"]["price_perturbation"], flush=True)
    out["timestamps"]["source_rules"] = SOURCE_RULES
    if not a.quick:
        out.update(run_model_tests(df))
    checks = {k: v["pass"] for k, v in out["timestamps"].items() if isinstance(v, dict) and "pass" in v}
    for k in ("reproduce", "shuffled", "canary"):
        if k in out and out[k]["pass"] is not None:
            checks[k] = out[k]["pass"]
    out["checks"] = checks
    out["frame"] = "fc1 (fresh runner)" if "source_frame" in df.columns else "acc cache (development PC)"
    out["pass"] = all(checks.values())
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("leak_tests_quick.json" if a.quick else "leak_tests.json")
    A.write_json(f, out)
    mlog.log_run("audit", "leak_tests_quick" if a.quick else "leak_tests", {"h": H, "quick": a.quick},
                 {k: float(v) for k, v in checks.items()}, data=[paths.prices_parquet()], source="audit/leak_tests.py",
                 is_trial=False)
    print("CHECKS", checks, "->", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
