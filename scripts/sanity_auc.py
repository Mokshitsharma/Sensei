"""Sanity checks for a horizon whose validation AUC is below 0.5.

    python scripts/sanity_auc.py --run results/horizon/run-b --horizon 63

1. Label alignment: 5 random validation rows, label recomputed from the raw
   cleaned bars (close[t+h] / close[t] - 1 > cost, features at t).
2. Sign: AUC of p and of 1 - p.
3. AUC per calendar year (validation and test).
4. Single-feature baselines: AUC of momentum / relative strength and their
   negations, on the same rows.
Writes results/horizon/sanity_h<h>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.data.clean import clean_prices  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import read_prices_parquet  # noqa: E402
from src.horizon.features import build_panel  # noqa: E402

FEATS = ["ret_21", "ret_63", "ret_252", "rel_63", "dist_52w_high", "rank_ret_63"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--horizon", type=int, required=True)
    args = ap.parse_args()
    h, run = args.horizon, Path(args.run)
    cost = json.loads((run / "meta.json").read_text())["config"]["cost"]
    lc = np.log1p(cost)
    p = pd.read_parquet(run / "predictions" / f"h{h}.parquet")
    p["period"] = p["period"].astype(str)
    out = {"horizon": h, "run": run.name}

    bars, _ = clean_prices(read_prices_parquet(paths.prices_parquet(),
                                               tickers=backtest_universe() + [INDEX_TICKER],
                                               columns=["ticker", "date", "open", "high", "low", "close", "volume"]))
    by = {t: g.reset_index(drop=True) for t, g in bars.groupby("ticker")}

    # 1. label alignment, recomputed independently from the bars
    val = p[(p.period == "validation") & p.fwd.notna()]
    rows = []
    for r in val.sample(5, random_state=1).itertuples():
        g = by[r.ticker]
        i = int(g.index[g["date"] == r.date][0])
        c0, c1, d1 = float(g.at[i, "close"]), float(g.at[i + h, "close"]), g.at[i + h, "date"]
        rows.append({"ticker": r.ticker, "t": str(r.date.date()), "close_t": round(c0, 2),
                     "t_plus_h": str(d1.date()), "close_t_plus_h": round(c1, 2), "stored_end": str(pd.Timestamp(r.end).date()),
                     "return": round(c1 / c0 - 1, 4), "stored_fwd_as_return": round(float(np.expm1(r.fwd)), 4),
                     "label_recomputed": bool(c1 / c0 - 1 > cost), "label_stored": bool(r.fwd > lc),
                     "p_raw": round(float(r.p_raw), 3)})
    out["alignment_rows"] = rows
    out["alignment_ok"] = all(r["t_plus_h"] == r["stored_end"] and r["label_recomputed"] == r["label_stored"]
                              and abs(r["return"] - r["stored_fwd_as_return"]) < 1e-4 for r in rows)

    # 2. sign
    y = (val.fwd > lc).to_numpy()
    out["auc_p"] = float(roc_auc_score(y, val.p_raw))
    out["auc_1_minus_p"] = float(roc_auc_score(y, 1 - val.p_raw))

    # 3. per year
    out["auc_by_year"] = {}
    for per in ("validation", "test"):
        d = p[(p.period == per) & p.fwd.notna()]
        out["auc_by_year"][per] = {
            int(yr): {"auc": round(float(roc_auc_score(g.fwd > lc, g.p_raw)), 4), "n": int(len(g)),
                      "base_rate": round(float((g.fwd > lc).mean()), 3)}
            for yr, g in d.groupby(d.date.dt.year) if (g.fwd > lc).nunique() == 2}

    # 4. single features on the same rows
    panel = build_panel(bars, horizons=[])[["ticker", "date", *FEATS]]
    out["single_feature_auc"] = {}
    for per in ("validation", "test"):
        d = p[(p.period == per) & p.fwd.notna()].merge(panel, on=["ticker", "date"], how="left").dropna(subset=FEATS)
        yy = (d.fwd > lc).to_numpy()
        out["single_feature_auc"][per] = {
            "model": round(float(roc_auc_score(yy, d.p_raw)), 4),
            **{f: round(float(roc_auc_score(yy, d[f])), 4) for f in FEATS},
            **{f"-{f}": round(float(roc_auc_score(yy, -d[f])), 4) for f in FEATS}}
    dest = paths.results_dir("horizon") / f"sanity_h{h}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
