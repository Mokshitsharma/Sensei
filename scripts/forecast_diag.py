"""Why L1 (fc1) differs from the old h5 `rank` V2: simulator vs. data vs. retrained model.

    python scripts/forecast_diag.py    # writes SENSEI_HOME/results/forecast/score_stability.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import scripts.rank_sim as RS  # noqa: E402
from src.forecast import frame as F  # noqa: E402
from src.forecast import levers as LV  # noqa: E402
from src.utils import paths  # noqa: E402


def main() -> int:
    old = RS.load(5, "rank")
    out = {}
    s = RS.stats(RS.simulate(old, 5, buffer=15, gate=None), 5)
    out["old_scores_old_data_rank_sim"] = {"mean": s["mean"], "t": s["t_stat"]}
    o2 = old.rename(columns={"gap": "gap_next"}).assign(sigma=0.02, stop_dist=0.05, **{"tbo_1.0": 0.0})
    s = LV.stats(LV.simulate(o2, 5, buffer=15), 5)
    out["old_scores_old_data_levers_sim"] = {"mean": s["mean"], "t": s["t_stat"]}
    f = F.dev_rows(F.frame(5))
    oof = pd.read_parquet(paths.results_dir("forecast") / "h5" / "rank_oof.parquet")
    new = f[["rid", "date", "ticker", "fwd", "gap_next"]].merge(oof[["rid", "score"]], on="rid")
    s = RS.stats(RS.simulate(new.rename(columns={"gap_next": "gap"}), 5, buffer=15, gate=None), 5)
    out["new_scores_new_data"] = {"mean": s["mean"], "t": s["t_stat"]}
    c = f[["date", "ticker", "fwd", "gap_next"]].merge(old[["date", "ticker", "score"]], on=["date", "ticker"])
    s = RS.stats(RS.simulate(c.rename(columns={"gap_next": "gap"}), 5, buffer=15, gate=None), 5)
    out["old_scores_new_data"] = {"mean": s["mean"], "t": s["t_stat"]}
    m = old[["date", "ticker", "score"]].merge(new[["date", "ticker", "score"]], on=["date", "ticker"], suffixes=("_old", "_new"))
    daily = m.groupby("date").apply(lambda g: g["score_old"].rank().corr(g["score_new"].rank()))
    top = m.groupby("date").apply(lambda g: len(set(g.nlargest(5, "score_old")["ticker"])
                                                & set(g.nlargest(5, "score_new")["ticker"])) / 5)
    out["scores"] = {"rows": int(len(m)), "pooled_corr": float(m["score_old"].corr(m["score_new"])),
                     "daily_rank_corr": float(daily.mean()), "top5_overlap": float(top.mean())}
    # reward:risk of the frozen 1-week setup on the newest bars: (1σ√5 target) / (1.0·ATR14·√5 stop)
    import numpy as np

    from src.forecast.labels import atr14

    p = F.panel()
    last = p["date"].max()
    h = p[p["date"] > last - pd.Timedelta(days=40)].sort_values(["ticker", "date"])
    h["atr"] = h.groupby("ticker", group_keys=False).apply(atr14)
    t = h[h["date"] == last]
    rr = (np.exp(t["sigma"] * np.sqrt(5)) - 1) / (t["atr"] * np.sqrt(5) / t["close"])
    out["reward_risk_h5"] = {"date": str(last.date()), "median": float(rr.median()), "min": float(rr.min()),
                             "max": float(rr.max()), "stocks": int(rr.notna().sum())}
    (paths.results_dir("forecast") / "score_stability.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
