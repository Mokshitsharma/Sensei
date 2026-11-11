"""Do support/resistance features help? Validation-window ablation.

Same split as scripts/ablation_deep.py (train on labels resolved before the
validation window, score the validation window; the test window is never
used). LightGBM with the base features vs base + LEVEL_FEATURES
(src/horizon/levels.py, point-in-time). Keep the level features only if
validation AUC improves on most horizons and on average.

    python scripts/ablation_levels.py --horizons 21,63,252
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import paths  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.backtest.horizon_engine import EngineConfig, RegimeCache  # noqa: E402
from src.data.clean import clean_prices, trading_calendar  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import CATEGORICAL, FEATURES, build_panel  # noqa: E402
from src.horizon.levels import LEVEL_FEATURES, build_all  # noqa: E402
from src.horizon.model import BASE_PARAMS, N_TREES_CLF  # noqa: E402
from src.horizon.regime import index_log_returns  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="21,63,252")
    ap.add_argument("--out", default=str(paths.results_dir("horizon") / "ablation_levels.json"))
    args = ap.parse_args()
    hs = [int(x) for x in args.horizons.split(",")]
    cfg = EngineConfig()
    bars, _ = clean_prices(read_prices_parquet(paths.prices_parquet(), tickers=backtest_universe() + [INDEX_TICKER],
                                               columns=["ticker", "date", "open", "high", "low", "close", "volume"]))
    cal = trading_calendar(bars)
    panel = build_panel(bars, horizons=hs)
    _, lvl = build_all(bars)
    panel = panel.merge(lvl[["ticker", "date", *LEVEL_FEATURES]], on=["ticker", "date"], how="left")
    rc = RegimeCache(index_log_returns(bars[bars.ticker == INDEX_TICKER].set_index("date")["close"]))
    pos = cal.searchsorted(panel["date"])
    lc = np.log1p(cfg.cost)
    res = {}
    for h in hs:
        known = panel[f"fwd_{h}"].notna().to_numpy()
        last_known = int(pos[known].max())
        val_end = last_known - cfg.test_days - h
        val_start = val_end - cfg.val_days + 1
        V0 = cal[val_start]
        _, p_calm = rc.probs(V0)
        panel["p_calm"] = panel["date"].map(p_calm).astype("float32")
        tr = known & (panel[f"end_{h}"] <= V0).to_numpy() & (pos % cfg.train_stride == 0)
        ev = known & (pos >= val_start) & (pos <= val_end)
        y = (panel[f"fwd_{h}"] > lc).astype(int).to_numpy()
        out = {"val_start": str(V0.date()), "val_end": str(cal[val_end].date())}
        for name, feats in (("base", FEATURES), ("with_levels", FEATURES + LEVEL_FEATURES)):
            m = lgb.LGBMClassifier(objective="binary", n_estimators=N_TREES_CLF, **BASE_PARAMS)
            m.fit(panel.loc[tr, feats], y[tr], categorical_feature=CATEGORICAL)
            out[name] = float(roc_auc_score(y[ev], m.predict_proba(panel.loc[ev, feats])[:, 1]))
        out["delta"] = out["with_levels"] - out["base"]
        res[str(h)] = out
        print(h, json.dumps(out))
    deltas = [r["delta"] for r in res.values()]
    res["keep_level_features"] = bool(np.mean(deltas) > 0 and sum(d > 0 for d in deltas) > len(deltas) / 2)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("keep:", res["keep_level_features"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
