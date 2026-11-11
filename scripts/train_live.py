"""Train the production model bundle (models/horizon/) from all resolved data.

    python scripts/train_live.py                 # uses results/horizon/LATEST
    python scripts/train_live.py --run 20261110-140001

Per horizon: one LightGBM classifier + 10/50/90% quantile regressors trained
on every row whose label has resolved by the last bar (same settings as the
backtest). The calibrator and BUY/SELL thresholds are copied unchanged from
the backtest run's validation fit, so the deployed rule is exactly the one
that was evaluated on the held-out test period. The regime HMM is fitted on
all index returns and saved as parameters.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.clean import clean_prices, trading_calendar  # noqa: E402
from src.data.nifty50 import INDEX_TICKER, backtest_universe  # noqa: E402
from src.etl.store import DEFAULT_PARQUET_PATH, read_prices_parquet  # noqa: E402
from src.horizon.features import FEATURES, build_panel  # noqa: E402
from src.horizon.model import HorizonModel, SeqContext  # noqa: E402
from src.horizon.regime import calm_probability, fit_regime, index_log_returns  # noqa: E402
from src.utils import paths  # noqa: E402

TEST_KEYS = ["buy_precision", "buy_coverage", "base_rate", "buy_edge", "buy_precision_lo", "buy_precision_hi",
             "buy_edge_lo", "buy_edge_hi", "sell_precision", "sell_coverage", "mape", "flat_mape",
             "interval_coverage", "n_buy", "n", "start", "end"]


def main() -> int:
    paths.setup_env()  # temp files -> SENSEI_HOME/tmp
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--out", default=str(ROOT / "models" / "horizon"))
    ap.add_argument("--parquet", default=str(paths.prices_parquet()))
    ap.add_argument("--from-store", default=None, metavar="DUCKDB", help="read features from features_daily")
    args = ap.parse_args()
    runs = paths.results_dir("horizon")
    run_id = args.run or (runs / "LATEST").read_text().strip()
    run = json.loads((runs / run_id / "run.json").read_text())
    stride = run["config"]["train_stride"]
    tp_dir = runs / run_id / "tradeplan"
    tp_sum = json.loads((tp_dir / "summary.json").read_text())["horizons"] if (tp_dir / "summary.json").exists() else {}
    track = json.loads((tp_dir / "track_record.json").read_text()) if (tp_dir / "track_record.json").exists() else {}
    cost = run["config"]["cost"]

    raw = read_prices_parquet(args.parquet, tickers=backtest_universe() + [INDEX_TICKER])
    bars, _ = clean_prices(raw)
    cal = trading_calendar(bars)
    last = cal[-1]
    hs = [int(h) for h in run["horizons"]]
    if args.from_store:
        from src.horizon.feature_store import training_panel
        panel = training_panel(bars, hs, args.from_store)
    else:
        panel = build_panel(bars, horizons=hs)
    returns = index_log_returns(bars[bars.ticker == INDEX_TICKER].set_index("date")["close"])
    regime = fit_regime(returns, last)
    panel["p_calm"] = panel["date"].map(calm_probability(regime, returns)).astype("float32")
    pos = pd.Series(cal.searchsorted(panel["date"]), index=panel.index)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = {"backtest_run": run_id, "trained_through": str(last.date()), "features": FEATURES,
              "cost": cost, "regime": asdict(regime), "horizons": {},
              "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for h in hs:
        t0 = time.time()
        train = panel[panel[f"end_{h}"].notna() & (panel[f"end_{h}"] <= last) & (pos % stride == 0)]
        kind = run["horizons"][str(h)].get("model_kind", "lgbm")
        seq = None
        if kind == "tcn":
            from src.horizon.deep import NUM, sequence_index
            seq = SeqContext(panel[NUM].to_numpy(np.float32), sequence_index(panel))
        m = HorizonModel(horizon=h, cost=cost, kind=kind).fit(train, seq)
        m.save(out)
        r = run["horizons"][str(h)]
        bundle["horizons"][str(h)] = {
            "rule": r["rule"], "calibrator": r["calibrator"], "split": r["split"],
            "test": {k: r["test"].get(k) for k in TEST_KEYS} if r["test"] else {},
            "validation": {k: r["validation"].get(k) for k in TEST_KEYS},
            "train_meta": m.meta,
            "conformal": (r.get("intervals") or {}).get("conformal"),
            "tradeplan": {k: (tp_sum.get(str(h)) or {}).get(k) for k in ("rr_min", "band_edges", "sell_calibrator")}
            if tp_sum.get(str(h)) else None,
            "track_record": track.get(str(h), {}),
        }
        print(f"h={h} ({kind}): {len(train)} rows, {time.time() - t0:.0f}s")
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2, default=str))
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"wrote {out} ({size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
