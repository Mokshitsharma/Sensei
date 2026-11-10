"""Nightly refresh end to end on SYNTHETIC data with a tiny bundle:
DuckDB signals, signals.json and static JSON agree; levels/features are
incremental; R:R gate turns weak plans into HOLD."""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from src.horizon.features import build_panel
from src.horizon.model import HorizonModel
from src.horizon.regime import fit_regime, index_log_returns
from tests.test_horizon_leakage import synthetic_bars

H = 21


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("nightly")
    bars = synthetic_bars()
    raw = bars.drop(columns=["filled"]).assign(source="t", ingested_at=pd.Timestamp("2020-01-01"))
    raw.to_parquet(root / "prices.parquet")
    panel = build_panel(bars, horizons=[H]).assign(p_calm=0.5)
    m = HorizonModel(horizon=H, cost=0.005).fit(panel.dropna(subset=[f"fwd_{H}"]).iloc[::3])
    bdir = root / "bundle"
    m.save(bdir)
    idx = bars[bars.ticker == "^NSEI"].set_index("date")["close"]
    reg = fit_regime(index_log_returns(idx), idx.index.max())
    rule = {"horizon": H, "buy_threshold": 0.3, "sell_threshold": -1.0, "use_regime": False,
            "buy_target_met": True, "sell_target_met": False, "val_buy_precision": 0.8, "val_buy_coverage": 0.5,
            "val_sell_precision": float("nan"), "val_sell_coverage": 0.0, "val_base_rate": 0.5}
    (bdir / "bundle.json").write_text(json.dumps({
        "backtest_run": "synthetic", "trained_through": "x", "regime": dataclasses.asdict(reg),
        "horizons": {str(H): {"rule": rule, "calibrator": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
                              "conformal": {"e50": 0.01, "e80": 0.0, "n_val": 10},
                              "tradeplan": {"rr_min": 1.5, "band_edges": {"high": 0.75, "medium": 0.6},
                                            "sell_calibrator": None},
                              "split": {"mode": "held_out_test"}, "test": {}}}}))
    mp = pytest.MonkeyPatch()
    for k, v in {"SENSEI_BUNDLE_DIR": bdir, "SENSEI_STATE_DIR": root / "state", "SENSEI_STATIC_DIR": root / "static",
                 "SENSEI_PRICES_PARQUET": root / "prices.parquet", "SENSEI_PRICE_SOURCE": "warehouse",
                 "SENSEI_TICKERS": "AAA.NS,BBB.NS"}.items():
        mp.setenv(k, str(v))
    from api import horizon_service
    from src.horizon.live import load_bundle
    load_bundle.cache_clear()
    yield root, horizon_service
    mp.undo()
    load_bundle.cache_clear()


def test_refresh_writes_db_json_and_static_consistently(env):
    root, hs = env
    out = hs.refresh_signals()
    assert {r["ticker"] for r in out["rows"]} == {"AAA.NS", "BBB.NS"}
    from src.etl import serving_store as ss
    con = ss.connect(hs.serving_db())
    db = ss.latest_signals(con).set_index(["ticker", "horizon"])
    con.close()
    for t in ("AAA.NS", "BBB.NS"):
        static = json.loads((root / "static" / "signals" / f"{t}.json").read_text())
        h = static["tickers"][0]["horizons"][0]
        assert h["probability"] == pytest.approx(db.loc[(t, H), "p_up"], abs=1e-6)
        assert h["signal"] == db.loc[(t, H), "signal"]
        assert h["price_low"] == pytest.approx(db.loc[(t, H), "p10"], rel=1e-6)
        assert h["band50_low"] < h["band50_high"]
        if h["model_signal"] in ("BUY", "SELL") and h["plan"] and h["plan"]["rr"] < 1.5:
            assert h["signal"] == "HOLD" and h["held_reason"]


def test_second_refresh_is_incremental(env):
    _, hs = env
    from src.etl import serving_store as ss
    hs.refresh_signals()
    con = ss.connect(hs.serving_db())
    n_feat = con.execute("SELECT count(*) FROM features_daily").fetchone()[0]
    meta = con.execute("SELECT ticker, n_bars FROM levels_meta ORDER BY ticker").fetchall()
    con.close()
    hs.refresh_signals()  # same data: nothing new to append or step
    con = ss.connect(hs.serving_db())
    assert con.execute("SELECT count(*) FROM features_daily").fetchone()[0] == n_feat
    assert con.execute("SELECT ticker, n_bars FROM levels_meta ORDER BY ticker").fetchall() == meta
    con.close()
