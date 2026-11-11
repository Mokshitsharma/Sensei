"""Horizon signal + backtest endpoints on the lean app (SYNTHETIC run, offline)."""

import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

from src.backtest.horizon_engine import assign_periods, calibrate_and_tune
from src.backtest.horizon_metrics import horizon_metrics, precision_coverage_curve
from src.horizon.features import HORIZON_LABELS
from tests.test_horizon_leakage import CFG, H, run, synthetic_bars


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("bt")
    cal, _, preds, folds = run(synthetic_bars())
    preds, split = assign_periods(preds, cal, H, CFG)
    preds, calib, rule = calibrate_and_tune(preds, H, CFG)
    grid = preds[preds.is_cutoff]
    test = grid[grid.period == "test"]
    run_json = {
        "run_id": "synthetic", "finished_at": "now", "config": dataclasses.asdict(CFG),
        "data": {"n_stocks": 4},
        "horizons": {str(H): {"label": HORIZON_LABELS[H], "split": dataclasses.asdict(split),
                              "rule": rule.to_dict(), "calibrator": dataclasses.asdict(calib),
                              "validation": horizon_metrics(grid[grid.period == "validation"], H, CFG.cost, 10),
                              "test": horizon_metrics(test, H, CFG.cost, 10),
                              "curve_validation": [], "curve_test": precision_coverage_curve(test, CFG.cost),
                              "folds": [dataclasses.asdict(f) for f in folds]}},
    }
    (d / "run.json").write_text(json.dumps(run_json, default=str))
    preds.to_parquet(d / "predictions.parquet")
    state = tmp_path_factory.mktemp("state")
    (state / "signals.json").write_text(json.dumps({
        "generated_at": "2026-11-10T16:30:00+05:30", "as_of": "2026-11-10", "disclaimer": "x",
        "rows": [{"ticker": "AAA.NS", "as_of": "2026-11-10", "close": 100.0, "horizon": H, "label": "1M",
                  "probability": 0.61, "signal": "HOLD", "price_low": 90, "price_mid": 101, "price_high": 112}]}))
    mp = pytest.MonkeyPatch()
    mp.setenv("SENSEI_BACKTEST_DIR", str(d))
    mp.setenv("SENSEI_STATE_DIR", str(state))
    mp.setenv("SENSEI_LIVE_REFRESH", "0")
    mp.setenv("SENSEI_PUBLIC_SIGNALS", "1")  # the old static demo serves signals openly
    from api import horizon_service
    horizon_service._run_json.cache_clear()
    horizon_service._predictions.cache_clear()
    from api.lean import app
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health_reports_signal_date(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["signals_as_of"] == "2026-11-10"


def test_signals_grouped_by_ticker(client):
    r = client.get("/api/v2/signals").json()
    assert r["tickers"][0]["ticker"] == "AAA.NS"
    assert r["tickers"][0]["horizons"][0]["probability"] == 0.61
    assert client.get("/api/v2/signals/ZZZ.NS").status_code == 404
    assert client.get("/api/v2/signals/bad;ticker").status_code == 400


def test_results_pair_precision_with_base_rate_and_period(client):
    r = client.get("/api/backtest/results").json()
    t = r["horizons"][str(H)]["test"]
    for k in ("buy_precision", "buy_coverage", "base_rate", "start", "end"):
        assert k in t
    d = client.get(f"/api/backtest/results/{H}").json()
    assert d["n_refits"] >= 5 and "curve_test" in d
    assert client.get("/api/backtest/results/999").status_code == 404


def test_series_and_replay(client):
    s = client.get("/api/backtest/series", params={"ticker": "AAA.NS", "horizon": H}).json()
    assert len(s["rows"]) > 10 and {"pred_price", "price_lo", "price_hi", "actual_price"} <= set(s["rows"][0])
    r = client.get("/api/backtest/replay", params={"ticker": "AAA.NS", "date": "2015-06-01"}).json()
    assert r["date"] <= "2015-06-01" and len(r["rows"]) == 1
    assert client.get("/api/backtest/replay", params={"ticker": "AAA.NS", "date": "June"}).status_code == 400


def test_backtest_run_is_disabled_by_default(client):
    assert client.post("/api/backtest/run").status_code == 403


def test_cache_hit_miss_etag_and_304(client):
    from api.http_cache import CACHE
    CACHE.clear()
    r1 = client.get("/api/backtest/results")
    r2 = client.get("/api/backtest/results")
    assert (CACHE.misses, CACHE.hits) == (1, 1)
    assert r1.headers["etag"] == r2.headers["etag"] and "max-age=" in r1.headers["cache-control"]
    r3 = client.get("/api/backtest/results", headers={"If-None-Match": r1.headers["etag"]})
    assert r3.status_code == 304 and r3.content == b""


def test_cache_invalidates_when_new_signals_land(client):
    import os
    import time
    from api import horizon_service
    from api.http_cache import CACHE
    CACHE.clear()
    a = client.get("/api/v2/signals")
    p = horizon_service.state_dir() / "signals.json"
    d = json.loads(p.read_text())
    d["generated_at"] = "2026-11-11T16:30:00+05:30"
    d["rows"][0]["probability"] = 0.42
    p.write_text(json.dumps(d))
    os.utime(p, (time.time() + 5, time.time() + 5))  # new mtime -> reloaded
    b = client.get("/api/v2/signals")
    assert b.json()["tickers"][0]["horizons"][0]["probability"] == 0.42
    assert a.headers["etag"] != b.headers["etag"] and CACHE.misses == 2


def test_gzip_on_large_responses(client):
    r = client.get(f"/api/backtest/results/{H}", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("content-encoding") == "gzip"


def test_lean_api_does_not_import_torch():
    import subprocess
    import sys
    code = "import sys, api.lean, api.horizon_service; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "SENSEI_LIVE_REFRESH": "0"})
    assert out.stdout.strip().endswith("False"), out.stderr[-500:]


def test_responses_are_strict_json_without_nan(client):
    """NaN metrics (e.g. SELL precision with no SELLs) must reach browsers as null."""
    import json as _json
    for path in ("/api/backtest/results", f"/api/backtest/results/{H}", "/api/v2/signals"):
        body = client.get(path).text
        _json.loads(body, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_signals_are_not_public_by_default(client, monkeypatch):
    # In the app, current signals are predictions: locked behind POST /api/unlock.
    monkeypatch.delenv("SENSEI_PUBLIC_SIGNALS")
    assert client.get("/api/v2/signals").status_code == 404
    assert client.get("/api/v2/signals/AAA.NS").status_code == 404
