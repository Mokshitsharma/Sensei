"""Bot commands, approvals, paper portfolio (SYNTHETIC data; no network: Telegram is not configured)."""

import json

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def state(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSEI_STATE", str(tmp_path))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    from src.delivery import publish

    card = {"ticker": "TCS.NS", "label": "Bullish", "strength": 2, "S": 0.7, "close": 100.0, "stop": 97.0,
            "p_up": 0.41, "p_dn": 0.3, "p_tb": 0.4, "reward_risk": 0.6, "signal_date": "2026-12-01",
            "ladder": [{"h": 5, "side": "up", "k": 1.0, "price": 103.0, "p": 0.41},
                       {"h": 5, "side": "dn", "k": 1.0, "price": 97.1, "p": 0.3}],
            "reasons": ["a strong last month (supports the up case)"], "track_record_cv": {}}
    publish.write_site("calls_latest", {"asof": "2026-12-01", "stocks": [card, {**card, "ticker": "ITC.NS",
                                         "label": "Strong Bearish", "S": 0.1}]})
    return tmp_path


def test_commands(state):
    import scripts.bot as B

    st = {"watchlist": []}
    assert "TCS: Bullish" in B.handle("/stock tcs", st)
    assert "not one of" in B.handle("/stock ZZZ", st)
    assert B.handle("/watch add TCS", st) == "Watchlist: TCS" and st["watchlist"] == ["TCS.NS"]
    assert "not one of" in B.handle("/watch add ZZZ", st)
    assert "Top bullish" in B.handle("/top", st)
    assert "No calls have been scored" in B.handle("/scorecard", st)
    assert "/stock TCS" in B.handle("hello", st)
    assert "lag" in B.handle("/stock ITC", st)  # bearish wording


def test_prereg_approval_records_sha(state, tmp_path):
    import scripts.bot as B

    f = B.ROOT / "brain" / "PREREG" / "2026-11-28-label-rule.md"
    B.cmd_prereg(str(f.relative_to(B.ROOT)))
    pend = json.loads((state / "bot" / "pending.json").read_text())
    key = next(iter(pend))
    assert "approved" in B.record_decision(f"pr:a:{key}")
    appr = json.loads((state / "bot" / "approvals.json").read_text())
    assert appr[0]["sha256"] == B._sha(f) and appr[0]["decision"] == "approved"
    assert "no longer open" in B.record_decision(f"pr:a:{key}")


def test_paper_portfolio_follows_strong_bullish():
    from src.forecast.paper import START, run

    days = pd.bdate_range("2026-12-01", periods=8)  # SYNTHETIC: A rises 1%/day
    px = 100 * 1.01 ** np.arange(8)
    bars = pd.DataFrame({"ticker": "A.NS", "date": days, "open": px, "high": px * 1.001, "low": px * 0.999, "close": px})
    calls = pd.DataFrame({"signal_date": [days[0]], "ticker": ["A.NS"], "label": ["Strong Bullish"], "S": [0.9],
                          "target": [px[0] * 1.025], "stop": [px[0] * 0.95], "h": [5]})
    res = run(calls, bars, pd.DataFrame({"open": px, "close": px}, index=days))
    assert res["trades"] and res["trades"][0]["outcome"] == "target"
    assert res["stats"]["return"] > 0 and res["equity"][0]["equity"] < START  # first day pays the buy cost


def test_step_ok_rejects_exit_code_1():
    import scripts.evening as E

    assert E.step_ok(None) and E.step_ok(0) and E.step_ok(True)
    assert not E.step_ok(1) and not E.step_ok(3) and not E.step_ok(False)


def test_model_sha_ignores_line_endings(tmp_path):
    import scripts.forecast_live as L

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_bytes(b"tree\r\nleaf=1\r\n")
    b.write_bytes(b"tree\nleaf=1\n")
    assert L.model_sha(a) == L.model_sha(b)
