"""Call store, scoring and drift check (SYNTHETIC data, labelled as such)."""

import numpy as np
import pandas as pd

from src.forecast import calls, signals


def path(rows):
    return pd.DataFrame([{"date": pd.Timestamp("2026-12-01") + pd.Timedelta(days=i), "open": o, "high": h,
                          "low": lo, "close": c} for i, (o, h, lo, c) in enumerate(rows)])


def test_score_trade_rules():
    # SYNTHETIC paths; signal close 100, target 104, stop 97
    assert calls.score_trade(path([(100, 101, 99, 100), (101, 104.5, 100, 104)]), 100, 104, 97)["outcome"] == "target"
    assert calls.score_trade(path([(100, 105, 96, 100)]), 100, 104, 97)["outcome"] == "stop"  # both: stop
    assert calls.score_trade(path([(105, 106, 104, 105)]), 100, 104, 97)["exit_px"] == 105  # gap past target
    assert calls.score_trade(path([(100, 101, 99, 100.5)] * 3), 100, 104, 97)["outcome"] == "timeout"


def test_save_refuses_second_run_and_scores(tmp_path):
    con = calls.connect(tmp_path / "t.duckdb")
    row = {"signal_date": pd.Timestamp("2026-12-01").date(), "ticker": "TCS.NS", "h": 2, "label": "Bullish", "strength": 2,
           "S": 0.65, "close": 100.0, "target": 104.0, "stop": 97.0, "down_level": 96.0, "p_up": 0.4, "p_dn": 0.3,
           "p_tb": 0.38, "reward_risk": 1.33, "ladder": "[]", "reasons": "[]", "track": "{}", "model_id": "x",
           "logged_at": pd.Timestamp("2026-12-01 13:00")}
    assert calls.save_calls(con, pd.DataFrame([row])) == 1
    assert calls.save_calls(con, pd.DataFrame([row])) == 0
    bars = path([(100, 101, 99, 100), (101, 104.5, 100, 104), (104, 105, 103, 104)]).assign(ticker="TCS.NS")
    bars["date"] = pd.to_datetime(["2026-12-02", "2026-12-03", "2026-12-04"])
    assert calls.score_matured(con, bars) == 1
    s = con.execute("SELECT outcome, net FROM scores").fetchone()
    assert s[0] == "target" and abs(s[1] - (np.log(104 / 100) - 0.003)) < 1e-9
    assert calls.score_matured(con, bars) == 0


def test_psi_flags_shift():
    rng = np.random.default_rng(0)
    a = rng.beta(2, 5, 5000)
    assert calls.psi(a, rng.beta(2, 5, 5000)) < 0.05
    assert calls.psi(a, rng.beta(5, 2, 5000)) > 0.25


def test_label_rule_bands_and_gate():
    rng = np.random.default_rng(1)  # SYNTHETIC
    d = pd.DataFrame({"date": pd.Timestamp("2026-12-01"), "ticker": [f"T{i}" for i in range(50)],
                      "score": rng.normal(size=50), "p_up_1.0": rng.uniform(0.2, 0.5, 50),
                      "p_dn_1.0": rng.uniform(0.2, 0.5, 50), "p_tb_1.0": rng.uniform(0.2, 0.5, 50)})
    out = signals.apply_rule(d)
    bull = out["label"].str.contains("Bullish")
    bear = out["label"].str.contains("Bearish")
    assert (out.loc[bull, "p_up_1.0"] > out.loc[bull, "p_dn_1.0"]).all()
    assert (out.loc[bear, "p_dn_1.0"] > out.loc[bear, "p_up_1.0"]).all()
    assert out["strength"].between(1, 5).all()
    assert (out.loc[out["label"] == "Strong Bullish", "S"] >= 0.8).all()


def test_spread_by_fold_marks_only_the_last_period_as_past_only():
    from scripts.forecast_live import spread_by_fold

    rows = [{"date": d, "fold": f, "label": lab, "ex": ex} for f, start, up in ((0, "2010-01-04", 0.01), (1, "2020-01-06", 0.0))
            for d in pd.bdate_range(start, periods=5) for lab, ex in (("Strong Bullish", up), ("Strong Bearish", 0.0))]
    a, b = spread_by_fold(pd.DataFrame(rows))["folds"]
    assert (round(a["spread_mean"], 6), b["spread_mean"], a["days"]) == (0.01, 0.0, 5)
    assert (a["trained_only_on_the_past"], b["trained_only_on_the_past"]) == (False, True)
