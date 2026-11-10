"""Known-answer tests for the voting score, thresholds and the report."""

import pytest

from src.pipeline.decision_engine import make_final_decision

BULL = {"ml_prob_up": 0.7, "lstm_return": 0.01, "tcn_return": 0.02, "regime": "BULL"}
BEAR = {"ml_prob_up": 0.3, "lstm_return": -0.01, "tcn_return": -0.02, "regime": "BEAR"}
REPORT_KEYS = {"headline", "trend", "momentum", "volatility", "ai_models", "shap_story", "news", "summary"}


def test_all_bullish_scores_max_and_buys():
    d = make_final_decision(BULL, news_sentiment=0.5, company="Acme")
    # ML +1, LSTM +1, TCN +0.5, BULL +1; news is info only
    assert d["score"] == pytest.approx(3.5)
    assert d["action"] == "BUY"
    assert d["confidence"] == 1.0  # clipped at 1


def test_all_bearish_scores_and_sells():
    d = make_final_decision(BEAR, news_sentiment=-0.5)
    # ML -1, LSTM -1, TCN 0, BEAR -1; news is info only
    assert d["score"] == pytest.approx(-3.0)
    assert d["action"] == "SELL"
    assert d["confidence"] == pytest.approx(3.0 / 3.5)


@pytest.mark.parametrize("sig,news,score,action", [
    # neutral ML, LSTM<=0 counts -1, TCN<=0 adds 0, neutral regime
    ({"ml_prob_up": 0.5, "lstm_return": 0.0, "tcn_return": 0.0}, 0.0, -1.0, "HOLD"),
    # exactly +2 is a BUY (>= threshold)
    ({"ml_prob_up": 0.61, "lstm_return": 0.001, "tcn_return": -0.1, "regime": "NEUTRAL"}, 0.0, 2.0, "BUY"),
    # exactly -2 is a SELL
    ({"ml_prob_up": 0.39, "lstm_return": -0.001, "regime": "NEUTRAL"}, 0.0, -2.0, "SELL"),
    # 1.5 stays HOLD
    ({"ml_prob_up": 0.5, "lstm_return": 0.01, "tcn_return": 0.01}, 0.0, 1.5, "HOLD"),
    # news never votes, even when strongly positive or negative
    ({"ml_prob_up": 0.5, "lstm_return": 0.01}, 0.9, 1.0, "HOLD"),
    ({"ml_prob_up": 0.61, "lstm_return": 0.01}, -0.9, 2.0, "BUY"),
])
def test_score_thresholds(sig, news, score, action):
    d = make_final_decision(sig, news_sentiment=news)
    assert d["score"] == pytest.approx(score)
    assert d["action"] == action
    assert d["confidence"] == pytest.approx(min(abs(score) / 3.5, 1))


def test_report_has_every_section_and_names_company():
    d = make_final_decision(BULL, news_sentiment=0.5, company="Acme Ltd",
                            feature_values={"rsi_norm": 0.72, "ema_spread": 0.01, "atr_pct": 0.02})
    assert set(d["narrative"]) == REPORT_KEYS
    assert all(isinstance(v, str) and v for v in d["narrative"].values())
    assert "Acme Ltd" in d["narrative"]["headline"]
    assert "BUY" in d["narrative"]["headline"].upper()
    assert "SHAP" in d["narrative"]["shap_story"]  # no SHAP passed -> explicit "unavailable"
    assert d["explanation"].count("|") == 4  # four voters + news info line


def test_missing_signals_use_neutral_defaults():
    d = make_final_decision({}, news_sentiment=0.0)
    assert d["action"] == "HOLD"
    assert set(d["narrative"]) == REPORT_KEYS


def test_ppo_action_is_ignored():
    with_ppo = make_final_decision({**BULL, "ppo_action": 2}, news_sentiment=0.0)
    assert with_ppo["score"] == make_final_decision(BULL, news_sentiment=0.0)["score"]
