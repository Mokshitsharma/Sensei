"""Live inference for the per-horizon models.

A model bundle (models/horizon/) holds, per horizon, the LightGBM text
models, the validation-fitted calibrator and signal rule, plus the regime
HMM's parameters. Nothing is refitted at request time: the regime is the
saved HMM applied with a forward filter, and the models are loaded once per
process.

`latest_signals(bars)` turns cleaned bars (stocks + ^NSEI, at least ~2 years
per stock) into one row per (ticker, horizon) for the most recent date.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.nifty50 import INDEX_TICKER
from src.horizon.features import HORIZON_LABELS, build_panel
from src.horizon.model import HorizonModel, SeqContext
from src.horizon.regime import RegimeParams, calm_probability, index_log_returns
from src.horizon.signal import Calibrator, SignalRule

DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / "models" / "horizon"


@functools.lru_cache(maxsize=4)
def load_bundle(directory: str = str(DEFAULT_BUNDLE)) -> dict:
    d = Path(directory)
    meta = json.loads((d / "bundle.json").read_text())
    horizons = {}
    for h_str, spec in meta["horizons"].items():
        h = int(h_str)
        horizons[h] = {
            "model": HorizonModel.load(d, h),
            "calibrator": Calibrator(**spec["calibrator"]),
            "rule": SignalRule(**spec["rule"]),
            "test": spec.get("test", {}),
            "split": spec.get("split", {}),
        }
    return {"meta": meta, "regime": RegimeParams(**meta["regime"]), "horizons": horizons}


def latest_signals(bars: pd.DataFrame, bundle: dict | None = None, as_of: str | None = None) -> pd.DataFrame:
    bundle = bundle or load_bundle()
    hs = sorted(bundle["horizons"])
    panel = build_panel(bars, horizons=hs)
    idx = bars[bars["ticker"] == INDEX_TICKER].set_index("date")["close"]
    p_calm = calm_probability(bundle["regime"], index_log_returns(idx))
    panel["p_calm"] = panel["date"].map(p_calm).astype("float32")
    if as_of is not None:
        panel = panel[panel["date"] <= pd.Timestamp(as_of)]
    panel = panel.reset_index(drop=True)
    latest = panel.loc[panel.groupby("ticker")["date"].idxmax()]  # keeps panel row positions (TCN windows)
    seq = None
    if any(bundle["horizons"][h]["model"].kind == "tcn" for h in hs):
        from src.horizon.deep import NUM, sequence_index
        seq = SeqContext(panel[NUM].to_numpy(np.float32), sequence_index(panel))

    rows = []
    for h in hs:
        spec = bundle["horizons"][h]
        pred = spec["model"].predict(latest, seq)
        p_cal = spec["calibrator"](pred["p_raw"])
        sig = spec["rule"].decide(p_cal, latest["p_calm"], latest["idx_ret_63"])
        t = spec.get("test") or {}
        for i in range(len(latest)):
            close = float(latest["close"].iloc[i])
            rows.append({
                "ticker": latest["ticker"].iloc[i],
                "as_of": str(latest["date"].iloc[i].date()),
                "horizon": h, "label": HORIZON_LABELS.get(h, str(h)),
                "target_date_est": str((latest["date"].iloc[i] + pd.offsets.BDay(h)).date()),
                "close": close,
                "probability": float(p_cal[i]),
                "signal": str(sig[i]),
                "price_low": close * float(np.exp(pred["q10"].iloc[i])),
                "price_mid": close * float(np.exp(pred["q50"].iloc[i])),
                "price_high": close * float(np.exp(pred["q90"].iloc[i])),
                "buy_threshold": spec["rule"].buy_threshold,
                "regime_calm_prob": float(latest["p_calm"].iloc[i]),
                # the backtest's held-out evidence for this horizon, shown next to every signal
                "evidence_mode": (spec.get("split") or {}).get("mode"),
                "evidence_buy_precision": t.get("buy_precision"),
                "evidence_buy_coverage": t.get("buy_coverage"),
                "evidence_base_rate": t.get("base_rate"),
                "evidence_period": f"{(spec.get('split') or {}).get('test_start')} to {(spec.get('split') or {}).get('test_end')}",
            })
    return pd.DataFrame(rows)


PRIMARY_HORIZON = 21  # the legacy single-signal views show the 1-month call

_FEATURE_TEXT = {
    "ret_252": "1-year return", "ret_126": "6-month return", "ret_63": "3-month return", "ret_21": "1-month return",
    "ret_10": "2-week return", "ret_5": "1-week return", "vol_21": "1-month volatility", "vol_63": "3-month volatility",
    "atr_pct": "average daily range", "rsi_14": "RSI", "macd_hist_pct": "MACD histogram",
    "dist_ema20": "distance from 20-day EMA", "dist_ema50": "distance from 50-day EMA",
    "dist_sma200": "distance from 200-day average", "dist_52w_high": "distance from 52-week high",
    "dist_52w_low": "distance from 52-week low", "drawdown_504": "drawdown from 2-year high",
    "volume_z": "volume vs normal", "rel_63": "3-month return vs Nifty", "rel_252": "1-year return vs Nifty",
    "rank_ret_21": "1-month return rank", "rank_ret_63": "3-month return rank", "rank_ret_252": "1-year return rank",
    "idx_ret_21": "Nifty 1-month return", "idx_ret_63": "Nifty 3-month return", "idx_ret_252": "Nifty 1-year return",
    "idx_vol_21": "Nifty volatility", "idx_dist_sma200": "Nifty vs its 200-day average",
    "p_calm": "market regime", "sector": "sector",
}


def ticker_snapshot(ticker: str, stock_prices: pd.DataFrame, index_prices: pd.DataFrame,
                    bundle: dict | None = None) -> dict:
    """Everything the legacy /analysis view needs for one ticker: every
    horizon's signal, the 1-month call's probability, the regime, raw
    feature values and per-feature contributions (LightGBM's built-in TreeSHAP)."""
    from src.data.clean import clean_prices
    from src.horizon.features import FEATURES

    bundle = bundle or load_bundle()
    cols = ["date", "open", "high", "low", "close", "volume"]
    raw = pd.concat([stock_prices[cols].assign(ticker=ticker), index_prices[cols].assign(ticker=INDEX_TICKER)])
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None).dt.normalize()
    bars, _ = clean_prices(raw.dropna(subset=["close"]))
    rows = latest_signals(bars, bundle)
    if rows.empty:
        raise ValueError(f"not enough history to score {ticker}")

    hs = sorted(bundle["horizons"])
    panel = build_panel(bars, horizons=hs)
    idx = bars[bars["ticker"] == INDEX_TICKER].set_index("date")["close"]
    panel["p_calm"] = panel["date"].map(calm_probability(bundle["regime"], index_log_returns(idx))).astype("float32")
    last = panel[panel["ticker"] == ticker].tail(1)
    model = bundle["horizons"][PRIMARY_HORIZON]["model"]
    contrib = model.clf.predict(last[FEATURES], pred_contrib=True)[0][:-1]  # last column = bias
    primary = rows[rows["horizon"] == PRIMARY_HORIZON].iloc[0]
    p_calm = float(last["p_calm"].iloc[0])
    return {
        "model": "per-horizon LightGBM (calibrated)",
        "as_of": primary["as_of"],
        "ml_prob_up": float(primary["probability"]),
        "primary_horizon": PRIMARY_HORIZON,
        "regime": "CALM" if p_calm >= 0.5 else "TURBULENT",
        "regime_calm_prob": p_calm,
        "horizons": rows.drop(columns=["ticker"]).to_dict("records"),
        "feature_values": {f: float(last[f].iloc[0]) for f in FEATURES if pd.notna(last[f].iloc[0])},
        "shap_values": {f: float(c) for f, c in zip(FEATURES, contrib)},
        "feature_labels": _FEATURE_TEXT,
    }


def narrative(company: str, snap: dict, news_sentiment: float | None = None) -> dict:
    """Plain-English summary of a ticker_snapshot."""
    h = {r["horizon"]: r for r in snap["horizons"]}
    p = h[PRIMARY_HORIZON]
    fv = snap["feature_values"]
    action = p["signal"]
    head = {"BUY": "gets a Buy", "SELL": "gets a Sell", "HOLD": "is a Hold"}[action]

    def ev(r):
        if r.get("evidence_mode") != "held_out_test" or r.get("evidence_buy_precision") is None:
            return "no held-out test is available for this horizon"
        return (f"in the held-out test ({r['evidence_period']}) its Buy calls were right "
                f"{r['evidence_buy_precision']:.0%} of the time against a {r['evidence_base_rate']:.0%} base rate")

    calls = ", ".join(f"{r['label']} {r['signal'].lower()} ({r['probability']:.0%})" for r in snap["horizons"])
    top = sorted(snap["shap_values"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    labels = snap.get("feature_labels", {})
    drivers = ", ".join(f"{labels.get(k, k)} ({'raises' if v > 0 else 'lowers'} the odds)" for k, v in top)
    out = {
        "headline": f"{company} {head} for the next month: {p['probability']:.0%} chance of beating +0.5%.",
        "trend": (f"Price is {fv.get('dist_sma200', 0):+.1%} from its 200-day average, with a 3-month return of "
                  f"{np.expm1(fv.get('ret_63', 0)):+.1%} ({np.expm1(fv.get('rel_63', 0)):+.1%} against the Nifty)."),
        "momentum": f"RSI is {fv.get('rsi_14', 50):.0f}. 1-month return {np.expm1(fv.get('ret_21', 0)):+.1%}.",
        "volatility": (f"Average daily range is {fv.get('atr_pct', 0):.1%}. The market regime model reads "
                       f"{'calm' if snap['regime'] == 'CALM' else 'turbulent'} "
                       f"(P(calm) {snap['regime_calm_prob']:.0%})."),
        "ai_models": f"Calls by horizon: {calls}. For the 1-month call, {ev(p)}.",
        "shap_story": f"Biggest drivers of the 1-month probability: {drivers}.",
        "news": ("News is shown for context only and does not change the signal (it cannot be backtested)."
                 + (f" Current headline sentiment: {news_sentiment:+.2f}." if news_sentiment is not None else "")),
        "summary": (f"Price range for 1 month (10–90%): ₹{p['price_low']:,.0f} to ₹{p['price_high']:,.0f}. "
                    "Not investment advice. Past performance does not guarantee future results."),
    }
    return out
