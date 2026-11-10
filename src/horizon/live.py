"""Live inference for the per-horizon models.

A model bundle (models/horizon/) holds, per horizon, the classifier (LightGBM
text or TCN ONNX) and quantile models, the validation-fitted calibrator,
signal rule, conformal bands and trade-plan settings, plus the regime HMM's
parameters. Nothing is refitted at request time: the regime is the saved
HMM applied with a forward filter, and models are loaded once per process.

- score(panel, bundle, levels): latest row per ticker -> one row per
  (ticker, horizon) with probability, signal, confidence, price bands and
  trade plan. BUY/SELL whose plan fails the R:R minimum become HOLD.
- latest_signals(bars): score from raw bars (pass the whole universe:
  rank features are cross-sectional).
- ticker_snapshot(): the legacy single-ticker view; its rank features are
  re-ranked against the stored universe cross-section.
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
PRIMARY_HORIZON = 21  # the legacy single-signal views show the 1-month call


@functools.lru_cache(maxsize=4)
def load_bundle(directory: str = str(DEFAULT_BUNDLE)) -> dict:
    from src.horizon.conformal import ConformalBands

    d = Path(directory)
    meta = json.loads((d / "bundle.json").read_text())
    horizons = {}
    for h_str, spec in meta["horizons"].items():
        h = int(h_str)
        tp = spec.get("tradeplan") or {}
        horizons[h] = {
            "model": HorizonModel.load(d, h),
            "calibrator": Calibrator(**spec["calibrator"]),
            "rule": SignalRule(**spec["rule"]),
            "conformal": ConformalBands(**spec["conformal"]) if spec.get("conformal") else None,
            "sell_calibrator": Calibrator(**tp["sell_calibrator"]) if tp.get("sell_calibrator") else None,
            "rr_min": tp.get("rr_min", 1.5),
            "band_edges": tp.get("band_edges", {"high": 0.75, "medium": 0.60}),
            "track": spec.get("track_record", {}),
            "test": spec.get("test", {}),
            "split": spec.get("split", {}),
        }
    return {"meta": meta, "regime": RegimeParams(**meta["regime"]), "horizons": horizons}


def _band(conf: float | None, edges: dict) -> str | None:
    if conf is None:
        return None
    return "High" if conf >= edges["high"] else "Medium" if conf >= edges["medium"] else "Low"


def add_regime(panel: pd.DataFrame, bars: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    idx = bars[bars["ticker"] == INDEX_TICKER].set_index("date")["close"]
    panel = panel.copy()
    panel["p_calm"] = panel["date"].map(calm_probability(bundle["regime"], index_log_returns(idx))).astype("float32")
    return panel


def score(panel: pd.DataFrame, bundle: dict, levels: dict[str, dict] | None = None) -> pd.DataFrame:
    """Score the latest row of every ticker in `panel` (features incl. p_calm,
    sorted by ticker/date, >= 30 rows per ticker when a TCN horizon is
    present). levels[ticker] = point-in-time support/resistance features."""
    from src.horizon.tradeplan import make_plan

    hs = sorted(bundle["horizons"])
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    latest = panel.loc[panel.groupby("ticker")["date"].idxmax()]  # keeps row positions (TCN windows)
    seq = None
    if any(bundle["horizons"][h]["model"].kind == "tcn" for h in hs):
        from src.horizon.deep import NUM, sequence_index
        seq = SeqContext(panel[NUM].to_numpy(np.float32), sequence_index(panel))
    levels = levels or {}
    rows = []
    for h in hs:
        spec = bundle["horizons"][h]
        pred = spec["model"].predict(latest, seq)
        p_cal = spec["calibrator"](pred["p_raw"])
        p_sell = spec["sell_calibrator"](1 - pred["p_raw"]) if spec["sell_calibrator"] else 1 - p_cal
        sig = spec["rule"].decide(p_cal, latest["p_calm"], latest["idx_ret_63"])
        cb = spec["conformal"]
        bands = cb.bands(pred["q10"], pred["q50"], pred["q90"]) if cb else None
        t = spec.get("test") or {}
        sp = spec.get("split") or {}
        for i in range(len(latest)):
            r = latest.iloc[i]
            close = float(r["close"])
            q10, q50, q90 = (close * float(np.exp(pred[c].iloc[i])) for c in ("q10", "q50", "q90"))
            model_sig = str(sig[i])
            conf = float(p_cal[i]) if model_sig == "BUY" else float(p_sell[i]) if model_sig == "SELL" else None
            plan, final, reason = None, model_sig, None
            if model_sig in ("BUY", "SELL"):
                lv = levels.get(r["ticker"], {})
                pl = make_plan(model_sig, close, float(r["atr_pct"]) * close, q10, q50, q90,
                               float(lv.get("support_level", np.nan)), float(lv.get("resistance_level", np.nan)),
                               float(lv.get("next_resistance_level", np.nan)))
                plan = {k: round(float(getattr(pl, k)), 2) for k in ("entry_lo", "entry_hi", "t1", "t2", "sl", "rr")}
                plan["valid"] = bool(pl.valid)
                if not pl.valid or pl.rr < spec["rr_min"]:
                    final = "HOLD"
                    reason = (f"{model_sig} held back: reward/risk {pl.rr:.2f} is below {spec['rr_min']}"
                              if pl.valid else f"{model_sig} held back: no valid trade plan")
            band = _band(conf, spec["band_edges"])
            row = {
                "ticker": r["ticker"], "as_of": str(r["date"].date()), "horizon": h,
                "label": HORIZON_LABELS.get(h, str(h)),
                "target_date_est": str((r["date"] + pd.offsets.BDay(h)).date()), "close": close,
                "probability": float(p_cal[i]), "signal": final, "model_signal": model_sig, "held_reason": reason,
                "confidence": conf, "confidence_band": band, "band_edges": spec["band_edges"],
                "price_low": q10, "price_mid": q50, "price_high": q90,
                "plan": plan, "rr_min": spec["rr_min"],
                "track_record": spec["track"].get(f"{model_sig}|{band}") if band else None,
                "buy_threshold": spec["rule"].buy_threshold, "regime_calm_prob": float(r["p_calm"]),
                "model_kind": spec["model"].kind,
                "evidence_mode": sp.get("mode"),
                "evidence_buy_precision": t.get("buy_precision"),
                "evidence_buy_coverage": t.get("buy_coverage"),
                "evidence_base_rate": t.get("base_rate"),
                "evidence_period": f"{sp.get('test_start')} to {sp.get('test_end')}",
            }
            if bands:
                for k, (lo, hi) in bands.items():
                    row[f"band{k}_low"] = close * float(np.exp(lo[i]))
                    row[f"band{k}_high"] = close * float(np.exp(hi[i]))
            rows.append(row)
    return pd.DataFrame(rows)


def latest_signals(bars: pd.DataFrame, bundle: dict | None = None, as_of: str | None = None,
                   levels: dict[str, dict] | None = None) -> pd.DataFrame:
    bundle = bundle or load_bundle()
    panel = add_regime(build_panel(bars, horizons=[]), bars, bundle)
    if as_of is not None:
        panel = panel[panel["date"] <= pd.Timestamp(as_of)]
    return score(panel, bundle, levels)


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
                    bundle: dict | None = None, reference: pd.DataFrame | None = None) -> dict:
    """Everything the legacy /analysis view needs for one ticker. `reference`
    = stored universe features (features_daily) used to rank this ticker."""
    from src.data.clean import clean_prices
    from src.horizon.features import FEATURES
    from src.horizon.levels import build as build_levels, features as level_features

    bundle = bundle or load_bundle()
    cols = ["date", "open", "high", "low", "close", "volume"]
    raw = pd.concat([stock_prices[cols].assign(ticker=ticker), index_prices[cols].assign(ticker=INDEX_TICKER)])
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None).dt.normalize()
    bars, _ = clean_prices(raw.dropna(subset=["close"]))
    panel = add_regime(build_panel(bars, horizons=[]), bars, bundle)
    if reference is not None and len(reference):
        from src.horizon.feature_store import universe_ranks
        tail = panel.index[panel["ticker"] == ticker][-1:]
        panel.loc[tail] = universe_ranks(panel.loc[tail], reference)
    g = bars[bars["ticker"] == ticker]
    st, _ = build_levels(g, ticker)
    rows = score(panel, bundle, {ticker: level_features(st, float(g["close"].iloc[-1]))})
    if rows.empty:
        raise ValueError(f"not enough history to score {ticker}")
    last = panel[panel["ticker"] == ticker].tail(1)
    model = bundle["horizons"][PRIMARY_HORIZON]["model"]
    native = model.native_clf()
    contrib = (native.predict(last[FEATURES], pred_contrib=True)[0][:-1] if native is not None
               else np.zeros(len(FEATURES)))  # last column = bias
    primary = rows[rows["horizon"] == PRIMARY_HORIZON].iloc[0]
    p_calm = float(last["p_calm"].iloc[0])
    return {
        "model": "per-horizon models (calibrated)",
        "as_of": primary["as_of"],
        "ml_prob_up": float(primary["probability"]),
        "primary_horizon": PRIMARY_HORIZON,
        "regime": "CALM" if p_calm >= 0.5 else "TURBULENT",
        "regime_calm_prob": p_calm,
        "horizons": rows.drop(columns=["ticker"]).astype(object).where(rows.drop(columns=["ticker"]).notna(), None)
        .to_dict("records"),
        "feature_values": {f: float(last[f].iloc[0]) for f in FEATURES if pd.notna(last[f].iloc[0])},
        "shap_values": {f: float(c) for f, c in zip(FEATURES, contrib)},
        "feature_labels": _FEATURE_TEXT,
    }


def narrative(company: str, snap: dict, news_sentiment: float | None = None) -> dict:
    """Plain-English summary of a ticker_snapshot."""
    h = {r["horizon"]: r for r in snap["horizons"]}
    p = h[PRIMARY_HORIZON]
    fv = snap["feature_values"]
    head = {"BUY": "gets a Buy", "SELL": "gets a Sell", "HOLD": "is a Hold"}[p["signal"]]

    def ev(r):
        if r.get("evidence_mode") != "held_out_test" or r.get("evidence_buy_precision") is None:
            return "no held-out test is available for this horizon"
        return (f"in the held-out test ({r['evidence_period']}) its Buy calls were right "
                f"{r['evidence_buy_precision']:.0%} of the time against a {r['evidence_base_rate']:.0%} base rate")

    calls = ", ".join(f"{r['label']} {r['signal'].lower()} ({r['probability']:.0%})" for r in snap["horizons"])
    top = sorted(snap["shap_values"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    labels = snap.get("feature_labels", {})
    drivers = ", ".join(f"{labels.get(k, k)} ({'raises' if v > 0 else 'lowers'} the odds)" for k, v in top)
    lo, hi = p.get("band80_low") or p["price_low"], p.get("band80_high") or p["price_high"]
    return {
        "headline": f"{company} {head} for the next month: {p['probability']:.0%} chance of beating +0.5%.",
        "trend": (f"Price is {fv.get('dist_sma200', 0):+.1%} from its 200-day average, with a 3-month return of "
                  f"{np.expm1(fv.get('ret_63', 0)):+.1%} ({np.expm1(fv.get('rel_63', 0)):+.1%} against the Nifty)."),
        "momentum": f"RSI is {fv.get('rsi_14', 50):.0f}. 1-month return {np.expm1(fv.get('ret_21', 0)):+.1%}.",
        "volatility": (f"Average daily range is {fv.get('atr_pct', 0):.1%}. The market regime model reads "
                       f"{'calm' if snap['regime'] == 'CALM' else 'turbulent'} (P(calm) {snap['regime_calm_prob']:.0%})."),
        "ai_models": f"Calls by horizon: {calls}. For the 1-month call, {ev(p)}.",
        "shap_story": f"Biggest drivers of the 1-month probability: {drivers}." if top else "",
        "news": ("News is shown for context only and does not change the signal (it cannot be backtested)."
                 + (f" Current headline sentiment: {news_sentiment:+.2f}." if news_sentiment is not None else "")),
        "summary": (f"1-month price range (80%): ₹{lo:,.0f} to ₹{hi:,.0f}. "
                    "Model-generated, not investment advice. Past performance doesn't guarantee future results."),
    }
