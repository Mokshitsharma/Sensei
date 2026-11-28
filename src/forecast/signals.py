"""Label rule (brain/PREREG/2026-11-28-label-rule.md) and plain-English reasons.

Inputs per (date, ticker), h = 5: ranking score, calibrated P(up 1σ), P(down 1σ), P(up 1σ before stop).
1. Within each date, percentile ranks (0..1) of: the ranking score, edge = P(up) − P(down), and P(tb).
2. S = mean of the three percentile ranks.
3. Band by S: >= 0.8 Strong Bullish, >= 0.6 Bullish, > 0.4 Neutral, > 0.2 Bearish, else Strong Bearish.
4. Absolute gate: a bullish label needs P(up) > P(down); a bearish label needs P(down) > P(up); otherwise Neutral.
5. Strength 1..5 = 1 + floor(|S − 0.5| * 10), capped at 5 (Neutral is 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ["Strong Bearish", "Bearish", "Neutral", "Bullish", "Strong Bullish"]

# User-facing wording (also mirrored in frontend/src/lib/forecast.ts). Labels are relative, not absolute.
LEGEND = ("Labels are relative to the other stocks in Sensei's 58-stock universe on the same day: Bullish = likely "
          "to beat them over the next week; Bearish = likely to lag them, not necessarily to fall; Neutral = no clear "
          "edge either way.")
RR_NOTE = "Reward:risk is below 1: the stop is further from today's price than the target."


def label_note(label: str) -> str:
    if "Bearish" in label:
        return "Likely to lag the other 57 stocks over the next week, not necessarily to fall."
    if "Bullish" in label:
        return "Likely to beat the other 57 stocks over the next week; it can still fall if the whole market falls."
    return "No clear edge against the other 57 stocks this week."


def rr_note(rr: float | None) -> str | None:
    return RR_NOTE if rr is not None and rr < 1 else None
ORDER = {lab: i for i, lab in enumerate(LABELS)}


def apply_rule(d: pd.DataFrame, score="score", p_up="p_up_1.0", p_dn="p_dn_1.0", p_tb="p_tb_1.0") -> pd.DataFrame:
    d = d.copy()
    g = d.groupby("date")
    edge = d[p_up] - d[p_dn]
    d["edge"] = edge
    r = pd.concat([g[score].rank(pct=True), edge.groupby(d["date"]).rank(pct=True), g[p_tb].rank(pct=True)], axis=1)
    d["S"] = r.mean(axis=1)
    lab = np.select([d["S"] >= 0.8, d["S"] >= 0.6, d["S"] > 0.4, d["S"] > 0.2],
                    ["Strong Bullish", "Bullish", "Neutral", "Bearish"], "Strong Bearish")
    bull = np.isin(lab, ["Bullish", "Strong Bullish"]) & ~(d[p_up] > d[p_dn]).to_numpy()
    bear = np.isin(lab, ["Bearish", "Strong Bearish"]) & ~(d[p_dn] > d[p_up]).to_numpy()
    lab = np.where(bull | bear, "Neutral", lab)
    d["label"] = lab
    st = 1 + np.floor((d["S"] - 0.5).abs() * 10).clip(0, 4)
    d["strength"] = np.where(d["label"] == "Neutral", 1, st).astype(int)
    return d


# feature -> (phrase when high, phrase when low)
PHRASES = {
    "ret_5": ("strong gains over the last week", "a weak last week"),
    "ret_21": ("a strong last month", "a weak last month"),
    "ret_63": ("strong 3-month momentum", "weak 3-month momentum"),
    "ret_252": ("a strong year", "a weak year"),
    "rel_63": ("beating the Nifty over 3 months", "lagging the Nifty over 3 months"),
    "rank_ret_21": ("one of the best 1-month performers among the 58", "one of the worst 1-month performers"),
    "vol_21": ("high recent volatility", "calm recent trading"),
    "atr_pct": ("wide daily ranges", "narrow daily ranges"),
    "rsi_14": ("overbought RSI", "oversold RSI"),
    "dist_sma200": ("trading well above its 200-day average", "trading below its 200-day average"),
    "dist_ema20": ("above its 20-day average", "below its 20-day average"),
    "dist_52w_high": ("close to its 52-week high", "far below its 52-week high"),
    "drawdown_504": ("near its 2-year high", "deep below its 2-year high"),
    "volume_z": ("unusually heavy volume", "light volume"),
    "vix": ("high India VIX (nervous market)", "low India VIX (calm market)"),
    "vix_chg_5": ("rising India VIX", "falling India VIX"),
    "idx_ret_21": ("a rising Nifty over the last month", "a falling Nifty over the last month"),
    "idx_ret_63": ("a rising Nifty over 3 months", "a falling Nifty over 3 months"),
    "idx_dist_sma200": ("the Nifty above its 200-day average", "the Nifty below its 200-day average"),
    "idx_vol_21": ("a volatile Nifty", "a calm Nifty"),
    "sp500_ret_5": ("a strong week for US stocks", "a weak week for US stocks"),
    "sp500_ret_1": ("US stocks up overnight", "US stocks down overnight"),
    "brent_ret_5": ("oil prices up this week", "oil prices down this week"),
    "usdinr_ret_5": ("a weaker rupee this week", "a stronger rupee this week"),
    "sector_rel_5": ("outperforming its sector this week", "underperforming its sector this week"),
    "sector_rel_21": ("outperforming its sector this month", "underperforming its sector this month"),
    "sector_rel_vol": ("more volatile than its sector", "less volatile than its sector"),
    "breadth_50": ("most Nifty stocks above their 50-day average", "few Nifty stocks above their 50-day average"),
    "dist_52w_low": ("far above its 52-week low", "close to its 52-week low"),
    "ret_10": ("gains over the last two weeks", "losses over the last two weeks"),
    "ret_126": ("a strong half-year", "a weak half-year"),
    "rel_252": ("beating the Nifty over a year", "lagging the Nifty over a year"),
    "rank_ret_63": ("a top 3-month performer among the 58", "a bottom 3-month performer among the 58"),
    "rank_ret_252": ("a top 1-year performer among the 58", "a bottom 1-year performer among the 58"),
    "vol_63": ("high 3-month volatility", "low 3-month volatility"),
    "dist_ema50": ("above its 50-day average", "below its 50-day average"),
    "macd_hist_pct": ("positive MACD momentum", "negative MACD momentum"),
    "ret_1": ("up yesterday", "down yesterday"),
    "gap": ("opened higher yesterday", "opened lower yesterday"),
    "range_pct": ("a wide range yesterday", "a narrow range yesterday"),
    "close_loc": ("closed near the day's high", "closed near the day's low"),
    "z_20": ("stretched above its 20-day mean", "stretched below its 20-day mean"),
    "z_50": ("stretched above its 50-day mean", "stretched below its 50-day mean"),
    "adv_share": ("most stocks rose yesterday", "most stocks fell yesterday"),
    "vol_ratio": ("short-term volatility above long-term", "short-term volatility below long-term"),
    "support_strength": ("strong support nearby", "weak support"),
    "resistance_strength": ("strong resistance overhead", "weak resistance"),
    "dist_support": ("far above support", "close to support"),
    "dist_resistance": ("close to resistance", "far from resistance"),
}


def reasons(contrib: pd.Series, values: pd.Series, medians: pd.Series, n: int = 3) -> list[str]:
    """contrib: SHAP contributions of one row (feature -> value, no bias). Returns up to n phrases,
    largest |contribution| first, each saying which way it pushes."""
    out = []
    for f in contrib.drop(labels=["bias"], errors="ignore").abs().sort_values(ascending=False).index:
        if f == "sector":
            continue
        hi = bool(values.get(f, np.nan) >= medians.get(f, np.nan))
        ph = PHRASES.get(f, (f"a high {f} reading (price-pattern feature)", f"a low {f} reading (price-pattern feature)"))[0 if hi else 1]
        out.append(f"{ph} ({'supports' if contrib[f] > 0 else 'weighs on'} the up case)")
        if len(out) == n:
            break
    return out
