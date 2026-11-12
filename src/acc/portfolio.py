"""Portfolio view of published signals, and the deflated Sharpe ratio.

portfolio(): each signal day, capital is split across that day's trades,
weighted by 1/sigma (volatility sizing) or equally, with at most `max_w` of
capital in one trade and the rest in cash. Daily portfolio return =
sum(weight * trade return after costs). Trades last h days; with h > 1 the
book holds h overlapping sleeves, each with 1/h of capital.

deflated_sharpe(): Bailey & Lopez de Prado (2014). Probability that the true
Sharpe is above zero after accounting for the number of configurations tried
(n_trials), the variance of their Sharpes, and the skew / kurtosis of the
chosen strategy's returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def portfolio(dates: pd.Series, ret: np.ndarray, sigma: np.ndarray, h: int, sizing: str = "vol",
              max_w: float = 0.2) -> dict:
    df = pd.DataFrame({"date": pd.to_datetime(dates).to_numpy(), "r": ret, "s": sigma}).dropna()
    if df.empty:
        return {"days": 0}
    df["raw"] = 1.0 / df["s"] if sizing == "vol" else 1.0
    df["w"] = df["raw"] / df.groupby("date")["raw"].transform("sum")
    df["w"] = df["w"].clip(upper=max_w) / h
    daily = (df["w"] * np.expm1(df["r"])).groupby(df["date"]).sum()
    all_days = pd.DatetimeIndex(sorted(set(daily.index)))
    daily = daily.reindex(all_days, fill_value=0.0)
    eq = (1 + daily).cumprod()
    years = max((all_days[-1] - all_days[0]).days / 365.25, 1 / 365.25)
    dd = float((eq / eq.cummax() - 1).min())
    sd = daily.std()
    return {"days": int(len(daily)), "total_return": float(eq.iloc[-1] - 1),
            "cagr": float(eq.iloc[-1] ** (1 / years) - 1), "sharpe_daily_ann": float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else None,
            "max_drawdown": dd, "daily": daily}


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, sr_var_trials: float, skew: float, kurt: float) -> float:
    """sr per period (not annualised). Returns P(true SR > 0 | selection)."""
    if n_trials < 1 or n_obs < 3:
        return float("nan")
    emc = 0.5772156649
    sd = np.sqrt(max(sr_var_trials, 1e-12))
    sr0 = sd * ((1 - emc) * stats.norm.ppf(1 - 1 / max(n_trials, 2)) + emc * stats.norm.ppf(1 - 1 / (max(n_trials, 2) * np.e)))
    z = (sr - sr0) * np.sqrt(n_obs - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))
