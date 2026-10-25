"""Walk-forward (expanding window) out-of-sample backtest helpers.

Accounting conventions (used by scripts/backtest_walkforward.py):
- A position decided with data up to the close of day t is held over day t+1.
- Each ticker is a separate sleeve that starts with 1/N of capital and is
  never rebalanced against the others; the portfolio equity is the mean of
  the sleeve equities. With positions fixed at 1 this is exactly an
  equal-weight buy-and-hold portfolio.
- Transaction cost is charged as `cost` x |change in position| on the day the
  trade is made (cost is per side, e.g. 0.002 = 0.20%).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm

TRADING_DAYS = 252


@dataclass(frozen=True)
class Fold:
    test_start: pd.Timestamp
    test_end: pd.Timestamp  # inclusive


def make_yearly_folds(first_test_year: int, end: pd.Timestamp) -> list[Fold]:
    """One fold per calendar year; the model for year Y is trained on all
    data strictly before Jan 1 of Y (minus the purge, see purge_train)."""
    end = pd.Timestamp(end)
    folds = []
    for y in range(first_test_year, end.year + 1):
        s = pd.Timestamp(f"{y}-01-01")
        e = min(pd.Timestamp(f"{y}-12-31"), end)
        if s <= e:
            folds.append(Fold(s, e))
    return folds


def purge_train(df: pd.DataFrame, test_start: pd.Timestamp, target_end_col: str = "target_end_date") -> pd.DataFrame:
    """Keep only training rows whose label is fully known before test_start.

    `target_end_col` is the date of the price the label depends on (t+5 for a
    5-day forward return), so no training label uses a test-period price.
    """
    return df[(df["date"] < test_start) & (df[target_end_col] < test_start)]


def sleeve_net_returns(asset_returns: pd.Series, positions: pd.Series, cost: float) -> pd.Series:
    """Daily net returns of one sleeve.

    asset_returns[t] is close-to-close return of day t; positions[t] is the
    position set at the close of day t (in [0, 1]). The sleeve starts flat.
    """
    pos = positions.astype(float)
    held = pos.shift(1).fillna(0.0)
    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    return held * asset_returns.fillna(0.0) - cost * turnover


def equity_from_returns(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def performance(equity: pd.Series) -> dict:
    """Total return, CAGR, annualised vol, Sharpe (rf = 0), max drawdown."""
    equity = equity.dropna()
    rets = equity.pct_change().dropna()
    # Treat the series as starting from 1.0 the day before its first point.
    start_value = 1.0
    total = float(equity.iloc[-1] / start_value - 1.0)
    years = len(equity) / TRADING_DAYS
    cagr = float((equity.iloc[-1] / start_value) ** (1 / years) - 1) if years > 0 else 0.0
    vol = float(rets.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(rets) > 1 else 0.0
    sharpe = float(rets.mean() / rets.std(ddof=1) * np.sqrt(TRADING_DAYS)) if len(rets) > 1 and rets.std() > 0 else 0.0
    curve = pd.concat([pd.Series([start_value]), equity.reset_index(drop=True)])
    mdd = float((curve / curve.cummax() - 1.0).min())
    return {
        "total_return": total,
        "cagr": cagr,
        "ann_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "days": int(len(equity)),
    }


def hmm_filtered_state_probs(model, returns: np.ndarray) -> np.ndarray:
    """Causal (forward-filter) state probabilities for a fitted 1-D GaussianHMM.

    Row t uses only returns[0..t]; hmmlearn's predict/predict_proba use the
    whole sequence (Viterbi / smoothing) and would look ahead.
    """
    x = np.asarray(returns, dtype=float).reshape(-1)
    means = model.means_.reshape(-1)
    sds = np.sqrt(np.asarray(model.covars_).reshape(len(means), -1)[:, 0])
    log_b = norm.logpdf(x[:, None], loc=means[None, :], scale=sds[None, :])
    log_a = np.log(model.transmat_ + 1e-300)
    out = np.empty_like(log_b)
    alpha = np.log(model.startprob_ + 1e-300) + log_b[0]
    out[0] = alpha - logsumexp(alpha)
    for t in range(1, len(x)):
        alpha = logsumexp(out[t - 1][:, None] + log_a, axis=0) + log_b[t]
        out[t] = alpha - logsumexp(alpha)
    return np.exp(out)
