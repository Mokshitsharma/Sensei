"""Probabilistic and Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2012 / 2014).

PSR(SR*) = Phi( (SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2) )
DSR      = PSR(SR0), SR0 = sqrt(V[SR_n]) * ((1 - e) * Z^-1(1 - 1/N) + e * Z^-1(1 - 1/(N e)))

SR, SR0 per period (not annualised); g3 = skewness, g4 = kurtosis (normal = 3);
N = number of trials for the research question (src/acc/mlog.py trial counter);
V[SR_n] = variance of the trials' Sharpe ratios. Trials can have different periods
(h=5 vs h=10 rebalances), so their Sharpe ratios are annualised before the variance is
taken and SR0 is converted back to the tested series' period.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

EULER = 0.5772156649


def moments(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std(ddof=1)
    return {"n": int(len(x)), "sr": float(x.mean() / sd) if sd > 0 else float("nan"),
            "skew": float(stats.skew(x)), "kurt": float(stats.kurtosis(x, fisher=False))}


def psr(x, sr_star: float = 0.0) -> float:
    m = moments(x)
    z = (m["sr"] - sr_star) * np.sqrt(m["n"] - 1) / np.sqrt(1 - m["skew"] * m["sr"] + (m["kurt"] - 1) / 4 * m["sr"] ** 2)
    return float(stats.norm.cdf(z))


def expected_max_sr(n_trials: int, sr_var: float) -> float:
    """SR0: the expected best Sharpe ratio among n_trials skill-less trials."""
    n = max(n_trials, 2)
    return float(np.sqrt(max(sr_var, 0.0)) * ((1 - EULER) * stats.norm.ppf(1 - 1 / n) + EULER * stats.norm.ppf(1 - 1 / (n * np.e))))


def dsr(x, periods_per_year: float, n_trials: int, trial_srs_annual: list[float]) -> dict:
    """x: the tested trial's per-period net returns. trial_srs_annual: annualised SR of every trial
    in the question (including x). Returns SR, SR0 and DSR."""
    m = moments(x)
    k = np.sqrt(periods_per_year)
    var_annual = float(np.var(np.asarray(trial_srs_annual, float), ddof=1)) if len(trial_srs_annual) > 1 else 0.0
    sr0 = expected_max_sr(n_trials, var_annual) / k  # back to per period of x
    d = psr(x, sr0)  # equals src.acc.portfolio.deflated_sharpe when all trials share x's period
    return {**m, "sr_annual": m["sr"] * k, "n_trials": int(n_trials), "trials_with_series": len(trial_srs_annual),
            "sr_var_annual": var_annual, "sr0_annual": sr0 * k, "psr0": psr(x, 0.0), "dsr": d}
