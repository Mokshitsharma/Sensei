"""Market regime from the NIFTY 50 index: a 2-state Gaussian HMM on daily
log returns, fitted on data up to a cutoff and applied with a causal forward
filter (row t uses returns up to t only).

Stable labels: the state with the lower variance is "calm"; the other is
"turbulent". Ranking by variance is far more stable across refits than
ranking by mean return (L5), and the fit is seeded with no random jitter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm


@dataclass
class RegimeParams:
    startprob: list[float]
    transmat: list[list[float]]
    means: list[float]
    variances: list[float]
    calm_state: int
    fit_end: str  # last date of the returns used to fit

    def to_model(self):
        from hmmlearn.hmm import GaussianHMM

        m = GaussianHMM(n_components=2, covariance_type="diag")
        m.n_features = 1
        m.startprob_ = np.asarray(self.startprob)
        m.transmat_ = np.asarray(self.transmat)
        m.means_ = np.asarray(self.means).reshape(2, 1)
        m.covars_ = np.asarray(self.variances).reshape(2, 1)
        return m


def index_log_returns(index_close: pd.Series) -> pd.Series:
    r = np.log(index_close.sort_index()).diff().dropna()
    return r.clip(-0.2, 0.2)


def fit_regime(returns: pd.Series, cutoff: pd.Timestamp, seed: int = 42) -> RegimeParams:
    """Fit on returns dated <= cutoff only."""
    r = returns[returns.index <= cutoff]
    if len(r) < 250:
        raise ValueError("need at least 250 index returns to fit the regime HMM")
    from hmmlearn.hmm import GaussianHMM  # training only; inference needs numpy/scipy

    m = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=seed, tol=1e-4)
    m.fit(r.to_numpy().reshape(-1, 1) * 100.0)  # percent units: better conditioned
    var = np.asarray(m.covars_).reshape(2, -1)[:, 0] / 1e4
    return RegimeParams(
        startprob=m.startprob_.tolist(), transmat=m.transmat_.tolist(),
        means=(m.means_.reshape(-1) / 100.0).tolist(), variances=var.tolist(),
        calm_state=int(np.argmin(var)), fit_end=str(r.index.max().date()),
    )


def calm_probability(params: RegimeParams, returns: pd.Series) -> pd.Series:
    """Causal P(calm state) for every date in `returns` (forward filter:
    row t uses returns[0..t] only; Viterbi/smoothing would look ahead)."""
    x = returns.to_numpy(dtype=float)
    log_b = norm.logpdf(x[:, None], loc=np.asarray(params.means)[None, :],
                        scale=np.sqrt(np.asarray(params.variances))[None, :])
    log_a = np.log(np.asarray(params.transmat) + 1e-300)
    out = np.empty_like(log_b)
    alpha = np.log(np.asarray(params.startprob) + 1e-300) + log_b[0]
    out[0] = alpha - logsumexp(alpha)
    for t in range(1, len(x)):
        alpha = logsumexp(out[t - 1][:, None] + log_a, axis=0) + log_b[t]
        out[t] = alpha - logsumexp(alpha)
    probs = np.exp(out)
    return pd.Series(probs[:, params.calm_state], index=returns.index, name="p_calm")
