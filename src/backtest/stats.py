"""Inference for the walk-forward backtest.

All resampling uses a fixed numpy Generator seed so results reproduce.

- stationary_bootstrap_indices: Politis & Romano (1994) stationary bootstrap
  (geometric block lengths, mean `block`), which keeps the serial dependence
  of daily returns that an i.i.d. bootstrap would destroy.
- Sharpe, max drawdown and hit-rate CIs are percentile intervals over
  bootstrap resamples of *dates*.
- Paired tests resample the same dates for strategy and benchmark.
"""

from __future__ import annotations

import math

import numpy as np

TRADING_DAYS = 252


def stationary_bootstrap_indices(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    starts = rng.random(n) < 1.0 / block
    starts[0] = True
    jumps = rng.integers(0, n, size=n)
    t = np.arange(n)
    s = np.maximum.accumulate(np.where(starts, t, 0))  # index of current block start
    return (jumps[s] + (t - s)) % n


def sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(r, dtype=float))])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def _ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    lo, hi = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def metric(value, lo=None, hi=None, n=None, **extra) -> dict:
    out = {"value": None if value is None else float(value), "ci_low": lo, "ci_high": hi, "n": n}
    out.update(extra)
    return out


def bootstrap_portfolio(returns: dict[str, np.ndarray], *, n_boot: int, block: float, seed: int,
                        benchmark: str | None = None) -> dict:
    """Sharpe and max-drawdown CIs for each daily-return series (all aligned on
    the same dates), plus paired Sharpe / annualised-return differences vs
    `benchmark` computed on the same resampled dates."""
    names = list(returns)
    mat = np.column_stack([returns[k] for k in names])
    n = mat.shape[0]
    rng = np.random.default_rng(seed)
    sh = np.empty((n_boot, len(names)))
    dd = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        s = mat[stationary_bootstrap_indices(n, block, rng)]
        sd = s.std(axis=0, ddof=1)
        sh[b] = np.where(sd > 0, s.mean(axis=0) / sd * math.sqrt(TRADING_DAYS), 0.0)
        eq = np.vstack([np.ones(len(names)), np.cumprod(1.0 + s, axis=0)])
        dd[b] = (eq / np.maximum.accumulate(eq, axis=0) - 1.0).min(axis=0)
    out = {}
    for j, k in enumerate(names):
        out[k] = {
            "sharpe": metric(sharpe(mat[:, j]), *_ci(sh[:, j]), n=n),
            "max_drawdown": metric(max_drawdown(mat[:, j]), *_ci(dd[:, j]), n=n),
            "ann_return_arith": metric(mat[:, j].mean() * TRADING_DAYS, n=n),
        }
    if benchmark is not None:
        jb = names.index(benchmark)
        for j, k in enumerate(names):
            if k == benchmark:
                continue
            diff = sh[:, j] - sh[:, jb]
            d_obs = sharpe(mat[:, j]) - sharpe(mat[:, jb])
            r_diff = mat[:, j] - mat[:, jb]
            # paired annualised mean-return difference with the same resamples
            rng2 = np.random.default_rng(seed + 1)
            md = np.array([r_diff[stationary_bootstrap_indices(n, block, rng2)].mean() * TRADING_DAYS
                           for _ in range(min(n_boot, 2000))])
            out[k]["sharpe_minus_benchmark"] = metric(
                d_obs, *_ci(diff), n=n,
                p_two_sided=float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))))
            out[k]["ann_return_minus_benchmark"] = metric(
                r_diff.mean() * TRADING_DAYS, *_ci(md), n=n, n_boot=len(md))
    return out


def day_clustered_hit_rate(hits_by_date: np.ndarray, ups_by_date: np.ndarray, counts_by_date: np.ndarray, *,
                           n_boot: int = 10_000, seed: int = 20261026, alpha: float = 0.05) -> dict:
    """Hit rate pooled over ticker-days with day-clustered bootstrap.
    Resamples trading days with replacement, keeping all tickers of a day together.
    Returns point estimates and percentile 95% CIs for RF hit rate, always-up baseline,
    and their paired difference.
    """
    hits = np.asarray(hits_by_date, float)
    ups = np.asarray(ups_by_date, float)
    counts = np.asarray(counts_by_date, float)
    n_days = len(hits)
    total_n = int(counts.sum())

    rf_obs = float(hits.sum() / total_n)
    base_obs = float(ups.sum() / total_n)
    diff_obs = float(rf_obs - base_obs)

    rng = np.random.default_rng(seed)
    boot_rf = np.empty(n_boot)
    boot_base = np.empty(n_boot)
    boot_diff = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n_days, size=n_days)
        h_sum = hits[idx].sum()
        u_sum = ups[idx].sum()
        n_sum = counts[idx].sum()
        boot_rf[b] = h_sum / n_sum
        boot_base[b] = u_sum / n_sum
        boot_diff[b] = (h_sum - u_sum) / n_sum

    return {
        "rf_directional": metric(rf_obs, *_ci(boot_rf, alpha), n=total_n, n_dates=n_days),
        "always_up_baseline": metric(base_obs, *_ci(boot_base, alpha), n=total_n, n_dates=n_days),
        "rf_minus_always_up": metric(diff_obs, *_ci(boot_diff, alpha), n=total_n, n_dates=n_days),
    }


def hit_rate_cluster_bootstrap(hits_by_date: np.ndarray, counts_by_date: np.ndarray, *, n_boot: int,
                               block: float, seed: int) -> dict:
    """Hit rate pooled over ticker-days; CI by stationary bootstrap of dates
    (dates are clusters: all tickers on one day share the market move)."""
    hits_by_date = np.asarray(hits_by_date, float)
    counts_by_date = np.asarray(counts_by_date, float)
    n = len(hits_by_date)
    rng = np.random.default_rng(seed)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        i = stationary_bootstrap_indices(n, block, rng)
        bs[b] = hits_by_date[i].sum() / counts_by_date[i].sum()
    return metric(hits_by_date.sum() / counts_by_date.sum(), *_ci(bs), n=int(counts_by_date.sum()),
                  n_dates=n)


def binomial_vs_baseline(k: int, n: int, p0: float) -> dict:
    from scipy import stats as sps  # lazy: scipy costs ~3 s at API startup
    r = sps.binomtest(int(k), int(n), float(p0), alternative="two-sided")
    ci = r.proportion_ci(confidence_level=0.95, method="exact")
    return {"k": int(k), "n": int(n), "baseline_p0": float(p0), "hit_rate": k / n, "p_value": float(r.pvalue),
            "clopper_pearson_low": float(ci.low), "clopper_pearson_high": float(ci.high)}


def binomial_vs_half(k: int, n: int) -> dict:
    from scipy import stats as sps
    r = sps.binomtest(int(k), int(n), 0.5, alternative="two-sided")
    ci = r.proportion_ci(confidence_level=0.95, method="exact")
    return {"k": int(k), "n": int(n), "hit_rate": k / n, "p_value": float(r.pvalue),
            "clopper_pearson_low": float(ci.low), "clopper_pearson_high": float(ci.high)}


def portfolio_returns_matrix(asset_ret: np.ndarray, pos: np.ndarray, cost: float) -> np.ndarray:
    """Vectorised equivalent of walkforward.sleeve_net_returns for a T x N
    panel, aggregated like the script: equal-weight sleeves never rebalanced,
    portfolio equity = mean of sleeve equities. Returns daily portfolio
    returns (length T)."""
    held = np.vstack([np.zeros((1, pos.shape[1])), pos[:-1]])
    turn = np.abs(np.diff(np.vstack([np.zeros((1, pos.shape[1])), pos]), axis=0))
    net = held * np.nan_to_num(asset_ret) - cost * turn
    eq = np.cumprod(1.0 + net, axis=0).mean(axis=1)
    return np.diff(np.concatenate([[1.0], eq])) / np.concatenate([[1.0], eq[:-1]])


def permutation_test(asset_ret: np.ndarray, pos: np.ndarray, cost: float, *, n_perm: int, seed: int,
                     mode: str) -> dict:
    """Null distribution of portfolio Sharpe with signals detached from returns.

    mode="circular_shift": each ticker's signal series is rotated by a random
    offset (keeps exposure, turnover and signal autocorrelation; breaks timing).
    mode="shuffle": each ticker's signals are i.i.d. shuffled in time (keeps
    exposure only; raises turnover, so compare at cost=0).
    """
    rng = np.random.default_rng(seed)
    obs = sharpe(portfolio_returns_matrix(asset_ret, pos, cost))
    T, N = pos.shape
    null = np.empty(n_perm)
    for b in range(n_perm):
        q = np.empty_like(pos)
        for j in range(N):
            q[:, j] = np.roll(pos[:, j], rng.integers(1, T)) if mode == "circular_shift" else rng.permutation(pos[:, j])
        null[b] = sharpe(portfolio_returns_matrix(asset_ret, q, cost))
    p = (1 + (null >= obs).sum()) / (1 + n_perm)
    return {"mode": mode, "cost_per_side": cost, "observed_sharpe": obs, "null_mean": float(null.mean()),
            "null_p95": float(np.percentile(null, 95)), "p_value_one_sided": float(p), "n_perm": n_perm}


def paired_across_tickers(strat: np.ndarray, bench: np.ndarray, *, n_boot: int, seed: int) -> dict:
    """Per-ticker metric (e.g. sleeve Sharpe) strategy minus benchmark: mean
    difference with bootstrap-over-tickers CI, Wilcoxon signed-rank p, wins."""
    d = np.asarray(strat, float) - np.asarray(bench, float)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    from scipy import stats as sps
    w = sps.wilcoxon(d) if np.any(d != 0) else None
    sd = d.std(ddof=1)
    return {**metric(d.mean(), *_ci(bs), n=int(len(d))),
            "median_diff": float(np.median(d)),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "wilcoxon_p": None if w is None else float(w.pvalue),
            "cohens_dz": float(d.mean() / sd) if sd > 0 else None}
