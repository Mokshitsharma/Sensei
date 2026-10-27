# ADR 0003: Walk-Forward Out-of-Sample Validation with Purging and Embargo

## Status
Accepted

## Context
Backtesting algorithmic trading strategies is notoriously susceptible to lookahead bias and overfitting. Traditional k-fold cross-validation is fundamentally flawed for financial time-series because future information leaks into past predictions through rolling autocorrelation and non-stationarity.

## Options Considered
1. **Standard In-Sample Backtest:**
   - *Rejected:* Completely invalid; yields artificially high Sharpe ratios that collapse in live markets.
2. **Simple Single Train/Test Split:**
   - *Rejected:* Evaluates only one market regime (e.g., bull market only), hiding strategy fragility during regime shifts.
3. **Walk-Forward Out-of-Sample with Purging:**
   - Yearly expanding windows: Year $Y$ is strictly predicted using models trained on data prior to $Y-1$, purging overlapping return horizons.
   - GaussianHMM regime probabilities computed via forward-filtering only (causal, no Viterbi smoothing).
   - Stationary bootstrap confidence intervals and permutation tests against random signal order.
   - *Selected:* Gold-standard quantitative finance validation methodology.

## Decision
All strategy performance claims must originate from walk-forward out-of-sample backtests with transaction costs (10 bps/side) and stationary bootstrap statistical tests.
