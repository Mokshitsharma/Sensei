# Walk-forward backtest report

Walk-forward out-of-sample backtest, 2018-01-01 to 2026-09-30 (2161 trading days, 45 Nifty 50 tickers, 20 bps per side). 95% CIs: stationary bootstrap (10,000 resamples, mean block 21 days, seed 20261026). Run `20261027-111713-backtest-walkforward`.

| Strategy | Sharpe [95% CI] | Max drawdown [95% CI] | Total return | Sharpe minus B&H [95% CI] |
|---|---|---|---|---|
| Buy-and-hold (equal weight) | 0.93 [0.19, 1.78] | -36.2% [-58.6%, -16.6%] | 282.3% | - |
| Random Forest | 0.79 [0.07, 1.61] | -34.4% [-55.9%, -15.1%] | 161.9% | -0.14 [-0.35, 0.10] |
| RF + HMM | 0.20 [-0.46, 1.00] | -19.8% [-36.9%, -6.9%] | 9.5% | -0.73 [-1.23, -0.19] |

- RF 5-day directional hit rate: 52.9% [52.0%, 53.7%] (n = 97,020 ticker-days); always-predict-up baseline: 53.2% [52.3%, 54.2%]; difference -0.4% [-0.7%, -0.1%].
- Binomial test vs always-up baseline (53.2%, non-overlapping 5-day windows, n = 19,440): hit rate 53.5%, p = 0.455.
- Random Forest: permutation test vs randomly shifted signals p = 0.552 (shuffled signals, zero cost: p = 0.469); per-ticker Sharpe minus B&H -0.10 [-0.12, -0.08], wins 3/45, Wilcoxon p = 6.25e-12. **Verdict: does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0).**
- RF + HMM: permutation test vs randomly shifted signals p = 0.222 (shuffled signals, zero cost: p = 0.525); per-ticker Sharpe minus B&H -0.53 [-0.63, -0.43], wins 1/45, Wilcoxon p = 1.14e-13. **Verdict: does NOT beat buy-and-hold (Sharpe diff CI includes or is below 0).**

Full numbers: `results/runs/20261027-111713-backtest-walkforward/report.md` and `metrics.json`.

## Limitations

- **Survivorship bias:** The backtest universe applies today's Nifty 50 constituents retrospectively from 2018 to 2026 (and only the 45 tickers with continuous price history across the window), ignoring historical index additions and deletions.
- **Execution cost assumptions:** A flat 20 bps cost per side is assumed with no slippage or market impact modeled; real-world execution in volatile conditions would degrade net performance further.
- **No demonstrated edge over buy-and-hold:** The strategy fails to achieve a statistically significant edge over equal-weight buy-and-hold; the paired Sharpe difference 95% bootstrap confidence interval includes zero and is predominantly negative.
- **Educational and research use only:** Not investment advice, a recommendation, or an offer to buy/sell securities. Past backtest results do not guarantee future live performance.
