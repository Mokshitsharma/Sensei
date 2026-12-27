# Sensei: research notes

Detailed results, scope and next steps. The overview is in the [README](../README.md).

## Scope

> **Sensei is a calibrated price-target probability and stock-ranking engine for 58 NSE stocks with a live, automatically scored track record. Not a profitable trading strategy yet; see [Limitations](#sensei-v3-limitations).**
>
> Evidence: [audit](../reports/AUDIT.md) (independent re-computation, leak tests, deflated Sharpe) · [forecast engine](../reports/FORECAST_ENGINE.md) (calibration, labels, trading tests) · [summary](../reports/SUMMARY.md).
>
> Labels are relative: **Bearish = likely to lag the other stocks in the 58-stock universe, not necessarily to fall**; Bullish = likely to beat them.
>
> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

The sections below "Sensei v3" describe the earlier multi-model platform (v1/v2), kept for reference.

## Position of the multi-model approach

Rigorous walk-forward backtests show that this multi-model approach does not outperform simple buy-and-hold; it serves as a transparent educational benchmark rather than an alpha generator.

**Labels** (`reports/FORECAST_ENGINE.md`, section 3): labels are relative to the other stocks on the same day (Bearish = likely to lag them, not necessarily to fall). Mean 5-session excess return rises in step from Strong Bearish to Strong Bullish; the Strong Bullish − Strong Bearish spread is 0.410% per week (95% CI 0.216% to 0.593%), before costs, over all cross-validation folds. **It does not hold in recent data:** in July 2020 to April 2026, the only period tested by models trained purely on the past, it is 0.036% (95% CI −0.263% to 0.332%), indistinguishable from zero (`reports/data/forecast/labels_cv_by_fold.json`).

**Trading levers** (section 2): none of the 8 pre-registered levers (rebalance 5/10 days, hold bands, volatility sizing, stop/take-profit, sector cap, 6-month filter) passed; the best Deflated Sharpe was 0.228 over 29 trials. A retrain on the corrected calendar cut the old swing edge from 0.187% to 0.068% per rebalance: it was not robust.

<a id="sensei-v3-limitations"></a>**Limitations.** The labels sort stocks but are not a tested trading strategy after costs; labels are relative ("Bearish" = likely to lag the other stocks, not necessarily to fall); reward:risk of the frozen 1-week setup has a median of 0.70 (range 0.44-1.14 on the 2026-11-20 bars, `scripts/forecast_diag.py`); news and NSE positioning features are off (news file missing); analyst feeds stay off until their terms are reviewed; the holdout is still unused.
- **Survivorship bias:** the 58 stocks are today's Nifty 50 plus eight that left it since 2024, applied back to 2005. Companies that shrank, were delisted or left the index earlier are missing, which flatters every historical result, including the ones above.
- **Late calls:** GitHub starts scheduled runs hours late, so only 2 of the first 9 scored dates (27 Nov to 15 Dec 2026) were public before the market opened. Every date now carries a publish time; a call that was not public before 09:15 IST on its first trading day is void: shown on the Scorecard, never counted in the headline score (`src/forecast/publication.py`).

### Walk-Forward Out-of-Sample Backtest Results

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

### Limitations

- **Survivorship bias:** The backtest universe applies today's Nifty 50 constituents retrospectively from 2018 to 2026 (and only the 45 tickers with continuous price history across the window), ignoring historical index additions and deletions.
- **Execution cost assumptions:** A flat 20 bps cost per side is assumed with no slippage or market impact modeled; real-world execution in volatile conditions would degrade net performance further.
- **No demonstrated edge over buy-and-hold:** The strategy fails to achieve a statistically significant edge over equal-weight buy-and-hold; the paired Sharpe difference 95% bootstrap confidence interval includes zero and is predominantly negative.
- **Educational and research use only:** Not investment advice, a recommendation, or an offer to buy/sell securities. Past backtest results do not guarantee future live performance.

### Price-Target Win Rate (goal: 80%)

**Result: the 80% goal is not met.** No horizon reached 80% on the held-out test.

A price target is a level k × σ√h away from today's close (σ = 21-day daily volatility, k ∈ {0.5, 1, 1.5, 2}), on the up or down side. It wins when the daily high (or low) touches it within h trading days. One LightGBM classifier per (side, k) predicts the touch; isotonic calibration and a threshold picked on cross-validation decide what is published. Guards: targets closer than 0.5σ√h never count; baselines are the touch rate at the same distance with no model; coverage is reported with every win rate; at most 50 Optuna trials per horizon; the test window was evaluated once with frozen configs.

| Horizon | CV win rate (coverage) | Test win rate (coverage) | Test baseline | Test edge [95% CI] |
|---|---|---|---|---|
| 1 day | 80.5% (8.0%) | 75.7% (5.2%) | 56.8% | +18.9 pp [+14.5, +22.0] |
| 1 week | not reachable on CV | nothing published | – | – |
| 2 weeks | 80.9% (0.8%) | 71.1% (5.3%) | 60.9% | +10.2 pp [+2.9, +16.6] |
| 1 month | 82.8% (1.0%) | 73.2% (9.2%) | 62.2% | +11.0 pp [−3.3, +20.3] |

- Test: 2024-09-25 to 2026-11-09, 58 stocks. CV: combinatorial purged CV (6 groups, 15 splits, purge + embargo = h) on earlier data.
- Every published target is at the smallest distance, k = 0.5 (0.6% to 2.2% from the close on test). Larger k never reached 80% on CV.
- The model beats the same-distance baseline (CI above zero at 1 day and 2 weeks), but by less than the 80% bar needs.
- CV win rates are optimistic: thresholds were picked on the same out-of-fold rows. On test, coverage rose and win rates fell.
- "Close within ±X of the predicted price" and "close inside the predicted range" have no edge over same-distance or same-width baselines.
- A forward test now logs each day's targets before the outcome is known (`scripts/targets_forward.py`).

Code: `scripts/targets_run.py`, `src/targets/`. Full tables: `results/targets/RESULTS.md`.

## 🔮 Future Improvements

1. **Per-stock model training** — automated training pipeline for all 50 Nifty stocks (current models trained on HDFCBANK only)
2. **Real-time WebSocket streaming** — live price tick updates instead of on-demand fetch
3. **Portfolio optimizer** — Markowitz / Kelly Criterion multi-stock allocation view
4. **Transformer model** — Temporal Fusion Transformer for longer-horizon (10–30 day) forecasting
5. **Alert system** — Telegram / email push notifications on signal changes
6. **Realistic backtest** — slippage, partial fills, position sizing, and commission modelling
7. **Options intelligence** — OI data, PCR, IV skew integration for derivatives traders
