# Pre-registration: low-turnover use of the label signal (written 2026-11-28, before any result)

Status: DRAFT, waiting for the owner's approval. Frozen on approval; never changed after a result is seen.
Development rows only (labels resolving before 2026-05-11). The holdout (2026-05-11 to 2026-11-09) stays sealed; its single use needs a pass here AND a separate owner approval.

## Why
The frozen label rule sorts stocks (Strong Bullish − Strong Bearish spread 0.410% per week, 95% CI 0.216% to 0.593%, before costs; `reports/data/forecast/labels_cv.json`), but the weekly trading levers did not survive costs (`reports/data/forecast/levers.json`). Holding for a month cuts turnover, so costs are paid about a quarter as often.

## Signal (unchanged, no tuning)
The approved label rule (`brain/PREREG/2026-11-28-label-rule.md`) on the existing CV out-of-fold inputs at h = 5: ranking score (`results/forecast/h5/rank_oof.parquet`) and calibrated P(up 1σ), P(down 1σ), P(target before stop) (`results/forecast/h5/oof.parquet`). No model is retrained. No input, threshold or band is changed.

## Portfolio: one trial, `M21_SB5`
- Rebalance every 21 trading sessions (about 4 weeks; non-overlapping, on the corrected `fc1` calendar). Positions are held 21 sessions: from the next open after the signal day to the close 21 sessions later.
- Buys: up to 5 names labelled **Strong Bullish** on the rebalance day, highest S first.
- Hold band: a held name is kept while its label on the rebalance day is Bullish or Strong Bullish (S >= 0.6); otherwise it is sold.
- Sector cap: at most 2 names per sector (sectors as in `src/data/nifty50.py`).
- Equal weight, 1/5 per slot. A slot with no qualifying name stays in cash (0 return), so cash drag counts against the strategy.
- Returns: newly bought names pay the gap from the signal close to the next open; held names earn close to close. Benchmark: the same-day equal-weight universe over the same 21 sessions.
- Costs: 0.15% per side on traded weight (STT 0.1% buy and sell, stamp duty, exchange, SEBI, GST, DP charge, slippage). Stress: 0.30% per side.
- Code: a new `src/forecast/lowturn.py` reusing `src/forecast/levers.simulate` conventions (written after approval; unit-tested on synthetic data before the run).

## Pass bar (all must hold on CV, base costs)
1. Mean net excess per rebalance > 0 with t > 2.5.
2. At least 55% of rebalances positive (the existing rule; not lowered).
3. The top 3 months make less than 50% of the net P&L.
4. Mean net excess per rebalance at stress costs > 0.
5. Mean rank IC between S on the rebalance day and the 21-session excess return > 0.
6. At least 150 rebalances. The weekly bar was 300; a monthly strategy over the development period cannot reach 300, and 150 is set here before any result.
7. Deflated Sharpe >= 0.95. Trial counter: research question `swing_rank`, currently 29 trials (21 + 8 levers); this round adds 1, so N = 30. DSR uses the per-rebalance series of all 30 trials, annualised before the variance is taken (`src/acc/dsr.py`).

Reported whatever the result: every number above, turnover, average number of names held, cash share, absolute return per rebalance vs. buy-and-hold Nifty 50 and the equal-weight 58, and a yearly breakdown. Logged to MLflow; trial registered in `trials.json`.

## Decision
- **Pass**: report; then a separate request to the owner for the single holdout test of exactly this trial (models and calibrators as frozen; no change).
- **Fail**: report; the trading question for this signal is closed until new data or a new pre-registered idea. The labels stay a research view.
