# Sensei: calibrated, pre-registered price-target forecasting for NSE large caps
## Outline for the final-year project report

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

### 1. Problem
- Analyst price targets are single numbers without probabilities, horizons or a public track record.
- Goal: for 58 large NSE stocks, publish targets with probabilities that come true as often as they say (calibration), score every call automatically, and test honestly whether the signal survives costs.
- Research questions: (1) Can touch probabilities for volatility-scaled targets be calibrated across 1 day to 6 months? (2) Does a ranking/label built on them sort future returns? (3) Does any trading rule built on it survive realistic Indian costs and multiple-testing correction?

### 2. Data
- Daily OHLCV, 2005 to 2026-11, 58 stocks (current Nifty 50 plus recent leavers, to reduce survivorship bias), Nifty 50 index, India VIX, USD/INR, Brent, S&P 500 (yfinance, auto-adjusted).
- NSE bhavcopy archive as an independent second source (audit); NSE bulk/block deal files collected point in time.
- Data-quality finding: 19 NSE sessions missing from yfinance's index series, affecting 2.10% of 5-day development windows [`audit/out/calendar.json`]; corrected calendar for the forecast engine (`src/data/nse_extra_sessions.json`; the older v1/v2 pipelines keep the index calendar). Source access decisions: `brain/SOURCES.md`.

### 3. Method
- Labels: touch of close·exp(±k·σ·√h), k ∈ {1, 1.5, 2}, h ∈ {1, 5, 21, 63, 126}; triple-barrier label (target / ATR stop / time-out, López de Prado).
- Features: 79 in total (price, volume, cross-sectional, macro, support/resistance and Alpha158-style), all computed from data available at the decision close; a future-price perturbation test changed none of the 79 on or before the cut-off [`audit/out/leak_tests.json`].
- Models: LightGBM classifiers with per-fold gain-based feature selection; LightGBM regressor for the cross-sectional ranking.
- Validation: combinatorial purged CV with embargo (3 covering folds of 6 groups); a sealed one-shot holdout (2026-05-11 to 2026-11-09) enforced in code.
- Calibration: isotonic (Platt when thin) fitted inside each fold on the latest 25% of training dates; Brier score, Brier skill vs. base rate, ECE, reliability tables.
- Pre-registration: every rule (labels, pass bars, levers, pick rule) committed to `brain/PREREG/` before it ran and frozen on approval.
- Multiple testing: trial counter per research question and the Deflated Sharpe Ratio (Bailey & López de Prado).
- Audit: independent recomputation from bhavcopy, shuffled-label, extra-lag and random-canary leak tests, MLflow experiment log.
- Costs: 0.15% per side (STT, stamp duty, exchange, SEBI, GST, DP charge, slippage), 0.30% stress.

### 4. Results (development data and cross-validation only; the holdout has not been used)
Every number names the saved output it comes from (summarised in `reports/AUDIT.md` and `reports/FORECAST_ENGINE.md`).
- Audit: 7 of 8 random rebalances reproduced within 0.05 pp from NSE bhavcopy; the 8th spans a missing session (the calendar defect) [`audit/out/recompute.json`, `audit/out/recompute_seed1.json`]. Shuffled training labels: mean daily IC 0.0041, 95% CI −0.0033 to 0.0114 (collapsed); random canary feature: 0.03-0.45% of the gain vs. 1.23% for an average feature [`audit/out/leak_tests.json`].
- Calibration: 36 of 45 (h, level) models meet ECE ≤ 0.03 and Brier skill > 0; the 9 failures are downside levels at 21-63 days and five 126-day models [`reports/data/forecast/h*_cv.json`]. Calibration is a statement about probabilities, not accuracy: the base-rate forecast is the baseline every model is compared with (Brier skill score).
- Labels: mean 5-session excess return rises from Strong Bearish to Strong Bullish; the spread is 0.410% per week, 95% CI 0.216% to 0.593%, before costs [`reports/data/forecast/labels_cv.json`]. By test period it is 0.692%, 0.574% and, in July 2020 to April 2026 (the only fold trained purely on the past), 0.036% with 95% CI −0.263% to 0.332%: not distinguishable from zero [`reports/data/forecast/labels_cv_by_fold.json`].
- Trading levers: 0 of 8 eligible; best Deflated Sharpe 0.228 over 29 trials [`reports/data/forecast/levers.json`]. The earlier best swing result fell from 0.187% to 0.068% per rebalance after a retrain on the corrected data; old and retrained top-5 picks overlapped 64.6% of the time [`reports/data/forecast/score_stability.json`].
- Discussion: a small cross-sectional signal whose probabilities are calibrated but which is too weak to trade after Indian delivery costs. No result here shows a profit.

### 5. Live forward-test plan
- From the first cloud run, every evening (GitHub Actions, five attempts between 16:53 and 22:07 IST): one call per stock saved with the model fingerprint and its publish time; calls not public before 09:15 IST on their first trading day are void and left out of the headline score; scored automatically after 5 sessions (target first / stop first / time-out, net of costs).
- Weekly: live calibration (ECE, PSI vs. CV; drift flag at ECE > 0.05 or PSI > 0.25), paper portfolio vs. Nifty 50, Sensei vs. analyst calls (when publisher feeds are enabled).
- Holdout: used once, only for a pre-registered pick that passes CV; none so far.
- Report checkpoint: 3 and 6 months of live calls; compare live ECE and label spread with the CV numbers.

### 6. Limitations
- Labels are relative to the other stocks in the universe ("Bearish" = likely to lag them, not necessarily to fall) and are not a tested trading strategy after costs.
- Reward:risk of the frozen 1-week setup: median 0.70, range 0.44-1.14 across the 58 stocks (2026-11-20 bars; `scripts/forecast_diag.py`): the ATR stop sits further away than the 1σ target.
- Survivorship bias: the universe is today's Nifty 50 plus eight stocks that left it since 2024, applied back to 2005; earlier leavers and delisted companies are missing, which flatters every historical result.
- Late publication: GitHub starts scheduled runs hours late; only 2 of the first 9 scored dates were public before the open.
- yfinance adjusted data; corporate actions from yfinance; NSE terms not fully verified.
- News and NSE positioning features unused (news file missing); analyst headline feeds disabled until terms are reviewed.
- Live track record is short at submission time; holdout unused.
- Regulatory: publishing recommendations in India may require SEBI RA registration; the product is framed as education.

### 7. Reproducibility
- Result files cited above: `audit/out/` (audit scripts) and `reports/data/forecast/` (copied from `SENSEI_HOME/results/forecast` by `scripts/forecast_report.py`).
- Code, pre-registrations, audit and reports in the repository; `scripts/README.md` lists the commands. Experiments in MLflow (`SENSEI_HOME/mlflow.db`).
