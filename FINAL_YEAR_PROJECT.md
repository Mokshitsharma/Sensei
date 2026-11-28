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
- Data-quality finding: 19 NSE sessions missing from yfinance's index series (2.10% of 5-day windows affected); corrected calendar (`src/data/nse_extra_sessions.json`). Source access decisions: `brain/SOURCES.md`.

### 3. Method
- Labels: touch of close·exp(±k·σ·√h), k ∈ {1, 1.5, 2}, h ∈ {1, 5, 21, 63, 126}; triple-barrier label (target / ATR stop / time-out, López de Prado).
- Features: 79 price, volume, cross-sectional, macro and support/resistance features plus Alpha158-style features; all computed from data available at the decision close (verified by a future-price perturbation test).
- Models: LightGBM classifiers with per-fold gain-based feature selection; LightGBM regressor for the cross-sectional ranking.
- Validation: combinatorial purged CV with embargo (3 covering folds of 6 groups); a sealed one-shot holdout (2026-05-11 to 2026-11-09) enforced in code.
- Calibration: isotonic (Platt when thin) fitted inside each fold on the latest 25% of training dates; Brier score, Brier skill vs. base rate, ECE, reliability tables.
- Pre-registration: every rule (labels, pass bars, levers, pick rule) committed to `brain/PREREG/` before it ran and frozen on approval.
- Multiple testing: trial counter per research question and the Deflated Sharpe Ratio (Bailey & López de Prado).
- Audit: independent recomputation from bhavcopy, shuffled-label, extra-lag and random-canary leak tests, MLflow experiment log.
- Costs: 0.15% per side (STT, stamp duty, exchange, SEBI, GST, DP charge, slippage), 0.30% stress.

### 4. Results (all from saved outputs; `reports/AUDIT.md`, `reports/FORECAST_ENGINE.md`)
- Audit: 7 of 8 random rebalances reproduced within 0.05 pp from bhavcopy (the 8th = the calendar defect); shuffled labels collapse the edge; canary feature ~0 importance.
- Calibration: 36 of 45 (h, level) models calibrated (ECE ≤ 0.03, Brier skill > 0); failures concentrate in downside levels and the 6-month horizon.
- Labels: monotonic mean excess from Strong Bearish to Strong Bullish; spread 0.410% per week, 95% CI 0.216% to 0.593% (before costs).
- Trading levers: 0 of 8 eligible; best Deflated Sharpe 0.228 over 29 trials. The earlier best swing result (0.187% per rebalance) fell to 0.068% after a retrain on corrected data: re-fit noise changed about a third of daily picks.
- Discussion: a real but small cross-sectional signal that is calibrated as a probability but too weak to trade after Indian delivery costs.

### 5. Live forward-test plan
- From the first cloud run, every evening (GitHub Actions, 16:45 IST): one call per stock saved with the model fingerprint; scored automatically after 5 sessions (target first / stop first / time-out, net of costs).
- Weekly: live calibration (ECE, PSI vs. CV; drift flag at ECE > 0.05 or PSI > 0.25), paper portfolio vs. Nifty 50, Sensei vs. analyst calls (when publisher feeds are enabled).
- Holdout: used once, only for a pre-registered pick that passes CV; none so far.
- Report checkpoint: 3 and 6 months of live calls; compare live ECE and label spread with the CV numbers.

### 6. Limitations
- Labels are relative to the 58 stocks ("bearish" = likely to lag, not to fall) and are not a tested trading strategy after costs.
- Reward:risk of the frozen 1-week setup: median 0.70, range 0.44-1.14 across the 58 stocks (2026-11-20 bars; `scripts/forecast_diag.py`): the ATR stop sits further away than the 1σ target.
- yfinance adjusted data; corporate actions from yfinance; NSE terms not fully verified.
- News and NSE positioning features unused (news file missing); analyst headline feeds disabled until terms are reviewed.
- Live track record is short at submission time; holdout unused.
- Regulatory: publishing recommendations in India may require SEBI RA registration; the product is framed as education.

### 7. Reproducibility
- Code, pre-registrations, audit and reports in the repository; `PROGRESS.md` lists every command. Experiments in MLflow (`SENSEI_HOME/mlflow.db`).
