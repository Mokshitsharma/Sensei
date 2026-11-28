# Pre-registration: Phase 2 forecast engine (written 2026-11-28, before any model result)

Status: DRAFT, waiting for the owner's approval. Frozen on approval; never changed after a result is seen.
Only development rows are used (label resolves before 2026-05-11). The holdout (2026-05-11 to 2026-11-09) stays sealed; its single use needs a separate approval.

Disclosure: before writing this file, the label base rates on development rows at h = 5 were printed once to check the label code (up 1σ touched 34.8%, down 1σ 30.1%, target-before-stop 34.5%, stop first 11.3%, time-out 54.2%). No model was trained and no model output was seen.

## 0. Data fix applied to everything below
Calendar = ^NSEI dates plus the 18 NSE sessions it lacks (`src/data/nse_extra_sessions.json`, from NSE bhavcopy, `audit/calendar_check.py`). New frames: `src/forecast/frame.py` (`fc1`). Features: v1 target-panel CANDIDATES + Alpha158-style ALPHA (79 + sector). The NSE/earnings/news EXT features are not used: `news.parquet` does not exist, so EXT would be partly empty.

## 1. Target ladder (touch probabilities)
- Horizons h (trading sessions): 1, 5, 21, 63, 126. (The brief says "4D (1 week of trading)"; a trading week is 5 sessions. Owner to confirm 5 or 4 at approval.)
- Levels from the close of t: up `close·exp(+k·σ·√h)`, down `close·exp(−k·σ·√h)`, k ∈ {1.0, 1.5, 2.0}; σ = 21-day std of daily log returns. Path = t+1 .. t+h (highs for up, lows for down).
- One LightGBM binary classifier per (h, side, k): learning_rate 0.03, num_leaves 15, min_child_samples 500, feature_fraction 0.7, bagging 0.7 every round, lambda_l2 5, 300 rounds, seed 42. Per fold, features = top 40 by gain of a 150-round model on the fold's fit rows, plus sector. No tuning.
- Training rows strided as acc_run (h=1:1, 5:2, 21:5, 63:10, 126:20).

## 2. Triple barrier: P(target before stop)
- Target = the k-level up target above (k ∈ {1.0, 1.5, 2.0}); stop = `close − 1.0 × ATR14 × √h` (ATR14 = 14-day mean true range); time-out at the close of t+h.
- A day whose open is past a barrier resolves to that barrier; a day touching both resolves as the stop. Label = 1 if the target comes first.
- Same model recipe as section 1, one model per (h, k).

## 3. Calibration (inside each CV fold only)
- CV: the existing 3 covering purged, embargoed folds (6 groups, 2 test groups each, embargo h).
- Within each fold's training rows: the latest 25% of dates are the calibration set; rows whose label ends after the first calibration date are purged from the fit set. The model is fit on the fit set, the calibrator on the calibration set, then the test fold is scored.
- Calibrator: isotonic if the calibration set has >= 200 positives and >= 200 negatives, else Platt.
- Reported per (h, label): rows, base rate, Brier (calibrated, raw, base-rate forecast), Brier skill score vs base rate, ECE (10 equal-width bins), reliability table. Baseline "always-up" = the training base rate as the forecast.
- Product bar (for Phase 3 use): a (h, label) model is "calibrated" if ECE <= 0.03 and Brier skill > 0 on CV. Models that fail are shown as research only.

## 4. Profit levers (new trials of research question `swing_rank`; CV only)
Ranking model = acc_run's ranking regressor (`rank_cv`, same params) re-run on the fc1 frames with CANDIDATES + ALPHA, h = 5 and h = 10 (and h = 126 for the filter in L8). Portfolio: long 5 names vs. the same-day equal-weight universe; newly bought names enter at the next open; costs 0.15% per side per traded weight (stress 0.30%).
Base = L1. Each other trial changes one thing from L1, except L4 (the grid cell).
- L1 `R5_B15`: rebalance every 5 sessions (h5 scores), keep a held name while it ranks in the top 15.
- L2 `R5_B20`: hold band top 20.
- L3 `R10_B15`: rebalance every 10 sessions with h10 scores.
- L4 `R10_B20`: both.
- L5 `VOL`: weights proportional to 1/σ (normalised), rebalanced to target each period; cost on |Δweight|.
- L6 `SLTP`: per held name and period, exit at the 1.0σ target or the ATR stop of section 2 (h = the rebalance period), whichever comes first (gaps exit at the open); exited weight sits in cash (0 return) for the rest of the period; the exit pays a sell.
- L7 `SEC2`: at most 2 names per sector.
- L8 `COMB`: candidates limited to the top half of the universe by the h126 ranking score of the same date; h5 rank picks within it. Evaluated only on dates where an h126 score exists.
That is 8 new trials; `swing_rank` goes from 21 to 29.

Eligibility (all on CV, base costs): mean net excess per rebalance > 0 with t > 2.5; at least 55% of rebalances positive (never lowered); top 3 months < 50% of net P&L; mean daily rank IC > 0; at least 300 rebalances; **and Deflated Sharpe >= 0.95** with all 29 trials.
Pick: the highest DSR among eligible trials. Reported for every trial: the above, stress-cost mean, turnover, absolute return per period vs. buy-and-hold Nifty and vs. equal-weight 58.
If nothing is eligible, no holdout is used and the levers stay research only.

## 5. Holdout
Only if a trial is eligible and the owner approves: one run of that single trial on the holdout (models trained on all development rows), reported whatever it shows, recorded permanently.
