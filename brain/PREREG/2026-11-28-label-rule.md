# Pre-registration: Phase 3 label rule and live monitoring (written 2026-11-28, before the rule was applied to any data)

Status: APPROVED by the owner 2026-11-28 (in the Claude Code session). FROZEN.
Code: `src/forecast/signals.py` (rule), `scripts/forecast_live.py evaluate` (CV test), `src/forecast/calls.py` (scoring, monitor).

## Label rule (horizon 5 sessions)
Inputs per stock and day: the h5 ranking score, calibrated P(up 1σ), P(down 1σ), P(up 1σ before the stop) (all three h5 models passed the calibration bar).
1. Within each day, percentile ranks of: the ranking score, edge = P(up) − P(down), P(target before stop).
2. S = the mean of the three ranks.
3. S >= 0.8 Strong Bullish; >= 0.6 Bullish; > 0.4 Neutral; > 0.2 Bearish; else Strong Bearish.
4. Gate: a bullish label needs P(up) > P(down), a bearish one P(down) > P(up); otherwise Neutral.
5. Strength = 1 + floor(|S − 0.5| × 10), capped at 5; Neutral = 1.
The labels are relative to the 58 stocks on that day (like an analyst's relative rating), with the absolute gate in step 4.

## Test on CV (development OOF only, no tuning)
- Per label: rows, mean 5-session return, mean excess over the same-day universe, 1σ up/down touch rates, target-first and stop-first shares.
- **Pass** if both hold: (a) mean excess strictly increases from Strong Bearish to Strong Bullish; (b) the daily (Strong Bullish − Strong Bearish) mean excess has a 95% circular-block-bootstrap CI (20-day blocks) above 0.
- If it fails, the product still shows the probabilities and levels (they are calibrated) but the five labels carry "research only".
- The per-stock track record shown on each card = the CV rows of that stock and label: count, mean excess, share where the call "worked" (bullish: up 1σ touched; bearish: down 1σ touched), target-first share.

## Live calls
- Every evening, one call per stock with: label, strength, close, 1σ h5 target, ATR stop (close − 1.0·ATR14·√5), 1σ h5 down level, the three probabilities, reward:risk = (target − close) / (close − stop), the full ladder (h = 1, 5, 21, 63, 126; k = 1, 1.5, 2; p shown only for calibrated models), top 3 SHAP reasons (h5 up 1σ model), the CV track record and the model fingerprint. Stored in DuckDB; a second run for the same day is refused.
- Scoring when the 5 sessions have printed: long from the next open; target first / stop first / time-out (same tie rule as the labels); net = gross − 0.30% round trip.
- Weekly monitor: on >= 50 scored calls, ECE of each probability vs. its outcome; PSI of the live probability distribution vs. CV. Drift flag if ECE > 0.05 or PSI > 0.25.

Production models: trained on development rows only (the holdout stays sealed); same recipe and calibrator split as the CV.
