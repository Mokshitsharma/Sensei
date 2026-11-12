# Accuracy plan (started 2026-11-12)

Goal: h1 touch-target hit rate >= 80% on the one-shot test, with a positive edge over the baseline and positive expectancy after costs (0.1%/side).
Every step reports results in the RESULTS.md format: hit rate, baseline, edge with 95% CI, coverage, avg distance, and expectancy after costs.
The current test record stays frozen. The forward log is the final test.
Run heavy steps one at a time. Stop if free RAM drops below 1.5 GB.

## Phase 0: setup
- [x] Fix the broken test and commit the pending UI work (e4d0b66)
- [ ] Record the baseline: re-read the current CV and test numbers for h1, h5, h10 and h21
- [ ] Add expectancy-after-costs to the standard results table

- [ ] Fix the partial 2026-11-11 bar in market.duckdb and prices.parquet before any retraining
- [ ] Use historical Nifty 50 constituents (survivorship bias)
- [ ] Check split and bonus adjustments in the price panel

- [ ] Test reuse: the 2024-09-25 test is already spent. Pick every change on CV only; reserve a new untouched holdout (the last 6 months) for one final check
- [ ] Real Indian costs: delivery STT 0.1% per side + stamp + exchange + DP charge (about 0.12-0.15% per side), not a flat 0.1%
- [ ] Back up SENSEI_HOME (forward log, Optuna DB, data) to a second disk or cloud; the forward log cannot be recreated
- [ ] Data source fallback: yfinance can break or rate-limit; add NSE bhavcopy as a second source
- [ ] Signal timing: a "close" entry needs a ~15:20 snapshot and a model run before 15:30, or use next-open entry only
- [ ] Wider universe (Nifty 100/200): more signals at the 80% threshold
- [ ] Heavy jobs (GDELT, FinBERT, TCN) can run on a free Kaggle or Colab notebook to spare local RAM

## Phase 1: models (no new data)
- [ ] 1. Ship TCN for 3M, 6M and 1Y (the ablation chose it; it is not in the bundle)
- [ ] 2. Add CatBoost and XGBoost; average the calibrated probabilities with LightGBM
- [ ] 3. Add DoubleEnsemble-style sample reweighting and feature selection
- [ ] 4. Apply isotonic calibration; pick the h1 threshold at 82% on CV (CV ran 4.8 pp above test)
- [ ] 5. Add Alpha158-style factors and sector-relative momentum and volatility

## Phase 2: labels
- [ ] 6. Triple-barrier labels (target, stop, time limit)
- [ ] 7. Entry at the next open; label the gap-skip case
- [ ] 8. Meta-label model for h1 signals (gap risk, VIX, regime, days to earnings, recent hit rate)

## Phase 3: new free data (keep only if walk-forward ablation shows a gain)
- [ ] 9. NSE bhavcopy delivery %
- [ ] 10. FII/DII daily flows (FII/DII ratio)
- [ ] 11. F&O bhavcopy OI change and PCR per stock
- [ ] 12. Earnings calendar
- [ ] 13. GDELT news (2015 onward) scored with FinBERT, in batches: sentiment mean, headline count, sentiment change
- [ ] 14. Lookahead check: use only data published before 15:45 IST on the signal day

## Phase 4: product
- [ ] 15. Down-side model (99% of signals are long now)
- [ ] 16. Regime gating (VIX >= 20, bear regime)
- [ ] 17. Volatility-based position sizing

## Phase 5: proof
- [ ] 18. CPCV with purge and embargo; log every trial; deflated Sharpe
- [ ] 19. One-shot test of the final config; write RESULTS.md
- [ ] 20. Create the forward scheduled task (needs the user's confirmation); 3 months of forward data before any public claim

## Cleanup (from the 12 Nov audit)
- [ ] Remove the invented numbers in the UI (PhoneStory.tsx, stock/[ticker]/loading.tsx)
- [ ] Wire PaperTradePanel into /portfolio, or hide the page
- [ ] Point the frontend at /api/app/* only, so the lean API works on Render
- [ ] Move the v1 stack (RF, LSTM, TCN, PPO, HMM, FinBERT voting, Streamlit app.py) to an archive branch
- [ ] Remove unused api.ts methods and the 8 unused Python modules
- [ ] Delete frontend/.next, infra/.terraform and the root *.log files (about 1.2 GB)
- [ ] Rewrite the README: it still advertises the v1 stack and Streamlit
- [ ] Serve or drop h42 (trained, not served)
- [ ] Model drift monitoring, a retraining schedule and model cards
- [ ] Pin requirements again (sklearn and streamlit are now `>=`); check that the old pickles still load
- [ ] Frontend tests; fix the remaining security advisories
- [ ] Write the client report honestly (HANDOFF item 2)
- [ ] Deploy: Render services, HF Space, push (the user runs the push)
- [ ] Legal: publishing buy/sell calls in India needs SEBI Research Analyst registration; until then present them as education with a clear disclaimer
- [ ] Note: .gitignore now ignores *.pt, *.onnx, *.joblib and *.zip; new model files need `git add -f`
