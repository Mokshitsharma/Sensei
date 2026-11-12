# Accuracy and profit results (v2)

Generated 2026-11-12 20:00 by `scripts/acc_report.py`.

## Method

**Data.** Daily OHLCV for 58 Nifty 50 stocks (current members plus recent leavers), 2005 to 2026-11-11. The data was re-downloaded on 2026-11-12, which fixed a partial bar and the dividend adjustment for two stocks.

**What is predicted.** For horizon h trading days, "price touches close × exp(±k·σ·√h) within h days", where σ is the 21-day volatility and k is one of 0.5, 0.75, 1.0 (v1: 0.5, 1.0, 1.5, 2.0). One classifier is trained per side and k.

**Accuracy (the old way).** A published target counts as a win if price touches it within h days. The edge is the win rate minus the best same-distance baseline (always-up, or a random side), with a 95% CI from a stationary bootstrap over dates.

**Profit.** Each published signal is simulated as a trade:
- Entry at the next open; skipped if the open is already past the target.
- Exit at the target if touched, otherwise at the close on day h.
- Real Indian delivery costs: 0.15% per side base, 0.30% stress (STT, stamp duty, exchange charges, DP charge, slippage).
- Expectancy = mean net log return per trade.
- Short trades need stock futures.

**Validation.**
- The 2024-09-25 test window was already used, so it is spent.
- Development data = rows whose label resolves before 2026-05-11.
- New one-shot holdout = 2026-05-11 to 2026-11-09.
- CV = 3 purged, embargoed time folds. Every threshold, calibrator, meta model and EV map applied to a fold is fitted on the other folds only (nested), so CV numbers are not tuned on the rows they score.

**Publish rules compared.**
1. **Threshold**: the smallest calibrated probability whose CV win rate is at least 80% (v1) or 82%.
2. **Meta**: a second model on the threshold signals, predicting a profitable trade.
3. **EV (profit-first)**: an isotonic map from model probability to expected net return. Publish the best (side, k) when the expected return is above 0.1% (fixed, not tuned).

**Selection** (pre-registered in `brain/ACCURACY-PREREG.md` before any holdout use). An EV candidate must have:
- at least 300 trades
- expectancy > 0
- an edge CI lower bound > 0
- at least 55% of months positive
- top 3 months under 50% of profit

The pick is the eligible candidate with the highest t-statistic. Its holdout is used once. It goes live only if the holdout expectancy and edge CI are both > 0.

**Models.** LightGBM (v1 params), XGBoost, CatBoost, their mean, and DoubleEnsemble-lite. Alpha158-style price/volume features are selected per fold (top 40 by gain). Phase 3 features: NSE delivery %, F&O OI/PCR (2016 on), FII/DII/client index-futures positioning, earnings proximity, and Google News + FinBERT headline tone (lagged one day).

## h = 1 trading day

### Threshold rule (CV, accuracy-first)

| exp | what | signals | coverage | win rate | best baseline | edge pp (95% CI) | exp/trade next open, long |
|---|---|---|---|---|---|---|---|
| v1 | old frozen config | 10509 | 4.6% | 80.5% | 64.1% | +16.4 (15.2%, 17.5%) | -0.125% |
| t82 | v1 + 82% CV threshold + k=0.75 | 2815 | 1.2% | 83.3% | 63.8% | +19.4 (17.3%, 21.5%) | -0.056% |
| alpha | + Alpha158-style features | 5409 | 2.4% | 81.8% | 64.1% | +17.7 (16.3%, 19.1%) | -0.114% |
| xgb | XGBoost | 4699 | 2.1% | 79.0% | 63.3% | +15.6 (12.6%, 18.6%) | -0.084% |
| cat | CatBoost | 592 | 0.3% | 75.8% | 55.0% | +20.9 (1.1%, 37.1%) | 0.393% |
| ens | mean of LightGBM, XGBoost, CatBoost | 5304 | 2.3% | 81.2% | 61.6% | +19.7 (17.2%, 22.1%) | 0.006% |
| de | DoubleEnsemble-lite | 2197 | 1.0% | 84.1% | 64.1% | +20.0 (17.7%, 22.2%) | -0.131% |
| tb | triple-barrier label | 0 | 0.0% | – | – | – | – |
| ext | + NSE delivery/OI/PCR, FII positioning, earnings, news | 5696 | 2.5% | 81.8% | 63.2% | +18.6 (17.1%, 20.0%) | -0.077% |

### Meta-label filter (CV)

| exp | signals | win rate | edge pp | exp/trade next open, long |
|---|---|---|---|---|
| v1 | 686 | 84.3% | +20.2 (14.5%, 25.2%) | 0.691% |
| t82 | 217 | 91.7% | +29.2 (22.9%, 33.2%) | -0.155% |
| alpha | 1635 | 82.9% | +18.9 (15.8%, 21.6%) | -0.127% |
| ens | 702 | 73.5% | +13.9 (4.5%, 22.1%) | -0.298% |
| de | 0 | – | – | – |

### Profit-first (EV) rule (CV, entry at next open)

| exp | sides | trades | win rate | edge pp (95% CI) | exp/trade | stress | profit factor | t-stat | months + | top-3 months share |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | long | 1293 | 74.3% | +25.6 (21.6%, 29.3%) | 0.041% | -0.259% | 1.06 | 0.60 | 43/120 | 501% |
| v1 | both | 2086 | 59.7% | +23.9 (20.0%, 27.9%) | 0.002% | -0.298% | 1.00 | 0.04 | 56/153 | 6757% |
| t82 | long | 1306 | 76.8% | +26.4 (22.5%, 30.2%) | 0.082% | -0.218% | 1.14 | 1.24 | 48/116 | 263% |
| t82 | both | 1510 | 74.9% | +25.3 (21.6%, 28.6%) | 0.051% | -0.249% | 1.08 | 0.86 | 56/122 | 367% |
| alpha | long | 1096 | 75.8% | +27.7 (22.7%, 32.2%) | 0.092% | -0.208% | 1.14 | 1.15 | 52/113 | 224% |
| alpha | both | 1255 | 73.5% | +26.8 (22.2%, 31.2%) | 0.051% | -0.249% | 1.07 | 0.71 | 56/120 | 362% |
| xgb | long | 1586 | 78.4% | +20.5 (15.3%, 25.4%) | 0.071% | -0.229% | 1.09 | 0.96 | 57/121 | 299% |
| xgb | both | 1836 | 77.4% | +21.7 (16.7%, 26.2%) | 0.068% | -0.232% | 1.08 | 1.01 | 74/150 | 314% |
| ens | long | 846 | 80.3% | +29.3 (23.1%, 34.6%) | 0.458% | 0.158% | 1.68 | 4.37 | 49/101 | 104% |
| ens | both | 1006 | 77.0% | +27.9 (21.8%, 33.1%) | 0.357% | 0.057% | 1.50 | 3.84 | 53/117 | 116% |
| de | long | 892 | 72.9% | +30.5 (26.1%, 34.3%) | 0.146% | -0.154% | 1.23 | 1.80 | 58/115 | 203% |
| de | both | 918 | 72.4% | +30.1 (25.8%, 33.8%) | 0.125% | -0.175% | 1.19 | 1.56 | 57/116 | 232% |

**Pre-registered pick:** none eligible: no product for this horizon, holdout not used.
Failed checks across 12 candidates: months_pos>=55% (12), top3<50% (12).

## h = 5 trading days

### Threshold rule (CV, accuracy-first)

| exp | what | signals | coverage | win rate | best baseline | edge pp (95% CI) | exp/trade next open, long |
|---|---|---|---|---|---|---|---|
| v1 | old frozen config | 3881 | 1.7% | 72.9% | 56.1% | +16.9 (13.8%, 20.0%) | 0.038% |
| t82 | v1 + 82% CV threshold + k=0.75 | 1745 | 0.8% | 82.0% | 63.4% | +18.6 (15.4%, 21.5%) | 0.079% |
| alpha | + Alpha158-style features | 1543 | 0.7% | 81.3% | 63.4% | +17.9 (13.6%, 21.4%) | -0.098% |

### Profit-first (EV) rule (CV, entry at next open)

| exp | sides | trades | win rate | edge pp (95% CI) | exp/trade | stress | profit factor | t-stat | months + | top-3 months share |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | long | 22406 | 27.8% | +11.5 (10.3%, 12.7%) | -0.104% | -0.404% | 0.92 | -4.17 | 104/205 | – |
| v1 | both | 24233 | 28.7% | +12.3 (10.8%, 13.8%) | 0.028% | -0.272% | 1.02 | 1.07 | 106/205 | 218% |
| t82 | long | 6087 | 63.8% | +19.4 (16.4%, 22.0%) | -0.143% | -0.443% | 0.89 | -2.86 | 122/193 | – |
| t82 | both | 7446 | 62.9% | +19.0 (16.4%, 21.5%) | -0.011% | -0.311% | 0.99 | -0.24 | 117/195 | – |
| alpha | long | 4687 | 65.0% | +19.3 (15.7%, 22.6%) | -0.233% | -0.533% | 0.82 | -3.85 | 113/170 | – |
| alpha | both | 5677 | 64.0% | +18.8 (16.0%, 21.6%) | -0.116% | -0.416% | 0.91 | -2.16 | 106/176 | – |

### Ranking (CV): long top 5 / short bottom 5 by predicted excess return, rebalanced every h days

Mean daily rank IC 0.039, IC IR 0.223.

| portfolio | rebalances | mean net / rebalance | t-stat | share positive | annualised | top-3 months share |
|---|---|---|---|---|---|---|
| long-short | 863 | 0.040% | 0.37 | 48.3% | 2.0% | 203% |
| long top 5 vs. market | 863 | 0.087% | 1.22 | 50.3% | 4.4% | 55% |
| long-short before costs | 863 | 0.640% | 5.91 | 58.2% | 32.3% | 14% |

### Ranking + NSE/earnings/news features (CV): long top 5 / short bottom 5 by predicted excess return, rebalanced every h days

Mean daily rank IC 0.0452, IC IR 0.257.

| portfolio | rebalances | mean net / rebalance | t-stat | share positive | annualised | top-3 months share |
|---|---|---|---|---|---|---|
| long-short | 863 | 0.057% | 0.52 | 49.7% | 2.9% | 183% |
| long top 5 vs. market | 863 | 0.155% | 2.1 | 50.9% | 7.8% | 41% |
| long-short before costs | 863 | 0.657% | 6.01 | 58.4% | 33.1% | 17% |

## h = 10 trading days

### Threshold rule (CV, accuracy-first)

| exp | what | signals | coverage | win rate | best baseline | edge pp (95% CI) | exp/trade next open, long |
|---|---|---|---|---|---|---|---|
| v1 | old frozen config | 2905 | 1.3% | 77.2% | 65.2% | +12.0 (6.2%, 16.2%) | -0.792% |
| t82 | v1 + 82% CV threshold + k=0.75 | 433 | 0.2% | 79.4% | 63.2% | +16.3 (4.5%, 24.0%) | -1.177% |
| alpha | + Alpha158-style features | 1033 | 0.5% | 78.4% | 63.4% | +15.0 (6.7%, 21.6%) | -1.050% |

### Profit-first (EV) rule (CV, entry at next open)

| exp | sides | trades | win rate | edge pp (95% CI) | exp/trade | stress | profit factor | t-stat | months + | top-3 months share |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | long | 218636 | 14.1% | -0.4 (-0.6%, -0.2%) | 0.276% | -0.024% | 1.13 | 19.97 | 126/212 | 41% |
| v1 | both | 218644 | 14.1% | -0.3 (-0.6%, -0.1%) | 0.291% | -0.009% | 1.13 | 21.06 | 126/212 | 39% |
| t82 | long | 153581 | 38.0% | +0.6 (-0.3%, 1.6%) | 0.094% | -0.206% | 1.05 | 6.82 | 129/212 | 73% |
| t82 | both | 153789 | 38.1% | +0.7 (-0.3%, 1.6%) | 0.095% | -0.205% | 1.05 | 6.86 | 129/212 | 73% |
| alpha | long | 198814 | 38.8% | +1.7 (1.4%, 2.1%) | 0.162% | -0.138% | 1.08 | 12.61 | 127/212 | 39% |
| alpha | both | 198817 | 38.8% | +1.7 (1.4%, 2.1%) | 0.163% | -0.137% | 1.08 | 12.72 | 127/212 | 39% |

### Ranking (CV): long top 5 / short bottom 5 by predicted excess return, rebalanced every h days

Mean daily rank IC 0.0334, IC IR 0.194.

| portfolio | rebalances | mean net / rebalance | t-stat | share positive | annualised | top-3 months share |
|---|---|---|---|---|---|---|
| long-short | 431 | -0.092% | -0.45 | 46.4% | -2.3% | – |
| long top 5 vs. market | 431 | 0.055% | 0.39 | 49.9% | 1.4% | 146% |
| long-short before costs | 431 | 0.508% | 2.47 | 53.4% | 12.8% | 32% |

## h = 21 trading days

### Threshold rule (CV, accuracy-first)

| exp | what | signals | coverage | win rate | best baseline | edge pp (95% CI) | exp/trade next open, long |
|---|---|---|---|---|---|---|---|
| v1 | old frozen config | 6783 | 3.0% | 78.7% | 67.6% | +11.1 (7.6%, 14.4%) | 0.449% |
| t82 | v1 + 82% CV threshold + k=0.75 | 687 | 0.3% | 77.9% | 67.6% | +10.3 (4.5%, 15.7%) | 0.510% |
| alpha | + Alpha158-style features | 2152 | 1.0% | 78.3% | 67.6% | +10.8 (7.0%, 14.6%) | 0.631% |

### Profit-first (EV) rule (CV, entry at next open)

| exp | sides | trades | win rate | edge pp (95% CI) | exp/trade | stress | profit factor | t-stat | months + | top-3 months share |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | long | 225511 | 15.4% | -0.9 (-1.1%, -0.6%) | 1.020% | 0.720% | 1.35 | 51.68 | 133/212 | 21% |
| v1 | both | 225510 | 15.5% | -0.9 (-1.2%, -0.6%) | 1.011% | 0.711% | 1.34 | 51.22 | 133/212 | 21% |
| t82 | long | 224254 | 40.6% | +0.2 (0.1%, 0.4%) | 0.809% | 0.509% | 1.29 | 45.43 | 137/212 | 18% |
| t82 | both | 224256 | 40.6% | +0.2 (0.1%, 0.4%) | 0.805% | 0.505% | 1.29 | 45.19 | 137/212 | 18% |
| alpha | long | 224641 | 40.4% | +0.1 (0.1%, 0.2%) | 0.811% | 0.511% | 1.29 | 45.55 | 139/212 | 18% |
| alpha | both | 224642 | 40.4% | +0.1 (0.0%, 0.3%) | 0.808% | 0.508% | 1.29 | 45.32 | 139/212 | 18% |

### Ranking (CV): long top 5 / short bottom 5 by predicted excess return, rebalanced every h days

Mean daily rank IC 0.0255, IC IR 0.124.

| portfolio | rebalances | mean net / rebalance | t-stat | share positive | annualised | top-3 months share |
|---|---|---|---|---|---|---|
| long-short | 205 | 0.057% | 0.12 | 50.7% | 0.7% | 486% |
| long top 5 vs. market | 205 | 0.018% | 0.06 | 48.8% | 0.2% | 978% |
| long-short before costs | 205 | 0.657% | 1.34 | 55.1% | 7.9% | 43% |

## Notes

- h1 threshold-rule setups reach 80-84% accuracy with a real edge, but entry at the next open loses money after costs: average target ~0.6% vs. average miss ~-1.6%.
- The h1 v1 meta-filter result (+0.69% per trade) did not replicate on 4 other primaries, so it is treated as luck.
- The h1 EV rule's best setup (`ens`, +0.46% per trade on CV) earned its whole profit in 2020 (COVID crash); 2021-2026 are net negative. The pre-registered rule rejected it.
- Entry at the close is profitable on CV for several setups, but it needs a live intraday feed (signal at ~15:20), which Sensei does not have.
- NSE F&O archives before 2016 return HTTP 403, so OI/PCR features start in 2016. The GDELT news API was rate-limited and was replaced by Google News RSS + FinBERT.
