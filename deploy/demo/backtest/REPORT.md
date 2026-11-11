# Sensei: prediction accuracy by horizon

Run `20261111-041346` · generated 2026-11-11T04:13:53Z · git `871b087`

**Not investment advice. Past performance does not guarantee future results.** Every figure below is from a walk-forward backtest: each prediction was made using only data available on its date.

## What was tested

- **Universe:** 58 stocks: the current NIFTY 50 plus 8 stocks that left the index since 2024. Prices from Yahoo Finance (split/dividend adjusted, demergers back-adjusted). Trading days 2007-09-17 to 2026-11-09.
- **Signal:** BUY when the calibrated probability that the stock beats +0.5% over the horizon is at or above that horizon's threshold. SELL by the mirror rule. Otherwise HOLD.
- **Correct BUY** = the stock's return over the horizon beat the cost hurdle. **Base rate** = the share of all stock/date pairs that beat it, i.e. how often "always BUY" is right.
- **Walk-forward:** models retrained every 63 trading days on labels that had fully resolved by the retrain date. Metrics are measured every 10 trading days.
- **Periods:** thresholds and calibration were fitted on a validation window (~3 years). They were then applied unchanged to the most recent ~2 years with known outcomes (test). The test window was evaluated once. Validation labels all resolve before the test begins.
- **Target:** BUY precision ≥ 80% with coverage ≥ 5% on validation.

## Results on the held-out test period

| Horizon | Test period (prediction dates) | BUY precision [95% CI] | Coverage | Base rate | Precision − base [95% CI] | SELL precision (coverage) | MAPE (flat baseline) | 10–90% band hit (width) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1W (5d) | 2024-10-18 → 2026-11-02 | 35.6% [27.4, 43.7] (n=1029) | 35.5% | 40.8% | -5.2 pp [-12.2, +1.6] | 54.1% (2.9%) | 2.9% (2.7%) | 75.9% (8.4%) | Below 80%; no clear edge over base rate |
| 2W (10d) | 2024-10-11 → 2026-10-26 | 59.8% [41.6, 75.1] (n=321) | 11.1% | 45.0% | +14.8 pp [-2.6, +28.9] | 44.2% (3.0%) | 4.0% (3.9%) | 78.5% (12.0%) | Below 80%; no clear edge over base rate |
| 1M (21d) | 2024-09-25 → 2026-10-08 | 51.2% [34.4, 66.7] (n=432) | 14.9% | 45.2% | +6.0 pp [-7.9, +18.6] | 49.3% (46.6%) | 5.9% (5.6%) | 77.1% (17.5%) | Below 80%; no clear edge over base rate |
| 2M (42d) | 2024-08-27 → 2026-09-07 | 45.3% [36.2, 54.9] (n=2678) | 90.6% | 46.8% | -1.5 pp [-3.3, +0.1] | – (0.0%) | 8.8% (7.9%) | 77.0% (25.6%) | Below 80%; no clear edge over base rate |
| 3M (63d) | 2024-07-26 → 2026-08-07 | 48.3% [37.9, 58.9] (n=2839) | 96.1% | 48.8% | -0.4 pp [-1.8, +0.1] | – (0.0%) | 10.8% (9.7%) | 76.5% (32.1%) | Below 80%; no clear edge over base rate |
| 6M (126d) | 2024-04-24 → 2026-05-08 | 57.3% [34.9, 100.0] (n=89) | 3.1% | 53.0% | +4.3 pp [-12.1, +46.6] | – (0.0%) | 15.4% (13.0%) | 77.5% (47.6%) | Below 80%; no clear edge over base rate |
| 1Y (252d) | 2023-10-16 → 2025-10-30 | 56.8% [51.6, 64.8] (n=1167) | 39.7% | 62.6% | -5.8 pp [-10.7, +1.2] | – (0.0%) | 21.6% (17.4%) | 77.9% (72.0%) | Below 80%; no clear edge over base rate |
| 2Y (504d) | 2022-10-10 → 2024-10-24 | 79.3% [70.8, 88.1] (n=2517) | 88.2% | 80.9% | -1.6 pp [-2.6, -0.8] | 7.3% (11.1%) | 31.4% (29.8%) | 71.7% (109.5%) | Below 80%; no clear edge over base rate |
| 5Y (1260d) | none: insufficient history for a held-out test (see below) | | | | | | | | |

Coverage = share of stock/date pairs that received a BUY. A precision is only meaningful next to its base rate: in a rising market most stocks go up, so "always BUY" already scores high. The CI is a block bootstrap over prediction dates (stocks on the same date move together).

## Price ranges: hit rate with width

Width is the band's size as a share of the price at prediction time. A band that is hit more often but is much wider says little more. Conformal bands are fitted on validation days only.

| Horizon | Period | Raw 10–90 hit (width) | Conformal 80% hit (width) | Conformal 50% hit (width) |
|---|---|---|---|---|
| 1W | validation | 78.5% (8.8%) | 80.8% (9.3%) | 50.3% (4.4%) |
| 1W | test | 75.9% (8.4%) | 78.0% (8.8%) | 50.2% (4.4%) |
| 2W | validation | 79.6% (12.4%) | 81.1% (12.9%) | 50.9% (6.5%) |
| 2W | test | 78.5% (12.0%) | 79.8% (12.5%) | 49.9% (6.5%) |
| 1M | validation | 76.5% (18.3%) | 79.5% (19.6%) | 50.0% (10.0%) |
| 1M | test | 77.1% (17.5%) | 80.4% (18.9%) | 52.9% (10.0%) |
| 2M | validation | 75.9% (26.4%) | 79.8% (28.8%) | 49.5% (14.5%) |
| 2M | test | 77.0% (25.6%) | 80.9% (28.0%) | 50.9% (14.5%) |
| 3M | validation | 77.2% (33.5%) | 80.0% (35.7%) | 50.3% (18.3%) |
| 3M | test | 76.5% (32.1%) | 79.6% (34.3%) | 52.8% (18.5%) |
| 6M | validation | 74.4% (48.5%) | 79.9% (55.1%) | 50.0% (27.5%) |
| 6M | test | 77.5% (47.6%) | 82.3% (54.2%) | 53.4% (27.2%) |
| 1Y | validation | 71.3% (75.9%) | 79.7% (91.7%) | 50.0% (43.9%) |
| 1Y | test | 77.9% (72.0%) | 85.1% (87.1%) | 53.0% (41.6%) |
| 2Y | validation | 63.1% (126.0%) | 79.9% (188.0%) | 49.3% (87.7%) |
| 2Y | test | 71.7% (109.5%) | 86.2% (163.9%) | 55.8% (79.1%) |
| 5Y | validation | 58.5% (308.8%) | 79.8% (504.6%) | 49.8% (219.8%) |

## Baselines on the test period

| Horizon | Model BUY avg return | Buy-and-hold avg return (all pairs) | SMA 50/200 BUY precision (coverage) | Direction accuracy (always-up) |
|---|---|---|---|---|
| 1W | -0.3% | 0.1% | 39.1% (56.9%) | 49.3% (47.2%) |
| 2W | 2.6% | 0.1% | 43.6% (57.5%) | 50.8% (48.6%) |
| 1M | 1.5% | 0.0% | 43.4% (58.6%) | 50.3% (48.3%) |
| 2M | 0.1% | 0.4% | 43.1% (60.9%) | 48.1% (48.8%) |
| 3M | 0.8% | 1.0% | 44.6% (62.3%) | 50.8% (50.5%) |
| 6M | 2.1% | 2.5% | 48.8% (66.7%) | 53.3% (54.1%) |
| 1Y | 7.9% | 11.4% | 61.7% (72.7%) | 61.9% (63.5%) |
| 2Y | 50.8% | 50.6% | 80.6% (80.6%) | 77.1% (81.4%) |

## Validation period (where thresholds were chosen)

| Horizon | Classifier (validation AUC) | Mode | Validation period | Threshold | Regime filter | BUY precision [95% CI] | Coverage | Base rate | Precision − base [95% CI] | MAPE (flat) | 10–90% band hit | Target met on validation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1W | LGBM (LGBM 0.517) | held-out test follows | 2021-09-20 → 2024-10-10 | P ≥ 0.50 | off | 47.9% [38.4, 57.5] | 22.3% | 48.4% | -0.5 pp [-8.5, +7.3] | 2.9% (2.8%) | 78.5% | no |
| 2W | LGBM (LGBM 0.525) | held-out test follows | 2021-09-03 → 2024-09-25 | P ≥ 0.56 | off | 68.8% [57.8, 74.2] | 5.1% | 53.1% | +15.8 pp [+5.3, +21.9] | 4.0% (4.0%) | 79.6% | no |
| 1M | LGBM (LGBM 0.515) | held-out test follows | 2021-08-03 → 2024-08-26 | P ≥ 0.63 | off | 70.3% [50.0, 83.3] | 5.4% | 56.6% | +13.6 pp [-4.7, +26.4] | 6.1% (6.1%) | 76.5% | no |
| 2M | LGBM (LGBM 0.482) | held-out test follows | 2021-06-03 → 2024-06-25 | P ≥ 0.61 | on | 62.7% [54.0, 70.7] | 94.1% | 62.5% | +0.2 pp [-0.3, +0.8] | 8.8% (8.9%) | 75.9% | no |
| 3M | LGBM (LGBM 0.432, TCN (comparison only) 0.474) | held-out test follows | 2021-03-31 → 2024-04-23 | P ≥ 0.30 | on | 64.2% [53.1, 74.9] | 96.1% | 64.7% | -0.5 pp [-1.5, +0.1] | 10.9% (10.8%) | 77.2% | no |
| 6M | LGBM (LGBM 0.488) | held-out test follows | 2020-09-25 → 2023-10-13 | P ≥ 0.73 | on | 75.8% [44.3, 86.4] | 8.0% | 72.3% | +3.5 pp [-20.4, +10.1] | 16.0% (16.2%) | 74.4% | no |
| 1Y | LGBM (LGBM 0.607) | held-out test follows | 2019-09-19 → 2022-10-07 | P ≥ 0.71 | off | 83.0% [70.3, 90.5] | 53.6% | 77.4% | +5.6 pp [+1.6, +7.6] | 22.6% (24.6%) | 71.3% | yes |
| 2Y | LGBM (LGBM 0.565) | held-out test follows | 2017-08-29 → 2020-09-24 | P ≥ 0.65 | off | 80.2% [67.2, 91.5] | 94.6% | 78.2% | +2.0 pp [+0.3, +3.2] | 41.7% (39.7%) | 63.1% | yes |
| 5Y | LGBM (LGBM 0.527) | **validation only: insufficient history for held-out test; numbers are in-sample for the tuning** | 2015-03-03 → 2021-10-01 | P ≥ 0.30 | off | 92.9% [88.8, 96.3] | 100.0% | 92.9% | +0.0 pp [+0.0, +0.0] | 61.7% (54.1%) | 58.5% | yes |

## Limitations

- **Survivorship bias:** the universe is today's NIFTY 50 plus stocks that left since 2024. It does not include stocks that left earlier or stocks that fell out of the large-cap set. This flatters long-horizon returns and base rates. Point-in-time index membership was not available.
- **Overlapping outcomes:** consecutive 2-week cutoffs share most of a long horizon's return window, so a 1Y test window has only about two independent outcomes per stock. CIs account for this with date-block bootstrap, but long-horizon results rest on few independent market periods.
- **One market regime per test window:** a 2-year test window is one market regime. A model that says BUY in a bull market looks precise there and may not elsewhere.
- **Not modelled:** news and fundamentals (no point-in-time history), slippage, taxes, dividends beyond Yahoo's adjustment. The 0.5% hurdle stands in for round-trip costs.
- **Not investment advice.** Past performance does not guarantee future results.
