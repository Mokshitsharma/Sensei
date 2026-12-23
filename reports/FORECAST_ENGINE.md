# Sensei forecast engine (Phase 2, CV only)

Generated 2026-11-28 22:55 by `scripts/forecast_report.py` from `SENSEI_HOME/results/forecast`. Rules: `brain/PREREG/2026-11-28-forecast-engine.md` (approved, frozen). Development rows only; the holdout was not used.

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

## 1. Calibration of the target ladder and P(target before stop)

Up/down = price touches close·exp(±k·σ·√h) within h sessions. tb = the up target is reached before the stop close − 1.0·ATR14·√h. Probabilities are calibrated inside each CV fold. Base = the training-fold hit rate used as the forecast (the 'always the same probability' baseline). BSS = 1 − Brier / Brier(base). Calibrated = ECE ≤ 0.03 and BSS > 0 (pre-registered).

### h = 1 (228421 development rows)

| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |
|---|---|---|---|---|---|---|---|
| up_1.0 | 33.0% | 0.2111 | 0.2216 | 0.047 | 0.0169 | 0.0037 | yes |
| dn_1.0 | 29.3% | 0.2001 | 0.2075 | 0.036 | 0.0135 | 0.0085 | yes |
| tb_1.0 | 32.2% | 0.2097 | 0.2187 | 0.041 | 0.0157 | 0.0032 | yes |
| up_1.5 | 16.6% | 0.1322 | 0.1383 | 0.045 | 0.0050 | 0.0030 | yes |
| dn_1.5 | 14.5% | 0.1201 | 0.1244 | 0.035 | 0.0072 | 0.0058 | yes |
| tb_1.5 | 16.2% | 0.1305 | 0.1360 | 0.041 | 0.0034 | 0.0031 | yes |
| up_2.0 | 8.6% | 0.0755 | 0.0783 | 0.035 | 0.0031 | 0.0010 | yes |
| dn_2.0 | 7.4% | 0.0665 | 0.0687 | 0.032 | 0.0029 | 0.0044 | yes |
| tb_2.0 | 8.4% | 0.0744 | 0.0769 | 0.032 | 0.0022 | 0.0015 | yes |

Reliability, h = 1, up 1.0σ (predicted vs. observed):

| bin | rows | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 2428 | 7.1% | 10.1% |
| 0.1-0.2 | 22727 | 16.5% | 17.7% |
| 0.2-0.3 | 82828 | 25.3% | 26.8% |
| 0.3-0.4 | 76564 | 34.3% | 36.2% |
| 0.4-0.5 | 30744 | 44.5% | 45.5% |
| 0.5-0.6 | 10192 | 51.7% | 54.7% |
| 0.6-0.7 | 1517 | 63.9% | 58.7% |
| 0.7-0.8 | 3 | 73.1% | 33.3% |
| 0.8-0.9 | 472 | 83.4% | 65.5% |
| 0.9-1.0 | 184 | 99.7% | 70.7% |

### h = 5 (228189 development rows)

| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |
|---|---|---|---|---|---|---|---|
| up_1.0 | 34.8% | 0.2186 | 0.2272 | 0.038 | 0.0091 | 0.0153 | yes |
| dn_1.0 | 30.1% | 0.2067 | 0.2106 | 0.018 | 0.0168 | 0.0256 | yes |
| tb_1.0 | 34.5% | 0.2179 | 0.2263 | 0.037 | 0.0093 | 0.0158 | yes |
| up_1.5 | 18.2% | 0.1428 | 0.1490 | 0.041 | 0.0066 | 0.0121 | yes |
| dn_1.5 | 15.5% | 0.1279 | 0.1311 | 0.024 | 0.0110 | 0.0173 | yes |
| tb_1.5 | 18.0% | 0.1419 | 0.1480 | 0.041 | 0.0063 | 0.0111 | yes |
| up_2.0 | 9.4% | 0.0823 | 0.0855 | 0.038 | 0.0041 | 0.0077 | yes |
| dn_2.0 | 8.1% | 0.0723 | 0.0741 | 0.024 | 0.0051 | 0.0105 | yes |
| tb_2.0 | 9.4% | 0.0816 | 0.0849 | 0.038 | 0.0034 | 0.0087 | yes |

Reliability, h = 5, up 1.0σ (predicted vs. observed):

| bin | rows | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 1595 | 6.4% | 8.5% |
| 0.1-0.2 | 14026 | 17.8% | 16.9% |
| 0.2-0.3 | 66350 | 26.4% | 27.0% |
| 0.3-0.4 | 85061 | 35.1% | 36.6% |
| 0.4-0.5 | 49660 | 43.9% | 44.1% |
| 0.5-0.6 | 10241 | 53.7% | 53.0% |
| 0.6-0.7 | 362 | 60.2% | 61.9% |
| 0.7-0.8 | 46 | 74.8% | 58.7% |
| 0.8-0.9 | 10 | 85.9% | 20.0% |
| 0.9-1.0 | 76 | 99.1% | 53.9% |

### h = 21 (227261 development rows)

| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |
|---|---|---|---|---|---|---|---|
| up_1.0 | 39.2% | 0.2289 | 0.2389 | 0.042 | 0.0061 | 0.0355 | yes |
| dn_1.0 | 29.9% | 0.2070 | 0.2098 | 0.013 | 0.0320 | 0.0540 | no |
| tb_1.0 | 39.0% | 0.2289 | 0.2385 | 0.040 | 0.0053 | 0.0361 | yes |
| up_1.5 | 20.9% | 0.1566 | 0.1656 | 0.054 | 0.0094 | 0.0232 | yes |
| dn_1.5 | 15.2% | 0.1274 | 0.1293 | 0.014 | 0.0244 | 0.0363 | yes |
| tb_1.5 | 20.8% | 0.1561 | 0.1649 | 0.054 | 0.0080 | 0.0223 | yes |
| up_2.0 | 10.7% | 0.0910 | 0.0958 | 0.050 | 0.0094 | 0.0137 | yes |
| dn_2.0 | 7.8% | 0.0718 | 0.0719 | 0.001 | 0.0181 | 0.0237 | yes |
| tb_2.0 | 10.6% | 0.0906 | 0.0953 | 0.049 | 0.0092 | 0.0140 | yes |

Reliability, h = 21, up 1.0σ (predicted vs. observed):

| bin | rows | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 942 | 6.8% | 6.7% |
| 0.1-0.2 | 12617 | 16.4% | 18.4% |
| 0.2-0.3 | 20913 | 25.1% | 25.6% |
| 0.3-0.4 | 81445 | 35.3% | 36.1% |
| 0.4-0.5 | 90130 | 45.0% | 44.7% |
| 0.5-0.6 | 16892 | 54.2% | 54.3% |
| 0.6-0.7 | 3189 | 65.2% | 61.7% |
| 0.7-0.8 | 122 | 74.9% | 67.2% |
| 0.8-0.9 | 21 | 80.5% | 61.9% |
| 0.9-1.0 | 228 | 98.2% | 73.7% |

### h = 63 (224825 development rows)

| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |
|---|---|---|---|---|---|---|---|
| up_1.0 | 43.5% | 0.2384 | 0.2467 | 0.034 | 0.0211 | 0.0439 | yes |
| dn_1.0 | 27.4% | 0.1993 | 0.1999 | 0.003 | 0.0538 | 0.0771 | no |
| tb_1.0 | 43.3% | 0.2387 | 0.2466 | 0.032 | 0.0185 | 0.0451 | yes |
| up_1.5 | 23.6% | 0.1727 | 0.1815 | 0.048 | 0.0211 | 0.0389 | yes |
| dn_1.5 | 13.9% | 0.1204 | 0.1203 | -0.000 | 0.0457 | 0.0529 | no |
| tb_1.5 | 23.5% | 0.1726 | 0.1810 | 0.046 | 0.0217 | 0.0383 | yes |
| up_2.0 | 12.5% | 0.1057 | 0.1100 | 0.039 | 0.0232 | 0.0281 | yes |
| dn_2.0 | 7.4% | 0.0690 | 0.0688 | -0.002 | 0.0325 | 0.0320 | no |
| tb_2.0 | 12.5% | 0.1055 | 0.1096 | 0.038 | 0.0232 | 0.0280 | yes |

Reliability, h = 63, up 1.0σ (predicted vs. observed):

| bin | rows | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 1048 | 6.1% | 17.0% |
| 0.1-0.2 | 9730 | 15.4% | 24.9% |
| 0.2-0.3 | 19653 | 25.8% | 30.0% |
| 0.3-0.4 | 60051 | 35.8% | 37.7% |
| 0.4-0.5 | 73336 | 45.1% | 46.4% |
| 0.5-0.6 | 55319 | 53.8% | 52.6% |
| 0.6-0.7 | 4926 | 60.6% | 62.9% |

### h = 126 (221171 development rows)

| label | hit rate | Brier | Brier base | BSS | ECE | ECE raw | calibrated |
|---|---|---|---|---|---|---|---|
| up_1.0 | 47.3% | 0.2437 | 0.2506 | 0.027 | 0.0301 | 0.0505 | no |
| dn_1.0 | 25.1% | 0.1894 | 0.1898 | 0.002 | 0.0476 | 0.0628 | no |
| tb_1.0 | 47.0% | 0.2443 | 0.2506 | 0.025 | 0.0330 | 0.0530 | no |
| up_1.5 | 26.7% | 0.1898 | 0.1966 | 0.034 | 0.0328 | 0.0370 | no |
| dn_1.5 | 12.7% | 0.1111 | 0.1124 | 0.012 | 0.0236 | 0.0437 | yes |
| tb_1.5 | 26.6% | 0.1894 | 0.1960 | 0.034 | 0.0311 | 0.0376 | no |
| up_2.0 | 14.4% | 0.1189 | 0.1237 | 0.039 | 0.0232 | 0.0227 | yes |
| dn_2.0 | 6.7% | 0.0624 | 0.0635 | 0.017 | 0.0201 | 0.0279 | yes |
| tb_2.0 | 14.3% | 0.1185 | 0.1231 | 0.038 | 0.0232 | 0.0234 | yes |

Reliability, h = 126, up 1.0σ (predicted vs. observed):

| bin | rows | mean predicted | observed |
|---|---|---|---|
| 0.0-0.1 | 677 | 5.0% | 19.4% |
| 0.1-0.2 | 3460 | 14.8% | 23.1% |
| 0.2-0.3 | 7729 | 26.3% | 27.7% |
| 0.3-0.4 | 33298 | 33.8% | 38.7% |
| 0.4-0.5 | 51329 | 44.2% | 43.6% |
| 0.5-0.6 | 96058 | 54.6% | 50.8% |
| 0.6-0.7 | 27156 | 63.1% | 61.5% |
| 0.7-0.8 | 577 | 74.6% | 61.4% |
| 0.8-0.9 | 65 | 83.3% | 66.2% |
| 0.9-1.0 | 60 | 100.0% | 83.3% |

Calibrated (h, label) pairs: 36 of 45. Positive Brier skill: 43 of 45.

## 2. Profit levers (swing ranking, long 5 names, CV)

Net = per-rebalance excess over the equal-weight universe after 0.15% per side; stress = 0.30% per side. DSR over 29 swing_rank trials (21 earlier + 8 here).

| trial | rebal. | net/rebal. | t | positive | top-3 months | stress net | turnover | DSR | result |
|---|---|---|---|---|---|---|---|---|---|
| L1_R5_B15 | 867 | 0.068% | 0.92 | 49.5% | 62% | -0.026% | 0.31 | 0.051 | fails t>2.5, pos>=55%, top3<50%, DSR>=0.95 |
| L2_R5_B20 | 867 | 0.094% | 1.26 | 49.9% | 51% | 0.022% | 0.24 | 0.097 | fails t>2.5, pos>=55%, top3<50%, DSR>=0.95 |
| L3_R10_B15 | 433 | 0.229% | 1.52 | 50.6% | 40% | 0.128% | 0.34 | 0.153 | fails t>2.5, pos>=55%, DSR>=0.95 |
| L4_R10_B20 | 433 | 0.234% | 1.59 | 50.1% | 39% | 0.158% | 0.26 | 0.169 | fails t>2.5, pos>=55%, DSR>=0.95 |
| L5_VOL | 867 | 0.051% | 0.71 | 47.4% | 81% | -0.056% | 0.36 | 0.032 | fails t>2.5, pos>=55%, top3<50%, DSR>=0.95 |
| L6_SLTP | 867 | -0.198% | -3.02 | 44.6% | – | -0.376% | 0.37 | 0.000 | fails t>2.5, pos>=55%, top3<50%, DSR>=0.95 |
| L7_SEC2 | 867 | 0.064% | 0.88 | 49.6% | 66% | -0.029% | 0.31 | 0.046 | fails t>2.5, pos>=55%, top3<50%, DSR>=0.95 |
| L8_COMB | 843 | 0.139% | 1.78 | 52.4% | 32% | 0.058% | 0.27 | 0.228 | fails t>2.5, pos>=55%, DSR>=0.95 |

Absolute return per rebalance vs. baselines (same dates, before costs for the baselines):

| trial | portfolio (gross) | equal-weight 58 | buy-and-hold Nifty 50 |
|---|---|---|---|
| L1_R5_B15 | 0.507% | 0.346% | 0.202% |
| L2_R5_B20 | 0.512% | 0.346% | 0.202% |
| L3_R10_B15 | 1.020% | 0.690% | 0.403% |
| L4_R10_B20 | 1.001% | 0.690% | 0.403% |
| L5_VOL | 0.503% | 0.346% | 0.202% |
| L6_SLTP | 0.327% | 0.346% | 0.202% |
| L7_SEC2 | 0.503% | 0.346% | 0.202% |
| L8_COMB | 0.577% | 0.357% | 0.213% |

**Why L1 is weaker than the old h5 `rank` V2** (`scripts/forecast_diag.py`):

| scores | data | simulator | net/rebal. | t |
|---|---|---|---|---|
| old OOF | old frame | rank_sim | 0.187% | 2.61 |
| old OOF | old frame | levers | 0.187% | 2.61 |
| old OOF | fc1 frame (calendar fixed) | rank_sim | 0.177% | 2.49 |
| fc1 OOF (retrained) | fc1 frame | rank_sim | 0.068% | 0.92 |

Old vs. retrained scores: pooled correlation 0.872, mean daily rank correlation 0.826, top-5 overlap 64.6%. The two simulators agree and the calendar fix moves little; retraining on slightly different data changes about a third of the daily picks and most of the edge. The old swing result was not robust to model re-fit noise.

**Pre-registered pick:** none eligible: no holdout use, levers stay research only.

## 3. Label rule (h = 5, CV)

Rule and pass bar: `brain/PREREG/2026-11-28-label-rule.md` (approved, frozen). Labels are relative to the 58 stocks on each day, with an absolute gate (bullish needs P(up) > P(down)). Excess = 5-session return over the same-day universe, before costs.

| label | rows | share | mean 5-day return | mean excess | up 1σ touched | down 1σ touched | target first | stop first |
|---|---|---|---|---|---|---|---|---|
| Strong Bullish | 21313 | 9.3% | 0.616% | 0.207% | 45.0% | 34.8% | 44.5% | 10.5% |
| Bullish | 46835 | 20.5% | 0.519% | 0.103% | 40.1% | 31.8% | 39.5% | 10.9% |
| Neutral | 121265 | 53.1% | 0.309% | -0.040% | 33.2% | 29.3% | 32.8% | 11.1% |
| Bearish | 25903 | 11.4% | 0.132% | -0.075% | 29.8% | 29.5% | 29.4% | 12.9% |
| Strong Bearish | 12873 | 5.6% | 0.074% | -0.194% | 23.8% | 24.8% | 23.7% | 11.2% |

Mean excess rises in step from Strong Bearish to Strong Bullish: yes. Daily Strong Bullish − Strong Bearish spread 0.410% per 5 sessions, 95% CI (0.216%, 0.593%) over 3064 days. Result: **PASS**.

**By test period** (`reports/data/forecast/labels_cv_by_fold.json`):

| test period | spread per 5 sessions | 95% CI | days | models trained on |
|---|---|---|---|---|
| 2008-09-22 to 2014-08-07 | 0.692% | (0.302%, 1.078%) | 890 | other periods, later ones included |
| 2014-08-08 to 2020-06-30 | 0.574% | (0.300%, 0.848%) | 1045 | other periods, later ones included |
| 2020-07-01 to 2026-04-30 | 0.036% | (-0.263%, 0.332%) | 1129 | the past only |

In the only period tested by models trained purely on the past, the spread is 0.036% and cannot be told apart from zero. The pooled figure must not be quoted without it.

Reading: the labels sort stocks in the right order, but the spread is before costs and the trading levers in section 2 (which trade the same ranking) did not survive costs and the pre-registered bars. The labels are a calibrated research view, not a tested trading strategy.

Strong Bearish stocks had a mean 5-session return of 0.074% (still positive): a bearish label means likely to lag the other 57, not likely to fall. The product copy must say this.

