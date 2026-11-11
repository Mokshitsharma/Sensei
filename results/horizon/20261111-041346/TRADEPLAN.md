# Trade-plan backtest

**Not investment advice. Past performance does not guarantee future results.**

Every BUY/SELL from the walk-forward run `20261111-041346` at 2-week cutoffs got a plan from that day's data. The plan was entry ±0.5 ATR, T1 = min(median forecast, nearest resistance), T2 = min(90th percentile, next resistance), and SL = max(10th percentile, nearest support − 0.5 ATR); SELL mirrors it. Fills happen at the next open if it is inside the entry zone. When a target and the stop are both inside one day's range, the stop counts. Returns are after a 0.5% round trip. The minimum R:R and the confidence band edges were chosen on validation and applied unchanged to test.

## Test period, signals passing the R:R filter

| Horizon | Side | Trades | T1 hit | T2 hit | SL hit | Expired (no target) | Avg days to T1 | Avg return/trade | Win rate | Profit factor | Max DD (all signals) | Hold signal to horizon | Buy-and-hold avg | Min R:R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1W | BUY | 7 | 0.0% | 0.0% | 100.0% | 0.0% | – | -1.4% | 0.0% | 0.00 | -6.9% | -1.9% | 0.1% | 1.5 |
| 2W | BUY | 18 | 66.7% | 27.8% | 33.3% | 0.0% | 3 | 0.8% | 61.1% | 1.87 | -11.0% | 4.3% | 0.1% | 1.5 |
| 1M | BUY | 56 | 33.9% | 25.0% | 64.3% | 1.8% | 5 | 0.1% | 35.7% | 1.09 | -22.5% | 1.0% | 0.0% | 1.5 |
| 1M | SELL | 1 | 0.0% | 0.0% | 100.0% | 0.0% | – | -1.0% | 0.0% | 0.00 | 0.0% | 2.3% | 0.0% | 1.5 |
| 2M | BUY | 603 | 36.3% | 16.7% | 63.3% | 0.3% | 5 | -0.7% | 35.0% | 0.53 | -62.4% | -0.6% | 0.4% | 1.0 |
| 3M | BUY | 513 | 35.3% | 16.8% | 64.5% | 0.2% | 6 | -0.6% | 35.1% | 0.62 | -47.0% | 0.6% | 1.0% | 1.25 |
| 6M | BUY | 16 | 6.2% | 6.2% | 93.8% | 0.0% | 2 | -1.9% | 6.2% | 0.08 | -28.8% | 3.4% | 2.5% | 2.0 |
| 1Y | BUY | 153 | 25.5% | 15.7% | 74.5% | 0.0% | 25 | 2.1% | 24.8% | 1.88 | -14.7% | 7.8% | 11.4% | 2.5 |
| 2Y | BUY | 315 | 24.1% | 12.1% | 74.3% | 1.6% | 82 | 4.4% | 25.4% | 2.60 | -6.1% | 34.3% | 50.6% | 2.5 |
| 2Y | SELL | 3 | 0.0% | 0.0% | 100.0% | 0.0% | – | -1.3% | 0.0% | 0.00 | -2.5% | -75.1% | 50.6% | 2.5 |

## By confidence band (test, BUY)

| Horizon | Band edges (High / Medium) | Band | Trades | T1 hit | SL hit | Avg return/trade |
|---|---|---|---|---|---|---|
| 1W | 0.75 / 0.58 | High | 2 | 0.0% | 100.0% | -1.5% |
| 1W | 0.75 / 0.58 | Medium | 3 | 0.0% | 100.0% | -1.3% |
| 1W | 0.75 / 0.58 | Low | 2 | 0.0% | 100.0% | -1.3% |
| 2W | 0.59 / 0.50 | High | 15 | 60.0% | 40.0% | 1.0% |
| 2W | 0.59 / 0.50 | Medium | 3 | 100.0% | 0.0% | 0.1% |
| 1M | 0.75 / 0.50 | High | 5 | 60.0% | 20.0% | 2.9% |
| 1M | 0.75 / 0.50 | Medium | 51 | 31.4% | 68.6% | -0.2% |
| 2M | 0.62 / 0.50 | High | 2 | 50.0% | 50.0% | 0.2% |
| 2M | 0.62 / 0.50 | Medium | 601 | 36.3% | 63.4% | -0.7% |
| 3M | 0.75 / 0.50 | High | 3 | 66.7% | 33.3% | 1.4% |
| 3M | 0.75 / 0.50 | Medium | 510 | 35.1% | 64.7% | -0.6% |
| 6M | 0.50 / 0.50 | High | 16 | 6.2% | 93.8% | -1.9% |
| 1Y | 0.50 / 0.50 | High | 153 | 25.5% | 74.5% | 2.1% |
| 2Y | 0.50 / 0.50 | High | 315 | 24.1% | 74.3% | 4.4% |

## Reliability (all predictions, calibrated P(beat +cost))

| Horizon | Period | Bucket | n | Predicted | Actual | Gap (pts) |
|---|---|---|---|---|---|---|
| 1W | validation | 50-60 | 9077 | 51.4% | 51.4% | +0.0 |
| 1W | validation | 60-70 | 376 | 62.8% | 62.8% | -0.0 |
| 1W | validation | 70-80 | 45 | 75.6% | 75.6% | -0.0 |
| 1W | validation | 80-90 | 6 | 83.3% | 83.3% | +0.0 |
| 1W | validation | 90-100 | 24 | 95.8% | 95.8% | +0.0 |
| 1W | test | 50-60 | 8108 | 51.7% | 43.2% | -8.4 ⚠ |
| 1W | test | 60-70 | 838 | 63.1% | 56.6% | -6.5 ⚠ |
| 1W | test | 70-80 | 292 | 75.7% | 51.0% | -24.7 ⚠ |
| 1W | test | 80-90 | 42 | 82.9% | 23.8% | -59.1 ⚠ |
| 1W | test | 90-100 | 41 | 95.2% | 34.1% | -61.1 ⚠ |
| 2W | validation | 50-60 | 39213 | 53.3% | 53.3% | -0.0 |
| 2W | validation | 60-70 | 1258 | 64.2% | 64.2% | +0.0 |
| 2W | validation | 90-100 | 2 | 100.0% | 100.0% | +0.0 |
| 2W | test | 50-60 | 25610 | 53.6% | 44.4% | -9.3 ⚠ |
| 2W | test | 60-70 | 2406 | 65.3% | 61.6% | -3.8 |
| 2W | test | 70-80 | 3 | 75.6% | 0.0% | -75.6 ⚠ |
| 2W | test | 90-100 | 4 | 98.4% | 100.0% | +1.6 |
| 1M | validation | 50-60 | 38016 | 56.5% | 56.5% | -0.0 |
| 1M | validation | 60-70 | 4113 | 63.5% | 63.5% | +0.0 |
| 1M | validation | 70-80 | 657 | 73.2% | 73.2% | -0.0 |
| 1M | validation | 90-100 | 44 | 95.5% | 95.5% | -0.0 |
| 1M | test | 50-60 | 21647 | 56.7% | 45.6% | -11.1 ⚠ |
| 1M | test | 60-70 | 5696 | 63.7% | 44.2% | -19.5 ⚠ |
| 1M | test | 70-80 | 1237 | 73.3% | 55.5% | -17.9 ⚠ |
| 1M | test | 80-90 | 1 | 85.0% | 100.0% | +15.0 ⚠ |
| 1M | test | 90-100 | 651 | 98.0% | 80.8% | -17.2 ⚠ |
| 2M | validation | 50-60 | 730 | 55.3% | 55.3% | +0.0 |
| 2M | validation | 60-70 | 41550 | 61.5% | 61.5% | +0.0 |
| 2M | validation | 70-80 | 251 | 71.7% | 71.7% | +0.0 |
| 2M | validation | 80-90 | 26 | 80.8% | 80.8% | +0.0 |
| 2M | validation | 90-100 | 3 | 100.0% | 100.0% | +0.0 |
| 2M | test | 50-60 | 535 | 55.2% | 55.0% | -0.2 |
| 2M | test | 60-70 | 27721 | 61.6% | 46.0% | -15.5 ⚠ |
| 2M | test | 70-80 | 233 | 72.5% | 64.8% | -7.7 ⚠ |
| 2M | test | 80-90 | 117 | 81.1% | 63.2% | -17.9 ⚠ |
| 2M | test | 90-100 | 385 | 100.0% | 69.1% | -30.9 ⚠ |
| 3M | validation | 60-70 | 42646 | 64.5% | 64.5% | +0.0 |
| 3M | validation | 90-100 | 16 | 93.8% | 93.8% | +0.0 |
| 3M | test | 60-70 | 29111 | 64.5% | 48.2% | -16.3 ⚠ |
| 3M | test | 70-80 | 3 | 77.2% | 66.7% | -10.5 ⚠ |
| 3M | test | 80-90 | 2 | 89.1% | 50.0% | -39.1 ⚠ |
| 3M | test | 90-100 | 91 | 93.7% | 76.9% | -16.8 ⚠ |
| 6M | validation | 70-80 | 41219 | 72.3% | 72.3% | +0.0 |
| 6M | validation | 80-90 | 1183 | 83.3% | 83.3% | -0.0 |
| 6M | validation | 90-100 | 8 | 100.0% | 100.0% | +0.0 |
| 6M | test | 70-80 | 29075 | 72.2% | 53.7% | -18.6 ⚠ |
| 6M | test | 80-90 | 69 | 81.3% | 53.6% | -27.7 ⚠ |
| 1Y | validation | 70-80 | 24640 | 71.7% | 71.7% | +0.0 |
| 1Y | validation | 80-90 | 14031 | 82.8% | 82.8% | +0.0 |
| 1Y | validation | 90-100 | 3235 | 96.9% | 96.9% | +0.0 |
| 1Y | test | 70-80 | 21404 | 71.5% | 65.1% | -6.4 ⚠ |
| 1Y | test | 80-90 | 7488 | 82.5% | 54.0% | -28.5 ⚠ |
| 1Y | test | 90-100 | 126 | 92.8% | 44.4% | -48.3 ⚠ |
| 2Y | validation | 50-60 | 183 | 54.1% | 54.1% | -0.0 |
| 2Y | validation | 60-70 | 1065 | 64.9% | 64.9% | -0.0 |
| 2Y | validation | 70-80 | 4441 | 75.7% | 75.7% | -0.0 |
| 2Y | validation | 80-90 | 32900 | 80.3% | 80.3% | +0.0 |
| 2Y | validation | 90-100 | 1023 | 94.3% | 94.3% | +0.0 |
| 2Y | test | 50-60 | 403 | 53.9% | 94.3% | +40.4 ⚠ |
| 2Y | test | 60-70 | 2310 | 64.7% | 86.1% | +21.5 ⚠ |
| 2Y | test | 70-80 | 7432 | 75.6% | 75.7% | +0.1 |
| 2Y | test | 80-90 | 17085 | 80.1% | 80.7% | +0.6 |
| 2Y | test | 90-100 | 90 | 92.9% | 100.0% | +7.1 ⚠ |
| 5Y | validation | 80-90 | 3230 | 88.5% | 88.5% | -0.0 |
| 5Y | validation | 90-100 | 82245 | 93.1% | 93.1% | -0.0 |

⚠ = off by more than 5 points. Calibration is fitted on validation, so validation rows are in-sample. A test gap shows drift since the validation window. It is reported, not re-fitted on test.

