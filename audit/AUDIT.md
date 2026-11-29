# Sensei audit

Generated 2026-11-29 16:01 by `audit/build_report.py` from `audit/out/*.json`. Every number below comes from those files.

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

## Summary

| check | result | numbers | script |
|---|---|---|---|
| Independent re-computation (bhavcopy), seed 20261129 | FAIL (data defect, see 3) | 4/5 rebalances within 0.05 pp | `audit/recompute.py` |
| Independent re-computation (bhavcopy), seed 1 | FAIL (data defect, see 3) | 4/5 rebalances within 0.05 pp | `audit/recompute.py` |
| Label window starts after feature date | PASS | 236193 rows, max fwd error 2.7e-08 | `audit/leak_tests.py` |
| Future-price perturbation | PASS | 79 features, 2 cut-offs, 0 moved before cut-off | `audit/leak_tests.py` |
| News features strictly lagged | PASS | synthetic news file | `audit/leak_tests.py` |
| Baseline OOF reproduces saved scores | SKIPPED | no saved OOF scores on this machine (fresh runner); runs on the development PC | `audit/leak_tests.py` |
| Shuffled labels: edge collapses | PASS | IC -0.0003 CI (-0.0074, 0.0067); top-5 gross -0.008% | `audit/leak_tests.py` |
| Features lagged one extra day | REPORT: shrinks | IC x0.75, top-5 gross x0.61 | `audit/leak_tests.py` |
| Random canary feature ~0 importance | PASS | gain share 0.17%, 0.29%, 0.31% vs average 1.23% | `audit/leak_tests.py` |
| Trading calendar: corrected calendar covers every missing NSE session | PASS | 19 sessions missing from yfinance ^NSEI (2.11% of h5 windows on the old frames); uncovered: none | `audit/calendar_check.py` |
| Holdout seal | PASS | acc_run.holdout_rows raises unless final_ev opens it; tests/test_audit_tools.py | `src/acc/holdout_guard.py` |
| Deflated Sharpe applied | REPORT | long_rank: best DSR 0.781 over 12 trials; swing_rank: best DSR 0.923 over 21 trials | `audit/dsr_report.py` |

## 1. Independent re-computation

`audit/recompute.py` imports no Sensei code. It takes the saved per-rebalance ledger of the best swing trial (h5 `rank_ext` V2, written by `scripts/rank_sim.py`), picks random rebalances, downloads the NSE cash-market bhavcopy for every session of each window, and recomputes the picks' returns (newly bought names from the next open), the equal-weight market average and itemised costs. Splits, bonus issues and dividends come from yfinance's corporate-action list (no yfinance prices).

Seed 20261129, itemised cost per side 0.1491% (Sensei base 0.15%):

| signal day | exit | picks | ledger net | audit net | diff pp | result |
|---|---|---|---|---|---|---|
| 2009-03-20 | 2009-03-27 | ADANIENT, TITAN, LT, SBIN, HDFCBANK | 1.801% | 1.802% | +0.0007 | PASS |
| 2012-01-05 | 2012-01-11 | ADANIENT, TATASTEEL, LT, HINDALCO, TRENT | 5.431% | 4.839% | -0.5923 | FAIL |
| 2014-12-08 | 2014-12-15 | KOTAKBANK, NESTLEIND, M&M, HINDALCO, TRENT | 1.181% | 1.182% | +0.0011 | PASS |
| 2017-08-24 | 2017-09-01 | SUNPHARMA, TRENT, ONGC, DRREDDY, ADANIENT | 2.470% | 2.470% | +0.0004 | PASS |
| 2022-10-13 | 2022-10-20 | ETERNAL, BHARTIARTL, TITAN, TRENT, ADANIPORTS | -0.564% | -0.563% | +0.0004 | PASS |

2012-01-05: data defect: NSE session 2012-01-07 is missing from Sensei's ^NSEI calendar, so the backtest window is h+1 sessions.

Seed 1, itemised cost per side 0.1491% (Sensei base 0.15%):

| signal day | exit | picks | ledger net | audit net | diff pp | result |
|---|---|---|---|---|---|---|
| 2010-01-22 | 2010-02-01 | BAJAJFINSV, ADANIENT, TRENT, ADANIPORTS, EICHERMOT | -0.222% | -0.222% | -0.0000 | PASS |
| 2011-07-11 | 2011-07-18 | EICHERMOT, TITAN, BRITANNIA, DRREDDY, BEL | 2.017% | 1.195% | -0.8214 | FAIL |
| 2020-08-25 | 2020-09-01 | INDUSINDBK, HDFCLIFE, LTM, TMPV, SHRIRAMFIN | 5.511% | 5.512% | +0.0008 | PASS |
| 2024-09-11 | 2024-09-18 | LTM, HDFCBANK, ONGC, TRENT, SBILIFE | -1.235% | -1.234% | +0.0011 | PASS |
| 2025-06-25 | 2025-07-02 | ICICIBANK, SBILIFE, INDUSINDBK, HDFCBANK, ETERNAL | -0.144% | -0.144% | +0.0004 | PASS |

2011-07-11: data defect: NSE session 2011-07-14 is missing from Sensei's ^NSEI calendar, so the backtest window is h+1 sessions.

## 2. Leak tests (h = 5, `rank` features, development rows only)

| run | mean daily rank IC (95% CI) | top-5 gross excess per rebalance (95% CI) |
|---|---|---|
| baseline (in-run, equals saved OOF) | 0.0404 (0.0306, 0.0510) | 0.445% (0.0030, 0.0060) |
| training labels shuffled within each date | -0.0003 (-0.0074, 0.0067) | -0.008% (-0.0013, 0.0012) |
| every feature lagged one more day | 0.0304 (0.0209, 0.0405) | 0.272% (0.0014, 0.0041) |

CIs: circular block bootstrap over dates (20-day blocks for IC, 4-rebalance blocks for returns).

Canary (N(0,1) feature added to the pool):

| fold | gain share | rank | selected into top 40 |
|---|---|---|---|
| 0 | 0.175% | 77 of 81 | no |
| 1 | 0.293% | 70 of 81 | no |
| 2 | 0.312% | 67 of 81 | no |

Future-price perturbation: real bars of M&M, ADANIPORTS, HINDALCO, TRENT, TMPV, SUNPHARMA, MARUTI, ULTRACEMCO plus ^NSEI and macro series; every price after the cut-off (2019-10-17, 2023-12-07) multiplied by a random walk. 79 features checked; none changed on or before the cut-off; 72, 72 changed after it (the test has power).

Source publication rules (not measurable from stored data):

- **nse_features (delivery %, F&O OI, PCR)**: NSE publishes the day-t files after the close (about 18:00-20:00 IST); they are joined on date t and used for an entry at the t+1 open (09:15 IST): before the label starts.
- **nse_participants (FII/DII/client index-futures positions)**: published after the day-t close; same rule.
- **earnings (earn_in_2, days_since_earn)**: earn_in_2 looks up to 2 sessions ahead at the stored results date. SEBI LODR Reg. 29 requires the board-meeting date to be announced at least 2 working days ahead, so the date is public at decision time when the stored date equals the meeting date. WARN: the stored date is the results date from yfinance, not the intimation timestamp; a rescheduled meeting could leak. Not used by the `rank` set tested here (EXT only).
- **news (Google News RSS + FinBERT)**: merged strictly as of the day before (tested above).

## 3. Data defect: sessions missing from the panel

The feature panel keeps only dates on which yfinance has a `^NSEI` bar. NSE sessions missing from that series disappear for every stock, so a label that spans one covers h+1 sessions instead of h.

- Confirmed NSE sessions (bhavcopy exists) missing from `^NSEI`: 19: 2010-02-06, 2011-05-31, 2011-07-14, 2011-11-24, 2011-12-26, 2012-01-02, 2012-05-21, 2012-08-28, 2013-01-01, 2014-01-01, 2014-02-17, 2015-01-01, 2015-04-15, 2016-01-01, 2016-08-12, 2018-01-01, 2019-01-01, 2019-10-27, 2020-11-14
- Stock bars on days with no NSE bhavcopy (yfinance artefacts, dropped anyway): 2008-11-27, 2009-04-30, 2009-10-13, 2014-04-24, 2014-10-15, 2026-01-15
- h5 development rows whose window spans a missing session: 4820 of 228189 (2.11%)
- h5 `rank_ext` V2 rebalances affected: 19 of 863. Mean net per rebalance 0.2476% with them, 0.2407% without (t 3.47 vs 3.35; share positive without them 53.9%).
- Impact on the existing conclusions: small; no swing trial was eligible either way. Fix (Phase 2): build the session calendar from the stocks' bars (or bhavcopy), not from the index, and rebuild the frames.

## 4. Trial counter and Deflated Sharpe Ratio

Trials per research question are kept in `SENSEI_HOME/results/acc/trials.json` (seeded from every past result by `audit/seed_trials.py`; new runs register themselves through `src/acc/mlog.py`, which also logs each run to MLflow at `SENSEI_HOME/mlflow.db`).

| question | trials |
|---|---|
| long_rank | 12 |
| swing_rank | 21 |
| touch_h1 | 30 |
| touch_h10 | 9 |
| touch_h126 | 9 |
| touch_h21 | 9 |
| touch_h252 | 9 |
| touch_h5 | 9 |
| touch_h63 | 9 |

DSR = probability that the true Sharpe ratio exceeds SR0, the best Sharpe expected from that many skill-less trials (Bailey & López de Prado). Sharpe ratios are annualised (252/h periods a year).

**long_rank** (12 trials):

| trial | rebalances | mean net | t | SR (ann.) | SR0 (ann.) | PSR(0) | DSR |
|---|---|---|---|---|---|---|---|
| h126|rank|ext|lx | 34 | 3.587% | 1.88 | 0.46 | 0.27 | 0.971 | 0.781 |
| h63|rank|ext|lx | 68 | 1.417% | 1.48 | 0.36 | 0.27 | 0.920 | 0.636 |
| h126|rank|ext|ls | 34 | 3.786% | 1.36 | 0.33 | 0.27 | 0.918 | 0.601 |
| h63|rank|ext|ls | 68 | 1.543% | 1.00 | 0.24 | 0.27 | 0.827 | 0.456 |
| h252|rank|base|lx | 17 | 3.407% | 1.00 | 0.24 | 0.27 | 0.824 | 0.457 |
| h252|rank|base|ls | 17 | 3.190% | 0.83 | 0.20 | 0.27 | 0.771 | 0.403 |

**swing_rank** (21 trials):

| trial | rebalances | mean net | t | SR (ann.) | SR0 (ann.) | PSR(0) | DSR |
|---|---|---|---|---|---|---|---|
| h5|rank_sim|rank_ext|V2 | 863 | 0.248% | 3.47 | 0.84 | 0.50 | 1.000 | 0.923 |
| h5|rank_sim|rank_ext|V2R | 639 | 0.193% | 2.55 | 0.71 | 0.50 | 0.995 | 0.782 |
| h5|rank_sim|rank|V2 | 863 | 0.187% | 2.61 | 0.63 | 0.50 | 0.996 | 0.707 |
| h5|rank_sim|rank_ext|V1 | 863 | 0.178% | 2.56 | 0.62 | 0.50 | 0.995 | 0.690 |
| h5|rank_sim|rank_ext|V3 | 863 | 0.167% | 2.38 | 0.58 | 0.50 | 0.992 | 0.623 |
| h5|rank|ext|lx | 863 | 0.155% | 2.10 | 0.51 | 0.50 | 0.984 | 0.513 |

Reading: best long_rank trial `h126|rank|ext|lx` has DSR 0.781 on 34 rebalances (below 0.95); best swing_rank trial `h5|rank_sim|rank_ext|V2` has DSR 0.923 on 863 rebalances (below 0.95). DSR is reported next to, not instead of, the pre-registered eligibility rules, which no ranking trial has met; all stay research only.

## 5. Holdout seal

`src/acc/holdout_guard.py`: `scripts/acc_run.py holdout_rows()` raises `HoldoutSealed` unless the caller is inside `holdout_guard.unseal(...)`. Only `acc_run.py final_ev` (non-dry) opens it. The refit stages, which train on holdout rows, refuse to run until `holdout_done.json` exists. The superseded `holdout` and `final` stages now raise. `stage_frame` counts holdout dates without reading labels. Covered by `tests/test_audit_tools.py`.

## Automation

- Every push to `horizon-backtest`: `.github/workflows/audit.yml` runs the audit unit tests and recomputes the DSR from the committed series (`audit/fixtures/trial_series.csv`).
- Weekly (GitHub Actions, Sunday 12:30 IST, `.github/workflows/audit.yml`): on a fresh runner, fresh prices, the calendar check, the full leak tests, the bhavcopy re-computation of 5 random rebalances on the committed ledger, the DSR and this report; results go to the workflow artifact and `audit/` on the `sensei-data` branch. The NSE-based checks are skipped with a warning if NSE refuses the runner; the 'reproduce saved OOF' check needs the PC's saved scores and is reported as skipped there.
- Optional local run on the development PC: `audit/weekly_audit.cmd` (no longer scheduled).

