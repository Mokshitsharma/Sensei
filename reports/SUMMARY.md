# Sensei v3: summary (2026-11-28)

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

## Tests

| | before (27b852d) | after |
|---|---|---|
| test functions in `tests/` | 183 | 207 |
| collected (with parametrisation) | – | 230 |
| full suite result | – | 227 passed, 3 failed (`test_unlock.py`: the same 3 fail at 27b852d; date-dependent fixtures, not this work) |
| new test files | – | test_audit_tools, test_forecast_labels, test_forecast_calls, test_external, test_delivery |
| frontend | – | `tsc --noEmit` and eslint clean on the new files; not visually checked in a browser (needs the API and the first `sensei-data` run) |

## What runs automatically

| what | where | when (IST) | status |
|---|---|---|---|
| Evening pipeline: prices, features, calls, scoring, paper portfolio, NSE deals, site JSON | GitHub Actions `sensei.yml` | 16:45 Mon-Fri | built; runs once pushed and the default branch is set |
| Fridays: drift monitor, Sensei vs analysts | inside the evening run | Fri 16:45 | built |
| Weekly report (`site/weekly.md`, e-mail if SMTP secrets) | GitHub Actions `sensei.yml` | Sun 09:00 | built |
| Morning brief, Telegram commands, one-tap approvals | GitHub Actions `sensei.yml` | 08:45 / every 15 min | **off** (owner's choice); code kept, cron lines commented |
| Audit fast subset (unit tests, DSR from fixtures) | GitHub Actions `audit.yml` | every push to horizon-backtest | built |
| Bhavcopy re-computation | GitHub Actions `audit.yml` | Sun 09:00 | built (skips if NSE refuses the runner) |
| Full leak tests, calendar check, recompute, DSR, AUDIT.md | PC `audit/weekly_audit.cmd` | Sun 11:00 | **pending**: owner registers the task (schtasks command in PROGRESS.md) |
| HF Space keep-awake | GitHub Actions `demo-wake.yml` | daily | existed before |
| Old PC jobs (targets, acc, rank_forward, export_web) | PC `\Sensei\ForwardDaily` | 16:30 Mon-Fri | unchanged; currently failing (task killed, "interactive only") |

## Still pending

1. Push; set the default branch to `horizon-backtest` (or merge to `main`) so schedules run.
2. Register the weekly PC audit task.
3. Review the terms of the 4 publisher feeds and enable the ones that allow it (`config/external_sources.json`).
4. Decide on the existing `scripts/news_rss.py` (Google News RSS is disallowed by its robots.txt); `news.parquet` is missing.
5. Fix or retire the PC task `\Sensei\ForwardDaily` (killed with 0xC000013A; runs only while logged in).
6. Optional: SMTP secrets for the weekly e-mail, `GROQ_API_KEY`, Telegram later.
7. Holdout: unused; nothing passed the pre-registered CV bars.
8. Conformal prediction (optional in the brief) not built.
