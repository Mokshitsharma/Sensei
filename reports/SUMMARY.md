# Sensei v3: summary (2026-11-28)

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

## Tests

| | before (27b852d) | after |
|---|---|---|
| test functions in `tests/` | 183 | 207 |
| collected (with parametrisation) | – | 230 |
| full suite result | – | 230 passed (the 3 date-dependent `test_unlock.py` failures fixed with a frozen clock, 2026-11-28) |
| new test files | – | test_audit_tools, test_forecast_labels, test_forecast_calls, test_external, test_delivery |
| frontend | – | `tsc --noEmit` and full `npm run lint` clean (7 older lint errors fixed); not visually checked in a browser (needs the API and the first `sensei-data` run) |
| CI equivalents | – | ruff, bandit `-ll`, coverage gate (94%), gitleaks full history: clean (`reports/GO_LIVE.md` section 0) |

## What runs automatically

| what | where | when (IST) | status |
|---|---|---|---|
| Evening pipeline: prices, features, calls, scoring, paper portfolio, NSE deals, site JSON | GitHub Actions `sensei.yml` | 16:53, 18:11, 19:23, 20:47, 22:07 Mon-Fri (first to publish wins) | built; runs once pushed and the default branch is set |
| Fridays: drift monitor, Sensei vs analysts | inside the evening run | Fri | built |
| Weekly report (`site/weekly.md`, e-mail if SMTP secrets) | GitHub Actions `sensei.yml` | Sun 09:00 | built |
| Morning brief, Telegram commands, one-tap approvals | GitHub Actions `sensei.yml` | 08:45 / every 15 min | **off** (owner's choice); code kept, cron lines commented |
| Audit fast subset (unit tests, DSR from fixtures) | GitHub Actions `audit.yml` | every push to horizon-backtest | built |
| Full weekly audit: fresh prices, calendar check, leak tests, bhavcopy recompute, DSR, AUDIT.md | GitHub Actions `audit.yml` | Sun 12:30 | built; NSE-based checks skip if NSE refuses the runner; no PC needed |
| HF Space keep-awake | GitHub Actions `demo-wake.yml` | daily | existed before |
| Old PC jobs (targets, acc, rank_forward, export_web) | PC `\Sensei\ForwardDaily` | 16:30 Mon-Fri | failing (killed, "interactive only"); news_rss steps commented out; disable command in `reports/GO_LIVE.md` section 7 |

## Still pending (owner; commands in `reports/GO_LIVE.md`)

1. Push `horizon-backtest` to `origin` (public) and `private`; set it as the default branch of `Mokshitsharma/Sensei`.
2. Trigger the first evening and audit runs; confirm `site/status.json`.
3. Disable the PC task `\Sensei\ForwardDaily` once the cloud runs are green (stops the old v1/v2 data updates too).
4. Optional secrets: SMTP (weekly e-mail), `GROQ_API_KEY`, `SENSEI_SPACE_URL`; Telegram later.
5. Publisher feeds: all four stay off (terms read: ET, Business Standard, Mint forbid it; Moneycontrol unreadable): `brain/SOURCES.md`.
6. Moneycontrol terms: read in a browser if you want that feed considered.
7. Holdout: unused; nothing passed the pre-registered CV bars. Low-turnover round drafted (`brain/PREREG/2026-11-28-low-turnover.md`), waiting for approval.
8. Conformal prediction (optional in the brief) not built.
