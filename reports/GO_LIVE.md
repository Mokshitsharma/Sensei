# Sensei: go-live checklist (2026-11-28)

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

The agent does not push or change remote settings. Run these yourself, in order, from `cmd` in `E:\Projects\04-ML-and-XAI\Sensei`.

## 0. Pre-push checks (done locally, 2026-11-28)

| check | result |
|---|---|
| Secrets in the whole git history (gitleaks 8.30.1, all branches, 160 commits) | 1 finding: the Clerk **publishable** key `pk_test_…` in `api/auth.py`. Publishable keys are public by design (they ship to the browser); allow-listed in `.gitleaksignore`. Re-scan: no leaks |
| `.env` files | not tracked (only `.env.example`, `frontend/.env.example`); `.gitignore` covers `.env`, `.env*` |
| Personal data | only `sharman48520@gmail.com` (your public contact, README). `sensei-data` will hold calls, scores, NSE deals: deals are now stored only for the 58 stocks (the client column can name individuals); Telegram watchlist off |
| File sizes | largest tracked file < 20 MB (GitHub blocks > 100 MB, warns > 50 MB); model bundle `models/forecast/` 20 MB in 78 files. No Git LFS needed |
| CI equivalents | pytest 230 passed; ruff (E9,F63,F7,F82) clean; bandit `-ll` clean (16 reviewed `# nosec` + an XML DTD guard); coverage gate 94% (≥ 85%); frontend `npm run lint` and `tsc --noEmit` clean |
| Not checked locally | GitHub-only jobs (CodeQL, gitleaks-action, `npm ci` on a clean runner, `pip-audit` (warning only)): see section 5 |

## 1. Where it runs (read first)

- `horizon-backtest` exists only on your **private** remote (`private` → `Mokshitsharma/sensei-private`, PRIVATE). The public repo (`origin` → `Mokshitsharma/Sensei`, PUBLIC) has only `main`.
- Recommended: run the pipeline in the **public** repo. Its GitHub Actions minutes are free and unlimited, and the frontend reads `https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site`, which only works in a public repo.
- What becomes public when you push `horizon-backtest` to `origin`: all of its history (code, `brain/` notes and pre-registrations, reports, model bundle, `deploy/data`). The secrets scan above covered all of it.
- Private-only alternative: push to `private` and set the default branch there. Then the runs count against the private-repo free allowance of Actions minutes, and the site cannot read `sensei-data` without a token. Not recommended.

## 2. Push

```
git push origin horizon-backtest
git push private horizon-backtest
```

The second command keeps the private copy (and anything reading it, such as the HF Space data sync) up to date. `sensei-data` does not exist yet: the first workflow run creates it.

## 3. Make the schedules run

GitHub runs scheduled workflows only from the default branch.

```
gh repo edit Mokshitsharma/Sensei --default-branch horizon-backtest
gh api repos/Mokshitsharma/Sensei/actions/permissions
```

The second command must show `"enabled": true`. If it doesn't, run `gh api -X PUT repos/Mokshitsharma/Sensei/actions/permissions -F enabled=true -f allowed_actions=all`.

## 4. Secrets and variables

None are required. Optional:

```
gh secret set SMTP_HOST -R Mokshitsharma/Sensei
gh secret set SMTP_PORT -R Mokshitsharma/Sensei
gh secret set SMTP_USER -R Mokshitsharma/Sensei
gh secret set SMTP_PASS -R Mokshitsharma/Sensei
gh secret set REPORT_EMAIL -R Mokshitsharma/Sensei
gh secret set GROQ_API_KEY -R Mokshitsharma/Sensei
gh variable set SENSEI_SPACE_URL -R Mokshitsharma/Sensei --body "https://<you>-sensei.hf.space"
```

- The SMTP secrets turn on the weekly report e-mail. For Gmail, use an app password, host `smtp.gmail.com`, port `465`.
- `GROQ_API_KEY` is only used once a headline feed is enabled.
- `SENSEI_SPACE_URL` drives the keep-awake ping.
- Telegram stays off. To turn it on later, set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, then uncomment the two cron lines in `.github/workflows/sensei.yml`.

## 5. First runs (manual)

```
gh workflow run sensei.yml -R Mokshitsharma/Sensei --ref horizon-backtest -f job=evening
gh run list -R Mokshitsharma/Sensei --workflow sensei.yml -L 1
gh run watch -R Mokshitsharma/Sensei <run id from the line above>
gh workflow run audit.yml -R Mokshitsharma/Sensei --ref horizon-backtest
gh run list -R Mokshitsharma/Sensei -L 5
```

The push itself also starts `ci.yml` and the fast `audit` job. Check that they are green with `gh run list -R Mokshitsharma/Sensei -L 5`.

## 6. Confirm it worked

```
curl -s https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site/status.json
curl -s https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site/calls_latest.json | findstr /c:"asof" /c:"model_id"
```

- `status.json`: `"ok": true` and every step `"ok": true`.
  - `"published": true` means calls were made for the newest session.
  - `"published": false` with ok steps is normal on holidays, or when the session was already published.
- `calls_latest.json`: `asof` is the latest trading day and `model_id` is `8c8c7a1b9b129f99`.
- The site: open `/scorecard` and any `/stock/<ticker>` page; the forecast card should show the calls.
- After a week, `site/scorecard.json` starts filling up as calls are scored.

## 7. Retire the failing PC task (don't run until 5 and 6 are green)

```
schtasks /Change /TN "\Sensei\ForwardDaily" /DISABLE
```

This stops the old v1/v2 jobs too: the next-day targets forward test, `acc_forward`, the monthly `rank_forward` log and `export_web`, which feeds `deploy/data` for the HF Space pages (Track Record, unlocks). Those pages then stop updating. The task was already failing (last result 0xC000013A, "interactive only"). To undo it: `schtasks /Change /TN "\Sensei\ForwardDaily" /ENABLE`.

The weekly audit now runs in GitHub Actions (Sunday 12:30 IST), so no PC task is needed for it.

## 8. Roll back

```
gh workflow disable sensei.yml -R Mokshitsharma/Sensei
gh workflow disable audit.yml -R Mokshitsharma/Sensei
gh repo edit Mokshitsharma/Sensei --default-branch main
```
