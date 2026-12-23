# Deploy Sensei for free (no card)

> 2026-11-29: Hugging Face no longer offers free Docker Spaces to free accounts, so the API now runs on **Render** (free): see `render.yaml` (full `api.main` with `requirements-site.txt`, about 160 MB). Sign-in is **off** by default (`SENSEI_AUTH` / `NEXT_PUBLIC_AUTH` unset): no Clerk keys are needed. The HF steps below are kept for reference.

Backend: Hugging Face Space (Docker, CPU basic, free). Frontend: Vercel Hobby (free).
Neither needs a card.

## 1. Push the code the Space builds from

The Space clones the public `Mokshitsharma/Sensei`, branch `horizon-backtest`, at build time (no token needed).

```
cd E:\Projects\04-ML-and-XAI\Sensei
git push private horizon-backtest
```

## 2. Backend: Hugging Face Space

1. huggingface.co -> New Space. Name `sensei`, SDK **Docker**, hardware **CPU basic (free)**, visibility Public.
2. Settings -> Variables and secrets:

| Name | Kind | Value |
|---|---|---|
| `GITHUB_TOKEN` | secret | optional: only raises GitHub's API rate limit for the data sync (the Space now builds from the public `Mokshitsharma/Sensei`) |
| `CLERK_JWKS_URL` | secret | Clerk dashboard -> API keys -> JWKS URL |
| `CLERK_PUBLISHABLE_KEY` | variable | same key as the frontend |
| `ALLOWED_ORIGINS` | variable | your Vercel URL, e.g. `https://sensei-xyz.vercel.app` (no trailing slash) |
| `HF_TOKEN` | secret | HF token with write access to the dataset below |
| `SENSEI_HF_DATASET` | variable | a **private** HF dataset, e.g. `<you>/sensei-state` (keeps unlocks across restarts) |

3. Upload the two Space files (only these; the code comes from GitHub):

```
git clone https://huggingface.co/spaces/<you>/sensei E:\tmp\sensei-space
copy deploy\hf-space\Dockerfile E:\tmp\sensei-space\
copy deploy\hf-space\README.md E:\tmp\sensei-space\
cd E:\tmp\sensei-space
git add . && git commit -m "Sensei API" && git push
```

The build takes about 10-15 minutes. Check `https://<you>-sensei.hf.space/api/live` returns `{"status": "alive"}`.

New code later: push to `private horizon-backtest`, then Space -> Settings -> Factory rebuild.
New daily data needs no rebuild: the Space pulls `deploy/data` and `deploy/prices` from GitHub on a timer.

## 3. Frontend: Vercel

1. vercel.com -> Add New Project -> import the GitHub repo, **Root Directory `frontend`**.
2. Environment variables:
   - `NEXT_PUBLIC_API_URL` = `https://<you>-sensei.hf.space`
   - `NEXT_PUBLIC_SITE_URL` = the Vercel URL
   - `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY` = from Clerk
3. Deploy. Then put the Vercel URL into the Space's `ALLOWED_ORIGINS` and restart the Space.

## Free-tier behaviour

- The Space sleeps after 48 h without visitors; the first visit after that waits 1-2 minutes.
- 2 vCPU / 16 GB RAM. All predictions are precomputed each evening on the laptop, so requests take milliseconds once awake.
- Space disk resets on restart; unlocks survive through the private HF dataset.

## 4. Forecast engine (cloud evening run, Scorecard, stock forecast card)

- `.github/workflows/sensei.yml` runs the evening pipeline in GitHub Actions (five attempts, 16:53 to 22:07 IST Mon-Fri) and the weekly
  report (Sunday 09:00 IST). It needs no secrets. GitHub runs schedules only from the repository's **default
  branch**: make `horizon-backtest` the default (`gh repo edit Mokshitsharma/Sensei --default-branch horizon-backtest`)
  or merge it into `main`.
- Results are committed by the workflow to the `sensei-data` branch (`site/*.json`, `calls.csv`, `scores.csv`).
- The frontend reads them directly: optional Vercel variable `NEXT_PUBLIC_FORECAST_DATA_URL`
  (default `https://raw.githubusercontent.com/Mokshitsharma/Sensei/sensei-data/site`). No Space rebuild is needed.
- Optional secrets: `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `REPORT_EMAIL` (weekly e-mail), `GROQ_API_KEY`.
  Telegram is off; to turn it on add `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` and uncomment the two cron lines in the workflow.
- After retraining on the PC: `python scripts/forecast_live.py train`, then `python scripts/forecast_live.py bundle`,
  then commit `models/forecast/`.
