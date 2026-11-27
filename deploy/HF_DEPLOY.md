# Deploy Sensei for free (no card)

Backend: Hugging Face Space (Docker, CPU basic, free). Frontend: Vercel Hobby (free).
Neither needs a card.

## 1. Push the code the Space builds from

The Space clones `Mokshitsharma/sensei-private`, branch `horizon-backtest`, at build time.

```
cd E:\Projects\04-ML-and-XAI\Sensei
git push private horizon-backtest
```

## 2. Backend: Hugging Face Space

1. huggingface.co -> New Space. Name `sensei`, SDK **Docker**, hardware **CPU basic (free)**, visibility Public.
2. Settings -> Variables and secrets:

| Name | Kind | Value |
|---|---|---|
| `GITHUB_TOKEN` | secret | GitHub fine-grained token, read-only "Contents" on `sensei-private` only |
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
