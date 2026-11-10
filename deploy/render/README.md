# Deploying the Sensei demo on Render

Two services, defined in `render.yaml` at the repo root:

| Service | Type | What it runs |
|---|---|---|
| `sensei-api` | Python web service (free plan) | `uvicorn api.lean:app`. Serves the precomputed signals and backtest results. |
| `sensei-web` | Static site | `web/` built with `next build`, which exports to `web/out/`. |

The API trains nothing. It loads `models/horizon/` once at startup: ONNX copies of the LightGBM models and the
TCN, run with onnxruntime. It serves
`deploy/demo/backtest/` (backtest results for the 5 demo stocks) and `deploy/demo/state/signals.json`.
After each NSE close (16:00 IST, weekdays) its background thread downloads the universe (rank features need
every stock) plus `^NSEI` from Yahoo and rescores the 5 demo stocks. That is inference only. If Yahoo fails, it keeps
serving the last file.

## Before deploying (local)

```bash
python scripts/ingest.py                                        # refresh data/prices.parquet
python scripts/backtest_horizons.py --horizons 5,10,21 --out results/horizon/run-a   # one batch per call keeps RAM < 0.5 GB
python scripts/backtest_horizons.py --horizons 42,63,126 --out results/horizon/run-b
python scripts/backtest_horizons.py --horizons 252,504,1260 --out results/horizon/run-c
python scripts/backtest_horizons.py --horizons 63,126,252 --tcn-horizons 63,126,252 --out results/horizon/run-d
python scripts/backtest_horizons.py --merge results/horizon/run-a results/horizon/run-b results/horizon/run-c results/horizon/run-d
python scripts/backtest_tradeplan.py                            # trade-plan backtest, confidence bands, reliability
python scripts/train_live.py                                    # models/horizon/ (LightGBM + ONNX, TCN ONNX)
python scripts/build_demo_bundle.py                             # deploy/demo/ + web/public/data/ for the 5 demo stocks
git add models/horizon deploy/demo web/public/data && git commit -m "demo: refresh bundle"
git push                                      # Render builds from the pushed branch
```

To change the demo stocks, edit `SENSEI_TICKERS` in `render.yaml` and rerun `build_demo_bundle.py --tickers ...`.

## Render dashboard steps

1. Push the branch to GitHub.
2. In Render, choose **New → Blueprint**, pick the repo and branch. Render reads `render.yaml` and proposes
   `sensei-api` and `sensei-web`. Click **Apply**.
3. Render asks for the two `sync: false` variables. Enter placeholders for now: `ALLOWED_ORIGINS=*` and
   `NEXT_PUBLIC_API_URL=https://sensei-api.onrender.com`.
4. Wait for `sensei-api` to go live. Open `https://<api-host>/api/health`. It should return
   `{"status":"ok","signals_as_of":"…"}`.
5. Open **sensei-api → Environment**. Set `ALLOWED_ORIGINS` to the static site's URL, for example
   `https://sensei-web.onrender.com`, with no trailing slash. Save; the service redeploys.
6. Open **sensei-web → Environment**. Set `NEXT_PUBLIC_API_URL` to the API URL, for example
   `https://sensei-api.onrender.com`. Then choose **Manual Deploy → Clear build cache & deploy**. The value
   is baked in at build time.
7. Optional: in GitHub, open **Settings → Variables → Actions** and add `DEMO_API_URL` (the API URL).
   `.github/workflows/demo-wake.yml` then wakes the free API at 16:45 IST on weekdays, so it refreshes that
   day's signals.

## Notes

- **Free plan sleep:** the free plan sleeps after 15 idle minutes, and the first request after sleep takes
  about 30–60 s. A paid instance or the wake workflow avoids a stale first page.
- **Memory:** see `results/benchmark_serving.json` for measured resident memory. The nightly refresh loads
  ~4.5 years of bars for the whole universe for a few seconds. That is needed because the rank features are
  cross-sectional.
- **Static data:** the static site ships `web/public/data/`, so it shows signals and backtest pages while the
  API sleeps. It then swaps in newer signals from the API when the API answers. Replay always needs the API.
- **Backtest runs:** `POST /api/backtest/run` is disabled unless `SENSEI_ALLOW_BACKTEST_RUN=1`. Keep it off
  on Render.
- **CORS:** only `GET`/`POST` from `ALLOWED_ORIGINS`. `*` is accepted for a throwaway test but should not
  stay.
