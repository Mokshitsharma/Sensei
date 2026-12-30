# Sensei demo guide (recruiters and interviews)

> Educational research, not investment advice. Distributing stock recommendations in India may require SEBI Research Analyst registration.

Two things to show:
- **Streamlit demo** (`demo/streamlit_app.py`): one link, loads fast, and tells the story in 3 to 5 minutes.
- **The full web app** (`frontend/`, Next.js): the product design, with the stock pages, forecast card and Scorecard.

## Run it locally

```
cd E:\Projects\04-ML-and-XAI\Sensei
.venv\Scripts\python -m streamlit run demo\streamlit_app.py
```

Then open http://localhost:8501. The demo reads the live calls from GitHub and the research results from `reports/data/`, `audit/out/` and `reports/AUDIT.md`. No model runs inside it.

## Host it on Streamlit Community Cloud (free)

1. Go to **share.streamlit.io**, click **Continue with GitHub**, and authorize.
2. Click **Create app** (top right), then **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `Mokshitsharma/Sensei`
   - **Branch:** `horizon-backtest`
   - **Main file path:** `demo/streamlit_app.py`
   - **App URL:** pick a name, e.g. `sensei-forecasts`
4. Click **Advanced settings**:
   - **Python version:** **3.11**
   - **Secrets:** optional, e.g. `SITE_URL = "https://<your-vercel-url>"`. This adds a "Full web app" link in the sidebar.
5. Click **Deploy**. The first build takes 2 to 4 minutes. It installs `demo/requirements.txt` (Streamlit, pandas, altair, requests), not the heavy root file.
6. Copy the link, e.g. `https://sensei-forecasts.streamlit.app`.

The demo updates by itself: the evening GitHub Actions run refreshes the live data, and the demo re-reads it every 15 minutes. A free Streamlit app sleeps after a few days without visitors. The first visit after that shows "This app has gone to sleep"; click **Yes, get this app back up** and it's ready in about 30 seconds. Open it yourself before an interview.

## The 3-minute talk track

1. **Hero and the four tiles** (30 s). "Every evening Sensei publishes, for 58 NSE stocks, price levels with the probability of reaching them, and every call is scored automatically. 36 of 45 models pass a calibration bar I fixed in advance. The labels sorted stocks over 17 years, but not measurably since 2020. And no trading rule I tested beat costs, so I don't claim profit."
2. **Today's calls → Stock card** (45 s). Pick the top stock: "this is the chance of reaching this target within a week, a stop, the chance of the target before the stop, the reasons in plain English, and this stock's own track record."
3. **Calibration** (45 s). Show the dots on the diagonal: "When it says 40%, it happened about 40% of the time across 17 years of out-of-sample tests. Most stock-prediction sites never show this."
4. **Trading tests** (30 s). "I pre-registered 8 ways to trade it, with Indian costs and a Deflated Sharpe for multiple testing. All 8 failed. That's the honest result. When I retrained, the earlier best result shrank, so I report the new number."
5. **Audit** (30 s). "An independent script re-derives the returns from NSE's own files. It found a real data bug (missing trading days), which I fixed."

Close: "It runs every weekday on free infrastructure: GitHub Actions, a data branch, Vercel and this demo. Here's the full web app." Then switch to the site's stock page and the Scorecard.

## The 5-minute version (technical interviews)

Add the following:
- **How it works:** purged, embargoed time-series CV; isotonic calibration fitted inside each fold; triple-barrier labels; a holdout sealed in code (an error is raised if code reads it); MLflow trial counter.
- **Do labels work?** The pre-registration was committed before the rule touched data. The pass bar was a monotonic excess and a CI above 0. Explain why "Bearish" is relative.
- **Engineering:** every number on screen comes from a saved script output; 235 tests; gitleaks, bandit and ruff in CI; line-ending-independent model hashes, a bug found in the first cloud run.

## Questions you'll get, and honest answers

- **"Is it profitable?"** No. The signal is about the size of Indian trading costs, and in the past-only test (2020 to 2026) it is 0.04% a week, which is no measurable edge. 0 of 8 pre-registered trading rules passed. The product is calibrated probabilities, not a strategy.
- **"How accurate is it?"** Accuracy alone is misleading: a target near the price is hit often anyway. In my earlier tests an "83% accurate" rule had a 64% no-model baseline and lost money after costs. Sensei reports calibration (ECE about 0.01 for the 1-week levels) and Brier skill against that baseline.
- **"Why should I trust the numbers?"** Pre-registration, an independent bhavcopy re-computation, leak tests (shuffled labels, a random canary feature, future-price perturbation), the Deflated Sharpe, a sealed holdout, and a public live scorecard.
- **"Does the universe have survivorship bias?"** Yes. It is today's Nifty 50 plus eight recent leavers, so older results are flattered.
- **"What would you do next?"** Let the live record run 3 to 6 months and compare live calibration with CV. Widen the universe. Add fundamentals. Run the single holdout test only if a rule passes.

Sources for every number: `reports/AUDIT.md`, `reports/FORECAST_ENGINE.md`, `reports/data/forecast/*.json`, `docs/PRODUCT_BRIEF.md`.
