# Sensei handoff (laptop → PC), 2026-11-11

> **PC → laptop again (2026-11-11, ~13:25 IST). Work was stopped mid-task; see "Continuation" below.**

## Continuation (PC → laptop, 2026-11-11 13:25 IST)

### Where things are

- Code: branch `horizon-backtest`, pushed to the **private** remote and in `D:\sensei_transfer\sensei-repo.bundle`
  on the pen drive. Never push to `origin`.
- Data: the pen drive's `D:\sensei` **is** the PC's SENSEI_HOME (data, Optuna DB, results, refit models, logs).
  On the laptop either point `SENSEI_HOME` at the pen drive or copy `D:\sensei` over the laptop's SENSEI_HOME.
  `D:\sensei_transfer\sensei` is the older laptop→PC copy; do not use it.

### Task being worked on (the user's brief, verbatim intent)

h1 touch-target edge looks real. Validate it as a product before any deploy. No retuning on test.
1. Tradeability (h1, h10, frozen config): entry at signal close, exit at target if touched else horizon close,
   optional −1σ stop; costs 0.1%/side and 0.3% stress; trades, win rate, avg win/loss, expectancy, PF, max DD,
   monthly returns, vs buy-and-hold.
2. Stability (h1): by year, month, stock, sector, direction, regime, VIX bucket; concentration; gap vs intraday wins.
3. Distance: k = 0.75 and 1.0 on test, report only.
4. Forward automation: Task Scheduler weekdays 16:30 IST (ingest → targets_forward log → score), logs to
   `D:\sensei\logs`; give the exact schtasks command and create it only after the user confirms; ingest refuses
   today's bar before 15:45 IST; weekly summary script.
5. Client-facing plain-language report; commit results tables to the repo; push to private.

### Done (this session)

- `scripts/targets_validate.py` + `config/targets_trading.json` → `results/targets/validation/`
  (`VALIDATION.md`, `validation.json`, `h1_by_*.csv`). Reproduces the one-shot publish decisions 100%
  (h1 1595/1595, h10 1587/1587). Rows whose label window reaches the partial 2026-11-11 bar are excluded
  (58 rows per horizon; 2 published h1 signals).
- Ingest guard (`src/etl/ingest.py: drop_unfinished_today`, 15:45 IST) + tests. Verified live at 13:18 IST:
  dropped 62 of today's rows.
- `scripts/targets_weekly.py` (forward n, coverage, win rate, baseline, edge + CI vs. the test reference) + test.
- `scripts/daily_forward.cmd` (ingest → log → score, weekly summary on Fridays, log to
  `%SENSEI_HOME%\logs\forward_YYYYMMDD.log`, skips logging if ingest fails). Dry run at 13:18 IST worked:
  ingest passed every DQ check, `log` refused (before 16:00), `score` found an empty log.
- Tests: `tests/test_etl.py`, `tests/test_targets_forward.py` pass (19). Full suite not rerun.

### Key findings (h1, test 2024-09-25 .. 2026-11-09)

- Hit-rate edge is real and broad: touch win 75.7% vs 56.8% baseline (+18.9 pp, CI +14.8..+22.3); positive in
  all 3 years, 26/26 months with n ≥ 10, 52/54 stocks with n ≥ 10, all sectors, regimes and VIX buckets.
  Edge holds without the top 5 stocks (+18.4) and without the top 3 months (+17.2).
- **It is not a profitable product at these costs.** Avg target is only 0.57% away; avg win +0.58% vs avg loss
  −1.61%. Base cost (0.1%/side), entry at close, no stop: expectancy +0.050%/trade, PF 1.13, but the portfolio
  return is negative under both sizings (day-split −20.6%, 5% slots −1.6%). With the −1σ stop: −0.060%/trade.
  Stress cost (0.3%/side): −0.350%/trade. Buy-and-hold of the same stocks: +5.8%; Nifty 50: −3.7%.
- Entry at the next open (the realistic case: the signal needs the close) is clearly negative: −0.161%/trade,
  and 367 of 1593 signals are skipped because the open has already gapped past the target. 30% of target hits
  happen at the open (gap), worth 1.33% gross vs 0.54% intraday.
- 99% of signals are up-targets (17 down). P&L (not hit rate) is concentrated: VIX ≥ 20 and bear-regime days
  carry all of the profit; the top 3 months are 209% of net P&L; 11/27 months net positive.
- Distance: the same h1 signals at k = 0.75 / 1.0 keep a +22 pp edge (63.3% / 51.2% touch vs 40.9% / 29.1%),
  expectancy +0.063% / +0.078%. The frozen k = 1.0 model is monotone in P (top 1%: 63.5% vs 29.1%). No k = 0.75
  model exists. h10: +10.2 pp hit edge, but expectancy −0.071%/trade at base cost; all signals are up-targets.
- Data caveat: `prices.parquet` (also the laptop backup) holds a 2026-11-11 stock bar fetched ~10:56 IST
  (partial). 2026-11-10 is an NSE holiday. The one-shot test's last h1 day (2026-11-09) and the refit models
  ("trained through 2026-11-09") used that partial bar as the next bar. The test record was left untouched.
  The partial rows are still in `market.duckdb`; the next ingest after 15:45 IST overwrites them.

### Not done yet

1. **Scheduled task: not created.** It needs the user's confirmation. It must run on the machine that keeps
   logging. Paths below are for the PC; on the laptop, change the `/TR` path:
   ```
   schtasks /Create /TN "Sensei\ForwardDaily" /TR "\"C:\Users\Administrator\Desktop\sensei_transfer\repo\scripts\daily_forward.cmd\"" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 16:30 /F
   ```
   It runs only while the user is logged on. To run while logged off, add `/RU <user> /RP *`, which prompts
   for the password. The machine's time zone must be IST. The forward log has 0 rows so far: the first real
   run is after 16:00 IST on a trading day.
2. **Client report not written.** Plain language: what Sensei predicts, hit rate, edge vs. baseline, P&L after
   costs, limitations. Must be honest: the hit-rate edge is real, but P&L after costs is not positive in a
   realistic setup. Limitations to cover:
   - entry at the close is not achievable exactly;
   - overnight shorts need F&O;
   - 99% long;
   - P&L depends on high-VIX periods;
   - test window is about 2 years and 58 stocks;
   - the partial-bar caveat.
   Put it in `results/targets/CLIENT_SUMMARY.md`. Add a short README pointer.
3. Run the full `pytest tests/ -q`, then commit and push to the private remote.

### Continuation prompt (paste into Claude Code on the laptop)

```
/caveman
Continue the Sensei product validation. Read HANDOFF.md section "Continuation (PC → laptop, 2026-11-11)"
first. Branch horizon-backtest; push only to the private remote. SENSEI_HOME = the pen drive's sensei folder
(or a copy of it). No retuning, no rerun of the one-shot test.
1. Re-run `python scripts/targets_validate.py` to confirm the numbers reproduce on this machine (report-only).
2. Write results/targets/CLIENT_SUMMARY.md (plain language, for a client): what Sensei predicts, hit rate, edge
   vs baseline, P&L after costs (base, stress, next-open entry), limitations. Honest verdict: real hit-rate
   edge, not profitable after realistic costs/execution. Add a README pointer.
3. Run full pytest, commit, push to private.
4. Show me the exact schtasks command for THIS machine (paths adjusted) and create it only after I confirm.
```

> **Status on the PC (2026-11-11, later the same day):** pending tasks 1–11 below are done.
> Price targets: CV, one-shot test, refit and forward logger are complete; the 80% goal is
> not met on test (see README "Price-Target Win Rate" and `results/targets/RESULTS.md`).
> Daily from now on, after 16:00 IST: `python scripts/ingest.py`, then
> `python scripts/targets_forward.py log`; run `targets_forward.py score` any time.
> PC notes: `SENSEI_HOME=D:\sensei` (set with setx); the MSVC x64 runtime had to be installed
> for LightGBM; tests pass with torch 2.15.0 (the pinned 2.2.2 fails one legacy TCN ONNX test);
> the LightGBM pip wheel has no GPU learner and CPU is fast enough (~1 s per fit).

Target machine: Windows, 16 GB RAM, RTX 3050. Branch: `horizon-backtest`.
Code is on the **private** remote only. Never push `horizon-backtest` to `origin` (public `Mokshitsharma/Sensei`).

```
git clone -b horizon-backtest https://github.com/Mokshitsharma/sensei-private.git Sensei
```

Data, results and the Optuna study are not in git. They come on the pen drive (`sensei_transfer/`).

---

## 1. What's done

### Commits on `horizon-backtest` (50 ahead of `main`, newest first, abridged)

| Phase | Commits | What |
|---|---|---|
| Price targets (current) | `f2f9b64` `379793c` | Resumable target pipeline (select, Optuna tune, CPCV OOF, calibrate, one-shot test, refit). Point-in-time features, touch/close labels, CPCV with purge + embargo, A/B/C win metrics with same-distance baselines and bootstrap CIs. |
| Macro data + infra | `63c0b83` `c3cfa6f` | India VIX, USDINR, Brent, S&P 500 as lagged macro features. `SENSEI_HOME` for all large/regenerable files. |
| Demo + serving | `2b407d7` `11d9ac3` `23d65a9` `bd15472` `6fa7761` `27b0e0f` `6f66145` `e441101` `c4d5098` | Live bundle (LightGBM + ONNX, 6.8 MB), 5-stock demo data as of 2026-11-09, static JSON, feature store, nightly incremental job, LRU/ETag/gzip API cache, strict JSON. |
| Web | `1580caa` `0aa57cc` | Static Next.js demo in `web/` (signal cards, confidence meter, trade plan, price ranges, track record). |
| Trade plan + intervals | `11a27b8` `7744942` `92c71cb` | Entry/T1/T2/SL/R:R per signal, path-dependent backtest, conformal 50/80% bands, final 9-horizon run. |
| Ablations | `a418a72` `2702fa2` `caefd12` `8f09287` | Deep models (LSTM/TCN) vs LightGBM, 3 seeds, validation only. S/R level features vs base. |
| Horizon backtest | `871b087` `efc8787` `a79926d` `c8a0210` `fc49d5e` `6f0e50c` `ae5db81` `d2ddbfd` `1580729` | Leak-free multi-horizon walk-forward, lean per-horizon stack (LightGBM classifier + quantiles, calibrated rule, causal regime), PPO and news votes dropped. |
| Deploy prep | `34ab095` | Render blueprint for the 5-stock demo (not deployed). |

Tests: **163 passed** on the laptop (2026-11-11, Python 3.11.9), excluding the untracked `tests/test_model_smoke.py`.

### Results: 9-horizon walk-forward, run `20261111-041346`

58 stocks (Nifty 50 + recent leavers). Validation and test windows are held out. 5Y has validation only.
Full report: `results/horizon/20261111-041346/REPORT.md` and `TRADEPLAN.md`.

| Horizon | Period | n | Base rate | BUY precision | BUY coverage | BUY edge (95% CI) | Direction acc. | Always-up acc. | Interval cov. (80%) |
|---|---|---|---|---|---|---|---|---|---|
| 1W | test | 2900 | 40.8% | 35.6% | 35.5% | -5.2 (-12.2, +1.6) | 49.3% | 47.2% | 75.9% |
| 2W | test | 2900 | 45.0% | 59.8% | 11.1% | +14.8 (-2.6, +28.9) | 50.8% | 48.6% | 78.5% |
| 1M | test | 2900 | 45.2% | 51.2% | 14.9% | +6.0 (-7.9, +18.6) | 50.3% | 48.3% | 77.1% |
| 2M | test | 2957 | 46.8% | 45.3% | 90.6% | -1.5 (-3.3, +0.1) | 48.1% | 48.8% | 77.0% |
| 3M | test | 2955 | 48.8% | 48.3% | 96.1% | -0.4 (-1.8, +0.1) | 50.8% | 50.5% | 76.5% |
| 6M | test | 2892 | 53.0% | 57.3% | 3.1% | +4.3 (-12.1, +46.6) | 53.3% | 54.1% | 77.5% |
| 1Y | test | 2936 | 62.6% | 56.8% | 39.7% | -5.8 (-10.7, +1.2) | 61.9% | 63.5% | 77.9% |
| 2Y | test | 2853 | 80.9% | 79.3% | 88.2% | -1.6 (-2.6, -0.8) | 77.1% | 81.4% | 71.7% |
| 5Y | validation | 8555 | 92.9% | 92.9% | 100% | 0.0 | 90.8% | 93.1% | 58.5% |

Reading: no horizon has a positive BUY edge whose CI excludes 0 on test (2Y is significantly negative). Calibration breaks on test at 1W and 2W (for example, 1W bucket 80-90% predicted shows 23.8% actual).

### Trade-plan backtest (test, BUY, after 0.5% round trip)

| Horizon | Trades | T1 hit | SL hit | Avg return/trade | Win rate | Profit factor |
|---|---|---|---|---|---|---|
| 1W | 7 | 0.0% | 100% | -1.4% | 0.0% | 0.00 |
| 2W | 18 | 66.7% | 33.3% | +0.8% | 61.1% | 1.87 |
| 1M | 56 | 33.9% | 64.3% | +0.1% | 35.7% | 1.09 |
| 2M | 603 | 36.3% | 63.3% | -0.7% | 35.0% | 0.53 |
| 3M | 513 | 35.3% | 64.5% | -0.6% | 35.1% | 0.62 |
| 6M | 16 | 6.2% | 93.8% | -1.9% | 6.2% | 0.08 |
| 1Y | 153 | 25.5% | 74.5% | +2.1% | 24.8% | 1.88 |
| 2Y | 315 | 24.1% | 74.3% | +4.4% | 25.4% | 2.60 |

### Ablations (validation only)

- Deep models, h126: LightGBM AUC 0.506, LSTM AUC 0.581 (mean of 3 seeds, min 0.566). TCN tested too. Deep models are not adopted (see decisions).
- S/R level features: AUC delta -0.005 (h21), +0.009 (h63), +0.004 (h252). Not adopted in the horizon stack; S/R distances are used as candidate features in the target pipeline.

---

## 2. Current goal: price-target win rate ≥ 80%

Code: `scripts/targets_run.py`, `src/targets/{features,labels,cv,metrics}.py`. Horizons h ∈ {1, 5, 10, 21} trading days.

### Definitions (`src/targets/metrics.py`)

Distance unit: σ·√h, where σ = 21-day daily log-return volatility at prediction time. Buckets: <0.5σ, 0.5–1σ, 1–2σ, ≥2σ.

- **A (touch):** target at k·σ·√h (k ∈ 0.5, 1.0, 1.5, 2.0) is touched within h days (daily high for up, low for down). Baselines at the same k: always-up = unconditional up-touch rate; random = mean of up and down rates.
- **B (close near target):** close at h within ±X (X ∈ 0.5%, 1%, 2%) of the model's median price. Baselines at the same |distance|: target above close (always-up) and coin-flip direction. Flat target (= close) is reported as a reference.
- **C (range):** close at h inside the predicted [low, high] (CQR-adjusted quantiles to 80% on CV; narrowest of q10/q90 and q25/q75). Baseline: a range of the same log width centred on today's close.
- **Edge** = win rate − best baseline. 95% CI by stationary bootstrap of prediction dates (block ≈ h); model and baselines are recomputed together.

### Anti-gaming guards

- Rows in the <0.5σ bucket never count toward a headline (trivially close targets).
- Baselines are always at the same distance/width as the model's targets.
- Publish rule: among (side, k) whose calibrated P ≥ its threshold, publish the largest k.
- Threshold: smallest t in 0.50–0.99 where CV win rate ≥ 80% **and** n ≥ max(200, 0.1% of rows). No such t gives "80% not reachable on CV" and nothing is published.
- Coverage is reported next to every win rate.
- Optuna budget: at most 50 trials per horizon (hard error above).

### Purged CV

CPCV with N=6 groups, k=2 test groups (15 splits), label windows purged, embargo = h. Only rows whose label resolved before `TEST_START = 2024-09-25` are used before `test`.

### One-shot test

`--stage test` trains on all pre-test rows, evaluates once on `TEST_START..`, and writes `test_done.json`. It refuses to rerun. `--force-retest` exists but marks the result `forced: true` in `test_done.json` and `experiments.csv`. Do not use it.

### Forward logger

**Not built yet.** `--stage refit` writes the final models for it. The logger must record each day's published targets (ticker, date, side, k, P, target price) before the outcome is known, then score A/B/C when the labels resolve.

### Current state

| h | select | tune | oof | calibrate | test | refit |
|---|---|---|---|---|---|---|
| 1 | done: 46 candidates → 30 kept, dropped `resistance_strength` (unstable) | 14 trials in Optuna study `targets_h1`, best CV logloss **0.59874** (trial 1); resumable | – | – | – | – |
| 5, 10, 21 | – | – | – | – | – | – |

- Optuna study: `SENSEI_HOME/optuna.db` (sqlite). `tune` resumes it automatically (`load_if_exists=True`).
- Experiment log: `SENSEI_HOME/results/targets/experiments.csv` (every config + CV result).
- h1 outputs: `SENSEI_HOME/results/targets/h1/{features.json,params.json}`. `params.json` was last written at 7 trials (same best trial).

---

## 3. Pending tasks, in order

1. Set up the PC (section 5). Verify the pen-drive checksums. Run `pytest tests/ -q`.
2. Fix tune resume: `TPESampler(seed=42)` is re-created on every call, so resumed runs repeat earlier configs (trials 7–9 = trials 0–2 in `experiments.csv`). Seed from `len(study.trials)` or use no fixed seed after the first call. Commit.
3. Docstring fix: `targets_run.py` usage says `--trials 10`; the argument is `--max-trials` (default 25, max 50).
4. h1: `tune` to 25 trials (`--max-trials 25`), then `oof` (repeat until all 15 splits are done), then `calibrate`. Record whether 80% is reachable on CV and the coverage per (side, k).
5. Repeat select → tune → oof → calibrate for h = 5, 10, 21.
6. Review all CV results together before any test. Freeze the configs. Commit.
7. Run `test` **once** per horizon. Commit `test_metrics.json` summaries and a results table.
8. `refit` per horizon. Build the forward logger (daily, append-only, logged before outcomes). Add tests.
9. Report honestly: if 80% is not reachable at a non-trivial distance with an edge over baselines, say so in the README and the UI.
10. Housekeeping: 37 `__pycache__/*.pyc` files are tracked in git; remove them with `git rm -r --cached` and add `__pycache__/` to `.gitignore` (the `.gitignore` edit is uncommitted on the laptop; see section 7).
11. Add `optuna==4.1.0` to `requirements-pipeline.txt`. It is installed on the laptop but not listed in any requirements file.

---

## 4. Decisions made

- **PPO removed** from the pipeline (`1580729`). The `models/ppo_*.zip` files are legacy.
- **News and fundamentals excluded from the backtest.**
- **TCN dropped.** It was tested in the deep-model ablation and is not adopted.
- **LightGBM only** for the horizon and price-target models (classifier + quantiles).
- **No torch in the live app.** The live API (`api/lean.py`, `requirements-api.txt`) runs LightGBM through ONNX Runtime. torch stays only for legacy code and tests.
- **Demo stocks:** `RELIANCE.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `INFY.NS`, `TCS.NS` (`scripts/build_demo_bundle.py`).
- **Render plan:** written (`render.yaml`, `deploy/render/README.md`) but **not deployed**.

---

## 5. Environment

### Python

Python **3.11.9** (`runtime.txt`: python-3.11). Laptop venv key versions: pandas 2.1.4, numpy 1.26.4, lightgbm 4.7.0, optuna 4.1.0, onnxruntime 1.23.2, onnx 1.17.0, onnxmltools 1.16.0, skl2onnx 1.20.0, pyarrow 25.0.1, duckdb 1.1.3, scikit-learn 1.9.1, torch 2.15.0 (CPU).

```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -U pip
# price-target work (lean, enough for scripts/targets_run.py):
pip install -r requirements-pipeline.txt optuna==4.1.0
# full test suite / legacy app:
pip install -r requirements.txt -r requirements-dev.txt -r requirements-pipeline.txt optuna==4.1.0 onnx==1.17.0 onnxmltools==1.16.0 skl2onnx==1.20.0
# live API only:
pip install -r requirements-api.txt
```

The committed `requirements.txt` pins older versions (scikit-learn 1.3.2, torch 2.2.2+cpu). The laptop has uncommitted security bumps (section 7). If the pinned install fails on 3.11, use the laptop versions above. The RTX 3050 is not needed: LightGBM runs on CPU.

### Web

`web/` is the current static Next.js demo (next 16.4.5, react 19.2.8). The laptop used Node v24.19.0.

```
cd web
npm ci
npm run build      # static export to web/out/
```

`frontend/` is the older Next.js app (Clerk auth): `cd frontend && npm ci`.

### Environment variables (names only)

- Data location: `SENSEI_HOME` (**set it on the PC**, section 6)
- API: `ALLOWED_ORIGINS`, `CLERK_JWKS_URL`, `CLERK_PUBLISHABLE_KEY`, `SENSEI_ALLOW_BACKTEST_RUN`, `SENSEI_BACKTEST_DIR`, `SENSEI_BUNDLE_DIR`, `SENSEI_ENABLE_PREWARM`, `SENSEI_GZIP`, `SENSEI_HTTP_CACHE`, `SENSEI_LGBM_RUNTIME`, `SENSEI_LIVE_REFRESH`, `SENSEI_MAX_QUEUED_JOBS`, `SENSEI_PRICE_SOURCE`, `SENSEI_RATE_LIMIT_MULTIPLIER`, `SENSEI_ROLE`, `SENSEI_SCHEDULER_TOKEN`, `SENSEI_SIGNAL_LOG`, `SENSEI_SKIP_MODEL_HASH`, `SENSEI_STATE_DIR`, `SENSEI_STATIC_DIR`, `SENSEI_TICKERS`
- HF persistence: `HF_TOKEN`, `SENSEI_HF_DATASET`, `SENSEI_HF_BACKUP_MINUTES`
- `frontend/`: `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SITE_URL`, `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY`
- `web/`: `NEXT_PUBLIC_API_URL`, `NEXT_PUBLIC_SITE_URL`

The price-target pipeline needs only `SENSEI_HOME`.

---

## 6. SENSEI_HOME and paths that change on the PC

`src/utils/paths.py` resolves the data home in this order:
1. `SENSEI_HOME` env var
2. `E:/sensei` if an `E:` drive exists (laptop default)
3. `<repo>/.sensei`

**Set `SENSEI_HOME` explicitly on the PC** (for example `D:\sensei`). If the PC has an `E:` drive, the code otherwise silently uses `E:/sensei`.

```
setx SENSEI_HOME D:\sensei
```

Open a new terminal afterwards. Layout under `SENSEI_HOME`:

```
data/market.duckdb, data/prices.parquet    price warehouse + panel
results/horizon/...                        walk-forward runs (LATEST = 20261111-041346)
results/targets/experiments.csv, h1/       price-target runs
optuna.db                                  Optuna study targets_h1
cache/                                     feature-panel cache (regenerated on first run)
models/, tmp/                              created on demand
```

| Laptop path | PC path |
|---|---|
| `E:\Projects\04-ML-and-XAI\Sensei` (repo) | wherever you clone it |
| `E:\sensei` (SENSEI_HOME) | `%SENSEI_HOME%`, for example `D:\sensei` |
| Optuna URL `sqlite:///E:/sensei/optuna.db` | derived from `SENSEI_HOME` automatically |

No other absolute paths are hardcoded in tracked text files.

---

## 7. Uncommitted on laptop

These were left as they are on purpose. They are not in the private repo.

- `requirements.txt`, `requirements-pipeline.txt`, `requirements-streamlit.txt`: security bumps from the 2026-11-06 pip-audit (scikit-learn ≥1.5.0, torch ≥2.13.0, transformers ≥4.53.0, streamlit ≥1.54.0, requests ≥2.33.0, plus minimums for certifi, gitpython, pyjwt, setuptools, tornado, urllib3)
- `frontend/package.json` + `frontend/package-lock.json`: next 16.3.1 → 16.4.5
- `.gitignore`: security-hardening block. Warning: it adds `*.onnx`, `*.pkl`, `*.joblib`, `*.db`, `*.zip`, which would stop tracking new model bundles (`models/horizon/*.onnx.gz` is not matched, but plain `.onnx` is). Review before committing.
- Untracked: `tests/test_model_smoke.py`
- Untracked: `brain/` (project notes: API, architecture, PRD, TRD, security patches, roadmap)

To bring them over, copy these files by hand from the laptop.
