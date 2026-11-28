# Sensei v3 progress (resume here)

Brief: Sensei v3 automated forecast engine, 6 phases. Work one phase at a time; stop after each for the owner's "continue".
Branch `horizon-backtest`. Local commits only; the owner pushes.

## Phase 1: automated audit (done 2026-11-28, waiting for "continue")

Built:
- `src/acc/holdout_guard.py`: seal on the holdout (2026-05-11..2026-11-09). `acc_run.holdout_rows` raises unless `final_ev` opens it; refit stages need `holdout_done.json`; old `holdout`/`final` stages raise.
- `src/acc/mlog.py`: MLflow (SQLite at `SENSEI_HOME/mlflow.db`; MLflow 3 retired the plain file store) + trial counter `SENSEI_HOME/results/acc/trials.json`. Wired into `acc_run.py` (`log_exp`, `stage_rank`), `rank_sim.py`, audit scripts. View: `mlflow ui --backend-store-uri sqlite:///E:/sensei/mlflow.db`.
- `audit/seed_trials.py`: registered past trials (swing_rank 21, long_rank 12, touch_h* per horizon).
- `scripts/rank_sim.py` now saves per-rebalance ledgers (`SENSEI_HOME/results/acc/ledgers/*.csv`); rerun reproduced all saved numbers exactly.
- `audit/recompute.py` (independent, NSE bhavcopy), `audit/leak_tests.py`, `audit/calendar_check.py`, `src/acc/dsr.py` + `audit/dsr_report.py`, `audit/build_report.py` -> `reports/AUDIT.md`.
- `scripts/acc_run.py`: `rank_cv()` and `rank_series()` split out of `stage_rank` / `rank_portfolios` (same outputs).
- CI: `.github/workflows/audit.yml` (push: unit tests + DSR from fixtures; Sunday: + bhavcopy recompute). Local weekly: `audit/weekly_audit.cmd`.
- Tests: `tests/test_audit_tools.py` (7).

Open issues:
1. **Calendar defect**: 19 NSE sessions missing from yfinance `^NSEI` drop out of the whole panel; 2.10% of h5 dev rows span h+1 sessions. Fix in Phase 2 (calendar from stock bars/bhavcopy, rebuild frames, re-run CV). Small effect on existing results (`audit/out/calendar.json`).
2. `SENSEI_HOME/data/news.parquet` does not exist: news features are NaN in any frame built now (`news_rss.py` scoring never wrote it). `rank_ext` OOF from 15 Nov may have been built with or without it; unknown.
3. Weekly local task not registered (permission denied to the agent). Owner runs once:
   `schtasks /Create /TN "\Sensei\AuditWeekly" /TR "\"E:\Projects\04-ML-and-XAI\Sensei\audit\weekly_audit.cmd\"" /SC WEEKLY /D SUN /ST 11:00 /F`
4. `scripts/daily_forward.cmd` (owner's existing task) commits and pushes data to `horizon-backtest` itself. Left as is.
5. `earn_in_2` uses stored results dates (a rescheduled meeting could leak); only in EXT features.
6. Cost model: Sensei uses a flat 0.15%/side; the audit's itemised model gives 0.1491%/side. Itemised costs go into Phase 2 code.
7. Frame caches are from 12-27 Nov prices; `acc_run.frame()` keys on the prices file, so the next `acc_run` call rebuilds them (Nov 20 prices). `rank_sim.py`/audit glob the single existing cache.

## Phase 2: forecast engine (done 2026-11-28, waiting for "continue")

- Calendar fix: `clean_prices(extra_sessions=...)` + `src/data/nse_extra_sessions.json` (18 NSE sessions). Used by the new engine only; old pipelines unchanged.
- `src/forecast/` (frame `fc1`, labels: ladder k=1/1.5/2 sigma*sqrt(h), triple barrier with 1.0*ATR14*sqrt(h) stop; in-fold isotonic/Platt; levers sim).
- `scripts/forecast_run.py` (frames / cv / rank / levers / smoke), `scripts/forecast_diag.py`, `scripts/forecast_report.py` -> `reports/FORECAST_ENGINE.md`.
- Pre-registration `brain/PREREG/2026-11-28-forecast-engine.md`: committed 64645ff before any model ran, approved + frozen 6f7e2ce (h=5 chosen for the 1-week horizon).
- Results: 36 of 45 (h, label) models calibrated (ECE <= 0.03, BSS > 0); failures are mostly down-side and h126. No lever trial eligible (best DSR 0.228, L8); holdout not used. swing_rank now 29 trials.
- Finding: the old h5 rank V2 edge (0.187%, t 2.61) drops to 0.068% (t 0.92) after a retrain on the fixed frame; simulators agree, calendar fix alone moves it to 0.177%; old vs new scores daily rank corr 0.83, top-5 overlap 65%.
- Note: at h=1 the calibrated ECE (about 0.015) is worse than the raw score's (about 0.004); the frozen method stays; noted for Phase 3 (label rule uses the calibrated numbers that pass the bar).
- Conformal prediction (optional in the brief) not done.

## Phase 3: signals and product data (done 2026-11-28, waiting for "continue")

- Label rule `src/forecast/signals.py`; pre-registration `brain/PREREG/2026-11-28-label-rule.md` committed 70de6f4 before use, approved + frozen aeac2fc.
- CV test (`forecast_live.py evaluate` -> `results/forecast/labels_cv.json`): PASS. Monotonic mean excess, Strong Bullish minus Strong Bearish spread 0.410% per 5 sessions, CI (0.216%, 0.593%), before costs. Strong Bearish mean 5-day return is still positive: "bearish" = likely to lag, not to fall.
- Production models: 36 calibrated (h, label) models + h5 ranking, dev rows only, `SENSEI_HOME/models/forecast/`, fingerprint 8c8c7a1b9b129f99 (sha256-checked on load).
- Evening calls: `forecast_live.py precompute` -> DuckDB `SENSEI_HOME/data/forecast_calls.duckdb` (calls, scores) + `results/forecast/live/calls_latest.json`. Refuses partial or > 4-day-old bars; refuses a second run per day. Dry run on 2026-11-20 bars: 58 calls OK.
- Auto-scoring `forecast_live.py score`; weekly drift check `forecast_live.py monitor` (ECE > 0.05 or PSI > 0.25).
- Wired into `scripts/daily_forward.cmd` (weekdays 16:30 IST task `\Sensei\ForwardDaily`): score + precompute daily, monitor Fridays. First live calls on the next weekday run after ingest.
- Open: reward:risk of the frozen h5 setup is about 0.5 (1σ target vs. 1×ATR√5 stop); news.parquet still missing although `news_rss.py build` runs daily (not investigated); drift alerts need Telegram (Phase 5).

## Phase 4: learning from other platforms (done 2026-11-28, waiting for "continue")

- Access decisions in `brain/SOURCES.md`, enforced by `config/external_sources.json`.
  Enabled: NSE bulk/block deal CSVs. Skipped: Google News RSS (robots.txt disallows /rss/), Google Trends (terms),
  Reddit (needs a registered API app), NSE website APIs (bot protection). Publisher RSS (ET, Moneycontrol,
  Business Standard, Mint): robots.txt allows the feeds, terms not readable by the agent -> disabled until the owner reviews.
- `src/external/` (store, collect, parse: regex + optional Groq via GROQ_API_KEY into a Pydantic schema, benchmark).
  `scripts/collect_external.py daily|benchmark`, in `scripts/daily_forward.cmd` (daily; benchmark Fridays).
- DuckDB `SENSEI_HOME/data/external.duckdb`; first run 2026-11-28: 126 deal rows (27 Nov), 0 in the 58-stock universe.
- Point in time: collected_at on every row; a headline is a call only if collected within 2 days of publication.
- Existing `scripts/news_rss.py` uses Google News RSS, which robots.txt disallows: owner to decide.
- Not built (by the rules above): corporate announcements, insider trades, Trends, Reddit.

## Next: Phase 5 (daily automation and delivery)
