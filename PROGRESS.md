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

## Next: Phase 2 (forecast engine)
Start with the calendar fix, then target ladder / triple-barrier / calibration; pre-register every lever in `brain/PREREG/` first.
