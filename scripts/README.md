# Script map

**Live** scripts run on a schedule. **On demand** scripts maintain the live system by hand. **Research** scripts are one-off
experiments kept so their results can be reproduced: do not schedule them, and do not re-run one to look for a better number.

## Live: forecast engine (GitHub Actions, `.github/workflows/sensei.yml`)

| script | job |
|---|---|
| `evening.py` | the evening run: prices, score, today's calls, paper portfolio, site JSON |
| `ingest.py` | prices into DuckDB and parquet (also `ingest.yml`, `audit.yml` and the PC task) |
| `forecast_live.py` | `score`, `precompute`, `monitor` every run; `train`, `bundle`, `evaluate` by hand |
| `publication.py` | when each day's calls became public (late calls are void) |
| `collect_external.py` | NSE deals; Sensei vs analysts on Fridays |
| `bot.py` | Sunday report; Telegram commands are off |

Two research files are also imported by live code, so keep them working: `forecast_run.py` (by `forecast_live.py`) and
`acc_run.py` (by `audit/`, which `audit.yml` runs every Sunday).

## Live: older app data (PC task `\Sensei\ForwardDaily`, `daily_forward.cmd`)

`ingest.py`, `targets_forward.py`, `nse_fetch.py`, `acc_forward.py`, `rank_forward.py`, `precompute_signals.py`, `export_web.py`
(which calls `precompute_app.py`); Fridays `earnings_fetch.py` and `targets_weekly.py`.
`news_rss.py` is switched off (robots.txt).

## On demand

| script | use |
|---|---|
| `train_live.py`, `hash_models.py` | rebuild and hash the older production models |
| `build_demo_bundle.py` | files for the Render demo |
| `forecast_report.py`, `acc_report.py`, `targets_summary.py` | rebuild reports from saved results |
| `scheduler.py`, `worker.py` | roles for the Docker/AWS setup in `infra/` (not deployed) |
| `loadtest.py`, `benchmark_serving.py` | load and latency checks |

## Research (one-off)

- Forecast engine: `forecast_run.py`, `forecast_diag.py`
- Accuracy v2 and ranking: `acc_run.py`, `rank_sim.py`
- Price targets: `targets_run.py`, `targets_pipeline.py`, `targets_validate.py`
- Older backtests: `backtest_walkforward.py`, `backtest_stats.py`, `backtest_horizons.py`, `backtest_tradeplan.py`
- Ablations and checks: `ablation_deep.py`, `ablation_levels.py`, `sanity_auc.py`
- Benchmarks and data trials: `benchmark_lgbm_onnx.py`, `benchmark_pipeline.py`, `news_fetch.py`
