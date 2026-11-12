# Technical requirements

Author: Mokshit Sharma

## Stack

Python API with DuckDB, scikit-learn, PyTorch, Stable-Baselines3, hmmlearn and FinBERT. Next.js 16.4.5 frontend. Streamlit (`app.py`).

## Modules

| Path | Responsibility |
|---|---|
| `api/` | HTTP API |
| `src/data`, `src/etl`, `src/pipeline` | Data and pipelines |
| `src/ml`, `src/dl`, `src/rl`, `src/regimes`, `src/training` | Models and training |
| `src/backtest`, `src/explainability`, `src/charts` | Backtests, SHAP, charts |
| `src/security` | Model integrity checks |
| `frontend/` | Web UI |

## Environment variables (names only)

`SENSEI_ROLE`, `ALLOWED_ORIGINS`, `CLERK_PUBLISHABLE_KEY`, `CLERK_JWKS_URL`, `SENSEI_ENABLE_PREWARM`, `SENSEI_SIGNAL_LOG`, `SENSEI_MAX_QUEUED_JOBS`, `SENSEI_DB_PATH`, `SENSEI_SKIP_MODEL_HASH`, `SENSEI_SCHEDULER_TOKEN`, `SENSEI_RATE_LIMIT_MULTIPLIER`, `SENSEI_HF_DATASET`, `HF_TOKEN`, `SENSEI_HF_BACKUP_MINUTES`.

## Performance notes

Measured here: 104 tests in 32 s. README figures were not reproduced.
