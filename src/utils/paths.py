"""Where generated data lives.

SENSEI_HOME (env) holds everything large or regenerable: price parquet and
warehouse, experiment results, experiment model artifacts, temp files and
the Optuna study DB. Default: E:/sensei when that drive exists (this
machine), else <repo>/.sensei (Colab, CI). The repo keeps code and the
small committed deliverables (models/horizon deploy bundle, deploy/demo,
committed result summaries).

    from src.utils import paths
    paths.setup_env()          # TMP/TEMP/JOBLIB_TEMP_FOLDER -> SENSEI_HOME/tmp
    paths.prices_parquet()     # SENSEI_HOME/data/prices.parquet
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def home() -> Path:
    env = os.environ.get("SENSEI_HOME")
    if env:
        return Path(env)
    if os.name == "nt" and Path("E:/").exists():
        return Path("E:/sensei")
    return REPO / ".sensei"


def _d(*parts: str) -> Path:
    p = home().joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    return _d("data")


def prices_parquet() -> Path:
    return data_dir() / "prices.parquet"


def warehouse_db() -> Path:
    return data_dir() / "market.duckdb"


def results_dir(*sub: str) -> Path:
    return _d("results", *sub)


def models_dir(*sub: str) -> Path:
    return _d("models", *sub)


def tmp_dir() -> Path:
    return _d("tmp")


def optuna_url() -> str:
    return "sqlite:///" + (home() / "optuna.db").as_posix()


def setup_env() -> None:
    """Point temp files (Python, joblib, LightGBM's OpenMP scratch) at SENSEI_HOME/tmp."""
    t = str(tmp_dir())
    for k in ("TMP", "TEMP", "TMPDIR", "JOBLIB_TEMP_FOLDER"):
        os.environ[k] = t
    import tempfile
    tempfile.tempdir = t
