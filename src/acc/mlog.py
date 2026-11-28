"""Experiment logging: MLflow (local file store) + a trial counter per research question.

Every experiment run calls `log_run(question, trial, params, metrics, data=...)`.
- The trial counter lives in SENSEI_HOME/results/acc/trials.json. A trial is a
  distinct configuration (its name); re-running the same trial does not add one.
  The count per question feeds the Deflated Sharpe Ratio (src/acc/dsr.py).
- MLflow runs go to SENSEI_HOME/mlflow.db (local SQLite file; MLflow 3 retired the
  plain file store). View: mlflow ui --backend-store-uri sqlite:///E:/sensei/mlflow.db
  If mlflow is not installed
  (e.g. a slim CI job), only the trial counter is written.

Research questions in use:
    swing_rank   cross-sectional ranking, h <= 21 trading days
    long_rank    cross-sectional ranking, h >= 63 trading days
    touch_<h>    touch-probability / EV publish rules at horizon h
    audit        audit checks (not trials of a strategy)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from src.utils import paths

ROOT = Path(__file__).resolve().parents[2]


def trials_file() -> Path:
    return paths.results_dir("acc") / "trials.json"


def _load() -> dict:
    f = trials_file()
    return json.loads(f.read_text()) if f.exists() else {}


def register_trial(question: str, trial: str, source: str = "", at: str | None = None) -> int:
    """Add `trial` to `question` (idempotent). Returns the number of trials for the question."""
    reg = _load()
    q = reg.setdefault(question, {})
    if trial not in q:
        q[trial] = {"first_run": at or time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source}
        f = trials_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(reg, indent=1, sort_keys=True))
        os.replace(tmp, f)
    return len(q)


def n_trials(question: str) -> int:
    return len(_load().get(question, {}))


def trials(question: str) -> list[str]:
    return sorted(_load().get(question, {}))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def data_hash(*files: Path) -> str:
    """Cheap fingerprint of input files: name, size, mtime (not the full bytes; files are ~150 MB)."""
    h = hashlib.sha256()
    for f in files:
        f = Path(f)
        if f.exists():
            st = f.stat()
            h.update(f"{f.name}-{st.st_size}-{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def _key(k: str) -> str:
    """MLflow keys allow letters, digits, _ - . / and space."""
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in str(k))


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{_key(k)}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def log_run(question: str, trial: str, params: dict | None = None, metrics: dict | None = None,
            data: list[Path] | None = None, source: str = "", is_trial: bool = True) -> int:
    """Register the trial and log one MLflow run. Returns the question's trial count."""
    n = register_trial(question, trial, source) if is_trial else n_trials(question)
    try:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow
    except ImportError:
        return n
    try:
        mlflow.set_tracking_uri("sqlite:///" + (paths.home() / "mlflow.db").as_posix())
        mlflow.set_experiment(f"sensei-{question}")
        with mlflow.start_run(run_name=trial):
            mlflow.set_tags({"question": question, "trial": trial, "source": source, "git_commit": git_commit(),
                             "data_hash": data_hash(*(data or [])), "trial_count": n, "is_trial": is_trial})
            p = {k: (json.dumps(v, default=str) if isinstance(v, (list, tuple)) else v) for k, v in _flat(params).items()}
            mlflow.log_params({k: str(v)[:500] for k, v in p.items()})
            m = {k: float(v) for k, v in _flat(metrics).items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
            if m:
                mlflow.log_metrics(m)
    except Exception as e:  # noqa: BLE001  logging must never break an experiment
        print(f"[mlog] mlflow logging failed: {e}", flush=True)
    return n
