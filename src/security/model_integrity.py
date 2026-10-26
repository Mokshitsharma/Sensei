"""SHA-256 verification of model artefacts before deserialisation.

joblib / torch.load / PPO.load can execute code embedded in a tampered file,
so every loader calls verify_model_file() first. Expected hashes live in
models/SHA256SUMS.json (regenerate with `python scripts/hash_models.py` after
retraining and review the diff). Set SENSEI_SKIP_MODEL_HASH=1 only for local
experiments with freshly trained, not-yet-registered models.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "models" / "SHA256SUMS.json"


class ModelIntegrityError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _manifest() -> dict:
    if not MANIFEST.exists():
        return {}
    return json.loads(MANIFEST.read_text())


def verify_model_file(path: str | Path) -> None:
    if os.environ.get("SENSEI_SKIP_MODEL_HASH") == "1":
        return
    p = Path(path)
    if not p.exists() and Path(str(p) + ".zip").exists():
        p = Path(str(p) + ".zip")  # SB3 appends .zip
    p = p.resolve()
    try:
        key = p.relative_to(ROOT).as_posix()
    except ValueError:
        key = p.name
    expected = _manifest().get(key)
    if expected is None:
        raise ModelIntegrityError(f"{key} is not listed in models/SHA256SUMS.json")
    if sha256_file(p) != expected:
        raise ModelIntegrityError(f"SHA-256 mismatch for {key}; refusing to load")
