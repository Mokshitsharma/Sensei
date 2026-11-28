"""Persistence for the free Hugging Face Space, whose disk is wiped on every
restart. A private HF Dataset repo (SENSEI_HF_DATASET, e.g. "user/sensei-data")
holds the files:

- market.duckdb: published daily by .github/workflows/ingest.yml; pulled at boot
  so the warehouse fallback works when Yahoo blocks the Space's IP.
- sensei.db: prediction log + paper trading; restored at boot and backed up
  every SENSEI_HF_BACKUP_MINUTES (default 30).

Disabled unless both SENSEI_HF_DATASET and HF_TOKEN are set (local dev, tests)."""

import hashlib
import logging
import os
import shutil
import sqlite3
import tempfile
import threading

from api import db

log = logging.getLogger("sensei.hf_sync")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKET_DB = os.path.join(ROOT, "data", "market.duckdb")
_last_backup_hash: str | None = None


def _repo() -> str | None:
    repo = os.environ.get("SENSEI_HF_DATASET")
    return repo if repo and os.environ.get("HF_TOKEN") else None


def _download(repo: str, filename: str, dest: str) -> bool:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(repo, filename, repo_type="dataset", token=os.environ["HF_TOKEN"])  # nosec B615
    except EntryNotFoundError:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(path, dest)
    return True


def restore() -> None:
    """Pull files missing locally. Runs before db.init_db(); never raises."""
    repo = _repo()
    if not repo:
        return
    for filename, dest in (("market.duckdb", MARKET_DB), ("sensei.db", db._DB_PATH)):
        if os.path.exists(dest):
            continue
        try:
            found = _download(repo, filename, dest)
            log.info("hf_sync: %s %s", "restored" if found else "no remote copy of", filename)
        except Exception as e:
            log.warning("hf_sync: restore of %s failed: %s", filename, e)


def backup() -> None:
    """Upload a consistent snapshot of sensei.db (SQLite online backup, safe under WAL).
    Skipped when nothing changed since the last upload."""
    global _last_backup_hash
    repo = _repo()
    if not repo:
        return
    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory() as tmp:
        snap = os.path.join(tmp, "sensei.db")
        with db._LOCK:
            dst = sqlite3.connect(snap)
            try:
                db._get_connection().backup(dst)
            finally:
                dst.close()
        with open(snap, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest == _last_backup_hash:
            return
        HfApi(token=os.environ["HF_TOKEN"]).upload_file(
            path_or_fileobj=snap, path_in_repo="sensei.db", repo_id=repo,
            repo_type="dataset", commit_message="backup sensei.db",
        )
        _last_backup_hash = digest


def backup_loop(stop: threading.Event) -> None:
    if not _repo():
        return
    interval = 60 * float(os.environ.get("SENSEI_HF_BACKUP_MINUTES", "30"))
    while not stop.wait(interval):
        try:
            backup()
        except Exception as e:
            log.warning("hf_sync: backup failed: %s", e)
