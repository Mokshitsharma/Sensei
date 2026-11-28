"""Keep the Space's data current without a rebuild.

The daily job pushes a "data: <date>" commit (deploy/data, deploy/prices) to
GitHub. This loop, inside the API, reads deploy/data/v3/manifest.json from
that branch every SENSEI_DATA_SYNC_MINUTES (default 30) and on startup. Only
files whose sha256 differs from the local copy are downloaded; each is
written to a temp file and renamed into place, and the manifest is written
last, so a request never sees a half-written file. No restart, no rebuild.

Why pull instead of restarting the Space after each push: a restart rebuilds
the image (pip install, model download), takes minutes, drops requests while
it runs and can fail on an unrelated build problem. A pull is one small API
call when nothing changed, needs only a read-only token, and never takes the
API down.

Environment (all optional; without SENSEI_DATA_REPO the loop does not run):
  SENSEI_DATA_REPO          owner/repo, e.g. Mokshitsharma/sensei-private
  SENSEI_DATA_BRANCH        default horizon-backtest
  GITHUB_TOKEN              fine-grained token, read-only "Contents" on that repo
  SENSEI_DATA_SYNC_MINUTES  default 30
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
MANIFEST = "data/v3/manifest.json"
log = logging.getLogger("sensei.data_sync")


def _get(path: str) -> bytes:
    repo = os.environ["SENSEI_DATA_REPO"]
    ref = os.environ.get("SENSEI_DATA_BRANCH", "horizon-backtest")
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/contents/deploy/{path}?ref={ref}",
                                 headers={"Accept": "application/vnd.github.raw", "User-Agent": "sensei-data-sync"})
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:  # nosec B310
        return r.read()


def _sha(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _put(rel: str, body: bytes) -> None:
    dst = DEPLOY / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(dst)


def sync_once(get=_get) -> int:
    """Download changed files; returns how many were updated."""
    raw = get(MANIFEST)
    remote = json.loads(raw)
    local = DEPLOY / MANIFEST
    if local.is_file() and local.read_bytes() == raw:
        return 0
    n = 0
    for rel, sha in (remote.get("files") or {}).items():
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            continue
        if _sha(DEPLOY / rel) == sha:
            continue
        body = get(rel)
        if hashlib.sha256(body).hexdigest() != sha:
            raise ValueError(f"checksum mismatch for {rel}")
        _put(rel, body)
        n += 1
    _put(MANIFEST, raw)
    from api.http_cache import CACHE

    CACHE.clear()
    log.info("data_sync: %d files updated to %s", n, remote.get("data_date"))
    return n


def loop(stop: threading.Event) -> None:
    every = 60 * float(os.environ.get("SENSEI_DATA_SYNC_MINUTES", "30"))
    while not stop.is_set():
        try:
            sync_once()
        except Exception as e:  # keep serving the files we have
            log.warning("data_sync failed: %s", type(e).__name__)
        stop.wait(every)


def start(stop: threading.Event) -> bool:
    if not os.environ.get("SENSEI_DATA_REPO"):
        return False
    threading.Thread(target=loop, args=(stop,), daemon=True, name="data-sync").start()
    return True
