"""Precomputed app data: 503 when a file is missing, and the Space data sync
downloads only changed files, checks hashes and writes the manifest last."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from api import appdata as A
from api import data_sync as S
from api.main import app


def test_missing_data_is_503_never_computed(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "DATA", tmp_path)
    A._files.clear()
    r = TestClient(app).get("/api/app/market")
    assert r.status_code == 503 and "not ready" in r.json()["detail"]
    A._files.clear()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_data_sync_only_changed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "DEPLOY", tmp_path)
    a, b = b'{"a":1}', b'{"b":2}'
    (tmp_path / "data" / "v3").mkdir(parents=True)
    (tmp_path / "data" / "v3" / "a.json").write_bytes(a)  # already current
    remote = {"data/v3/a.json": a, "data/v3/b.json": b}
    manifest = json.dumps({"data_date": "2026-11-12", "files": {k: _sha(v) for k, v in remote.items()}}).encode()
    calls = []

    def get(path):
        calls.append(path)
        return manifest if path == S.MANIFEST else remote[path]

    assert S.sync_once(get) == 1 and calls == [S.MANIFEST, "data/v3/b.json"]
    assert (tmp_path / "data/v3/b.json").read_bytes() == b
    calls.clear()
    assert S.sync_once(get) == 0 and calls == [S.MANIFEST]  # unchanged manifest: one request

    bad = json.dumps({"files": {"data/v3/c.json": "0" * 64}}).encode()
    with pytest.raises(ValueError):
        S.sync_once(lambda p: bad if p == S.MANIFEST else b"tampered")
    assert not (tmp_path / "data/v3/c.json").exists()
    evil = json.dumps({"files": {"../outside.json": "0" * 64}}).encode()
    S.sync_once(lambda p: evil if p == S.MANIFEST else b"x")
    assert not (tmp_path.parent / "outside.json").exists()
