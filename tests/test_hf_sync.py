import os

import huggingface_hub
import pytest

from api import db, hf_sync


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SENSEI_HF_DATASET", "user/sensei-data")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(hf_sync, "MARKET_DB", str(tmp_path / "market.duckdb"))
    monkeypatch.setattr(hf_sync, "_last_backup_hash", None)
    db.reset_for_tests(str(tmp_path / "sensei.db"))
    return tmp_path


def test_disabled_without_token(env, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: pytest.fail("network"))
    hf_sync.restore()
    hf_sync.backup()


def test_restore_pulls_only_missing_files(env, monkeypatch):
    remote = env / "remote.bin"
    remote.write_bytes(b"remote")
    (env / "sensei.db").write_bytes(b"local")
    calls = []

    def fake_download(repo, filename, **kw):
        calls.append(filename)
        return str(remote)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    hf_sync.restore()
    assert calls == ["market.duckdb"]
    assert (env / "market.duckdb").read_bytes() == b"remote"
    assert (env / "sensei.db").read_bytes() == b"local"


def test_backup_uploads_snapshot_and_skips_when_unchanged(env, monkeypatch):
    uploads = []

    class FakeApi:
        def __init__(self, token):
            pass

        def upload_file(self, path_or_fileobj, **kw):
            assert os.path.getsize(path_or_fileobj) > 0
            uploads.append(kw["path_in_repo"])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    db.init_db()
    hf_sync.backup()
    hf_sync.backup()
    assert uploads == ["sensei.db"]
    with db.cursor() as cur:
        cur.execute("INSERT INTO paper_accounts VALUES ('u1', 100000, '2026-10-30')")
    hf_sync.backup()
    assert uploads == ["sensei.db", "sensei.db"]
