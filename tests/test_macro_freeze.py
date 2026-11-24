import sqlite3

import pytest

from macro.freeze import SnapshotStore, canonical_json, seal, sha256_of, verify, write_once

RECORD = {"forecast_id": "fc_test", "created_at": "2026-11-25T00:00:00Z", "inputs_hash": "sha256:x",
          "probs": {"cut": 0.1, "hold": 0.8, "hike": 0.1}}


def test_hash_ignores_key_order():
    assert sha256_of({"a": 1, "b": 2}) == sha256_of({"b": 2, "a": 1})
    assert sha256_of({"a": 1}) != sha256_of({"a": 2})


def test_canonical_json_rejects_nan():
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})


def test_seal_and_verify_detects_tampering():
    sealed = seal(RECORD)
    assert verify(sealed)
    tampered = {**sealed, "probs": {"cut": 0.9, "hold": 0.05, "hike": 0.05}}
    assert not verify(tampered)


def test_store_appends_and_reads(tmp_path):
    store = SnapshotStore(tmp_path / "m.sqlite3")
    sealed = seal(RECORD)
    store.append(sealed)
    assert store.get("fc_test") == sealed
    assert store.get("missing") is None


def test_store_rejects_duplicate_and_unsealed(tmp_path):
    store = SnapshotStore(tmp_path / "m.sqlite3")
    store.append(seal(RECORD))
    with pytest.raises(sqlite3.IntegrityError):
        store.append(seal(RECORD))
    with pytest.raises(ValueError):
        store.append({**RECORD, "forecast_id": "fc_other", "payload_hash": "sha256:bad"})


@pytest.mark.parametrize("sql", ["UPDATE forecast_snapshots SET payload = '{}'", "DELETE FROM forecast_snapshots"])
def test_store_blocks_update_and_delete(tmp_path, sql):
    db = tmp_path / "m.sqlite3"
    SnapshotStore(db).append(seal(RECORD))
    conn = sqlite3.connect(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(sql)
    conn.close()


def test_write_once_refuses_overwrite(tmp_path):
    path = tmp_path / "sub" / "snap.json"
    write_once(path, seal(RECORD))
    with pytest.raises(FileExistsError):
        write_once(path, seal(RECORD))
