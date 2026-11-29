"""예측 스냅샷 동결 저장 (append-only).

- 정규화 JSON + SHA-256 해시
- SQLite 테이블에 UPDATE/DELETE 금지 트리거
- 파일은 한 번만 쓸 수 있다(이미 있으면 실패)

트리거는 파일 접근 권한이 있는 사람이 지울 수 있으므로, 사후 수정 불가의 증빙은
해시를 외부(원격 Git 등)에 남기는 것으로 보완한다.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

from .store import ClosingConnection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS forecast_snapshots (
    forecast_id  TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    inputs_hash  TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    payload      TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS forecast_snapshots_no_update
BEFORE UPDATE ON forecast_snapshots
BEGIN SELECT RAISE(ABORT, 'forecast_snapshots is append-only'); END;
CREATE TRIGGER IF NOT EXISTS forecast_snapshots_no_delete
BEFORE DELETE ON forecast_snapshots
BEGIN SELECT RAISE(ABORT, 'forecast_snapshots is append-only'); END;
"""


def canonical_json(obj: Any) -> str:
    """키 정렬·공백 제거한 정규화 JSON. NaN/Infinity 는 허용하지 않는다."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_of(obj: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def seal(record: Mapping[str, Any]) -> dict[str, Any]:
    """payload_hash 를 붙인 복사본을 반환한다(해시는 payload_hash 를 뺀 내용 기준)."""
    body = {k: v for k, v in record.items() if k != "payload_hash"}
    return {**body, "payload_hash": sha256_of(body)}


def verify(record: Mapping[str, Any]) -> bool:
    body = {k: v for k, v in record.items() if k != "payload_hash"}
    return record.get("payload_hash") == sha256_of(body)


class SnapshotStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def append(self, sealed: Mapping[str, Any]) -> None:
        if not verify(sealed):
            raise ValueError("payload_hash 가 내용과 맞지 않는다")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?)",
                (
                    sealed["forecast_id"],
                    sealed["created_at"],
                    sealed["inputs_hash"],
                    sealed["payload_hash"],
                    canonical_json(sealed),
                ),
            )

    def get(self, forecast_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload FROM forecast_snapshots WHERE forecast_id = ?", (forecast_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None


def write_once(path: str | Path, sealed: Mapping[str, Any]) -> Path:
    """사람이 읽을 수 있는 JSON 파일로 한 번만 쓴다. 이미 있으면 FileExistsError."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(sealed, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    return path
