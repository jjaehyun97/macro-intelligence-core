"""Observation 저장소: vintage 추가 전용 저장과 as-of 조회 (요구사항 1.2, 1.3, 1.5, tasks 2.1).

- 같은 (indicator, period) 에 다른 값이 들어오면 덮어쓰지 않고 새 vintage 로 추가한다.
- get_as_of(indicator, T) 는 period 별로 vintage <= T 중 최신 값만 돌려준다(미래 정보 누출 방지).
- vintage 와 T 는 YYYY-MM-DD(UTC 기준 날짜)로 고정해 문자열 비교가 곧 시간 비교가 되게 한다.
"""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_COLUMNS = ("indicator", "period", "vintage", "value", "unit", "release_date", "retrieved_at",
            "previous", "consensus", "source", "source_url")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    indicator TEXT NOT NULL, period TEXT NOT NULL, vintage TEXT NOT NULL,
    value REAL NOT NULL, unit TEXT, release_date TEXT, retrieved_at TEXT NOT NULL,
    previous REAL, consensus REAL, source TEXT NOT NULL, source_url TEXT,
    PRIMARY KEY (indicator, period, vintage)
);
CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON observations
BEGIN SELECT RAISE(ABORT, 'observations is append-only'); END;
CREATE TRIGGER IF NOT EXISTS observations_no_delete BEFORE DELETE ON observations
BEGIN SELECT RAISE(ABORT, 'observations is append-only'); END;
"""


class ClosingConnection(sqlite3.Connection):
    """`with` 블록을 나갈 때 커밋(예외면 롤백)한 뒤 연결도 닫는다.

    sqlite3.Connection 의 `with` 는 트랜잭션만 끝내고 연결은 열어 둔다. 운영 서버의 파이썬 3.11 에서는 그 연결이
    함수가 끝나도 바로 닫히지 않고 순환 GC 가 돌 때까지 파일(DB·WAL·SHM)을 쥐고 있다. 이 저장소들은 호출마다 새 연결을
    열기 때문에 그 사이 열린 파일이 쌓여 프로세스 한도(운영 서버 1,024)에 닿을 수 있다(전체 테스트 실행에서 실제로 닿았다).
    블록을 나간 뒤에는 이 연결을 다시 쓸 수 없다. 블록 안에서 결과를 다 읽어 둔다(fetchone·list)."""

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


def _check_date(name: str, value: Any) -> str:
    if not isinstance(value, str) or not _DATE.match(value):
        raise ValueError(f"{name} 는 YYYY-MM-DD 형식이어야 한다: {value!r}")
    return value


class ObservationStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def add(self, obs: Mapping[str, Any]) -> bool:
        """관측값 추가. 새 vintage 가 저장되면 True, 직전 vintage 와 값이 같아 건너뛰면 False."""
        for key in ("indicator", "period", "source", "retrieved_at"):
            if not obs.get(key):
                raise ValueError(f"필수 필드 누락: {key}")
        vintage = _check_date("vintage", obs.get("vintage"))
        value = obs.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"value 가 유한한 숫자가 아니다: {value!r}")
        with self._connect() as conn:
            last = conn.execute(
                "SELECT vintage, value FROM observations WHERE indicator = ? AND period = ? "
                "ORDER BY vintage DESC LIMIT 1", (obs["indicator"], obs["period"])).fetchone()
            if last is not None:
                if last["value"] == float(value):
                    return False
                if vintage <= last["vintage"]:
                    raise ValueError(
                        f"기존 vintage({last['vintage']}) 이전·동일 시점에 다른 값을 넣을 수 없다: "
                        f"{obs['indicator']} {obs['period']} {vintage}")
            conn.execute(f"INSERT INTO observations ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
                         tuple(obs.get(c) for c in _COLUMNS))
        return True

    def get_as_of(self, indicator: str, as_of: str, period: Optional[str] = None) -> list[dict[str, Any]]:
        """시점 as_of 에 공개돼 있던 값(period 별 최신 vintage)을 period 오름차순으로 반환한다."""
        _check_date("as_of", as_of)
        sql = ("SELECT o.* FROM observations o JOIN ("
               " SELECT period, MAX(vintage) AS v FROM observations"
               " WHERE indicator = ? AND vintage <= ? GROUP BY period) m"
               " ON o.period = m.period AND o.vintage = m.v WHERE o.indicator = ?")
        params: list[Any] = [indicator, as_of, indicator]
        if period is not None:
            sql += " AND o.period = ?"
            params.append(period)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY o.period", params)]

    def vintages(self, indicator: str, period: str) -> list[dict[str, Any]]:
        """한 period 의 수정 이력(vintage 오름차순)."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM observations WHERE indicator = ? AND period = ? ORDER BY vintage",
                (indicator, period))]
