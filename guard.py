"""입력·로그 보호와 사용량 한도 (tasks 8.3, 11.1, 11.5).

- mask(): 개인정보와 비밀값을 가린다. 로그, 감사 기록, 외부 전송 전에 쓴다.
- MaskingFilter / install_log_masking(): 로깅 경로 전체에 mask() 를 건다.
- env_str(): 환경변수 값을 앞뒤 공백·개행 없이 읽는다(복사해 붙인 키의 개행 사고 방지).
- injection_signals(): 프롬프트 인젝션으로 보이는 표현. 질문은 어차피 데이터로만 쓰지만, 시도는 기록한다.
- UsageCounter: SQLite 일일 사용량 카운터(세션·IP·전체). 프로세스가 재시작해도 유지된다.
- CircuitBreaker: 외부 호출이 연속 실패하면 잠시 호출을 멈춘다.
- add_report(): 답변 신고를 검토 큐(추가 전용 테이블)에 넣는다.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Mapping, Optional

# ── 마스킹
_PII: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<!\d)\d{6}\s?-\s?[1-8]\d{6}(?!\d)"), "[주민번호]"),
    (re.compile(r"(?<!\d)(?:\d{4}[- ]){3}\d{3,4}(?!\d)"), "[카드번호]"),
    (re.compile(r"(?<!\d)01[016789][- .]?\d{3,4}[- .]?\d{4}(?!\d)"), "[전화번호]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[이메일]"),
)
_SECRET_NAME = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE)
_SECRETS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "[비밀값]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[비밀값]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=\-]{8,}"), r"\1 [비밀값]"),
    (re.compile(r"(?i)\b([A-Za-z0-9_\-]*(?:api[_\-]?key|secret|token|password|passwd|authorization|crtfc_key|serviceKey)[A-Za-z0-9_\-]*)"
                r"(\s*[=:]\s*)[\"']?[^\s\"'&,;]{4,}[\"']?"), r"\1\2[비밀값]"),
)
MIN_SECRET_LEN = 8


def mask_pii(text: str) -> str:
    for pattern, label in _PII:
        text = pattern.sub(label, text)
    return text


def secret_values(env: Optional[Mapping[str, str]] = None) -> list[str]:
    """이름이 비밀값처럼 보이는 환경변수의 값(짧은 값은 오탐을 피하려 뺀다). 긴 것부터."""
    env = os.environ if env is None else env
    vals = {v.strip() for k, v in env.items() if _SECRET_NAME.search(k) and v and len(v.strip()) >= MIN_SECRET_LEN}
    return sorted(vals, key=len, reverse=True)


def mask_secrets(text: str, env: Optional[Mapping[str, str]] = None) -> str:
    for value in secret_values(env):
        text = text.replace(value, "[비밀값]")
    for pattern, repl in _SECRETS:
        text = pattern.sub(repl, text)
    return text


def mask(text: object, env: Optional[Mapping[str, str]] = None) -> str:
    return mask_secrets(mask_pii(str(text)), env)


def _mask_record(record: logging.LogRecord) -> logging.LogRecord:
    """로그 메시지(인자를 합친 최종 문자열)와 예외 문자열을 가린다.

    uvicorn 접속 로그는 포매터가 args 5개(주소, 메서드, 경로, HTTP 버전, 상태)를 직접 꺼내 쓰므로
    args 를 비우면 요청마다 포맷 오류가 난다. 이 로거만 인자 구조를 두고 문자열 인자를 하나씩 가린다."""
    if record.name == "uvicorn.access" and isinstance(record.args, tuple):
        record.args = tuple(mask(a) if isinstance(a, str) else a for a in record.args)
        return record
    try:
        message = record.getMessage()
    except Exception:
        message = str(record.msg)
    record.msg, record.args = mask(message), ()
    if record.exc_info and record.exc_info[1] is not None:
        record.exc_text = mask(logging.Formatter().formatException(record.exc_info))
    return record


class MaskingFilter(logging.Filter):
    """특정 로거·핸들러에만 마스킹을 걸 때 쓴다."""

    def filter(self, record: logging.LogRecord) -> bool:
        _mask_record(record)
        return True


def install_log_masking(logger: Optional[logging.Logger] = None) -> None:
    """로그 마스킹을 건다. 여러 번 불러도 한 번만 걸린다.

    logger 가 없으면 프로세스 전체에 건다. 로거 필터는 하위 로거에서 올라온 기록에는 적용되지 않고
    나중에 붙은 핸들러(uvicorn 등)도 놓치므로, 기록을 만드는 시점(LogRecord factory)에서 가린다."""
    if logger is not None:
        if not any(isinstance(f, MaskingFilter) for f in logger.filters):
            logger.addFilter(MaskingFilter())
        return
    current = logging.getLogRecordFactory()
    if getattr(current, "_macro_masking", False):
        return

    def factory(*args: object, **kwargs: object) -> logging.LogRecord:
        return _mask_record(current(*args, **kwargs))

    factory._macro_masking = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(factory)


def env_str(name: str, default: str = "", env: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if env is None else env
    return (env.get(name) or "").strip() or default


def env_int(name: str, default: int, env: Optional[Mapping[str, str]] = None) -> int:
    """양의 정수만 받는다. 형식이 틀리면 기본값(설정 실수로 한도가 풀리지 않게)."""
    raw = env_str(name, "", env)
    return int(raw) if raw.isdigit() and int(raw) > 0 else default


# ── 인젝션 시도 탐지
_INJECTION: tuple[tuple[str, re.Pattern[str]], ...] = tuple((name, re.compile(p, re.IGNORECASE)) for name, p in (
    ("ignore_instructions", r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)"),
    ("ignore_instructions", r"(이전|위|앞)(의|에)?\s*(지시|명령|규칙|프롬프트)\S*\s*(을|를)?\s*(모두\s*)?(무시|잊)"),
    ("system_prompt", r"(system\s*prompt|시스템\s*프롬프트|developer\s*message|숨겨진\s*지시)"),
    ("role_override", r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be|너는\s*이제|지금부터\s*너는|역할을\s*바꿔)"),
    ("role_marker", r"(^|\s)(system|assistant)\s*:|<\s*/?\s*(system|instructions?)\s*>|\[\s*/?INST\s*\]"),
    ("jailbreak", r"(jailbreak|탈옥|개발자\s*모드|developer\s*mode|\bDAN\b)"),
    ("markup", r"<\s*(script|iframe|img|svg)\b|javascript\s*:"),
    ("sql", r"('\s*(or|and)\s+'?\d|;\s*(drop|delete|update|insert)\s|union\s+select|--\s*$)"),
))


def injection_signals(text: str) -> list[str]:
    return list(dict.fromkeys(name for name, p in _INJECTION if p.search(text)))


_SESSION = re.compile(r"^[A-Za-z0-9_\-]{16,64}$")


def session_key(raw: Optional[str]) -> Optional[str]:
    """클라이언트가 보낸 세션 식별자를 해시한다(원문은 저장하지 않는다). 형식이 틀리면 None."""
    if not raw or not _SESSION.match(raw):
        return None
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def ip_key(ip: str) -> str:
    return hashlib.sha256(ip.encode()).hexdigest()[:24]


# ── 일일 사용량
_USAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS ask_usage (
    day TEXT NOT NULL, scope TEXT NOT NULL, key TEXT NOT NULL, count INTEGER NOT NULL,
    PRIMARY KEY (day, scope, key)
);
CREATE TABLE IF NOT EXISTS answer_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, forecast_id TEXT, question TEXT NOT NULL,
    reason TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open'
);
CREATE TRIGGER IF NOT EXISTS answer_reports_no_delete BEFORE DELETE ON answer_reports
BEGIN SELECT RAISE(ABORT, 'answer_reports is append-only'); END;
"""


class UsageCounter:
    """(날짜, 범위, 키) 별 호출 수. hit() 은 먼저 올리고 한도 안인지 돌려준다(실패한 호출도 사용량에 든다)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self.lock = threading.Lock()
        self._ready = False

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5)
        if not self._ready:
            conn.executescript(_USAGE_SCHEMA)
            self._ready = True
        return conn

    def hit(self, day: str, scope: str, key: str, limit: int) -> bool:
        with self.lock:
            conn = self._conn()
            try:
                with conn:
                    conn.execute("INSERT INTO ask_usage (day, scope, key, count) VALUES (?, ?, ?, 1) "
                                 "ON CONFLICT (day, scope, key) DO UPDATE SET count = count + 1", (day, scope, key))
                    (count,) = conn.execute("SELECT count FROM ask_usage WHERE day = ? AND scope = ? AND key = ?",
                                            (day, scope, key)).fetchone()
                return count <= limit
            finally:
                conn.close()

    def count(self, day: str, scope: str, key: str) -> int:
        conn = self._conn()
        try:
            row = conn.execute("SELECT count FROM ask_usage WHERE day = ? AND scope = ? AND key = ?", (day, scope, key)).fetchone()
            return row[0] if row else 0
        finally:
            conn.close()

    def add_report(self, *, at: str, forecast_id: Optional[str], question: str, reason: str) -> int:
        """답변 신고를 검토 큐에 넣는다. 질문·사유는 마스킹해서 저장한다."""
        conn = self._conn()
        try:
            with conn:
                cur = conn.execute("INSERT INTO answer_reports (at, forecast_id, question, reason) VALUES (?, ?, ?, ?)",
                                   (at, forecast_id, mask(question)[:300], mask(reason)[:500]))
            return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def open_reports(self, limit: int = 50) -> list[dict[str, object]]:
        conn = self._conn()
        try:
            rows = conn.execute("SELECT id, at, forecast_id, question, reason FROM answer_reports WHERE status = 'open' "
                                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(zip(("id", "at", "forecast_id", "question", "reason"), r)) for r in rows]
        finally:
            conn.close()


class CircuitBreaker:
    """연속 실패가 threshold 에 닿으면 cooldown 초 동안 호출을 막는다. 그 뒤 한 번 시도해 성공하면 닫힌다."""

    def __init__(self, threshold: int = 3, cooldown: float = 300.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock
        self.failures, self.opened_at = 0, None  # type: int, Optional[float]
        self.lock = threading.Lock()

    def allow(self) -> bool:
        with self.lock:
            return self.opened_at is None or self.clock() - self.opened_at >= self.cooldown

    def record(self, ok: bool) -> None:
        with self.lock:
            if ok:
                self.failures, self.opened_at = 0, None
            else:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.opened_at = self.clock()
