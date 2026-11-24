"""7대 aitestbed 개발지원도구 비차단(Non-blocking) 어댑터 (요구사항 36.8, tasks 1.1a).

원칙: 외부 도구 호출은 절대 코어 파이프라인을 멈추지 않는다.
- call(): 도구 호출이 실패하면 예외를 올리지 않고 내장 폴백을 실행한다.
- health(): 7개 도구 상태를 한 번에 점검한다. 도구 하나가 죽어도 나머지는 계속 점검한다.

오류 기록에는 예외 유형만 남긴다(메시지에는 URL·토큰이 섞일 수 있다).
"""
from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

log = logging.getLogger(__name__)

# 도구 이름 -> (모듈, 클래스). 루트에 이미 있는 클라이언트를 그대로 쓴다.
TOOLS: dict[str, tuple[str, str]] = {
    "airbyte": ("airbyte_client", "AirbyteClient"),
    "elastic": ("elastic_client", "ElasticClient"),
    "n8n": ("n8n_client", "N8nClient"),
    "sim": ("sim_client", "SimClient"),
    "superset": ("superset_client", "SupersetClient"),
    "appsmith": ("appsmith_client", "AppsmithClient"),
    "grafana": ("grafana_client", "GrafanaClient"),
}


@dataclass(frozen=True)
class ToolResult:
    tool: str
    ok: bool
    value: Any = None
    error: Optional[str] = None
    used_fallback: bool = False


def is_ok(payload: Any) -> bool:
    """클라이언트 반환값이 성공인지 판정한다(클라이언트마다 status / success 표기가 다르다)."""
    if isinstance(payload, Mapping):
        if "success" in payload:
            return payload["success"] is True
        if "status" in payload:
            return payload["status"] in ("ok", "healthy")
    return payload is not None


def call(tool: str, fn: Callable[[], Any], *, fallback: Optional[Callable[[], Any]] = None) -> ToolResult:
    """외부 도구 호출. 실패하면 fallback 을 실행하고, 어떤 경우에도 예외를 올리지 않는다."""
    error: Optional[str]
    try:
        value = fn()
        if is_ok(value):
            return ToolResult(tool, True, value)
        error = "도구가 실패 상태를 반환"
    except Exception as e:  # 외부 도구 장애는 유형과 무관하게 격리한다
        error = type(e).__name__
    log.warning("외부 도구 %s 호출 실패(%s)%s", tool, error, " -> 폴백" if fallback else "")
    if fallback is None:
        return ToolResult(tool, False, error=error)
    try:
        return ToolResult(tool, True, fallback(), error=error, used_fallback=True)
    except Exception as e:
        return ToolResult(tool, False, error=f"{error}; 폴백 실패({type(e).__name__})", used_fallback=True)


def load_client(tool: str) -> Any:
    module, cls = TOOLS[tool]
    return getattr(importlib.import_module(module), cls)()


def health(loader: Callable[[str], Any] = load_client) -> dict[str, dict[str, Any]]:
    """7대 도구 상태 요약. 반환값에는 ok 와 상태 문자열만 담는다(원본 응답은 담지 않는다)."""
    out: dict[str, dict[str, Any]] = {}
    for tool in TOOLS:
        res = call(tool, lambda t=tool: loader(t).check_health())
        raw = res.value if isinstance(res.value, Mapping) else {}
        out[tool] = {"ok": res.ok, "status": str(raw.get("status", "ok" if res.ok else "error")),
                     "error": res.error}
    return out
