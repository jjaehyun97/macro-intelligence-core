"""공식 통계 원자료 수집 (ECOS, FRED). 수치 계산은 하지 않는다.

- ECOS: ECOS_API_KEY 가 없으면 공개 샘플 키("sample", 요청당 10행)를 쓴다.
- FRED: 키가 필요 없는 공개 CSV 를 쓴다.
- 기록에 남기는 URL 에는 키 대신 {KEY} 를 넣는다.
- 기본 조회 함수(session_get)는 연결을 재사용한다. 샘플 키 백필은 지표 하나에 수백 번 요청하는데,
  requests.get 은 부를 때마다 TLS 연결을 새로 맺어 그만큼 느리다.
"""
from __future__ import annotations

import csv
import io
import os
import time
from typing import Any, Callable, Optional

import requests

ECOS_BASE = "https://ecos.bok.or.kr/api/StatisticSearch"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SAMPLE_KEY = "sample"
SAMPLE_MAX_ROWS = 10
_session: Optional[requests.Session] = None


class IngestError(RuntimeError):
    pass


def session_get(url: str, **kw: Any) -> Any:
    """requests.get 과 같은 모양의 GET. 프로세스 안에서 연결 하나를 계속 쓴다(끊긴 연결은 _get 의 재시도가 받아 준다)."""
    global _session
    if _session is None:
        _session = requests.Session()
    return _session.get(url, **kw)


def ecos_key() -> str:
    return (os.getenv("ECOS_API_KEY") or "").strip() or SAMPLE_KEY


def _get(url: str, *, http: Callable[..., Any], retries: int, sleep: Callable[[float], None]) -> Any:
    last = "unknown"
    for attempt in range(retries):
        try:
            resp = http(url, timeout=20)
            if resp.status_code == 200:
                return resp
            last = f"HTTP {resp.status_code}"
        except requests.RequestException as e:
            last = type(e).__name__  # 예외 메시지에는 키가 든 URL 이 섞일 수 있어 유형만 남긴다
        if attempt < retries - 1:
            sleep(2**attempt)
    raise IngestError(f"요청 실패({last}), {retries}회 시도")


def ecos_url(stat: str, cycle: str, start: str, end: str, item_path: str, key: str = "{KEY}") -> str:
    rows = SAMPLE_MAX_ROWS if key in (SAMPLE_KEY, "{KEY}") else 1000
    return f"{ECOS_BASE}/{key}/json/kr/1/{rows}/{stat}/{cycle}/{start}/{end}/{item_path}"


def ecos_rows(
    stat: str,
    cycle: str,
    start: str,
    end: str,
    item_path: str,
    *,
    http: Callable[..., Any] = session_get,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """ECOS 관측값을 시간 오름차순으로 반환한다. 데이터가 없으면 빈 목록."""
    resp = _get(ecos_url(stat, cycle, start, end, item_path, ecos_key()), http=http, retries=retries, sleep=sleep)
    try:
        data = resp.json()
    except ValueError as e:
        raise IngestError("ECOS 응답이 JSON 이 아니다") from e
    if "StatisticSearch" not in data:
        code = (data.get("RESULT") or {}).get("CODE", "")
        if code == "INFO-200":  # 해당하는 데이터가 없습니다
            return []
        raise IngestError(f"ECOS 오류: {code or '알 수 없음'}")
    out = []
    for r in data["StatisticSearch"].get("row", []):
        try:
            value = float(r["DATA_VALUE"])
        except (TypeError, ValueError, KeyError):
            continue
        item = " / ".join(x for x in (r.get("ITEM_NAME1"), r.get("ITEM_NAME2")) if x)
        out.append({"time": r["TIME"], "value": value, "item": item, "unit": r.get("UNIT_NAME")})
    return sorted(out, key=lambda x: x["time"])


def fred_rows(
    series_id: str,
    start: str,
    *,
    http: Callable[..., Any] = session_get,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """FRED 일별·월별 시계열을 반환한다(결측 '.' 은 건너뜀). start 는 YYYY-MM-DD."""
    resp = _get(f"{FRED_CSV}?id={series_id}&cosd={start}", http=http, retries=retries, sleep=sleep)
    rows = list(csv.reader(io.StringIO(resp.text)))
    if not rows or len(rows[0]) != 2 or rows[0][1] != series_id:
        raise IngestError(f"FRED 응답 형식 오류: {series_id}")
    out = []
    for date, raw in rows[1:]:
        try:
            out.append({"time": date, "value": float(raw)})
        except ValueError:
            continue
    return out
