"""웹 검색 보조 근거(Grounding) 클라이언트 (tasks 9.4).

데모 저장소의 Vercel 함수 `api/grounding.ts`(Vertex AI Google Search Grounding 브리지)를 서버에서 부른다.
브리지 시크릿은 서버 환경변수에만 두고 브라우저로 내보내지 않는다.

환경변수
- MACRO_GROUNDING_URL    : 브리지 주소(https). 없으면 기능이 꺼진다
- MACRO_GROUNDING_SECRET : 브리지 공유 시크릿(`x-grounding-secret`)

응답은 외부 LLM 이 웹 검색으로 만든 글이다. 신뢰하지 않는다.
- 모양·길이를 검사하고 링크는 https 만 남긴다.
- 투자 권유 문구가 있으면 본문을 버린다.
- 모형 확률의 근거로 쓰지 않는다. 화면에는 "보조 웹 검색"으로 따로 표시한다.
- Google 검색 제안 HTML(searchEntryPoint)은 이용 조건상 그대로 보여 줘야 하므로 문자열로 넘기고,
  웹은 스크립트가 꺼진 sandbox iframe 안에서만 그린다.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional

import requests

from . import guard
from .report import ADVICE_PATTERNS

MAX_TEXT, MAX_SOURCES, MAX_WIDGET = 1500, 5, 20_000
_HTTPS = re.compile(r"^https://[^\s\"'<>]+$")


def parse(payload: Any) -> Optional[dict[str, Any]]:
    """브리지 응답 -> {text, sources[{title, url, domain}], search_entry_html, queries}. 쓸 수 없으면 None."""
    if not isinstance(payload, Mapping):
        return None
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    text = guard.mask_pii(text.strip())[:MAX_TEXT]
    if any(p.search(text) for p in ADVICE_PATTERNS):
        return None
    sources = []
    for chunk in payload.get("groundingChunks") or []:
        if not isinstance(chunk, Mapping):
            continue
        url = chunk.get("uri")
        if isinstance(url, str) and _HTTPS.match(url) and len(url) <= 1000:
            sources.append({"title": str(chunk.get("title") or "")[:120], "url": url, "domain": str(chunk.get("domain") or "")[:80]})
        if len(sources) >= MAX_SOURCES:
            break
    widget = payload.get("searchEntryPointHtml")
    queries = [str(q)[:100] for q in (payload.get("webSearchQueries") or []) if isinstance(q, str)][:5]
    return {"text": text, "sources": sources, "queries": queries,
            "search_entry_html": widget if isinstance(widget, str) and 0 < len(widget) <= MAX_WIDGET else None,
            "source_tier": "auxiliary_web_grounding"}


def make_client(env: Optional[Mapping[str, str]] = None, *, post: Callable[..., Any] = requests.post,
                timeout: float = 12.0) -> Optional[Callable[[str], Optional[dict[str, Any]]]]:
    """설정이 있으면 query -> 결과(또는 None) 함수를 돌려준다. 설정이 없거나 주소가 https 가 아니면 None."""
    url, secret = guard.env_str("MACRO_GROUNDING_URL", env=env), guard.env_str("MACRO_GROUNDING_SECRET", env=env)
    if not secret or not _HTTPS.match(url):
        return None

    def client(query: str) -> Optional[dict[str, Any]]:
        try:
            res = post(url, json={"query": guard.mask_pii(query)[:500], "mode": "fast"},
                       headers={"x-grounding-secret": secret}, timeout=timeout)
            if res.status_code != 200:
                return None
            return parse(res.json())
        except (requests.RequestException, ValueError):
            return None

    return client
