"""LLM 공급자 (tasks 1.4). 에이전트는 llm(system, user) -> str 호출기만 알면 된다.

- AITestbedProvider: aitestbed 게이트웨이(OpenAI 호환 /chat/completions). 키는 환경변수에서만 읽는다.
- make_llm(): 키가 없으면 (None, None, 경고)를 돌려준다. 그러면 파이프라인은 규칙 기반 신호로 돈다.
오류에는 예외 유형·HTTP 코드만 남긴다(응답 본문·헤더에 키가 섞일 수 있다).
"""
from __future__ import annotations

import os
from typing import Any, Callable, Optional

import requests

DEFAULT_BASE_URL = "https://gateway.aitestbed.kr/v1"
DEFAULT_MODEL = "claude-sonnet"
PLACEHOLDER_KEYS = ("", "sk-your-api-key-here")
LLM = Callable[[str, str], str]


class LLMError(RuntimeError):
    pass


class AITestbedProvider:
    def __init__(self, api_key: str, *, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 timeout: float = 60.0, http: Callable[..., Any] = requests.post) -> None:
        if not api_key or api_key.strip() in PLACEHOLDER_KEYS:
            raise ValueError("API 키가 없다")
        if not base_url.startswith("https://"):
            raise ValueError("base_url 은 https 여야 한다")     # 키를 평문으로 보내지 않는다
        self._key, self.base_url, self.model, self.timeout, self._http = api_key.strip(), base_url.rstrip("/"), model, timeout, http

    def __repr__(self) -> str:          # 키가 로그에 찍히지 않게 한다
        return f"AITestbedProvider(model={self.model!r}, base_url={self.base_url!r})"

    def __call__(self, system: str, user: str) -> str:
        body = {"model": self.model, "temperature": 0.0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            resp = self._http(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        except requests.RequestException as e:
            raise LLMError(f"LLM 호출 실패({type(e).__name__})") from None
        if resp.status_code != 200:
            raise LLMError(f"LLM 호출 실패(HTTP {resp.status_code})")
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("LLM 응답 형식 오류") from None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM 응답이 비어 있다")
        return content


def make_llm(model: Optional[str] = None, *, env: Optional[dict[str, str]] = None,
             http: Callable[..., Any] = requests.post) -> tuple[Optional[LLM], Optional[str], Optional[str]]:
    """(llm, 모델명, 경고). 키가 없거나 설정이 잘못되면 llm 은 None."""
    env = dict(os.environ) if env is None else env
    name = model or (env.get("AITESTBED_DEFAULT_MODEL") or "").strip() or DEFAULT_MODEL
    try:
        provider = AITestbedProvider((env.get("AITESTBED_API_KEY") or "").strip(), model=name, http=http,
                                     base_url=(env.get("AITESTBED_BASE_URL") or "").strip() or DEFAULT_BASE_URL)
    except ValueError as e:
        return None, None, f"LLM 사용 불가({e}) -> 규칙 기반 신호 사용"
    return provider, name, None
