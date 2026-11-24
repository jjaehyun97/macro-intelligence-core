import pytest
import requests

from macro import llm


class Resp:
    def __init__(self, data=None, status=200):
        self._d, self.status_code = data, status

    def json(self):
        if self._d is None:
            raise ValueError("not json")
        return self._d


OK = {"choices": [{"message": {"content": '{"direction": "NEUTRAL"}'}}]}


def test_call_sends_bearer_and_temperature_zero():
    seen = {}

    def http(url, **kw):
        seen.update(url=url, **kw)
        return Resp(OK)

    p = llm.AITestbedProvider("sk-TOPSECRET", model="m1", http=http)
    assert p("sys", "usr") == '{"direction": "NEUTRAL"}'
    assert seen["url"] == "https://gateway.aitestbed.kr/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sk-TOPSECRET"
    assert seen["json"]["temperature"] == 0.0 and seen["json"]["model"] == "m1"
    assert [m["role"] for m in seen["json"]["messages"]] == ["system", "user"]
    assert "TOPSECRET" not in repr(p)


@pytest.mark.parametrize("key", ["", "  ", "sk-your-api-key-here"])
def test_rejects_missing_or_placeholder_key(key):
    with pytest.raises(ValueError):
        llm.AITestbedProvider(key)


def test_rejects_plain_http_base_url():
    with pytest.raises(ValueError):
        llm.AITestbedProvider("sk-x", base_url="http://gateway.example/v1")


@pytest.mark.parametrize("resp,msg", [
    (Resp(OK, 401), "HTTP 401"), (Resp(OK, 429), "HTTP 429"), (Resp(None), "형식 오류"),
    (Resp({"choices": []}), "형식 오류"), (Resp({"choices": [{"message": {"content": "  "}}]}), "비어"),
    (Resp({"choices": [{"message": {"content": None}}]}), "비어"),
])
def test_bad_responses_raise_llm_error(resp, msg):
    p = llm.AITestbedProvider("sk-x", http=lambda *a, **k: resp)
    with pytest.raises(llm.LLMError, match=msg):
        p("s", "u")


def test_network_error_hides_details():
    def http(url, **kw):
        raise requests.ConnectionError(f"failed with {kw['headers']['Authorization']}")

    p = llm.AITestbedProvider("sk-TOPSECRET", http=http)
    with pytest.raises(llm.LLMError) as e:
        p("s", "u")
    assert "TOPSECRET" not in str(e.value) and e.value.__cause__ is None and "ConnectionError" in str(e.value)


def test_make_llm_without_key_returns_none_and_warning():
    fn, name, warn = llm.make_llm(env={})
    assert fn is None and name is None and "규칙 기반" in warn


def test_make_llm_uses_env_model_and_base_url():
    seen = {}
    env = {"AITESTBED_API_KEY": " sk-abc ", "AITESTBED_DEFAULT_MODEL": "gemini-x", "AITESTBED_BASE_URL": "https://gw.example/v1/"}
    fn, name, warn = llm.make_llm(env=env, http=lambda url, **kw: seen.update(url=url, **kw) or Resp(OK))
    assert warn is None and name == "gemini-x"
    fn("s", "u")
    assert seen["url"] == "https://gw.example/v1/chat/completions" and seen["headers"]["Authorization"] == "Bearer sk-abc"
    assert llm.make_llm("override", env=env)[1] == "override"
    assert llm.make_llm(env={**env, "AITESTBED_BASE_URL": "http://insecure/v1"})[0] is None


def test_provider_failure_becomes_abstain_in_agent():
    from macro import agents
    p = llm.AITestbedProvider("sk-x", http=lambda *a, **k: Resp(OK, 500))
    sig = agents.run_agent("inflation", [{"id": "f", "label": "l", "value": 1.0, "unit": "%"}], p)
    assert sig["abstain"] and sig["warnings"] == ["LLM 호출 실패: LLMError"]
