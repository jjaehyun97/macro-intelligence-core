import pytest

from macro import sources as s


class Resp:
    def __init__(self, text="", status=200):
        self.text, self.status_code = text, status


def by_id(sid):
    return next(x for x in s.SOURCES if x.id == sid)


def test_registry_ids_unique_and_well_formed():
    ids = [x.id for x in s.SOURCES]
    assert len(ids) == len(set(ids))
    for x in s.SOURCES:
        assert x.priority in (1, 2, 3) and x.method in ("KEY", "OPEN", "CRAWL", "MANUAL")
        assert (x.method == "KEY") == bool(x.env)
        if x.method in ("OPEN", "CRAWL"):
            assert x.url.startswith("http")


def test_open_source_ok():
    seen = []
    r = s.probe(by_id("upbit"), env={}, http=lambda url, **kw: seen.append(url) or Resp('{"trade_price":1}'))
    assert r.status == "ok" and len(seen) == 1


def test_need_key_does_not_call():
    def http(*a, **kw):
        raise AssertionError("키가 없으면 호출하지 않는다")

    r = s.probe(by_id("kosis"), env={}, http=http)
    assert r.status == "need_key" and "KOSIS_API_KEY" in r.detail and r.fallback


def test_blank_key_counts_as_missing():
    r = s.probe(by_id("dart"), env={"DART_API_KEY": "  "}, http=lambda *a, **k: Resp("x"))
    assert r.status == "need_key"


def test_key_is_sent_but_never_reported():
    seen = {}

    def http(url, headers=None, **kw):
        seen["url"], seen["headers"] = url, headers
        return Resp('{"items":[]}')

    env = {"NAVER_CLIENT_ID": "IDSECRET", "NAVER_CLIENT_SECRET": "PWSECRET"}
    r = s.probe(by_id("naver_news"), env=env, http=http)
    assert r.status == "ok"
    assert seen["headers"]["X-Naver-Client-Id"] == "IDSECRET"
    assert "SECRET" not in repr(r)


def test_exception_reports_type_only():
    def http(url, **kw):
        raise ConnectionError(url)

    r = s.probe(by_id("kosis"), env={"KOSIS_API_KEY": "TOPSECRET"}, http=http)
    assert r.status == "fail" and "ConnectionError" in r.detail and "TOPSECRET" not in repr(r)


@pytest.mark.parametrize("resp,detail", [(Resp("x", 403), "HTTP 403"), (Resp("<html>"), "기대한 내용")])
def test_fail_on_status_or_content(resp, detail):
    r = s.probe(by_id("fred"), env={}, http=lambda *a, **k: resp)
    assert r.status == "fail" and detail in r.detail


def test_keyless_limited_path_for_ecos():
    seen = []
    r = s.probe(by_id("ecos"), env={}, http=lambda url, **kw: seen.append(url) or Resp('{"DATA_VALUE":"3.0"}'))
    assert r.status == "limited" and "/sample/" in seen[0]


def test_keyed_failure_falls_back_to_open_path():
    calls = []

    def http(url, **kw):
        calls.append(url)
        return Resp("x", 401) if "MYKEY" in url else Resp('{"DATA_VALUE":"3.0"}')

    r = s.probe(by_id("ecos"), env={"ECOS_API_KEY": "MYKEY"}, http=http)
    assert r.status == "limited" and len(calls) == 2 and "MYKEY" not in repr(r)


def test_manual_and_priority_filter():
    assert s.probe(by_id("freesis"), env={}).status == "manual"
    out = s.probe_all(1, env={}, http=lambda *a, **k: Resp("", 500))
    assert out and all(p.priority == 1 for p in out)
