"""정책 발표 수집(policyfeed): 공식 RSS 파싱, 분야 분류, 추가 전용 저장, 화면 묶음."""
import sqlite3
from datetime import datetime, timezone

import pytest
import requests

from macro import policyfeed as pf

MOEF = """<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title><![CDATA[긴급 시장상황점검회의 개최]]></title>
<link><![CDATA[http://mofe.go.kr/nw/nes/detailNesDtaView.do?searchBbsId=B&menuNo=1&searchNttId=MOSF_1]]></link>
<pubDate>2026-11-22 09:00:00.0</pubDate><author>홍길동</author></item>
<item><title><![CDATA[[보도참고] 2026년 종합부동산세 고지]]></title>
<link><![CDATA[http://mofe.go.kr/nw/nes/detailNesDtaView.do?searchNttId=MOSF_2]]></link><pubDate>2026-11-26 00:00:00.0</pubDate></item>
<item><title><![CDATA[제18회 국제금융기구 채용설명회 개최]]></title>
<link><![CDATA[http://mofe.go.kr/x?searchNttId=MOSF_3]]></link><pubDate>2026-11-12 00:00:00.0</pubDate></item>
<item><title><![CDATA[날짜 없는 항목 예산]]></title><link>https://www.moef.go.kr/a</link><pubDate>어제</pubDate></item>
<item><title></title><link>https://www.moef.go.kr/b</link><pubDate>2026-11-01 00:00:00.0</pubDate></item>
<item><title><![CDATA[스크립트 주소 예산]]></title><link>javascript:alert(1)</link><pubDate>2026-11-01 00:00:00.0</pubDate></item>
</channel></rss>"""
FED = """<?xml version="1.0"?><rss><channel>
<item><title>Federal Reserve issues FOMC statement</title>
<link>https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm</link>
<pubDate>Wed, 28 Oct 2026 18:00:00 GMT</pubDate></item></channel></rss>"""


class Resp:
    def __init__(self, body, status=200):
        self.content, self.status_code = body.encode("utf-8") if isinstance(body, str) else body, status


@pytest.mark.parametrize("title,area", [
    ("긴급 시장상황점검회의 개최", "금융시장·외환"), ("[보도참고] 2026년 종합부동산세 고지", "부동산·가계부채"),
    ("2027년 예산안 국회 제출", "재정·세제"), ("범부처 민생안정지원단 현장 점검", "물가·민생"),
    ("10월 고용동향 및 평가", "고용"), ("비상경제장관회의 개최", "성장·산업·수출"),
    ("제18회 국제금융기구 채용설명회 개최", ""), ("", ""),
])
def test_classify_by_title_words(title, area):
    assert pf.classify(title) == area


def test_parse_rss_keeps_valid_items_and_upgrades_old_http_address():
    items = pf.parse_rss(MOEF, "기획재정부")
    assert [i["published"] for i in items] == ["2026-11-22", "2026-11-26", "2026-11-12"]      # 날짜·제목·주소가 틀린 3건은 버린다
    assert all(i["url"].startswith("https://www.moef.go.kr/") and i["source"] == "기획재정부" for i in items)
    assert [i["area"] for i in items] == ["금융시장·외환", "부동산·가계부채", ""]
    fed = pf.parse_rss(FED, "Federal Reserve", pf.FED_AREA)
    assert fed == [{"title": "Federal Reserve issues FOMC statement", "source": "Federal Reserve", "area": "미국 통화정책",
                    "url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm",
                    "published": "2026-10-29"}]                                                  # 18:00 GMT = KST 다음 날 03:00
    with pytest.raises(pf.PolicyError):
        pf.parse_rss("<html>not rss", "x")
    assert pf.parse_rss("<rss><channel></channel></rss>", "x") == []


def test_fetch_errors_do_not_leak_details():
    def boom(*a, **k):
        raise requests.ConnectionError("secret-host")
    for http in (boom, lambda *a, **k: Resp("x", 503), lambda *a, **k: Resp(b"x" * (pf.MAX_BYTES + 1))):
        with pytest.raises(pf.PolicyError) as e:
            pf.fetch("기획재정부", "https://x", None, http=http)
        assert "secret" not in str(e.value)


def test_store_is_append_only_and_dedupes(tmp_path):
    store = pf.PolicyStore(tmp_path / "p.sqlite3")
    items = pf.parse_rss(MOEF, "기획재정부")
    assert store.add(items, "t1") == 3 and store.add(items, "t2") == 0
    assert [i["published"] for i in store.items()] == ["2026-11-26", "2026-11-22", "2026-11-12"]
    assert [i["published"] for i in store.items(start="2026-11-20")] == ["2026-11-26", "2026-11-22"]
    with pytest.raises(sqlite3.DatabaseError):
        with store._connect() as conn:
            conn.execute("DELETE FROM policy_items")
    with pytest.raises(sqlite3.DatabaseError):
        with store._connect() as conn:
            conn.execute("UPDATE policy_items SET title='x'")
    with pytest.raises(ValueError):
        store.add([{**items[0], "published": "nope"}], "t")
    assert store.add([{**items[0], "url": "http://insecure.example/x"}], "t") == 0


def test_view_groups_by_area_and_hides_unclassified():
    items = pf.parse_rss(MOEF, "기획재정부") + pf.parse_rss(FED, "Federal Reserve", pf.FED_AREA)
    v = pf.view(items, "2026-11-29")
    assert [a["area"] for a in v["areas"]] == ["부동산·가계부채", "금융시장·외환", "미국 통화정책"]   # 정해진 분야 순서
    assert v["count"] == 3 and v["sources"] == ["Federal Reserve", "기획재정부"] and v["asOf"] == "2026-11-29"
    assert "채용설명회" not in str(v) and set(v["areas"][0]["items"][0]) == {"date", "title", "source", "url"}
    many = [{"title": f"예산 {i}", "url": f"https://www.moef.go.kr/{i}", "source": "기획재정부", "area": "재정·세제",
             "published": f"2026-11-{i + 1:02d}"} for i in range(9)]
    area = pf.by_area(many, per_area=6)[0]
    assert area["total"] == 9 and len(area["items"]) == 6 and area["items"][0]["date"] == "2026-11-09"   # 최신 순, 개수 제한
    assert pf.view([i for i in items if not i["area"]], "2026-11-29") is None and pf.view([], "2026-11-29") is None


def test_sync_continues_when_one_source_fails(tmp_path):
    store = pf.PolicyStore(tmp_path / "p.sqlite3")

    def http(url, **k):
        return Resp(MOEF) if "moef" in url else Resp("down", 500)

    res = pf.sync(store, http=http, now=datetime(2026, 11, 29, tzinfo=timezone.utc))
    assert res["fetched"] == 3 and res["added"] == 3 and len(res["failed"]) == 1 and "Federal Reserve" in res["failed"][0]
    assert pf.sync(store, http=http)["added"] == 0

