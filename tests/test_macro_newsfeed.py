import sqlite3
from datetime import datetime, timezone

import pytest
import requests

from macro import newsfeed as nf

RSS = """<?xml version="1.0" encoding="UTF-8"?><rss><channel>
<item><title>채권전문가 54% “11월 금통위, 기준금리 인상 전망” - 조세일보</title>
<link>https://news.google.com/rss/articles/a1</link><pubDate>Tue, 24 Nov 2026 01:00:00 GMT</pubDate><source url="https://x">조세일보</source></item>
<item><title>&lt;b&gt;굵은&lt;/b&gt; 제목 &amp; 기호</title>
<link>https://news.google.com/rss/articles/a2</link><pubDate>Mon, 23 Nov 2026 20:00:00 GMT</pubDate><source>매체</source></item>
<item><title>http 링크</title><link>http://insecure.example/a</link><pubDate>Mon, 23 Nov 2026 20:00:00 GMT</pubDate></item>
<item><title>날짜 없음</title><link>https://news.google.com/rss/articles/a3</link></item>
<item><title></title><link>https://news.google.com/rss/articles/a4</link><pubDate>Mon, 23 Nov 2026 20:00:00 GMT</pubDate></item>
</channel></rss>"""


class Resp:
    def __init__(self, content=RSS.encode("utf-8"), status=200):
        self.content, self.status_code = content, status


def item(title, published="2026-11-24", url=None, source="매체"):
    return {"title": title, "url": url or f"https://news.google.com/rss/articles/{abs(hash((title, published)))}",
            "source": source, "published": published, "query": "q"}


def test_parse_rss_keeps_valid_items_and_cleans_titles():
    out = nf.parse_rss(RSS, "q")
    assert [i["url"][-2:] for i in out] == ["a1", "a2"]
    assert out[0]["title"] == "채권전문가 54% “11월 금통위, 기준금리 인상 전망”" and out[0]["source"] == "조세일보"
    assert out[0]["published"] == "2026-11-24"
    assert out[1]["title"] == "굵은 제목 & 기호" and out[1]["published"] == "2026-11-24"   # 20:00 GMT = 다음 날 05:00 KST


def test_parse_rss_broken_xml_raises():
    with pytest.raises(nf.NewsError):
        nf.parse_rss("<rss><channel><item>")


def test_parse_rss_caps_items():
    one = "<item><title>t{0}</title><link>https://n.example/{0}</link><pubDate>Mon, 23 Nov 2026 20:00:00 GMT</pubDate></item>"
    xml = "<rss><channel>" + "".join(one.format(i) for i in range(nf.MAX_ITEMS + 20)) + "</channel></rss>"
    assert len(nf.parse_rss(xml)) == nf.MAX_ITEMS


def test_clean_title_strips_control_chars_and_caps_length():
    assert nf.clean_title("a\x00b\n\tc") == "a b c"
    assert len(nf.clean_title("가" * 500)) == nf.MAX_TITLE
    assert nf.clean_title(None) == ""


def test_fetch_builds_query_and_handles_failures():
    seen = {}

    def ok(url, **kw):
        seen["url"] = url
        return Resp()

    assert len(nf.fetch("금통위", days=7, http=ok)) == 2
    assert "when%3A7d" in seen["url"] and seen["url"].startswith("https://news.google.com/rss/search?q=")

    def boom(url, **kw):
        raise requests.ConnectionError("x")

    with pytest.raises(nf.NewsError, match="ConnectionError"):
        nf.fetch("q", http=boom)
    with pytest.raises(nf.NewsError, match="HTTP 503"):
        nf.fetch("q", http=lambda url, **kw: Resp(status=503))
    with pytest.raises(nf.NewsError, match="너무 크다"):
        nf.fetch("q", http=lambda url, **kw: Resp(content=b"x" * (nf.MAX_BYTES + 1)))


@pytest.mark.parametrize("title,label,share,n", [
    ("채권전문가 54% “11월 금통위, 기준금리 인상 전망”", "hike", 0.54, None),
    ("채권시장 전문가 54% \"11월 금통위 기준금리 인상\"", "hike", 0.54, None),
    ("[인포맥스 POLL] 19명 전문가 중 18명 11월 금통위서 인상 전망", "hike", 18 / 19, 19),
    ("전문가 10명 전원 \"11월 금리인상…내년 3.5%까지 올린다\"", "hike", 1.0, 10),
    ("[금통위폴] 전문가 전원 “11월 금리 3.25%로 인상 예상”", "hike", 1.0, None),
    ("채권전문가 96% \"이달 기준금리 동결\"", "hold", 0.96, None),
    ("전문가 12명 가운데 9명 '기준금리 인하' 예상", "cut", 0.75, 12),
])
def test_extract_view_reads_survey_titles(title, label, share, n):
    v = nf.extract_view(title)
    assert v["label"] == label and v["share"] == pytest.approx(share, abs=1e-4) and v["n"] == n


@pytest.mark.parametrize("title", [
    "한은, 기준금리 3.25%로 인상",                      # 전문가 표현 없음
    "전문가 \"금리 인상 불가피\"",                         # 숫자 없음
    "전문가 54% \"환율 더 오른다\"",                       # 인상·인하·동결 없음
    "5명 전문가 중 9명 인상 전망",                         # 부분이 전체보다 큼
    "전문가 0% 인상",                                     # 0%
    "",
])
def test_extract_view_rejects_non_survey_titles(title):
    assert nf.extract_view(title) is None


def test_extract_view_uses_label_after_the_number():
    v = nf.extract_view("동결 깨질까…채권전문가 54% \"11월 인상\"")
    assert v["label"] == "hike"


def test_store_is_append_only_and_dedupes(tmp_path):
    store = nf.NewsStore(tmp_path / "n.sqlite3")
    a = item("제목 A", url="https://news.google.com/rss/articles/a")
    assert store.add([a, a], "t1") == 1 and store.add([a], "t2") == 0
    assert store.add([item("b", url="http://insecure/b"), item("", url="https://n.example/c")], "t") == 0
    with pytest.raises(ValueError):
        store.add([{**a, "url": "https://news.google.com/rss/articles/z", "published": "2026-13-40"}], "t")
    assert [i["title"] for i in store.items()] == ["제목 A"]
    assert store.items(start="2026-11-25") == []
    with sqlite3.connect(tmp_path / "n.sqlite3") as conn:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE news_items SET title = 'x'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM news_items")


def test_by_date_groups_newest_first_and_dedupes_titles():
    items = [item("같은 제목", "2026-11-24", url="https://n.example/1"), item("같은 제목", "2026-11-24", url="https://n.example/2"),
             item("다른 제목", "2026-11-23")] + [item(f"t{i}", "2026-11-22") for i in range(20)]
    days = nf.by_date(items, per_day=5)
    assert [d["date"] for d in days] == ["2026-11-24", "2026-11-23", "2026-11-22"]
    assert len(days[0]["items"]) == 1 and len(days[2]["items"]) == 5
    assert set(days[0]["items"][0]) == {"title", "url", "source"}
    assert nf.by_date([]) == []


def test_consensus_groups_same_survey_and_respects_window():
    items = [
        item("채권전문가 54% \"11월 인상\"", "2026-11-23", source="A"),
        item("채권시장 전문가 54% 11월 금통위 인상 전망", "2026-11-24", source="B"),       # 같은 설문의 다른 보도
        item("19명 전문가 중 18명 인상 전망", "2026-11-20"),
        item("전문가 10명 전원 인상", "2026-11-26"),                                       # 회의 당일: 제외
        item("전문가 10명 전원 동결", "2026-11-01"),                                       # 창 밖: 제외
        item("한은 기준금리 인상", "2026-11-22"),                                          # 설문 아님
    ]
    con = nf.consensus(items, "2026-11-26")
    assert len(con["surveys"]) == 2 and con["top"] == "hike" and con["agree"] is True
    first = con["surveys"][0]
    assert first["share"] == 0.54 and first["reports"] == 2 and first["source"] == "A"


def test_consensus_empty_and_split():
    assert nf.consensus([], "2026-11-26") == {"meeting_date": "2026-11-26", "window_days": 14, "surveys": [], "top": None, "agree": False}
    split = nf.consensus([item("전문가 60% 인상", "2026-11-20"), item("전문가 55% 동결", "2026-11-21")], "2026-11-26")
    assert split["agree"] is False and len(split["surveys"]) == 2
    with pytest.raises(ValueError):
        nf.consensus([], "not-a-date")


def test_sync_continues_when_one_query_fails(tmp_path):
    store = nf.NewsStore(tmp_path / "n.sqlite3")
    calls = []

    def http(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            raise requests.Timeout("x")
        return Resp()

    res = nf.sync(store, queries=("q1", "q2", "q3"), http=http, now=datetime(2026, 11, 28, tzinfo=timezone.utc))
    assert len(calls) == 3 and len(res["failed"]) == 1 and res["failed"][0]["query"] == "q1"
    assert res["fetched"] == 4 and res["added"] == 2 and res["at"] == "2026-11-28T00:00:00Z"
    assert len(store.items()) == 2
