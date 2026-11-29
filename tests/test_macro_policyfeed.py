"""정책 발표 수집(policyfeed): 공식 RSS 파싱, 분야·분류, 본문 발췌, 전망 수정폭 추출, 추가 전용 저장, 화면 묶음.

tests/data/policyfeed 의 자료는 2026-11-29 에 받은 실제 응답이다(RSS 는 항목 수만 줄였고 남긴 항목은 바이트 그대로).
bok_outlook_sentences.json 은 같은 날 받은 결정문 19건에서 '전망'과 % 값이 같이 든 문장만 모은 것이다.
"""
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
import requests

from macro import policyfeed as pf

DATA = Path(__file__).parent / "data" / "policyfeed"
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
FED_URL = "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm"
MPD_SKIP = r"^금융통화위원회 의사록"

# 결정문 19건에서 읽혀야 하는 값(변수:대상 연도:직전:이번:방향). 문장을 사람이 읽어 확인한 표다. '-' 는 이번 값이 문장에 없다는 뜻
EXPECTED = {
    "2026-11-26": "growth:2026:3.3:3.9:up growth:2027:2.9:4.1:up cpi:2026:2.7:2.7:same cpi:2027:2.3:2.4:up core:2026:2.5:2.6:up core:2027:2.5:2.6:up",
    "2026-10-22": "growth:2026:3.3:-:up growth:2027:2.9:-:up cpi:2026:2.7:-:same core:2026:2.5:-:same cpi:2027:2.3:-:up core:2027:2.5:-:up",
    "2026-08-27": "growth:2026:2.6:3.3:up growth:2027:2.1:2.9:up cpi:2026:2.7:2.7:same cpi:2027:2.3:2.3:same core:2026:2.4:2.5:up core:2027:2.3:2.5:up",
    "2026-07-16": "growth:2026:2.6:-:up cpi:2026:2.7:-:same core:2026:2.4:-:up",
    "2026-05-28": "growth:2026:2.0:2.6:up cpi:2026:2.2:2.7:up core:2026:2.1:2.4:up",
    "2026-04-10": "growth:2026:2.0:-:down cpi:2026:2.2:-:up core:2026:2.1:-:up",
    "2026-02-26": "growth:2026:1.8:2.0:up cpi:2026:2.1:2.2:up core:2026:2.0:2.1:up",
    "2026-01-15": "growth:2026:1.8:-:same cpi:2026:2.1:-:same core:2026:2.0:-:same",
    "2025-11-27": "growth:2025:0.9:1.0:up growth:2026:1.6:1.8:up cpi:2025:2.0:2.1:up core:2025:1.9:1.9:same cpi:2026:1.9:2.1:up core:2026:1.9:2.0:up",
    "2025-10-23": "growth:2025:0.9:-:same growth:2026:1.6:-:same",          # 물가 문장은 "…(2.0% 및 1.9%)과 …모두 8월 전망치에 부합" 꼴이라 읽지 않는다
    "2025-08-28": "growth:2025:0.8:0.9:up growth:2026:1.6:-:same cpi:2025:1.9:2.0:up core:2025:1.9:1.9:same cpi:2026:1.8:1.9:up core:2026:1.8:1.9:up",
    "2025-07-10": "cpi:2025:1.9:-:same core:2025:1.9:-:same",
    "2025-05-29": "growth:2025:1.5:0.8:down cpi:2025:1.9:1.9:same core:2025:1.8:1.9:up",
    "2025-04-17": "growth:2025:1.5:-:down cpi:2025:1.9:-:same core:2025:1.8:-:same",
    "2025-02-25": "growth:2025:1.9:1.5:down cpi:2025:1.9:1.9:same core:2025:1.9:1.8:down",
    "2025-01-16": "",                                                        # "(24년 2.2%, 25년 1.9%)" 꼴은 읽지 않는다
    "2024-11-28": "growth:2024:2.4:2.2:down growth:2025:2.1:1.9:down cpi:2024:2.5:2.3:down cpi:2025:2.1:1.9:down core:2024:2.2:2.2:same core:2025:2.0:1.9:down",
    "2024-10-11": "cpi:2024:2.5:-:down core:2024:2.2:-:same cpi:2025:2.1:-:same core:2025:2.0:-:same",
    "2024-08-22": "growth:2024:2.5:2.4:down growth:2025:2.1:2.1:same cpi:2024:2.6:2.5:down cpi:2025:2.1:2.1:same core:2024:2.2:2.2:same core:2025:2.0:2.0:same",
}


class Resp:
    def __init__(self, body, status=200):
        self.content, self.status_code = body.encode("utf-8") if isinstance(body, str) else body, status


def compact(revs):
    return " ".join(f"{r['variable']}:{r['year']}:{r['previous']}:{'-' if r['current'] is None else r['current']}:{r['direction']}"
                    for r in revs)


def real_http(calls=None, page_status=200, page=None):
    """실제 응답 사본을 주소별로 돌려주는 대역. calls 에 부른 주소를 쌓는다."""
    def http(url, **k):
        if calls is not None:
            calls.append(url)
        if "moef" in url:
            return Resp(MOEF)
        for part, name in (("P0000559", "bok_mpd_20261129.xml"), ("B0000245", "bok_minutes_20261129.xml"),
                           ("B0000501", "bok_stat_20261129.xml"), ("press_monetary", "fed_press_monetary_20261129.xml")):
            if part in url:
                return Resp((DATA / name).read_bytes())
        if "/pressreleases/monetary" in url:
            return Resp(page if page is not None else (DATA / "fed_statement_20261028.htm").read_bytes(), page_status)
        return Resp("not found", 404)
    return http


@pytest.mark.parametrize("title,area", [
    ("긴급 시장상황점검회의 개최", "금융시장·외환"), ("[보도참고] 2026년 종합부동산세 고지", "부동산·가계부채"),
    ("2027년 예산안 국회 제출", "재정·세제"), ("범부처 민생안정지원단 현장 점검", "물가·민생"),
    ("10월 고용동향 및 평가", "고용"), ("비상경제장관회의 개최", "성장·산업·수출"),
    ("제18회 국제금융기구 채용설명회 개최", ""), ("", ""),
])
def test_classify_by_title_words(title, area):
    assert pf.classify(title) == area


@pytest.mark.parametrize("source,title,area,kind", [
    (pf.BOK, "통화정책방향(2026.11.26)", pf.BOK_AREA, "decision"),
    (pf.BOK, "통화정책방향 결정회의 일정 안내", pf.BOK_AREA, "release"),                 # 날짜 괄호가 없으면 결정문이 아니다
    (pf.BOK, "금융통화위원회 의사록(2026년 제20차)(2026.10.22)", pf.BOK_AREA, "minutes"),
    (pf.BOK, "「금융안정 상황」(2026년 9월)", pf.BOK_AREA, "report"),
    (pf.BOK, "「통화신용정책보고서」(2026년 9월)", pf.BOK_AREA, "report"),
    (pf.BOK, "[보도자료] 한국은행, 금융중개지원대출 제도 개편", pf.BOK_AREA, "release"),
    (pf.BOK, "2026년 3/4분기중 가계신용(잠정)", pf.BOK_STAT_AREA, "stats"),
    (pf.BOK, "「2026 한국은행-한국통계학회 공동포럼」 개최", pf.BOK_STAT_AREA, "release"),
    (pf.FED, "Federal Reserve issues FOMC statement", pf.FED_AREA, "decision"),
    (pf.FED, "Minutes of the Federal Open Market Committee, October 27-28, 2026", pf.FED_AREA, "minutes"),
    (pf.FED, "Federal Reserve Board and Federal Open Market Committee release economic projections from the meeting", pf.FED_AREA, "projection"),
    (pf.FED, "Federal Reserve announces revised tentative schedule", pf.FED_AREA, "release"),
    ("기획재정부", "통화정책방향(2026.11.26)", "", "release"),                             # 다른 기관의 같은 제목은 결정문으로 보지 않는다
])
def test_kind_from_source_and_title_form(source, title, area, kind):
    assert pf.kind_of(source, title, area) == kind and kind in pf.KIND_KO


def test_parse_rss_keeps_valid_items_and_upgrades_old_http_address():
    items = pf.parse_rss(MOEF, "기획재정부")
    assert [i["published"] for i in items] == ["2026-11-22", "2026-11-26", "2026-11-12"]      # 날짜·제목·주소가 틀린 3건은 버린다
    assert all(i["url"].startswith("https://www.moef.go.kr/") and i["source"] == "기획재정부" for i in items)
    assert [i["area"] for i in items] == ["금융시장·외환", "부동산·가계부채", ""]
    assert all(i["kind"] == "release" and "excerpt" not in i for i in items)                    # 본문이 없는 피드는 발췌 키가 없다
    fed = pf.parse_rss(FED, "Federal Reserve", pf.FED_AREA)
    assert fed == [{"title": "Federal Reserve issues FOMC statement", "source": "Federal Reserve", "area": "미국 통화정책",
                    "url": FED_URL, "published": "2026-10-29", "kind": "decision"}]            # 18:00 GMT = KST 다음 날 03:00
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
        with pytest.raises(pf.PolicyError) as e:
            pf.fetch_fed_statement(FED_URL, http=http)
        assert "secret" not in str(e.value)


# ---------------------------------------------------------------- 본문 글과 발췌

def test_plain_text_strips_tags_scripts_and_control_chars():
    escaped = "&lt;p class=&quot;0&quot;&gt;□ 첫 줄&amp;nbsp;입니다&lt;br&gt;둘째 줄&lt;/p&gt;&lt;script&gt;alert(1)&lt;/script&gt;&lt;p&gt;&amp;lt;붙임&amp;gt; 참조\x07&lt;/p&gt;"
    assert pf.plain_text(escaped) == "□ 첫 줄 입니다\n둘째 줄\n참조"                              # 두 번 이스케이프된 태그도 남지 않는다
    assert pf.plain_text("<div>a</div><style>p{}</style><b>b</b>\t c") == "a\nb c"
    assert pf.plain_text(None) == "" and pf.plain_text("&amp;lt;script&amp;gt;x&amp;lt;/script&amp;gt;") == "x"
    assert pf.plain_text("앞<script>alert(1) 닫히지 않음") == "앞"                                 # 닫히지 않은 script 는 끝까지 지운다
    assert pf.plain_text("A < B 이고 <b>C</b>") == "A < B 이고 C"                                  # 태그가 아닌 부등호는 글자로 남는다
    started = time.perf_counter()                                                                 # 닫히지 않은 태그가 많아도 오래 걸리지 않는다
    assert pf.plain_text("<script " * 40_000) == "" and len(pf.plain_text("<" * 300_000)) == pf.TEXT_MAX
    assert time.perf_counter() - started < 5


def test_body_text_drops_heading_and_attachment_notice():
    body = pf.body_text("<p>통화정책방향</p><p>□ 본문 첫 줄</p><p>붙 임 : 보고서. 끝.</p><p>※ 자세한 내용은 &lt;붙임&gt;을 참고</p><p>뉴스/자료 &gt; 간행물</p>")
    assert body == "□ 본문 첫 줄"
    assert pf.body_text("<p>□ 자세한 내용은 (붙임) 참조</p>") == "" and pf.body_text("<p>* 자세한 내용은 첨부파일</p>") == ""


def test_excerpt_cuts_at_sentence_boundary_within_limit():
    text = "첫 문장은 짧다. 둘째 문장도 짧다.\n셋째 줄이다."
    assert pf.excerpt(text, 100) == "첫 문장은 짧다. 둘째 문장도 짧다. 셋째 줄이다."                 # 한도 안이면 전부, 말줄임표 없음
    assert pf.excerpt(text, 15) == "첫 문장은 짧다.…"                                              # 문장 경계에서 끊는다
    assert pf.excerpt("가" * 500, 50) == "가" * 49 + "…"                                           # 첫 문장이 한도를 넘으면 글자 수로 자른다
    assert pf.excerpt(text, 0) == "" and pf.excerpt("", 100) == "" and pf.excerpt("  \n ", 100) == ""
    eng = "The Committee approved the following statement by a 10 - 2 vote: The Committee decided to hold. Inflation remains elevated."
    assert pf.excerpt(eng, 100) == "The Committee approved the following statement by a 10 - 2 vote: The Committee decided to hold.…"
    for limit in (1, 2, 10, 37, 300):
        assert len(pf.excerpt(text * 30, limit)) <= limit
    assert len(pf.excerpt("가" * 1000)) == pf.EXCERPT_MAX                                          # 기본 한도


def test_real_bok_policy_feed_gives_kind_excerpt_and_outlook_revisions():
    items = pf.parse_rss((DATA / "bok_mpd_20261129.xml").read_bytes(), pf.BOK, pf.BOK_AREA, body=True, skip=MPD_SKIP)
    assert [(i["published"], i["kind"]) for i in items] == [("2026-11-26", "decision"), ("2026-09-28", "release"),
                                                           ("2026-09-22", "report"), ("2026-07-21", "release")]   # 의사록 1건은 받지 않는다
    assert all(i["area"] == pf.BOK_AREA and i["source"] == pf.BOK and i["url"].startswith("https://www.bok.or.kr/portal/bbs/P0000559/")
               for i in items)
    dec = items[0]
    assert dec["title"] == "통화정책방향(2026.11.26)"
    assert dec["excerpt"].startswith("□ 금융통화위원회는 다음 통화정책방향 결정시까지 한국은행 기준금리를 현재의 3.00% 수준에서 3.25%로")
    assert dec["excerpt"].endswith("판단하였다.…") and len(dec["excerpt"]) <= pf.EXCERPT_MAX and "<" not in dec["excerpt"]
    assert compact(dec["revisions"]) == EXPECTED["2026-11-26"]
    growth = dec["revisions"][0]
    assert growth == {"variable": "growth", "label": "성장률", "year": 2026, "yearLabel": "금년", "previous": 3.3, "current": 3.9,
                      "changePp": 0.6, "direction": "up", "previousMonth": 8, "unit": "%",
                      "evidence": "이에 따라 금년 및 내년 성장률은 지난 8월 전망치(각각 3.3%, 2.9%)를 큰 폭 상회하는 3.9%, 4.1%를 나타낼 것으로 전망된다."}
    assert items[1]["excerpt"] == "" and items[1]["revisions"] == []                              # "자세한 내용은 첨부파일…"뿐인 항목
    assert items[2]["excerpt"] == "□ 한국은행은 2026년 9월 22(화) 금융통화위원회 정기회의(금융안정회의)에서 금융안정 상황을 점검하였음"
    assert "·금융감독기구수장" in items[3]["title"] and all(i["revisions"] == [] for i in items[1:])  # 제목의 &middot; 가 풀린다


def test_real_bok_minutes_and_stat_feeds():
    minutes = pf.parse_rss((DATA / "bok_minutes_20261129.xml").read_bytes(), pf.BOK, pf.BOK_AREA, body=True)
    assert [(i["published"], i["kind"], i["excerpt"]) for i in minutes] == [
        ("2026-11-10", "minutes", "- 회의일자: 2026.10.22일"), ("2026-10-13", "minutes", "- 회의일자: 2026.9.22일")]
    assert all("/bbs/B0000245/" in i["url"] for i in minutes)
    stats = pf.parse_rss((DATA / "bok_stat_20261129.xml").read_bytes(), pf.BOK, pf.BOK_STAT_AREA, body=True)
    by_title = {i["title"]: i for i in stats}
    assert len(stats) == 6 and all(i["area"] == pf.BOK_STAT_AREA and i["revisions"] == [] for i in stats)
    assert [i["kind"] for i in stats].count("stats") == 5 and by_title["「2026 한국은행-한국통계학회 공동포럼」 개최"]["kind"] == "release"
    credit = by_title["2026년 3/4분기중 가계신용(잠정)"]
    assert credit["published"] == "2026-11-18" and credit["excerpt"].startswith("□ 2026년 3/4분기말 가계신용 잔액은 2,030.5조원으로 전분기말 대비 9.8조원 증가")
    rates = by_title["2026년 10월 금융기관 가중평균금리"]["excerpt"]
    assert "저축성수신금리는 연 3.62%로 전월대비 0.17%p 상승" in rates and "자세한 내용" not in rates
    assert by_title["2026년 3/4분기 차주별 가계부채(잠정)"]["excerpt"] == ""                       # 안내 문구뿐이면 빈 발췌
    assert all(len(i["excerpt"]) <= pf.EXCERPT_MAX for i in stats)


# ---------------------------------------------------------------- 결정문의 전망 수정폭

def test_outlook_revisions_on_19_real_statements():
    rows = json.loads((DATA / "bok_outlook_sentences.json").read_text(encoding="utf-8"))
    assert [r["date"] for r in rows] == list(EXPECTED)
    for row in rows:
        revs = pf.outlook_revisions("\n".join(row["sentences"]), int(row["date"][:4]))
        assert compact(revs) == EXPECTED[row["date"]], row["date"]
        for r in revs:
            assert r["evidence"] in row["sentences"] and pf.valid_revision(r)                    # 근거는 원문 문장 그대로
            assert r["changePp"] == (None if r["current"] is None else round(r["current"] - r["previous"], 1))
            assert r["unit"] == "%" and r["label"] == pf.VAR_KO[r["variable"]]
    aug = pf.outlook_revisions("\n".join(rows[2]["sentences"]), 2026)
    assert [r["previousMonth"] for r in aug] == [5, 5, 5, 5, None, None]                          # 문장에 달이 적힌 것만 채운다


@pytest.mark.parametrize("sentence", [
    "금년 성장률은 지난 8월 전망치(3.3%)를 상회하는 3.0%를 나타낼 것으로 전망된다.",              # '상회'인데 값이 내려갔다
    "금년 성장률은 지난 8월 전망치(3.3%)를 하회하는 3.9%로 전망된다.",                           # '하회'인데 값이 올라갔다
    "금년 소비자물가 상승률은 지난 전망(1.9%)에 부합하는 2.0%로 전망된다.",                      # '부합'인데 값이 다르다
    "금년 성장률은 지난 8월 전망치(3.3%)를 상회하는 13.9%로 전망된다.",                          # 범위 밖
    "금년 성장률은 지난 8월 전망치(1.0%)를 큰 폭 상회하는 4.5%로 전망된다.",                     # 수정폭 상한 초과
    "성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망된다.",                                    # 대상 연도가 없다
    "금년 수출 증가율은 지난 전망치(2.0%)를 상회하는 2.2%로 전망된다.",                          # 성장률·물가가 아니다
    "금년 성장률은 지난 전망치(2.0%)를 0.5%p 상회할 것으로 전망된다.",                           # %p 는 전망치가 아니다
    "금년 성장률은 지난 전망치(2.0%)를 상회하지 않을 것으로 전망된다.",                          # 부정문
    "금년 성장률은 지난 전망치(2.0%)를 상회하였다.",                                             # 실적 서술
    "금년 및 내년 소비자물가 및 근원물가 상승률은 지난 전망치(각각 2.0%, 2.1%)를 상회하는 2.2%, 2.3%로 전망된다.",   # 변수 둘 × 연도 둘
    "금년 성장률은 지난 전망치(각각 2.0%, 2.1%)를 상회하는 2.2%로 전망된다.",                    # 대상 하나에 직전 값 둘
    "금년 및 내년 성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망된다.",                       # '각각'·'모두' 없이 값 하나를 둘에 쓸 수 없다
    "금년 성장률은 2.2%로 지난 전망치(2.0%)를 상회하는 2.3%로 전망된다.",                        # 이번 값이 앞뒤에 둘
    "지난해 및 금년 성장률은 11월 전망치(24년 2.2%, 25년 1.9%)를 하회할 가능성이 큰 것으로 보인다.",
    "금년 세계경제 성장률은 지난 전망치(3.0%)를 상회하는 3.2%로 전망된다.",                      # 한국 전망이 아니다
    "금년 미국 소비자물가 상승률은 지난 전망치(2.5%)를 상회할 것으로 예상된다.",
    "물가상승률은 2% 내외로 전망된다.", "", "전망",
])
def test_outlook_revisions_drop_what_cannot_be_verified(sentence):
    assert pf.outlook_revisions(sentence, 2026) == []


def test_outlook_revisions_scope_and_conflict_rules():
    # 변수가 바뀌었는데 연도 낱말이 없으면 '금년'만 물려받는다. '내년'은 물려받지 않는다
    carried = "내년 성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망되며, 소비자물가 상승률은 지난 전망치(2.0%)를 상회하는 2.1%로 전망된다."
    assert compact(pf.outlook_revisions(carried, 2026)) == "growth:2027:2.0:2.2:up"
    this_year = "금년 성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망되며, 소비자물가 상승률은 지난 전망치(2.0%)를 상회하는 2.1%로 전망된다."
    assert compact(pf.outlook_revisions(this_year, 2026)) == "growth:2026:2.0:2.2:up cpi:2026:2.0:2.1:up"
    # 같은 대상이 서로 다른 값으로 읽히면 그 대상만 버린다
    clash = ("금년 성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망된다.\n금년 성장률은 지난 전망치(2.0%)를 상회하는 2.4%로 전망된다.\n"
             "내년 성장률은 지난 전망치(1.8%)를 하회하는 1.6%로 전망된다.")
    assert compact(pf.outlook_revisions(clash, 2026)) == "growth:2027:1.8:1.6:down"
    # 방향만 읽은 것과 숫자까지 읽은 것이 어긋나지 않으면 숫자가 있는 쪽을 남긴다
    merged = "금년 성장률은 지난 전망치(2.0%)를 상회할 것으로 전망된다.\n금년 성장률은 지난 전망치(2.0%)를 상회하는 2.2%로 전망된다."
    assert compact(pf.outlook_revisions(merged, 2026)) == "growth:2026:2.0:2.2:up"
    assert compact(pf.outlook_revisions("□ 금년 성장률은 지난 전망치(−0.5%)를 상회하는 0.1%로 전망된다.", 2026)) == "growth:2026:-0.5:0.1:up"
    tail = "지난 전망치(2.0%)를 상회하는 2.2%로 전망된다."
    fits = "금년 성장률은 " + "가" * (pf.EVIDENCE_MAX - len("금년 성장률은 ") - len(tail) - 1) + " " + tail
    assert len(fits) == pf.EVIDENCE_MAX and pf.outlook_revisions(fits, 2026)[0]["evidence"] == fits   # 근거는 문장을 통째로 싣는다
    assert pf.outlook_revisions(fits.replace("가 ", "가가 "), 2026) == []                             # 한도를 넘는 문장에서는 읽지 않는다


def test_valid_revision_checks_shape_range_and_evidence():
    good = {"variable": "cpi", "year": 2027, "previous": 2.3, "current": 2.4, "direction": "up",
            "evidence": "내년 소비자물가 상승률은 지난 전망치(2.3%)를 상회하는 2.4%로 전망된다."}
    assert pf.valid_revision(good) and pf.valid_revision({**good, "current": None})
    for bad in ({**good, "variable": "wage"}, {**good, "year": "2027"}, {**good, "year": 1999}, {**good, "previous": 12.0},
                {**good, "current": 99}, {**good, "direction": "sideways"}, {**good, "direction": "down"},
                {**good, "evidence": "근거 없음"}, {**good, "evidence": "성장률 전망"}, {**good, "previous": "x"}, {**good, "evidence": None},
                {k: v for k, v in good.items() if k != "evidence"}, {}):
        assert not pf.valid_revision(bad), bad


# ---------------------------------------------------------------- 연준 성명 본문

def test_fed_statement_text_from_real_page():
    text = pf.fed_statement_text((DATA / "fed_statement_20261028.htm").read_bytes())
    paras = text.split("\n")
    assert paras[0] == "The Federal Open Market Committee approved the following statement for release by a 10 – 2 vote:"
    assert paras[1].startswith("The Committee decided to maintain the target range for the federal funds rate at 3-3/4 to 4 percent")
    assert len(paras) == 5 and "<" not in text and "media inquiries" not in text and "Implementation Note" not in text
    ex = pf.excerpt(text)
    assert ex.startswith(paras[0]) and "3-3/4 to 4 percent" in ex and ex.endswith("dual mandate.…") and len(ex) <= pf.EXCERPT_MAX
    assert pf.fed_statement_text("<html><body><p>no article here</p></body></html>") == ""          # 본문 영역이 없으면 빈 글
    assert pf.fed_statement_text(b'<div id="article"><p class="article__time">October 28</p><p>Body one.</p><p>&nbsp;</p></div>') == "Body one."


@pytest.mark.parametrize("url", [
    "https://evil.example/newsevents/pressreleases/monetary20261028a.htm",
    "https://www.federalreserve.gov.evil.example/newsevents/pressreleases/monetary20261028a.htm",
    "http://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm",
    "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm?next=https://evil.example",
    "https://www.federalreserve.gov/newsevents/pressreleases/../../x.htm", "https://169.254.169.254/latest/meta-data/", "", None,
])
def test_fed_statement_fetch_only_follows_fed_press_release_addresses(url):
    def http(*a, **k):
        raise AssertionError("허용하지 않는 주소로 요청이 나갔다")
    with pytest.raises(pf.PolicyError):
        pf.fetch_fed_statement(url, http=http)


# ---------------------------------------------------------------- 저장

def test_store_is_append_only_and_dedupes(tmp_path):
    store = pf.PolicyStore(tmp_path / "p.sqlite3")
    items = pf.parse_rss(MOEF, "기획재정부")
    assert store.add(items, "t1") == 3 and store.add(items, "t2") == 0
    assert [i["published"] for i in store.items()] == ["2026-11-26", "2026-11-22", "2026-11-12"]
    assert [i["published"] for i in store.items(start="2026-11-20")] == ["2026-11-26", "2026-11-22"]
    assert all(i["excerpt"] == "" and i["revisions"] == [] and i["kind"] == "release" for i in store.items())
    assert store.add_details(items, "t1") == 0                                                    # 발췌 키가 없는 항목은 상세가 없다
    with pytest.raises(sqlite3.DatabaseError):
        with store._connect() as conn:
            conn.execute("DELETE FROM policy_items")
    with pytest.raises(sqlite3.DatabaseError):
        with store._connect() as conn:
            conn.execute("UPDATE policy_items SET title='x'")
    with pytest.raises(ValueError):
        store.add([{**items[0], "published": "nope"}], "t")
    assert store.add([{**items[0], "url": "http://insecure.example/x"}], "t") == 0


def test_store_keeps_excerpt_and_revisions_by_version(tmp_path, monkeypatch):
    store = pf.PolicyStore(tmp_path / "p.sqlite3")
    items = pf.parse_rss((DATA / "bok_mpd_20261129.xml").read_bytes(), pf.BOK, pf.BOK_AREA, body=True, skip=MPD_SKIP)
    assert store.add(items, "t1") == 4 and store.add_details(items, "t1") == 3 and store.add_details(items, "t2") == 0
    assert [i["title"] for i in store.without_details(pf.BOK)] == [items[1]["title"]]             # 발췌도 수정폭도 없으면 쌓지 않는다
    got = store.items()
    assert [(i["published"], i["kind"]) for i in got] == [(i["published"], i["kind"]) for i in items]
    assert got[0]["excerpt"] == items[0]["excerpt"] and got[0]["revisions"] == items[0]["revisions"] and got[1]["excerpt"] == ""
    for sql in ("UPDATE policy_details SET excerpt='x'", "DELETE FROM policy_details"):          # 상세 표도 추가 전용이다
        with pytest.raises(sqlite3.DatabaseError):
            with store._connect() as conn:
                conn.execute(sql)
    empty = {"url": items[1]["url"], "excerpt": "", "revisions": []}                              # 받아 봤다는 표시는 keep_empty 로만 남긴다
    assert store.add_details([empty], "t2") == 0 and store.add_details([empty], "t2", keep_empty=True) == 1
    assert store.without_details(pf.BOK) == [] and store.items()[1]["excerpt"] == ""

    # 검증에 걸리는 수정폭과 한도를 넘는 발췌는 저장 단계에서도 걸러진다. 태그는 지운다
    bad = {"url": "https://www.bok.or.kr/x", "title": "통화정책방향(2026.12.31)", "source": pf.BOK, "area": pf.BOK_AREA,
           "published": "2026-12-31", "excerpt": "<b>굵게</b> " + "가" * 900,
           "revisions": [{**items[0]["revisions"][0], "current": 99.0}, items[0]["revisions"][1], "문자열"]}
    assert store.add([bad], "t3") == 1 and store.add_details([bad], "t3") == 1
    row = store.items(start="2026-12-31")[0]
    assert len(row["excerpt"]) == pf.EXCERPT_MAX and row["excerpt"].startswith("굵게 가") and row["revisions"] == [items[0]["revisions"][1]]
    assert store.add_details([{"url": "javascript:alert(1)", "excerpt": "x"}, {"excerpt": "주소 없음"}], "t3") == 0

    # 손상된 JSON 이 들어 있어도 읽기는 계속한다
    with store._connect() as conn:
        conn.execute("INSERT INTO policy_items VALUES ('https://www.bok.or.kr/y', '통화정책방향(2027.1.14)', '한국은행', '한국 통화정책', '2027-01-14', 't')")
        conn.execute("INSERT INTO policy_details VALUES ('https://www.bok.or.kr/y', ?, '발췌', '{broken', 't')", (pf.DETAIL_VERSION,))
    assert store.items(start="2027-01-01")[0]["revisions"] == [] and store.items(start="2027-01-01")[0]["excerpt"] == "발췌"

    # 추출 규칙의 판을 올리면 옛 판은 읽지 않고, 같은 주소에 새 판이 한 줄 더 쌓인다
    monkeypatch.setattr(pf, "DETAIL_VERSION", pf.DETAIL_VERSION + 1)
    assert all(i["excerpt"] == "" and i["revisions"] == [] for i in store.items())
    assert len(store.without_details(pf.BOK)) == 6 and store.add_details(items, "t4") == 3
    assert store.items(end="2026-11-30")[0]["revisions"] == items[0]["revisions"]
    with store._connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM policy_details WHERE url = ?", (items[0]["url"],)).fetchone()[0] == 2


# ---------------------------------------------------------------- 화면 묶음과 수집

def test_view_groups_by_area_and_hides_unclassified():
    items = pf.parse_rss(MOEF, "기획재정부") + pf.parse_rss(FED, "Federal Reserve", pf.FED_AREA)
    v = pf.view(items, "2026-11-29")
    assert [a["area"] for a in v["areas"]] == ["부동산·가계부채", "금융시장·외환", "미국 통화정책"]   # 정해진 분야 순서
    assert v["count"] == 3 and v["sources"] == ["Federal Reserve", "기획재정부"] and v["asOf"] == "2026-11-29"
    assert "채용설명회" not in str(v) and set(v["areas"][0]["items"][0]) == {"date", "title", "source", "url", "kind"}
    assert v["outlookRevisions"] is None and v["kinds"] == pf.KIND_KO and v["excerptMax"] == pf.EXCERPT_MAX
    assert {"asOf", "windowDays", "count", "areas", "sources", "note"} <= set(v)                  # 기존 키는 그대로
    many = [{"title": f"예산 {i}", "url": f"https://www.moef.go.kr/{i}", "source": "기획재정부", "area": "재정·세제",
             "published": f"2026-11-{i + 1:02d}"} for i in range(9)]
    area = pf.by_area(many, per_area=6)[0]
    assert area["total"] == 9 and len(area["items"]) == 6 and area["items"][0]["date"] == "2026-11-09"   # 최신 순, 개수 제한
    assert pf.view([i for i in items if not i["area"]], "2026-11-29") is None and pf.view([], "2026-11-29") is None


def test_view_carries_excerpts_and_latest_outlook_revisions():
    rev = {"variable": "growth", "label": "성장률", "year": 2026, "yearLabel": "금년", "previous": 3.3, "current": None, "changePp": None,
           "direction": "up", "previousMonth": 8, "unit": "%", "evidence": "금년 성장률은 지난 8월 전망치(3.3%)를 상당폭 상회할 것으로 예상된다."}
    items = pf.parse_rss((DATA / "bok_mpd_20261129.xml").read_bytes(), pf.BOK, pf.BOK_AREA, body=True, skip=MPD_SKIP)
    older = {"title": "통화정책방향(2026.10.22)", "url": "https://www.bok.or.kr/old", "source": pf.BOK, "area": pf.BOK_AREA,
             "published": "2026-10-22", "excerpt": "", "revisions": [rev]}
    fake = {"title": "통화정책방향(2026.11.27)", "url": "https://www.moef.go.kr/z", "source": "기획재정부", "area": "재정·세제",
            "published": "2026-11-27", "revisions": [rev]}                                         # 한국은행 결정문이 아니면 쓰지 않는다
    v = pf.view(items + [older, fake], "2026-11-29")
    bok = next(a for a in v["areas"] if a["area"] == pf.BOK_AREA)
    assert [a["area"] for a in v["areas"]] == ["재정·세제", pf.BOK_AREA] and bok["total"] == 5
    assert bok["items"][0]["kind"] == "decision" and bok["items"][0]["excerpt"].startswith("□ 금융통화위원회는")
    assert "excerpt" not in bok["items"][1] and "revisions" not in bok["items"][0]                 # 빈 발췌는 키를 넣지 않는다
    out = v["outlookRevisions"]
    assert out["statementDate"] == "2026-11-26" and out["source"] == pf.BOK and out["title"] == "통화정책방향(2026.11.26)"
    assert out["url"].startswith("https://www.bok.or.kr/") and compact(out["items"]) == EXPECTED["2026-11-26"] and "자동으로 읽은" in out["note"]
    assert pf.outlook([older, fake])["statementDate"] == "2026-10-22" and pf.outlook([fake]) is None
    assert "source_url" not in json.dumps(v, ensure_ascii=False)


def test_sync_continues_when_one_source_fails(tmp_path):
    store = pf.PolicyStore(tmp_path / "p.sqlite3")

    def http(url, **k):
        return Resp(MOEF) if "moef" in url else Resp("down", 500)

    res = pf.sync(store, http=http, now=datetime(2026, 11, 29, tzinfo=timezone.utc))
    assert res["fetched"] == 3 and res["added"] == 3 and res["details"] == 0
    assert len(res["failed"]) == 4 and "Federal Reserve" in res["failed"][0] and all("한국은행" in f for f in res["failed"][1:])
    assert len(set(res["failed"])) == 4                                                           # 어느 피드인지 구분된다
    assert pf.sync(store, http=http)["added"] == 0


def test_sync_with_real_responses_stores_excerpts_and_fetches_each_fed_statement_once(tmp_path):
    store, calls = pf.PolicyStore(tmp_path / "p.sqlite3"), []
    res = pf.sync(store, http=real_http(calls), now=datetime(2026, 11, 29, tzinfo=timezone.utc))
    assert res["failed"] == [] and res["fetched"] == 3 + 15 + 4 + 2 + 6 and res["added"] == 30
    pages = [u for u in calls if "/pressreleases/" in u]
    assert len(pages) == pf.FED_PAGE_LIMIT and pages[0] == FED_URL and len(calls) == len(pf.SOURCES) + pf.FED_PAGE_LIMIT
    assert res["details"] == 3 + 2 + 5 + pf.FED_PAGE_LIMIT                                        # 발췌가 빈 한국은행 항목 2건은 쌓지 않는다

    items = store.items()
    titles = [i["title"] for i in items]
    assert titles.count("금융통화위원회 의사록(2026년 제20차)(2026.10.22)") == 1                    # 두 피드에 겹치는 의사록은 한 번만
    fomc = [i for i in items if i["source"] == pf.FED and i["kind"] == "decision"]
    assert len(fomc) == 4 and [bool(i["excerpt"]) for i in fomc] == [True, True, True, False]      # 최신 3건만 이번에 받았다
    assert fomc[0]["excerpt"].startswith("The Federal Open Market Committee approved the following statement")
    assert all(not i["excerpt"] for i in items if i["source"] == "기획재정부")

    v = pf.view(store.items(start="2026-09-30"), "2026-11-29")
    assert [a["area"] for a in v["areas"]] == ["부동산·가계부채", "금융시장·외환", pf.BOK_AREA, pf.FED_AREA, pf.BOK_STAT_AREA]
    assert v["sources"] == ["Federal Reserve", "기획재정부", "한국은행"] and v["outlookRevisions"]["statementDate"] == "2026-11-26"
    assert len(v["outlookRevisions"]["items"]) == 6

    calls.clear()                                                                                 # 두 번째: 남은 성명 1건만 받는다
    res2 = pf.sync(store, http=real_http(calls))
    assert res2["added"] == 0 and res2["details"] == 1 and len([u for u in calls if "/pressreleases/" in u]) == 1
    calls.clear()                                                                                 # 세 번째: 더 받을 페이지가 없다
    res3 = pf.sync(store, http=real_http(calls))
    assert res3["details"] == 0 and [u for u in calls if "/pressreleases/" in u] == [] and len(calls) == len(pf.SOURCES)


def test_sync_fed_page_failure_and_empty_page(tmp_path):
    store, calls = pf.PolicyStore(tmp_path / "a.sqlite3"), []
    res = pf.sync(store, http=real_http(calls, page_status=503))
    assert res["failed"] == ["Federal Reserve 성명 본문: 요청 실패(HTTP 503)"] and res["added"] == 30    # 목록 수집은 그대로 된다
    assert len([u for u in calls if "/pressreleases/" in u]) == 1                                 # 한 번 실패하면 더 두드리지 않는다
    assert len(store.without_details(pf.FED)) == 15                                               # 다음 수집에서 다시 시도한다

    store2, calls2 = pf.PolicyStore(tmp_path / "b.sqlite3"), []
    http = real_http(calls2, page=b"<html><body>layout changed</body></html>")
    assert pf.sync(store2, http=http)["details"] == 10 + pf.FED_PAGE_LIMIT                         # 본문을 못 찾아도 받아 봤다는 표시는 남긴다
    pf.sync(store2, http=http)
    calls2.clear()
    pf.sync(store2, http=http)
    assert [u for u in calls2 if "/pressreleases/" in u] == []                                    # 같은 페이지를 되풀이해 받지 않는다
    assert all(i["excerpt"] == "" for i in store2.items() if i["source"] == pf.FED)
