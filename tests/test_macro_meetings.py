import pytest
import requests

from macro import meetings as m

ROW = """<tr><th scope="row">{md}</th><td>{cell}</td><td class="tal">
<a href="/static/jslibrary/pdfjs/viewer.html?file=%2FfileSrc%2Fportal%2Fzz%2F4%2Fother.pdf">참고자료</a></td></tr>"""
VIEW = '<a href="/static/jslibrary/pdfjs/viewer.html?file=%2FfileSrc%2Fportal%2Fabc%2F2%2Fdoc.pdf" class="viewer">'


def page(*rows):
    return "<html><table><tbody>" + "".join(rows) + "</tbody></table></html>"


def test_parse_meetings_takes_statement_from_first_cell_only():
    html = page(ROW.format(md="02월 26일(목)", cell=VIEW), ROW.format(md="01월 15일(목)", cell=VIEW))
    out = m.parse_meetings(html, 2026)
    assert [r["meeting_date"] for r in out] == ["2026-01-15", "2026-02-26"]
    assert out[0]["statement_url"] == "https://www.bok.or.kr/fileSrc/portal/abc/2/doc.pdf"


def test_parse_meetings_future_meeting_without_statement():
    out = m.parse_meetings(page(ROW.format(md="11월 26일(목)", cell="")), 2026)
    assert out == [{"meeting_date": "2026-11-26", "statement_url": None}]


def test_parse_meetings_rejects_foreign_or_traversal_path_and_bad_date():
    bad = '<a href="viewer.html?file=%2FfileSrc%2F..%2F..%2Fetc%2Fx.pdf">'
    ext = '<a href="viewer.html?file=https%3A%2F%2Fevil.example%2Fx.pdf">'
    out = m.parse_meetings(page(ROW.format(md="01월 15일", cell=bad), ROW.format(md="02월 26일", cell=ext),
                                ROW.format(md="02월 31일", cell=VIEW)), 2026)
    assert [r["statement_url"] for r in out] == [None, None]


def test_parse_meetings_no_table():
    with pytest.raises(m.MeetingError):
        m.parse_meetings("<html></html>", 2026)


RATES = [{"period": f"2026-07-{d:02d}", "value": 2.5 if d < 16 else 2.75} for d in range(10, 21)]


@pytest.mark.parametrize("day,label,bp", [("2026-07-16", "hike", 25), ("2026-07-15", "hike", 25), ("2026-07-12", "hold", 0)])
def test_outcome_effective_same_or_next_day(day, label, bp):
    out = m.outcome(RATES, day)
    assert out["label"] == label and out["change_bp"] == bp


def test_outcome_cut_and_values():
    rates = [{"period": "2024-10-10", "value": 3.5}, {"period": "2024-10-11", "value": 3.25}, {"period": "2024-10-12", "value": 3.25}]
    assert m.outcome(rates, "2024-10-11") == {"meeting_date": "2024-10-11", "label": "cut", "change_bp": -25,
                                               "rate_before": 3.5, "rate_after": 3.25}


def test_outcome_unknown_when_no_data_after_or_stale():
    assert m.outcome(RATES, "2026-07-20") is None      # 다음 날 값 없음
    assert m.outcome(RATES, "2026-07-10") is None      # 전날 값 없음
    assert m.outcome(RATES[:3] + [{"period": "2026-09-01", "value": 3.0}], "2026-07-12") is None  # 공백이 너무 김


@pytest.fixture
def store(tmp_path):
    return m.DocStore(tmp_path / "d.sqlite3")


def add(store, day, body):
    return store.add_document(doc_id="BOK_STMT_" + day.replace("-", ""), kind="bok_statement", doc_date=day,
                              title="t", source_url="u", body=body, retrieved_at="2026-11-25T00:00:00Z")


def test_docstore_append_only_and_no_overwrite(store):
    assert add(store, "2026-08-27", "기준금리를 인상하였다") is True
    assert add(store, "2026-08-27", "다른 본문") is False
    import sqlite3
    with pytest.raises(sqlite3.DatabaseError):
        with store._connect() as conn:
            conn.execute("DELETE FROM documents")
    with pytest.raises(ValueError):
        add(store, "2026-10-01", "   ")


def test_latest_before_excludes_meeting_day(store):
    add(store, "2026-07-16", "칠월 결정문")
    add(store, "2026-08-27", "팔월 결정문")
    assert [d["doc_date"] for d in store.latest_before("2026-08-27")] == ["2026-07-16"]
    assert [d["doc_date"] for d in store.latest_before("2026-08-28", n=5)] == ["2026-08-27", "2026-07-16"]
    assert store.latest_before("2026-01-01") == []


def test_search_respects_as_of_and_sanitizes(store):
    add(store, "2026-07-16", "물가 상승 압력이 확대되어 기준금리를 인상")
    add(store, "2026-08-27", "가계부채 증가세와 물가 오름세를 점검")
    assert {d["doc_date"] for d in store.search("물가")} == {"2026-07-16", "2026-08-27"}
    assert [d["doc_date"] for d in store.search("물가", as_of="2026-08-01")] == ["2026-07-16"]
    assert store.search('") OR 1=1 --') == []            # 구문 문자는 버리고 낱말(OR, 1)만 검색 -> 일치 없음
    assert [d["doc_date"] for d in store.search('물가" OR "가계부채', as_of="2026-08-01")] == ["2026-07-16"]
    assert store.search("!!!") == []


def test_search_recent_orders_by_date_and_keeps_as_of(store):
    add(store, "2025-07-10", "기준금리 기준금리 기준금리 유지 결정")      # 낱말이 많아 관련도는 더 높다
    add(store, "2026-08-27", "기준금리 인상 결정")
    add(store, "2026-11-26", "기준금리 인상")
    assert [d["doc_date"] for d in store.search("기준금리", recent=True)] == ["2026-11-26", "2026-08-27", "2025-07-10"]
    assert [d["doc_date"] for d in store.search("기준금리", recent=True, limit=1)] == ["2026-11-26"]
    assert [d["doc_date"] for d in store.search("기준금리", recent=True, as_of="2026-11-26")] == ["2026-08-27", "2025-07-10"]
    assert store.search("없는낱말", recent=True) == []


def test_meetings_upsert_keeps_existing_url(store):
    store.add_meeting("2026-11-26", None, "t")
    store.add_meeting("2026-11-26", "https://www.bok.or.kr/fileSrc/x.pdf", "t")
    store.add_meeting("2026-11-26", None, "t")
    assert store.meetings()[0]["statement_url"].endswith("x.pdf")
    with pytest.raises(ValueError):
        store.add_meeting("20261126", None, "t")


class Resp:
    def __init__(self, text="", content=b"", status=200):
        self.text, self.content, self.status_code = text, content, status


def test_sync_skips_future_and_existing_and_survives_failures(store, monkeypatch):
    from datetime import date
    html = page(ROW.format(md="08월 27일(목)", cell=VIEW), ROW.format(md="11월 26일(목)", cell=VIEW))
    calls = []

    def http(url, **kw):
        calls.append(url)
        if "listYear" in url:
            if "pYear=2025" in url:
                raise requests.ConnectionError("down")
            return Resp(text=html)
        return Resp(content=b"%PDF-fake")

    monkeypatch.setattr(m, "pdf_text", lambda data: "기준금리 인상")
    stats = m.sync(store, [2025, 2026], http=http, sleep=lambda s: None, today=date(2026, 11, 25))
    assert stats == {"meetings": 2, "documents": 1, "failed": 1}
    assert sum("fileSrc" in u for u in calls) == 1          # 미래 회의(11/26)는 받지 않는다
    again = m.sync(store, [2026], http=http, sleep=lambda s: None, today=date(2026, 11, 25))
    assert again["documents"] == 0 and sum("fileSrc" in u for u in calls) == 1   # 재수집하지 않는다


def test_pdf_text_rejects_non_pdf():
    with pytest.raises(m.MeetingError):
        m.pdf_text(b"<html>not pdf</html>")


RSS = """﻿<?xml version="1.0" encoding="utf-8" ?><rss version="2.0"><channel><title>FRB</title>
<item><title>Federal Reserve issues FOMC statement</title>
<link><![CDATA[https://www.federalreserve.gov/newsevents/pressreleases/monetary20261104a.htm]]></link>
<description><![CDATA[<p>The Committee decided to maintain 3.50 percent.</p>]]></description>
<pubDate>Wed, 04 Nov 2026 19:00:00 GMT</pubDate></item>
<item><title>Other site</title><link>https://evil.example.com/a.htm</link><pubDate>Wed, 04 Nov 2026 19:00:00 GMT</pubDate></item>
<item><title>No date</title><link>https://www.federalreserve.gov/x.htm</link><pubDate>soon</pubDate></item>
</channel></rss>"""


class _Rss:
    status_code = 200
    content = RSS.encode("utf-8")           # 실제 서버처럼 BOM 이 붙은 바이트
    text = content.decode("iso-8859-1")     # requests 가 인코딩을 잘못 추정한 결과


def test_parse_fed_rss_keeps_only_valid_fed_items():
    out = m.parse_fed_rss(RSS)
    assert [(d["doc_id"], d["doc_date"]) for d in out] == [("FED_PRESS_monetary20261104a", "2026-11-04")]
    assert "<p>" not in out[0]["body"] and "3.50 percent" in out[0]["body"]
    with pytest.raises(m.MeetingError):
        m.parse_fed_rss("<rss><channel>")


def test_sync_fed_press_is_idempotent_and_separate_from_bok(store):
    def get(url, **kw):
        return _Rss()
    assert m.sync_fed_press(store, http=get) == {"documents": 1, "failed": 0}
    assert m.sync_fed_press(store, http=get) == {"documents": 0, "failed": 0}
    assert store.latest_before("2026-12-01") == []
    assert len(store.latest_before("2026-12-01", kind="fed_press")) == 1

    def down(url, **kw):
        raise requests.ConnectionError()
    assert m.sync_fed_press(store, http=down) == {"documents": 0, "failed": 1}
