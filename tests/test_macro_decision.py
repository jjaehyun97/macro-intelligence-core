"""최근 결정 배경(의결문 발췌), 다음 회의, 전문가 설문, 새로 조회 API."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from macro import api, export, meetings, newsfeed, pipeline, views
from macro.store import ObservationStore
from macro.tests.test_macro_api import NOW, seed

STATEMENT = """2026년 11월 26일 공보
□ 2026년 11월 26일 금융통화위원회는 (붙임 참조)
(붙임)
통화정책방향
□ 금융통화위원회는 다음 통화정책방향 결정시까지 한국은행 기준금리를 현재의
3.00% 수준에서 3.25%로 상향 조정하여 통화정책을 운용하기로 하였다. 국내경
제는 성장세가 강화되었다.
□ 세계경제는 양호
한 성장세를 지속하였다.
□ 국내경제는 높은 성장세를 지속하였다. 취업자수도
서비스업을 중심으로 늘었다.
□ 물가를 보면 근원물가 상승률은 전망치(2.5%)
를 상회하였다.
□ 금융·외환시장에서는 변동성이 확대되었다.
□ 금융통화위원회는 앞으로 물가·경기 흐름을 점검하면서 추가 인상의 시기 등을 결정해 나갈 것이다.
□ 금번 기준금리 인상 결정에 대해 금융통화위원 5명은 찬성하였으며, 황건일 위
원과 이수형 위원은 3.00%로 유지하는 것이 바람직하다는 의견을 나타냈다.
(별첨)
□ 금번 회의에서 제시한 전망은 다음과 같음
주: 1) 2026.8월에 제시된 6개월 후 기준금리 전망.
 3.50% 6개, 3.25% 10개, 3.00% 5개
주: 2) 2026.11월에 제시된 6개월 후 기준금리 전망.
 3.75% 7개, 3.50% 8개, 3.25% 6개
□ 제시주기는 연 4회
"""


# ── meetings.statement_brief
def test_statement_brief_splits_topics_and_joins_wrapped_lines():
    b = meetings.statement_brief(STATEMENT)
    s = b["sections"]
    assert set(s) == {"decision", "global", "domestic", "inflation", "financial", "outlook", "vote"}
    assert "현재의 3.00% 수준" in s["decision"] and "국내경제는 성장세가" in s["decision"]      # 낱말 중간은 붙이고 숫자 앞은 띄운다
    assert s["global"] == "세계경제는 양호한 성장세를 지속하였다."
    assert "취업자수도 서비스업" in s["domestic"]                                               # 조사로 끝난 줄은 띄운다
    assert "전망치(2.5%)를 상회" in s["inflation"]                                              # 괄호 뒤 조사는 붙인다
    assert "황건일 위원과 이수형 위원" in s["vote"]
    assert b["rate_path"] == [{"rate": 3.75, "count": 7}, {"rate": 3.5, "count": 8}, {"rate": 3.25, "count": 6}]   # 마지막 주(금번)


def test_statement_brief_without_markers_or_rate_path():
    b = meetings.statement_brief("□ 국내경제는 좋다.\n□ 알 수 없는 문단")
    assert b == {"sections": {"domestic": "국내경제는 좋다."}, "rate_path": None}
    assert meetings.statement_brief("") == {"sections": {}, "rate_path": None}
    assert meetings.statement_brief("물가 오름세를 점검하며 기준금리를 유지") == {"sections": {}, "rate_path": None}


def test_statement_brief_caps_section_length_and_keeps_first_match():
    b = meetings.statement_brief("□ 국내경제는 " + "가" * 3000 + "\n□ 국내경제는 두 번째")
    assert len(b["sections"]["domestic"]) == 1500 and not b["sections"]["domestic"].endswith("두 번째")


# ── views
@pytest.fixture(scope="module")
def db(tmp_path_factory):
    """11-26 회의에서 3.00 -> 3.25 로 오른 뒤(11-27 값까지 있음)의 상태."""
    path = tmp_path_factory.mktemp("decision") / "d.sqlite3"
    seed(path)
    obs, docs = ObservationStore(path), meetings.DocStore(path)
    for d, v in (("2026-11-25", 3.0), ("2026-11-26", 3.25), ("2026-11-27", 3.25)):
        obs.add({"indicator": "KR_BASE_RATE", "period": d, "vintage": d, "value": v, "source": "ecos", "retrieved_at": "t"})
    docs.add_document(doc_id="BOK_STMT_20261126", kind="bok_statement", doc_date="2026-11-26", title="결정문",
                      source_url="https://www.bok.or.kr/fileSrc/b.pdf", body=STATEMENT, retrieved_at="t")
    pipeline.run(path, now=NOW + timedelta(days=3))
    newsfeed.NewsStore(path).add([
        {"title": "19명 전문가 중 18명 11월 금통위서 인상 전망", "url": "https://news.google.com/rss/articles/s1",
         "source": "인포맥스", "published": "2026-11-20", "query": "q"},
        {"title": "한은, 기준금리 3.25%로 인상", "url": "https://news.google.com/rss/articles/n1",
         "source": "매체", "published": "2026-11-26", "query": "q"}], "t")
    return path


def test_latest_decision_has_outcome_and_statement_sections(db):
    d = views.latest_decision(ObservationStore(db), meetings.DocStore(db), "2026-11-28")
    assert d["meetingDate"] == "2026-11-26" and d["label"] == "up" and d["labelKo"] == "인상"
    assert d["changeBp"] == 25 and d["rateBefore"] == 3.0 and d["rateAfter"] == 3.25 and d["status"] == "confirmed"
    assert d["statementUrl"] == "https://www.bok.or.kr/fileSrc/b.pdf"
    assert d["summary"].startswith("금융통화위원회는 다음 통화정책방향") and "5명은 찬성" in d["vote"]
    assert [s["topic"] for s in d["sections"]] == ["domestic", "inflation", "financial", "global", "outlook"]
    assert d["ratePath"][0] == {"rate": 3.75, "count": 7}


def test_latest_decision_provisional_then_falls_back_to_previous_meeting(db):
    obs, docs = ObservationStore(db), meetings.DocStore(db)
    assert views.latest_decision(obs, docs, "2026-11-26")["status"] == "provisional"      # 다음 날 값이 아직 없다
    before = views.latest_decision(obs, docs, "2026-11-25")                               # 회의 전: 직전 회의(10-22 동결)
    assert before["meetingDate"] == "2026-10-22" and before["label"] == "hold" and before["sections"] == []
    assert before["summary"] is None and before["ratePath"] is None                       # 형식이 다른 의결문이어도 죽지 않는다
    assert views.latest_decision(obs, docs, "2020-01-01") is None


def test_next_meeting_view_with_and_without_date():
    rec = {"probs": {"cut": 0.0026, "hold": 0.6051, "hike": 0.3923}, "meeting_date": None, "model_version": "m"}
    v = views.next_meeting_view(rec)
    assert v["date"] is None and v["note"] and v["top"] == "hold" and v["topKo"] == "동결"
    assert sum(v["probs"].values()) == 100 and v["probs"]["up"] == 39
    dated = views.next_meeting_view({**rec, "meeting_date": "2027-01-14"})
    assert dated["date"] == "2027-01-14" and dated["note"] is None


def test_expert_view_none_cases_and_shape(db):
    items = newsfeed.NewsStore(db).items()
    assert views.expert_view(items, None) is None and views.expert_view([], "2026-11-26") is None
    e = views.expert_view(items, "2026-11-26")
    assert e["top"] == "up" and e["agree"] is True and len(e["surveys"]) == 1
    s = e["surveys"][0]
    assert s["sharePct"] == 94.7 and s["n"] == 19 and s["url"].startswith("https://") and s["label"] == "up"


def test_dashboard_carries_new_blocks_and_stays_compatible(db):
    rec = pipeline.latest_records(db, limit=1)[0]
    plain = views.dashboard(rec)
    assert plain["latestDecision"] is None and plain["expertViews"] is None and plain["news"] == []
    assert plain["nextMeeting"]["probs"] == plain["forecast"]["probs"]
    full = views.dashboard(rec, obs=ObservationStore(db), docs=meetings.DocStore(db),
                           news=newsfeed.NewsStore(db).items(), today="2026-11-28")
    assert full["latestDecision"]["labelKo"] == "인상"
    assert full["expertViews"]["meetingDate"] == "2026-11-26"          # 다음 회의 설문이 없으면 방금 끝난 회의 것
    assert [d["date"] for d in full["news"]] == ["2026-11-26", "2026-11-20"]


def test_export_includes_new_blocks(db):
    out = export.build(db, backtest_path=db.parent / "none.json", today="2026-11-28")
    assert out["latestDecision"]["meetingDate"] == "2026-11-26" and out["news"] and out["nextMeeting"]["top"]


# ── API
def client(db, **kw):
    kw.setdefault("today", lambda: "2026-11-28")
    kw.setdefault("backtest_path", db.parent / "none.json")
    return TestClient(api.create_app(db_path=db, **kw))


def test_dashboard_and_news_endpoints(db):
    c = client(db)
    body = c.get("/v1/dashboard/KR").json()
    assert body["latestDecision"]["changeBp"] == 25 and body["expertViews"]["surveys"]
    news = c.get("/v1/news").json()
    assert news["count"] == 2 and news["days"][0]["date"] == "2026-11-26"
    assert c.get("/v1/news?days=1").json()["count"] == 0
    assert c.get("/v1/news?days=0").status_code == 422 and c.get("/v1/news?days=999").status_code == 422


def test_refresh_runs_once_per_cooldown(db):
    calls, t = [], [1000.0]
    rec = pipeline.latest_records(db, limit=1)[0]

    def runner():
        calls.append(1)
        return {"record": {**rec, "run_id": f"run-{len(calls)}"}, "stored": False, "alerts": []}

    c = client(db, runner=runner, refresh_cooldown=600, clock=lambda: t[0])
    first = c.post("/v1/refresh").json()
    assert first["refresh"]["refreshed"] is True and first["refresh"]["reason"] == "ok" and first["asOf"]["runId"] == "run-1"
    assert first["refresh"]["retryAfterSec"] == 600 and first["refresh"]["servedAt"].endswith("Z")
    t[0] += 100
    second = c.post("/v1/refresh").json()
    assert second["refresh"] == {**second["refresh"], "refreshed": False, "reason": "cooldown", "retryAfterSec": 500}
    assert second["asOf"]["runId"] == "run-1" and len(calls) == 1          # 간격 안에서는 방금 결과를 그대로 준다
    t[0] += 600
    assert c.post("/v1/refresh").json()["asOf"]["runId"] == "run-2" and len(calls) == 2


def test_refresh_without_runner_or_on_failure_serves_latest(db):
    stored = pipeline.latest_records(db, limit=1)[0]["run_id"]
    none = client(db).post("/v1/refresh").json()
    assert none["refresh"]["refreshed"] is False and none["refresh"]["reason"] == "runner_unavailable"
    assert none["asOf"]["runId"] == stored and none["refresh"]["retryAfterSec"] == 0

    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("secret detail")

    c = client(db, runner=boom, refresh_cooldown=600, clock=lambda: 5.0)
    res = c.post("/v1/refresh")
    assert res.status_code == 200 and res.json()["refresh"]["reason"] == "run_failed" and "secret" not in res.text
    assert c.post("/v1/refresh").json()["refresh"]["reason"] == "cooldown" and len(calls) == 1   # 실패해도 간격을 지킨다
    assert res.headers["cache-control"] == "no-store"


def test_refresh_is_post_only(db):
    assert client(db).get("/v1/refresh").status_code == 405


def test_refresh_in_background_reports_started_running_then_status(db):
    """운영 구성(spawn 있음): 바로 답하고, 도는 중에는 다시 시작하지 않으며, 끝나면 status 와 dashboard 에 반영된다."""
    rec = pipeline.latest_records(db, limit=1)[0]
    pending, calls = [], []

    def runner():
        calls.append(1)
        return {"record": {**rec, "run_id": "run-bg"}, "stored": False, "alerts": []}

    c = client(db, runner=runner, refresh_cooldown=600, clock=lambda: 50.0, spawn=pending.append)
    assert c.get("/v1/refresh/status").json() == {"running": False, "lastReason": None, "finishedAt": None, "retryAfterSec": 0}
    first = c.post("/v1/refresh").json()
    assert first["refresh"]["reason"] == "started" and first["refresh"]["running"] is True and first["refresh"]["refreshed"] is False
    assert first["asOf"]["runId"] == rec["run_id"] and calls == []                 # 아직 안 돌았다: 저장된 최신 결과를 준다
    again = c.post("/v1/refresh").json()["refresh"]
    assert again["reason"] == "running" and again["running"] is True and len(pending) == 1   # 중복 실행 없음
    assert c.get("/v1/refresh/status").json()["running"] is True
    pending.pop()()                                                                 # 백그라운드 작업 완료
    st = c.get("/v1/refresh/status").json()
    assert st["running"] is False and st["lastReason"] == "ok" and st["finishedAt"].endswith("Z") and st["retryAfterSec"] == 600
    after = c.post("/v1/refresh").json()
    assert after["refresh"]["reason"] == "cooldown" and after["asOf"]["runId"] == "run-bg" and calls == [1]


def test_refresh_background_failure_keeps_latest_and_hides_error(db):
    stored = pipeline.latest_records(db, limit=1)[0]["run_id"]
    pending = []

    def boom():
        raise RuntimeError("secret-token-abc")

    c = client(db, runner=boom, refresh_cooldown=600, clock=lambda: 5.0, spawn=pending.append)
    assert c.post("/v1/refresh").json()["refresh"]["reason"] == "started"
    pending.pop()()                                                                 # 예외가 밖으로 새지 않는다
    st = c.get("/v1/refresh/status")
    assert st.json()["lastReason"] == "run_failed" and st.json()["running"] is False and "secret" not in st.text
    res = c.post("/v1/refresh")
    assert res.json()["refresh"]["reason"] == "cooldown" and res.json()["asOf"]["runId"] == stored and "secret" not in res.text
    assert c.post("/v1/refresh/status").status_code == 405


def test_dashboard_carries_real_policy_items_when_stored(db):
    """화면 묶음: 저장된 것이 없으면 None, 있으면 60일 안의 분류된 항목만 싣는다."""
    from macro import policyfeed
    assert client(db).get("/v1/dashboard/KR").json()["policies"] is None
    policyfeed.PolicyStore(db).add([
        {"title": "긴급 시장상황점검회의 개최", "url": "https://www.moef.go.kr/a", "source": "기획재정부",
         "area": "금융시장·외환", "published": "2026-11-22"},
        {"title": "아주 오래된 예산 발표", "url": "https://www.moef.go.kr/old", "source": "기획재정부",
         "area": "재정·세제", "published": "2026-01-02"},
        {"title": "분류 안 됨", "url": "https://www.moef.go.kr/n", "source": "기획재정부", "area": "", "published": "2026-11-23"}], "t")
    pol = client(db).get("/v1/dashboard/KR").json()["policies"]
    assert pol["count"] == 1 and pol["areas"][0]["area"] == "금융시장·외환" and pol["asOf"] == "2026-11-28"
    assert pol["areas"][0]["items"][0]["url"] == "https://www.moef.go.kr/a"
