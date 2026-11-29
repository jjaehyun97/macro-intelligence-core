"""최근 결정 배경(의결문 발췌), 다음 회의, 전문가 설문, 새로 조회 API."""
from datetime import date, datetime, timedelta, timezone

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


KST = timezone(timedelta(hours=9))
BIG = 1000          # 일일 상한을 따로 보지 않는 시험에서 쓰는 넉넉한 상한(모듈이 DB 하나를 같이 쓴다)


def test_refresh_runs_once_per_cooldown(db):
    calls, t = [], [1000.0]
    stored = pipeline.latest_records(db, limit=1)[0]

    def collector():
        calls.append(1)
        return {"collected": {"ok": 3, "total": 4}}

    c = client(db, refresh_runner=collector, refresh_cooldown=600, refresh_daily=BIG, clock=lambda: t[0])
    first = c.post("/v1/refresh").json()
    assert first["refresh"]["refreshed"] is True and first["refresh"]["reason"] == "ok" and first["refresh"]["scope"] == "collect"
    assert first["asOf"]["runId"] == stored["run_id"] and first["forecast"]["official"] is True     # 예측은 저장된 공식 기록 그대로다
    assert first["refresh"]["retryAfterSec"] == 600 and first["refresh"]["servedAt"].endswith("Z")
    assert first["refresh"]["dailyLimit"] == BIG and first["refresh"]["nextAllowedAt"]
    t[0] += 100
    second = c.post("/v1/refresh").json()
    assert second["refresh"] == {**second["refresh"], "refreshed": False, "reason": "cooldown", "retryAfterSec": 500}
    assert second["asOf"]["runId"] == stored["run_id"] and len(calls) == 1  # 간격 안에서는 다시 돌리지 않는다
    t[0] += 600
    third = c.post("/v1/refresh").json()
    assert third["refresh"]["reason"] == "ok" and len(calls) == 2
    assert third["refresh"]["dailyUsed"] == first["refresh"]["dailyUsed"] + 1


def test_refresh_never_runs_the_official_runner_or_stores_a_forecast(db):
    """새로 조회는 수집만 한다. 공식 실행기(runner)를 부르지 않고, 예측 기록 표에 한 줄도 더하지 않는다."""
    before = pipeline.latest_records(db, limit=50)
    official, collected = [], []
    c = client(db, runner=lambda: official.append(1), refresh_runner=lambda: collected.append(1) or {},
               refresh_cooldown=600, refresh_daily=BIG, clock=lambda: 7.0)
    body = c.post("/v1/refresh").json()
    assert body["refresh"]["reason"] == "ok" and collected == [1] and official == []
    assert pipeline.latest_records(db, limit=50) == before
    assert body["forecast"]["forecastId"] == before[0]["forecast_id"] and body["forecast"]["storedAt"] == before[0]["created_at"]
    only = client(db, runner=lambda: official.append(1)).post("/v1/refresh").json()   # 공식 실행기만 있으면 새로 조회는 돌지 않는다
    assert only["refresh"]["reason"] == "runner_unavailable" and official == []


def test_refresh_daily_cap_returns_429_with_next_allowed_time(db, monkeypatch):
    """간격은 지났는데 오늘 상한을 다 썼으면 429 와 다음 가능 시각. 간격 안의 요청은 전처럼 200 으로 최신 결과를 준다."""
    t, calls = [0.0], []
    wall = datetime(2026, 12, 1, 23, 0, tzinfo=KST)                     # 다음 날 0시(KST)까지 3600초
    kw = dict(today=lambda: "2026-12-01", now=lambda: wall, refresh_runner=lambda: calls.append(1) or {},
              refresh_cooldown=600, clock=lambda: t[0])
    c = client(db, refresh_daily=2, **kw)
    first = c.post("/v1/refresh").json()["refresh"]
    assert (first["dailyUsed"], first["dailyLimit"], first["retryAfterSec"]) == (1, 2, 600)
    assert first["nextAllowedAt"] == "2026-12-01T23:10:00+09:00"
    t[0] += 600
    second = c.post("/v1/refresh").json()["refresh"]
    assert second["reason"] == "ok" and second["dailyUsed"] == 2 and second["retryAfterSec"] == 3600      # 상한에 닿으면 자정까지
    assert second["nextAllowedAt"] == "2026-12-02T00:00:00+09:00"
    inside = c.post("/v1/refresh")                                       # 간격 안: 화면의 두 번째 POST 는 계속 200
    assert inside.status_code == 200 and inside.json()["refresh"]["reason"] == "cooldown" and inside.json()["refresh"]["retryAfterSec"] == 3600
    t[0] += 600
    res = c.post("/v1/refresh")
    assert res.status_code == 429 and res.headers["retry-after"] == "3600" and res.headers["cache-control"] == "no-store"
    assert res.json()["detail"] == {"error": "refresh_daily_limit", "message": res.json()["detail"]["message"], "retryAfterSec": 3600,
                                    "nextAllowedAt": "2026-12-02T00:00:00+09:00", "dailyLimit": 2, "dailyUsed": 2}
    assert len(calls) == 2 and "forecast" not in res.json()
    st = c.get("/v1/refresh/status").json()
    assert st["retryAfterSec"] == 3600 and st["dailyUsed"] == 2 and st["running"] is False
    # 프로세스가 다시 떠도 횟수는 DB 에 남는다
    assert client(db, refresh_daily=2, **kw).post("/v1/refresh").status_code == 429
    # 날짜(KST)가 바뀌면 다시 된다
    nxt = client(db, refresh_daily=2, **{**kw, "today": lambda: "2026-12-02", "now": lambda: wall + timedelta(hours=2)})
    assert nxt.post("/v1/refresh").json()["refresh"]["dailyUsed"] == 1 and len(calls) == 3
    # 상한은 환경변수로 정한다. 0·형식 오류는 기본값으로 돌아간다(설정 실수로 한도가 풀리지 않게)
    for raw, want in (("3", 3), ("0", api.REFRESH_DAILY_DEFAULT), ("many", api.REFRESH_DAILY_DEFAULT)):
        monkeypatch.setenv("MACRO_REFRESH_DAILY", raw)
        assert client(db, **{**kw, "today": lambda: "2026-12-03"}).get("/v1/refresh/status").json()["dailyLimit"] == want
    assert api.REFRESH_DAILY_DEFAULT == 6


def test_refresh_cap_fails_closed_when_the_counter_is_unreadable(db, monkeypatch):
    import sqlite3
    calls = []

    def locked(self, day, scope, key):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(api.guard.UsageCounter, "count", locked)
    c = client(db, today=lambda: "2026-12-05", refresh_runner=lambda: calls.append(1) or {}, refresh_daily=5, clock=lambda: 1.0)
    res = c.post("/v1/refresh")
    assert res.status_code == 429 and calls == [] and "locked" not in res.text
    monkeypatch.undo()

    def cannot_write(self, day, scope, key, limit):                     # 읽기는 되는데 횟수를 올리지 못하는 경우
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(api.guard.UsageCounter, "hit", cannot_write)
    c = client(db, today=lambda: "2026-12-06", refresh_runner=lambda: calls.append(1) or {}, refresh_daily=5, clock=lambda: 1.0)
    res = c.post("/v1/refresh")
    assert res.status_code == 429 and calls == [] and "readonly" not in res.text
    assert res.json()["detail"]["retryAfterSec"] >= 1 and res.headers["retry-after"] == str(res.json()["detail"]["retryAfterSec"])
    assert c.get("/v1/refresh/status").json()["running"] is False       # 시작하지 않았으므로 도는 중으로 남지 않는다


def test_refresh_without_runner_or_on_failure_serves_latest(db):
    stored = pipeline.latest_records(db, limit=1)[0]["run_id"]
    none = client(db).post("/v1/refresh").json()
    assert none["refresh"]["refreshed"] is False and none["refresh"]["reason"] == "runner_unavailable"
    assert none["asOf"]["runId"] == stored and none["refresh"]["retryAfterSec"] == 0

    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("secret detail")

    c = client(db, refresh_runner=boom, refresh_cooldown=600, refresh_daily=BIG, clock=lambda: 5.0)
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

    def collector():
        calls.append(1)
        return {"collected": {"ok": 1, "total": 1}}

    c = client(db, refresh_runner=collector, refresh_cooldown=600, refresh_daily=BIG, clock=lambda: 50.0, spawn=pending.append)
    idle = c.get("/v1/refresh/status").json()
    assert idle == {**idle, "running": False, "lastReason": None, "finishedAt": None, "retryAfterSec": 0, "nextAllowedAt": None,
                    "dailyLimit": BIG}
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
    assert after["refresh"]["reason"] == "cooldown" and after["asOf"]["runId"] == rec["run_id"] and calls == [1]
    import sqlite3
    with sqlite3.connect(db) as conn:                                              # 감사 기록에는 범위와 건수만 남는다
        event, ref, detail = conn.execute("SELECT event, ref, detail FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    assert event == "refresh" and ref is None and '"scope": "collect"' in detail and '"total": 1' in detail


def test_refresh_background_failure_keeps_latest_and_hides_error(db):
    stored = pipeline.latest_records(db, limit=1)[0]["run_id"]
    pending = []

    def boom():
        raise RuntimeError("secret-token-abc")

    c = client(db, refresh_runner=boom, refresh_cooldown=600, refresh_daily=BIG, clock=lambda: 5.0, spawn=pending.append)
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
