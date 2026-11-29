"""정책 진단(diagnosis): 사실 목록, LLM 응답 수치 검증, 재시도, 저장, API 연결."""
import json

import pytest
from fastapi.testclient import TestClient

from macro import api, diagnosis as dg
from macro.tests.test_macro_api import NOW, TODAY, seed

FACTS = [
    {"id": "rate.KR", "label": "한국 정책금리", "value": 3.25, "unit": "%", "period": "2026-11-26"},
    {"id": "inflation.KR", "label": "한국 소비자물가 상승률", "value": 2.82, "unit": "%", "period": "2026-10"},
    {"id": "hh.aptSeoulYoy", "label": "서울 아파트 매매가격지수(전년 대비)", "value": 14.1, "unit": "%", "period": "2026-10"},
    {"id": "hh12m.mortgageRate", "label": "주택담보대출 금리 1년 전 대비 변화", "value": 1.0, "unit": "%p", "period": "2026-10"},
]
POLICIES = [{"title": "긴급 시장상황점검회의 개최", "url": "https://www.moef.go.kr/a", "source": "기획재정부", "published": "2026-11-22"}]
STATEMENT = {"decision": "기준금리를 3.00% 수준에서 3.25%로 상향 조정하였다."}


def answer(**over):
    base = {
        "regime": "긴축 속 자산 과열",
        "headline": "기준금리는 3.25%로 올랐고 서울 아파트값은 전년 대비 14.1% 올랐습니다.",
        "causes": [{"title": "집값 상승", "body": "서울 아파트값이 14.1% 올랐습니다.", "evidence": ["hh.aptSeoulYoy"]},
                   {"title": "물가", "body": "물가 상승률은 2.82%입니다.", "evidence": []}],
        "assessments": [{"title": "금리 인상", "body": "기준금리를 3.00%에서 3.25%로 올렸습니다.", "evidence": ["rate.KR"], "policies": ["P1"]}],
        "prescriptions": [{"who": "가계", "action": "상환 계획을 다시 점검합니다.", "why": "대출 금리가 1년 전보다 1.0%p 올랐습니다.",
                           "evidence": ["hh12m.mortgageRate"]}],
    }
    return json.dumps({**base, **over}, ensure_ascii=False)


def check(raw):
    return dg.validate(raw, FACTS, statement=STATEMENT, policies=POLICIES)


def test_valid_answer_keeps_items_and_links_numbers_to_facts():
    d = check("설명 " + answer() + " 끝")
    assert d["regime"] == "긴축 속 자산 과열" and d["dropped"] == 0
    assert set(d["headlineEvidence"]) == {"rate.KR", "hh.aptSeoulYoy"}
    assert d["causes"][1]["evidence"] == ["inflation.KR"]                       # 숫자가 가리키는 fact 를 근거로 채운다
    assert d["assessments"][0]["policies"] == [{"title": "긴급 시장상황점검회의 개최", "url": "https://www.moef.go.kr/a",
                                                 "date": "2026-11-22", "source": "기획재정부"}]
    assert d["assessments"][0]["evidence"] == ["rate.KR"]                        # 3.00 은 의결문에 나온 숫자라 허용
    assert {f["id"] for f in d["facts"]} == {"rate.KR", "hh.aptSeoulYoy", "inflation.KR", "hh12m.mortgageRate"}


@pytest.mark.parametrize("bad", [
    {"title": "지어낸 수치", "body": "가계부채가 9.9% 늘었습니다.", "evidence": ["rate.KR"]},
    {"title": "없는 근거", "body": "물가가 오릅니다.", "evidence": ["made.up"]},
    {"title": "근거 없음", "body": "심리가 나빠졌습니다.", "evidence": []},
    {"title": "", "body": "제목 없음", "evidence": ["rate.KR"]},
    {"title": "형식 오류", "body": "x", "evidence": "rate.KR"},
    "문자열",
])
def test_bad_items_are_dropped_not_fixed(bad):
    good = {"title": "집값 상승", "body": "서울 아파트값이 14.1% 올랐습니다.", "evidence": ["hh.aptSeoulYoy"]}
    d = check(answer(causes=[bad, good]))
    assert [c["title"] for c in d["causes"]] == ["집값 상승"] and d["dropped"] == 1


def test_whole_answer_rejected_when_summary_or_all_causes_fail():
    for raw in ("no json", "{bad json}", "[1, 2]", answer(headline="성장률이 7.7%입니다."), answer(headline=""), answer(regime=None),
                answer(causes=[]), answer(causes=[{"title": "x", "body": "8.8% 상승", "evidence": ["rate.KR"]}])):
        with pytest.raises(dg.DiagnosisError):
            check(raw)


def test_prescription_and_policy_reference_rules():
    d = check(answer(
        prescriptions=[{"who": "외계인", "action": "a", "why": "b", "evidence": ["rate.KR"]},
                       {"who": "정부", "action": "점검을 강화합니다.", "why": "금리가 3.25%입니다.", "evidence": []}],
        assessments=[{"title": "없는 번호", "body": "b", "evidence": ["rate.KR"], "policies": ["P9"]},
                     {"title": "형식이 틀린 인용", "body": "b", "evidence": ["rate.KR"], "policies": "P1"}]))
    assert [p["who"] for p in d["prescriptions"]] == ["정부"] and d["prescriptions"][0]["evidence"] == ["rate.KR"]
    assert [a["title"] for a in d["assessments"]] == ["형식이 틀린 인용"] and d["assessments"][0]["policies"] == [] and d["dropped"] == 2
    many = [{"title": "원인 " + "가나다라마바사아자"[i], "body": "금리는 3.25%입니다.", "evidence": ["rate.KR"]} for i in range(9)]
    assert len(check(answer(causes=many))["causes"]) == dg.LIMITS["causes"]
    assert len(check(answer(headline="가" * 2000))["headline"]) == 600


def test_numbers_must_match_the_fact_value_as_written():
    assert dg._same("3.25", 3.25) and dg._same("3.3", 3.25) is False and dg._same("14.1", 14.1) and dg._same("0.9", -0.9)
    assert not dg._same("3", 3.25) and not dg._same("14", 14.1) and not dg._same("1", 0.98)     # 정수로 뭉개 쓴 값은 인정하지 않는다
    assert dg._same("75", 75) and dg._same("1", 1.0) and dg._same("4916", 4915.68) and dg._same("1343", 1342.7)
    d = check(answer(causes=[{"title": "1년 사이의 변화", "body": "집값이 14.1% 올랐습니다.", "evidence": []},
                             {"title": "뭉갠 수치", "body": "집값이 약 14% 올랐습니다.", "evidence": ["hh.aptSeoulYoy"]}]))
    assert len(d["causes"]) == 1 and d["causes"][0]["evidence"] == ["hh.aptSeoulYoy"]   # "1년"의 1 은 이름에 나온 숫자라 허용, 14 는 탈락


def test_generate_retries_with_error_feedback_then_gives_up():
    calls = []

    def llm(system, user):
        calls.append(user)
        return answer(headline="성장률이 7.7%입니다.") if len(calls) == 1 else answer()

    out = dg.generate(llm, FACTS, statement=STATEMENT, policies=POLICIES)
    assert out["regime"] and len(calls) == 2 and "근거 없는 수치: 7.7" in calls[1] and "P1 | 2026-11-22" in calls[0]
    assert "rate.KR | 한국 정책금리 | 3.25% | 2026-11-26" in calls[0]
    with pytest.raises(dg.DiagnosisError):
        dg.generate(lambda s, u: "nothing", FACTS)
    with pytest.raises(dg.DiagnosisError):
        dg.generate(lambda s, u: answer(), [])


def test_facts_from_real_bundle_and_record():
    real = {"world": {"countries": [
                {"code": "KR", "name": "한국", "policyRate": {"value": 3.25, "period": "2026-11-26", "change12mBp": 75},
                 "inflation": {"value": 2.82, "unit": "%", "period": "2026-10"}, "growth": None, "unemployment": None},
                {"code": "VN", "name": "베트남", "policyRate": None, "inflation": {"value": 3.3, "unit": "%", "period": "2025"}}]},
            "stress": {"domestic": [{"id": "USDKRW", "label": "원/달러 환율", "value": 1342.7, "unit": "원", "period": "2026-11-27", "z": -0.9}], "global": []},
            "household": {"indicators": [{"key": "ccsi", "name": "소비자심리지수", "value": 103.1, "unit": "지수", "period": "2026-11", "change12m": None}]},
            "markets": {"assets": [{"id": "KR_KOSPI", "name": "코스피", "value": 4915.68, "unit": "지수", "period": "2026-11-27", "mode": "pct",
                                    "change": {"m3": -27.59, "y1": None}},
                                   {"id": "VIX", "name": "VIX", "value": 26.8, "unit": "지수", "period": "2026-11-26", "mode": "pct", "change": {}}]}}
    f = {x["id"]: x for x in dg.facts(real, {"probs": {"hold": 0.61, "hike": 0.39, "cut": 0.0}, "meeting_date": "2027-01-14"})}
    assert f["prob.hold"]["value"] == 61 and f["rate12m.KR"]["value"] == 75 and f["inflation.KR"]["value"] == 2.82
    assert f["z.USDKRW"]["value"] == -0.9 and f["mkt.KR_KOSPI.m3"]["value"] == -27.59
    assert not any(k.startswith(("rate.VN", "inflation.VN", "mkt.VIX", "hh12m.", "mkt.KR_KOSPI.y1")) for k in f)
    assert dg.facts({}, None) == []


def test_store_keeps_one_per_day_and_serves_latest_before(tmp_path):
    store = dg.DiagnosisStore(tmp_path / "d.sqlite3")
    assert store.latest("2026-11-29") is None
    store.save("2026-11-28", {"regime": "a"}, "m1", "t1")
    store.save("2026-11-28", {"regime": "b"}, "m2", "t2")
    store.save("2026-11-30", {"regime": "c"}, None, "t3")
    got = store.latest("2026-11-29")
    assert (got["regime"], got["asOf"], got["model"], got["createdAt"]) == ("b", "2026-11-28", "m2", "t2") and "의견" in got["note"]
    assert store.latest("2026-11-01") is None
    with pytest.raises(ValueError):
        store.save("내일", {}, None, "t")
    assert dg.run(tmp_path / "d.sqlite3", {}, None, None, as_of="2026-11-29") is None      # LLM 없으면 만들지 않는다


def test_dashboard_carries_real_bundle_and_stored_diagnosis(tmp_path):
    db = tmp_path / "t.sqlite3"
    seed(db)
    api.pipeline.run(db, now=NOW)
    client = TestClient(api.create_app(db_path=db, today=lambda: TODAY, backtest_path=tmp_path / "none.json"))
    real = client.get("/v1/dashboard/KR").json()["real"]
    assert set(real) == {"world", "markets", "household", "stress", "sectors", "targets", "transmission", "scenarios",
                         "diagnosis", "learning", "policy"} and real["diagnosis"] is None and real["learning"] is None
    assert real["world"]["countries"][0]["code"] == "KR" and real["world"]["countries"][0]["policyRate"]["value"] > 0

    rec = api.pipeline.latest_records(db, limit=1)[0]
    today = TODAY
    fact_list = dg.facts(api.build_real(db, today), rec)
    rate = next(f for f in fact_list if f["id"] == "rate.KR")
    raw = json.dumps({"regime": "점검", "headline": f"기준금리는 {rate['value']}%입니다.",
                      "causes": [{"title": "금리", "body": f"기준금리 {rate['value']}%", "evidence": ["rate.KR"]}]}, ensure_ascii=False)
    assert api.write_diagnosis(db, rec, lambda s, u: raw, "test-model", today) is True
    diag = client.get("/v1/dashboard/KR").json()["real"]["diagnosis"]
    assert diag["regime"] == "점검" and diag["model"] == "test-model" and diag["causes"][0]["evidence"] == ["rate.KR"]
    assert api.write_diagnosis(db, rec, lambda s, u: "엉뚱한 답", "m", today) is False           # 실패해도 이전 진단이 남는다
    assert api.write_diagnosis(db, rec, None, None, today) is False
    calls = []

    def flaky(system, user):                       # 첫 호출은 시간 초과, 두 번째는 성공
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("LLM 호출 실패(Timeout)")
        return raw.replace("점검", "재시도")

    assert api.write_diagnosis(db, rec, flaky, "m2", today) is True and len(calls) == 2

    def down(system, user):
        calls.append(1)
        raise RuntimeError("LLM 호출 실패(HTTP 503)")

    assert api.write_diagnosis(db, rec, down, "m3", today) is False and len(calls) == 2 + api.DIAGNOSIS_TRIES
    assert client.get("/v1/dashboard/KR").json()["real"]["diagnosis"]["regime"] == "재시도"


# ── 진단이 인용하는 모형 확률은 그날 저장된 예측의 것이어야 한다
def test_prob_pct_matches_the_dashboard_rounding():
    from macro import views
    probs = {"cut": 0.005, "hold": 0.605, "hike": 0.39}                 # 각각 반올림하면 합이 100 이 안 되는 경우
    assert dg.prob_pct(probs) == {k: views.to_pct(probs)[k] for k in ("hold", "hike", "cut")} and sum(dg.prob_pct(probs).values()) == 100
    shuffled = {"hike": 0.39, "hold": 0.605, "cut": 0.005}              # DB 에서 읽은 기록은 키 순서가 다르다. 결과는 같아야 한다
    assert views.to_pct(shuffled) == views.to_pct(probs) == views.to_pct(dict(sorted(probs.items())))
    assert dg.prob_pct({"hold": 0.7}) == {"hold": 70} and dg.prob_pct({}) == {} and dg.prob_pct({"hold": "x", "hike": True}) == {}
    assert dg.prob_pct({"cut": 0.0, "hold": 0.0, "hike": 0.0}) == {"hold": 0, "hike": 0, "cut": 0}     # 합이 0 이어도 오류 없이


def test_consistent_compares_cited_probs_with_the_stored_forecast():
    rec = {"probs": {"cut": 0.0026, "hold": 0.6061, "hike": 0.3913}}
    cites = lambda **kv: {"facts": [{"id": f"prob.{k}", "value": v} for k, v in kv.items()] + [{"id": "rate.KR", "value": 3.25}]}
    assert dg.cited_probs(cites(hold=61, hike=39)) == {"hold": 61, "hike": 39}
    assert dg.consistent(cites(hold=61, hike=39), rec) is True
    assert dg.consistent(cites(hold=72, hike=28), rec) is False        # 저장되지 않은 실행의 확률을 인용한 진단
    assert dg.consistent(cites(hold=61), None) is False and dg.consistent(cites(hold=61), {"probs": {}}) is False
    assert dg.consistent({"facts": [{"id": "rate.KR", "value": 3.25}]}, None) is True      # 확률을 인용하지 않았으면 대조할 것이 없다
    assert dg.consistent({}, rec) is True and dg.consistent({"facts": None}, rec) is True
    odd = {"probs": {"cut": 0.004, "hold": 0.603, "hike": 0.393}}       # 화면식(합 100)은 인하 1%, 옛 진단식(값마다 반올림)은 인하 0%
    assert dg.prob_pct(odd["probs"]) == {"hold": 60, "hike": 39, "cut": 1} and round(0.004 * 100) == 0
    assert dg.consistent(cites(cut=1, hold=60), odd) is True and dg.consistent(cites(cut=0, hold=60), odd) is True
    assert dg.consistent(cites(cut=2), odd) is False and dg.consistent(cites(cut=1, hold=61), odd) is False


def hawkish(system, user):
    import json as _json
    fid = "KR_CPI.yoy" if "'inflation'" in system else _json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
    return _json.dumps({"direction": "HAWKISH", "strength": 0.9, "trend": "STABLE", "key_drivers": [{"feature_id": fid, "value": 0}],
                        "rationale": "입력 지표에 근거한 판단"}, ensure_ascii=False)


def citing_llm(seen):
    """사실 목록에서 동결 확률을 읽어 요약에 그대로 쓰는 진단 LLM."""
    def llm(system, user):
        line = next(ln for ln in user.splitlines() if ln.startswith("prob.hold |"))
        hold = line.split("|")[2].strip()
        seen.append(hold)
        return json.dumps({"regime": "점검", "headline": f"모형상 다음 회의 동결 확률은 {hold}입니다.",
                           "causes": [{"title": "모형 확률", "body": f"동결 확률 {hold}", "evidence": ["prob.hold"]}]}, ensure_ascii=False)
    return llm


def test_diagnosis_cites_the_stored_forecast_even_when_a_later_run_would_differ(tmp_path, caplog):
    """2026-11-29 운영 사례의 재현: 그날 저장분은 규칙 신호, 뒤의 실행은 LLM 신호. 진단은 저장분의 확률만 인용해야 한다."""
    from datetime import timedelta
    from macro import pipeline, views
    db = tmp_path / "c.sqlite3"
    seed(db)
    stored = pipeline.run(db, now=NOW)["record"]                                    # 그날의 공식 예측(규칙 신호)
    later = pipeline.run(db, now=NOW + timedelta(hours=12), llm=hawkish, llm_model="m", k=1)      # 같은 날(KST) 19시의 실행
    unstored = pipeline.build_record(pipeline.ObservationStore(db), pipeline.meetings.DocStore(db), as_of=TODAY,
                                     now=NOW + timedelta(hours=12), llm=hawkish, llm_model="m", k=1)
    assert later["record"] == stored and views.to_pct(unstored["probs"]) != views.to_pct(stored["probs"])
    seen = []
    assert api.write_diagnosis(db, later["record"], citing_llm(seen), "diag-model", TODAY) is True
    hold = views.to_pct(stored["probs"])["hold"]
    assert seen == [f"{hold}%"]
    client = TestClient(api.create_app(db_path=db, today=lambda: TODAY, backtest_path=tmp_path / "none.json"))
    body = client.get("/v1/dashboard/KR").json()
    diag = body["real"]["diagnosis"]
    assert f"{hold}%" in diag["headline"] and body["forecast"]["probs"]["hold"] == hold      # 진단 문장 = 대시보드
    assert client.get("/v1/forecasts/history").json()["items"][0]["probs"] == stored["probs"]  # = 이력
    assert diag["forecast"] == {"forecastId": stored["forecast_id"], "payloadHash": stored["payload_hash"],
                                "storedAt": stored["created_at"], "signalSource": "rules", "vintage": TODAY,
                                "probs": dg.prob_pct(stored["probs"])}

    # 저장되지 않은 기록으로 쓴 진단(옛 동작)은 화면에 내보내지 않는다
    wrong = views.to_pct(unstored["probs"])["hold"]
    assert api.write_diagnosis(db, unstored, citing_llm(seen), "diag-model", TODAY) is True and seen[-1] == f"{wrong}%"
    with caplog.at_level("WARNING"):
        assert dg.latest_view(db, TODAY) is None
    assert "저장된 예측과 달라" in caplog.text
    assert dg.DiagnosisStore(db).latest(TODAY)["regime"] == "점검"                   # 저장소에는 남아 있다(지우지 않는다)
    assert client.get("/v1/dashboard/KR").json()["real"]["diagnosis"] is None
    # 공식 기록으로 다시 쓰면 풀린다(다음 일일 실행이 하는 일)
    assert api.write_diagnosis(db, stored, citing_llm(seen), "diag-model", TODAY) is True
    assert client.get("/v1/dashboard/KR").json()["real"]["diagnosis"]["forecast"]["forecastId"] == stored["forecast_id"]


def test_latest_view_handles_old_diagnoses_without_a_forecast_reference(tmp_path):
    from macro import pipeline
    db = tmp_path / "o.sqlite3"
    seed(db)
    stored = pipeline.run(db, now=NOW)["record"]
    hold = dg.prob_pct(stored["probs"])["hold"]
    store = dg.DiagnosisStore(db)
    plain = {"regime": "r", "headline": "h", "facts": [{"id": "rate.KR", "value": 3.0}]}
    store.save(TODAY, plain, "m", "t1")
    assert dg.latest_view(db, TODAY)["regime"] == "r"                               # 확률을 인용하지 않은 옛 진단은 그대로 나간다
    store.save(TODAY, {**plain, "facts": [{"id": "prob.hold", "value": hold}]}, "m", "t2")
    assert dg.latest_view(db, TODAY) is not None                                    # 그날 저장분과 같은 확률을 인용한 옛 진단
    store.save(TODAY, {**plain, "facts": [{"id": "prob.hold", "value": hold + 11}]}, "m", "t3")
    assert dg.latest_view(db, TODAY) is None                                        # 운영의 2026-11-29 진단(72% 인용, 저장분 61%)과 같은 경우
    ref = dg.forecast_ref(stored)
    store.save(TODAY, {**plain, "facts": [{"id": "prob.hold", "value": hold}], "forecast": {**ref, "payloadHash": "sha256:other"}}, "m", "t4")
    assert dg.latest_view(db, TODAY) is None                                        # 표시한 예측의 해시가 저장분과 다르다
    store.save("2026-11-20", {**plain, "facts": [{"id": "prob.hold", "value": hold}]}, "m", "t5")
    assert dg.latest_view(db, "2026-11-21") is None                                 # 그날 저장된 예측이 없는데 확률을 인용했다
    assert dg.latest_view(tmp_path / "none.sqlite3", TODAY) is None                 # 진단이 없으면 None
