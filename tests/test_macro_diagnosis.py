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
                         "diagnosis", "learning"} and real["diagnosis"] is None and real["learning"] is None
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
