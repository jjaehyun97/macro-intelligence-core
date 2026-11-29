import json
from datetime import date, datetime, timedelta, timezone

import pytest

from macro import freeze, meetings, pipeline
from macro.store import ObservationStore

NOW = datetime(2026, 11, 24, 22, 0, tzinfo=timezone.utc)      # KST 2026-11-25 07:00
AS_OF = "2026-11-25"
PRIOR = {"theta_cut": -2.0, "theta_hold": 2.0, "beta": 4.0, "temperature": 1.0, "model_version": "test@v0"}


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "p.sqlite3"
    obs, docs = ObservationStore(path), meetings.DocStore(path)

    def put(ind, period, value, vintage):
        obs.add({"indicator": ind, "period": period, "vintage": vintage, "value": value, "source": "t",
                 "retrieved_at": "2026-11-25T00:00:00Z"})

    for i in range(150):
        d = (date(2026, 11, 24) - timedelta(days=i)).isoformat()
        put("KR_BASE_RATE", d, 3.0, d)
        put("KR_MSB1Y", d, 3.6, d)
        put("KR_CD91", d, 3.4, d)
        put("VIX", d, 18.0, d)
    for i in range(16):
        idx = 2026 * 12 + 9 - i
        p = f"{idx // 12}-{idx % 12 + 1:02d}"
        put("KR_CPI", p, 120.0 - 0.3 * i, f"{idx // 12}-{idx % 12 + 1:02d}-28")
    docs.add_meeting("2026-10-22", None, "t")
    docs.add_meeting("2026-11-26", None, "t")
    docs.add_document(doc_id="BOK_STMT_20261022", kind="bok_statement", doc_date="2026-10-22", title="t",
                      source_url="https://www.bok.or.kr/x.pdf", body="기준금리를 3.00%에서 유지", retrieved_at="t")
    return path


def reply(direction, strength, fid):
    return json.dumps({"direction": direction, "strength": strength, "trend": "STABLE",
                       "key_drivers": [{"feature_id": fid, "value": 0}], "rationale": "입력 지표에 근거한 판단"}, ensure_ascii=False)


def test_rules_only_record_is_sealed_and_complete(db):
    rec = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, params=PRIOR)
    assert freeze.verify(rec)
    assert rec["meeting_date"] == "2026-11-26" and rec["signal_source"] == "rules" and rec["llm_model"] is None
    assert abs(sum(rec["probs"].values()) - 1) < 1e-3 and abs(sum(rec["scenarios"].values()) - 1) < 1e-3
    assert rec["probs"]["hike"] > rec["probs"]["cut"]             # 스프레드 +0.6%p -> 긴축 쪽
    assert rec["inputs"]["documents"][0]["id"] == "BOK_STMT_20261022"
    assert len(rec["agent_signals"]) == 6
    assert {s["agent"] for s in rec["agent_signals"] if s["abstain"]} == {"growth", "labor", "financial", "global"}   # 입력 지표가 없는 에이전트
    assert rec["model_version"] == "test@v0"


def test_same_inputs_give_same_hash_and_probs(db):
    a = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, params=PRIOR)
    b = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW + timedelta(hours=1), params=PRIOR)
    assert a["inputs_hash"] == b["inputs_hash"] and a["probs"] == b["probs"]


def test_llm_signals_used_and_statement_only_for_centralbank(db):
    seen = []

    def llm(system, user):
        seen.append((system, user))
        fid = "KR_CPI.yoy" if "'inflation'" in system else json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
        return reply("HAWKISH", 0.6, fid)

    rec = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, llm=llm,
                                llm_model="m", k=1, params=PRIOR)
    by = {s["agent"]: s for s in rec["agent_signals"]}
    assert by["inflation"]["source"] == "llm" and by["inflation"]["rule_score"] is not None
    assert rec["signal_source"] == "llm" and rec["llm_model"] == "m"
    with_docs = [s for s, u in seen if "<documents>" in u]
    assert len(with_docs) == 1 and "'centralbank'" in with_docs[0]


def test_llm_failure_falls_back_to_rules_per_agent(db):
    def llm(system, user):
        if "'inflation'" in system:
            raise TimeoutError("down")
        fid = json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
        return reply("NEUTRAL", 0.1, fid)

    rec = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, llm=llm, k=1, params=PRIOR)
    by = {s["agent"]: s for s in rec["agent_signals"]}
    assert by["inflation"]["source"] == "rules" and not by["inflation"]["abstain"]
    assert any("규칙 기반 신호로 대체" in w for w in by["inflation"]["warnings"])
    assert rec["signal_source"] == "mixed"


def test_run_stores_once_per_day_and_is_append_only(db):
    first = pipeline.run(db, now=NOW)
    again = pipeline.run(db, now=NOW + timedelta(hours=2))
    assert first["stored"] is True and again["stored"] is False
    assert len(pipeline.latest_records(db, limit=10)) == 1


def test_freeze_writes_once_and_never_on_or_after_meeting_day(db, tmp_path):
    out = pipeline.run(db, now=NOW, freeze_dir=tmp_path / "rec")
    assert out["frozen_path"] and out["frozen_path"].endswith("snap_BOK_20261126_asof_20261125.json")
    assert pipeline.run(db, now=NOW + timedelta(hours=1), freeze_dir=tmp_path / "rec")["frozen_path"] is None
    late = pipeline.run(db, now=NOW + timedelta(days=1), freeze_dir=tmp_path / "rec2")     # 회의 당일
    assert late["frozen_path"] is None and late["record"]["meeting_date"] is None


def test_alerts_on_prob_shift_and_new_crisis_condition():
    base = {"meeting_date": "2026-11-26", "inputs_vintage": "2026-11-24", "probs": {"cut": 0.1, "hold": 0.6, "hike": 0.3},
            "crisis_conditions": {"vix_ge_30_last_5d": False}}
    cur = {**base, "inputs_vintage": "2026-11-25", "probs": {"cut": 0.05, "hold": 0.45, "hike": 0.5},
           "crisis_conditions": {"vix_ge_30_last_5d": True}}
    out = pipeline.alerts(cur, base)
    assert {a["kind"] for a in out} == {"prob_shift", "crisis_condition"}
    assert sorted(a["delta_pp"] for a in out if a["kind"] == "prob_shift") == [-15.0, 20.0]
    assert pipeline.alerts(base, base) == []
    assert pipeline.alerts(cur, {**base, "meeting_date": "2026-10-22"})[0]["kind"] == "crisis_condition"   # 회의가 다르면 확률 비교 안 함
    assert [a["kind"] for a in pipeline.alerts(cur, None)] == ["crisis_condition"]


def test_latest_records_empty_db_and_naive_now_rejected(tmp_path, db):
    assert pipeline.latest_records(tmp_path / "empty.sqlite3") == []
    with pytest.raises(ValueError):
        pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=datetime(2026, 11, 25))


def test_parallel_workers_give_same_signals_in_same_order(db):
    """workers>1 은 호출만 동시에 보낸다. 결과와 순서는 순차 실행과 같아야 한다. 한 에이전트가 터져도 나머지는 산다."""
    import threading
    import time
    threads = set()

    def llm(system, user):
        threads.add(threading.get_ident())
        time.sleep(0.05)                    # 호출이 겹치게 해서 스레드 수 확인이 운에 좌우되지 않게 한다
        if "'labor'" in system:
            raise RuntimeError("boom")
        fid = "KR_CPI.yoy" if "'inflation'" in system else json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
        return reply("HAWKISH", 0.6, fid)

    def build(workers):
        return pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, llm=llm,
                                     llm_model="m", k=1, params=PRIOR, workers=workers)

    seq = build(1)
    threads.clear()
    par = build(6)
    assert [s["agent"] for s in par["agent_signals"]] == [s["agent"] for s in seq["agent_signals"]]
    assert par["agent_signals"] == seq["agent_signals"] and par["probs"] == seq["probs"]
    assert {s["agent"]: s["source"] for s in par["agent_signals"]}["labor"] == "rules"     # 실패한 에이전트만 규칙으로
    assert len(threads) > 1                                                                 # 실제로 여러 스레드에서 불렸다
    rules_only = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, params=PRIOR, workers=6)
    assert rules_only["signal_source"] == "rules"                                           # LLM 없으면 workers 는 무시


def test_run_uses_version_registered_by_learning_loop(db):
    from macro import forecast, learning
    first = pipeline.run(db, now=NOW)["record"]
    assert first["model_version"] == forecast.current_params()["model_version"]  # 등록된 버전이 없으면 파일 계수
    new = {"theta_cut": -1.25, "theta_hold": 2.75, "beta": 5.5, "temperature": 1.1}
    learning.LearningStore(db).add_version(learning.BOK_KEY, "ord_logit@learn-test", "promoted", new, AS_OF, "테스트 승격")
    rec = pipeline.run(db, now=NOW + timedelta(days=1))["record"]
    assert rec["model_version"] == "ord_logit@learn-test" and {k: rec["model_params"][k] for k in new} == new
    assert freeze.verify(rec) and rec["probs"] != first["probs"]
    assert pipeline.latest_records(db, limit=5)[-1]["payload_hash"] == first["payload_hash"]      # 이미 저장된 예측은 그대로다
