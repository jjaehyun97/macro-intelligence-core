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


def hawkish_llm(calls):
    """규칙 신호와 다른 답을 내는 LLM. 불리면 calls 에 남는다."""
    def llm(system, user):
        calls.append(system)
        fid = "KR_CPI.yoy" if "'inflation'" in system else json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
        return reply("HAWKISH", 0.9, fid)
    return llm


def test_run_returns_the_stored_record_and_does_not_rebuild_it(db):
    """같은 날 두 번째 실행은 저장된 공식 기록을 그대로 돌려준다. 신호 출처가 달라도 다시 만들지 않는다(LLM 호출 0회)."""
    first = pipeline.run(db, now=NOW)                                   # 규칙 신호로 저장
    calls = []
    again = pipeline.run(db, now=NOW + timedelta(hours=3), llm=hawkish_llm(calls), llm_model="m", k=1)
    assert again["stored"] is False and again["official"] is True and calls == []
    assert again["record"] == first["record"] and again["record"]["signal_source"] == "rules"
    assert again["record"]["created_at"] == first["record"]["created_at"]            # 저장 시각도 처음 것 그대로다
    preview = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, llm=hawkish_llm([]),
                                    llm_model="m", k=1, params=PRIOR)
    assert preview["probs"] != first["record"]["probs"]                             # 다시 만들었다면 다른 확률이 나왔을 입력이다
    assert pipeline.official_record(db, AS_OF) == first["record"] and pipeline.official_record(db, "2026-11-24") is None


def test_dry_run_builds_a_preview_and_never_takes_the_day(db, tmp_path):
    calls = []
    dry = pipeline.run(db, now=NOW, llm=hawkish_llm(calls), llm_model="m", k=1, store=False, freeze_dir=tmp_path / "rec")
    assert dry["official"] is False and dry["stored"] is False and dry["frozen_path"] is None and calls
    assert freeze.verify(dry["record"]) and dry["record"]["signal_source"] == "llm"
    assert pipeline.latest_records(db, limit=10) == [] and not (tmp_path / "rec").exists()   # 기록 표도 봉인 폴더도 그대로다
    real = pipeline.run(db, now=NOW + timedelta(hours=1))                          # 미리보기 뒤의 공식 실행이 그날 자리를 채운다
    assert real["stored"] is True and real["record"]["signal_source"] == "rules"
    again = pipeline.run(db, now=NOW + timedelta(hours=2), store=False)            # 저장된 뒤의 미리보기도 기록을 건드리지 않는다
    assert again["official"] is False and pipeline.latest_records(db, limit=10) == [real["record"]]


def test_freeze_file_is_the_stored_record_even_when_inputs_changed_since(db, tmp_path):
    """봉인 파일과 DB 기록은 같은 예측이어야 한다(실현 채점은 파일을, 학습 주기는 DB 를 읽는다)."""
    stored = pipeline.run(db, now=NOW)["record"]
    out = pipeline.run(db, now=NOW + timedelta(hours=5), llm=hawkish_llm([]), llm_model="m", k=1, freeze_dir=tmp_path / "rec")
    frozen = json.loads((tmp_path / "rec" / "snap_BOK_20261126_asof_20261125.json").read_text(encoding="utf-8"))
    assert out["frozen_path"] and frozen == stored and freeze.verify(frozen)


def test_run_returns_the_winner_when_another_run_stores_first(db, monkeypatch):
    """만드는 사이에 다른 실행이 먼저 저장했으면(기본 키 충돌) 저장된 쪽을 돌려준다."""
    winner = pipeline.run(db, now=NOW)["record"]
    get, seen = freeze.SnapshotStore.get, []

    def racing_get(self, forecast_id):
        seen.append(forecast_id)
        return None if len(seen) == 1 else get(self, forecast_id)       # 첫 조회 때는 아직 없었던 것처럼

    monkeypatch.setattr(freeze.SnapshotStore, "get", racing_get)
    out = pipeline.run(db, now=NOW + timedelta(minutes=1), llm=hawkish_llm([]), llm_model="m", k=1)
    assert out["stored"] is False and out["record"] == winner and len(seen) == 2


def test_cli_dry_run_writes_no_record_and_no_audit_log(db, monkeypatch, capsys):
    import sqlite3
    import sys
    import types
    monkeypatch.setitem(sys.modules, "dotenv", types.SimpleNamespace(load_dotenv=lambda: None))    # 시험에서 .env 를 읽지 않는다
    assert pipeline.main(["--no-llm", "--dry-run", "--freeze", "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "미리보기" in out and "감사 로그" not in out
    assert pipeline.latest_records(db, limit=5) == []
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'audit_log'").fetchone() is None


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
    crisis = next(a for a in out if a["kind"] == "crisis_condition")                # 제목은 사람이 읽는 이름, 내부 이름은 따로
    assert crisis["title"] == "금융 불안 조건 충족: VIX 30 이상(최근 5거래일 최고값)" and crisis["condition"] == "vix_ge_30_last_5d"
    unknown = pipeline.alerts({**cur, "crisis_conditions": {"new_rule": True}}, None)[0]
    assert unknown["title"].endswith("new_rule")                                    # 이름표가 없는 조건은 그대로 둔다(오류 없이)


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


# ── 결합 지수용 계수(등록 후보가 승격됐을 때)와 신호 출처별 재계산
def test_record_shape_is_unchanged_without_an_index(db):
    rec = pipeline.build_record(ObservationStore(db), meetings.DocStore(db), as_of=AS_OF, now=NOW, params=PRIOR)
    assert "model_index" not in rec and "market_input" not in rec and "index" not in rec["model_params"]
    assert sorted(rec["model_params"]) == ["beta", "temperature", "theta_cut", "theta_hold", "weights"]


def test_combined_params_use_the_market_signal_and_fall_back_without_it(db):
    from macro import forecast
    comb = {**PRIOR, "model_version": "combined@test", "index": dict(forecast.MARKET_SPEC)}
    obs, docs = ObservationStore(db), meetings.DocStore(db)
    missing = pipeline.build_record(obs, docs, as_of=AS_OF, now=NOW, params=comb)       # 통안증권 91일 값이 아직 없다
    assert "model_index" not in missing and any("시장금리 입력이 없어" in w for w in missing["warnings"])
    assert missing["model_version"] == forecast.current_params(forecast.PARAMS_PATH)["model_version"] and freeze.verify(missing)
    for i in range(10):
        d = (date(2026, 11, 24) - timedelta(days=i)).isoformat()
        obs.add({"indicator": "KR_MSB91", "period": d, "vintage": d, "value": 2.75, "source": "t", "retrieved_at": "2026-11-25T00:00:00Z"})
    rec = pipeline.build_record(obs, docs, as_of=AS_OF, now=NOW, params=comb)
    plain = pipeline.build_record(obs, docs, as_of=AS_OF, now=NOW, params=PRIOR)
    assert rec["market_input"] == {"period": "2026-11-24", "rate": 2.75, "base": 3.0, "base_period": "2026-11-24", "spread": -0.25, "m": -1.0}
    assert rec["model_index"] == round(0.5 * rec["pressure_index"] + 0.5 * -1.0, 4) and rec["pressure_index"] == plain["pressure_index"]
    assert rec["model_params"]["index"]["id"] == "combined_msb91@v1" and rec["model_version"] == "combined@test" and freeze.verify(rec)
    expected = forecast.ordinal_probs(0.5 * plain["pressure_index"] - 0.5, -2.0, 2.0, 4.0, 1.0)
    assert rec["probs"]["cut"] == pytest.approx(expected["cut"], abs=2e-4) and rec["probs"]["cut"] > plain["probs"]["cut"]


def test_rule_track_equals_a_rules_only_record_and_differs_from_llm(db):
    from macro import learning
    obs, docs = ObservationStore(db), meetings.DocStore(db)
    rules_rec = pipeline.build_record(obs, docs, as_of=AS_OF, now=NOW, params=PRIOR)
    again = learning.rule_probs(rules_rec)                       # 규칙 신호 기록은 다시 계산해도 같은 확률이다
    assert {k: round(v, 4) for k, v in again.items()} == rules_rec["probs"]

    def llm(system, user):
        fid = "KR_CPI.yoy" if "'inflation'" in system else json.loads(user.split("<features>")[1].split("</features>")[0])[0]["id"]
        return reply("DOVISH", 0.9, fid)

    llm_rec = pipeline.build_record(obs, docs, as_of=AS_OF, now=NOW, llm=llm, llm_model="m", k=1, params=PRIOR)
    assert llm_rec["signal_source"] == "llm" and llm_rec["probs"] != rules_rec["probs"]
    assert {k: round(v, 4) for k, v in learning.rule_probs(llm_rec).items()} == rules_rec["probs"]      # LLM 기록에서도 규칙 쪽은 같다
