"""자기개선 루프(learning): 예측 기록 불변, 실현 채점, 승격·유지·가드레일·롤백, 주기 기록과 요약."""
import json
import math
import sqlite3
from contextlib import closing
from datetime import date, timedelta

import pytest

from macro import baselines, forecast, freeze, meetings, model
from macro import learning as L
from macro.store import ObservationStore

USD = baselines.TARGET_BY_ID["USDKRW"]
TABLES = (("predictions", "probs"), ("prediction_scores", "rps"), ("model_versions", "params"), ("learning_log", "detail"))


def day(start, i):
    return (date.fromisoformat(start) + timedelta(days=i)).isoformat()


def daily(start, values):
    return [(day(start, i), float(v)) for i, v in enumerate(values)]


def noise(n, seed=1):
    """파이썬 버전과 무관하게 같은 값을 내는 의사 난수(-1~1)."""
    x, out = seed, []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2 ** 31
        out.append(x / 2 ** 30 - 1)
    return out


def walk(n, seed=1, step=0.004, start=1300.0):
    out = [start]
    for e in noise(n - 1, seed):
        out.append(out[-1] * (1 + step * e))
    return out


def fill(db, indicator, pairs, unit="%"):
    """관측값을 한 번에 넣는다(vintage = period 라서 as_of 가 그날까지의 값만 돌려준다)."""
    ObservationStore(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executemany("INSERT INTO observations (indicator, period, vintage, value, unit, retrieved_at, source) "
                         "VALUES (?, ?, ?, ?, ?, ?, 'ecos')", [(indicator, p, p, v, unit, p + "T00:00:00Z") for p, v in pairs])


def count(db, table):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def as_rows(pairs):
    return [(date.fromisoformat(p), p, v, "원", "한국은행 ECOS") for p, v in pairs]


@pytest.fixture
def db(tmp_path):
    """2024-01-01 부터 900일(마지막 2026-06-18)의 환율·미국 금리·기준금리."""
    path = tmp_path / "learn.sqlite3"
    fill(path, "USDKRW", daily("2024-01-01", walk(900)), "원")
    fill(path, "FED_UPPER", daily("2024-01-01", [5.5] * 300 + [5.0] * 200 + [4.5] * 200 + [4.0] * 200))
    fill(path, "KR_BASE_RATE", daily("2024-01-01", [3.5] * 300 + [3.25] * 300 + [3.0] * 300))
    return path


# ── (a) 예측 기록과 채점
def test_predictions_are_recorded_once_per_observation_and_sealed(db):
    store, obs = L.LearningStore(db), ObservationStore(db)
    out = L.record_predictions(store, obs, "2026-06-18", {})
    assert out == {"recorded": 12, "stale": []}                                     # 자료가 있는 3개 대상 × 4개 기간
    assert L.record_predictions(store, obs, "2026-06-18", {})["recorded"] == 0      # 같은 날 다시: 덮어쓰지 않는다
    assert L.record_predictions(store, obs, "2026-06-20", {})["recorded"] == 0      # 새 관측이 없으면 새 예측도 없다
    assert L.record_predictions(store, obs, "2026-07-10", {}) == {"recorded": 0, "stale": ["BOK", "FED", "USDKRW"]}
    p = store.predictions("WHERE pred_id = ?", ("USDKRW|1M|2026-06-18",))[0]
    assert (p["made_on"], p["due_on"], p["base_period"], p["model_version"]) == ("2026-06-18", "2026-07-18", "2026-06-18", "baseline:USDKRW@w1825")
    assert set(p["probs"]) == {"down", "hold", "up"} and abs(sum(p["probs"].values()) - 1) < 1e-4 and store.verify(p)
    assert not store.verify({**p, "probs": {**p["probs"], "up": 0.99}})             # 내용이 바뀌면 해시가 맞지 않는다
    with pytest.raises(ValueError):
        store.record({**p, "pred_id": "X", "probs": {"down": 0.5, "hold": 0.6, "up": 0.2}}, "2026-06-18T00:00:00Z")


def test_due_predictions_are_scored_against_actual_values(db):
    store, obs = L.LearningStore(db), ObservationStore(db)
    L.record_predictions(store, obs, "2026-06-18", {})
    assert L.score_due(store, obs, "2026-07-10") == {"scored": 0, "waiting": 0, "broken": 0}    # 기한 전
    assert L.score_due(store, obs, "2026-07-20") == {"scored": 0, "waiting": 3, "broken": 0}    # 기한은 지났지만 값이 아직 없다
    base = store.predictions("WHERE pred_id = ?", ("USDKRW|1M|2026-06-18",))[0]
    fill(db, "USDKRW", daily("2026-06-19", [base["base_value"] * 1.05] * 35), "원")           # 환율 +5%
    fill(db, "FED_UPPER", daily("2026-06-19", [4.0] * 35))
    fill(db, "KR_BASE_RATE", daily("2026-06-19", [3.0] * 20 + [2.75] * 15))                    # 07-09 인하
    before = store.predictions()
    assert L.score_due(store, obs, "2026-07-23") == {"scored": 3, "waiting": 0, "broken": 0}
    assert L.score_due(store, obs, "2026-07-23")["scored"] == 0                                # 한 번만 채점한다
    scores = {r["target"]: r for r in store._all("SELECT * FROM prediction_scores")}
    assert (scores["USDKRW"]["outcome"], scores["FED"]["outcome"], scores["BOK"]["outcome"]) == ("up", "hold", "down")
    probs = [base["probs"][k] for k in baselines.LABELS]
    usd = scores["USDKRW"]
    assert usd["rps"] == pytest.approx(model.rps(probs, 2)) and usd["brier"] == pytest.approx(model.brier(probs, 2))
    assert usd["rps_nochange"] == 0.5 and usd["rps_uniform"] == pytest.approx(model.rps([1 / 3] * 3, 2))
    assert usd["actual_period"] == "2026-07-18" and usd["change"] == 5.0 and usd["scored_on"] == "2026-07-23"
    assert scores["BOK"]["change"] == -25.0 and scores["FED"]["rps_nochange"] == 0
    assert store.predictions() == before and all(store.verify(p) for p in before)              # 예측 기록은 그대로다


def test_recorded_rows_cannot_be_updated_or_deleted(db):
    L.cycle(db, "2026-06-18", bok_rows=[])
    fill(db, "USDKRW", daily("2026-06-19", [1400.0] * 35), "원")
    L.cycle(db, "2026-07-23", bok_rows=[])
    with closing(sqlite3.connect(db)) as conn:
        for table, col in TABLES:
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(f"UPDATE {table} SET {col} = 'x'")
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                conn.execute(f"DELETE FROM {table}")


def test_tampered_prediction_is_not_scored(db):
    store, obs = L.LearningStore(db), ObservationStore(db)
    L.record_predictions(store, obs, "2026-06-18", {})
    with closing(sqlite3.connect(db)) as conn, conn:                                 # 누군가 트리거를 지우고 기록을 고친 경우
        conn.execute("DROP TRIGGER predictions_no_update")
        conn.execute("UPDATE predictions SET probs = ? WHERE pred_id = 'USDKRW|1M|2026-06-18'",
                     (json.dumps({"down": 0.0, "hold": 0.0, "up": 1.0}),))
    for ind, unit, value in (("USDKRW", "원", 1500.0), ("FED_UPPER", "%", 4.0), ("KR_BASE_RATE", "%", 3.0)):
        fill(db, ind, daily("2026-06-19", [value] * 35), unit)
    assert L.score_due(store, obs, "2026-07-23") == {"scored": 2, "waiting": 0, "broken": 1}
    assert not store.has_score("USDKRW|1M|2026-06-18") and L.score_due(store, obs, "2026-07-24")["broken"] == 1


def _snapshot(meeting, vintage, probs, **extra):
    return freeze.seal({"forecast_id": f"fc_BOK_{meeting.replace('-', '')}_asof_{vintage.replace('-', '')}",
                        "created_at": vintage + "T00:00:00Z", "inputs_hash": "sha256:x", "meeting_date": meeting,
                        "inputs_vintage": vintage, "probs": probs, "model_version": "ord_logit@loo-n47", **extra})


def test_bok_snapshots_are_scored_once_after_the_outcome_is_confirmed(tmp_path):
    db = tmp_path / "bok.sqlite3"
    fill(db, "KR_BASE_RATE", daily("2026-01-01", [3.0] * 56 + [3.25] * 13))          # 02-26 회의에서 인상, 마지막 03-10
    docs, snaps = meetings.DocStore(db), freeze.SnapshotStore(db)
    docs.add_meeting("2026-01-15", None, "2026-01-01T00:00:00Z")
    docs.add_meeting("2026-02-26", None, "2026-01-01T00:00:00Z")
    snaps.append(_snapshot("2026-02-26", "2026-02-20", {"cut": 0.3, "hold": 0.6, "hike": 0.1}))
    snaps.append(_snapshot("2026-02-26", "2026-02-24", {"cut": 0.1, "hold": 0.6, "hike": 0.3}))    # 회의 전 마지막 스냅샷
    snaps.append(_snapshot("2026-02-26", "2026-02-26", {"cut": 0.0, "hold": 0.0, "hike": 1.0}))    # 회의 당일 것은 쓰지 않는다
    broken = {**_snapshot("2026-01-15", "2026-01-13", {"cut": 0.1, "hold": 0.8, "hike": 0.1}), "payload_hash": "sha256:bad"}
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?)",
                     (broken["forecast_id"], broken["created_at"], "sha256:x", "sha256:bad", json.dumps(broken)))
    store, obs = L.LearningStore(db), ObservationStore(db)
    with closing(sqlite3.connect(db)) as conn:
        sealed = conn.execute("SELECT * FROM forecast_snapshots ORDER BY forecast_id").fetchall()
    assert L.score_bok(store, db, obs, docs, "2026-02-26") == {"scored": 0, "pending": 1, "broken": 1}   # 다음 날 값이 아직 없다
    assert L.score_bok(store, db, obs, docs, "2026-03-10") == {"scored": 1, "pending": 0, "broken": 1}
    assert L.score_bok(store, db, obs, docs, "2026-03-11")["scored"] == 0
    row = store._all("SELECT * FROM prediction_scores")[0]
    assert (row["pred_id"], row["target"], row["horizon"], row["outcome"]) == ("fc_BOK_20260226_asof_20260224", "BOK_RATE", "NEXT_MEETING", "up")
    assert row["rps"] == round(model.rps([0.1, 0.6, 0.3], 2), 4) and row["change"] == 25.0 and row["due_on"] == "2026-02-26"
    assert json.loads(row["detail"])["hit"] is False and row["rps_nochange"] == 0.5
    with closing(sqlite3.connect(db)) as conn:                                       # 봉인된 스냅샷은 건드리지 않는다
        assert conn.execute("SELECT * FROM forecast_snapshots ORDER BY forecast_id").fetchall() == sealed


# ── (b)(c) 한국은행 모형: 승격·유지·가드레일·롤백
def bok_rows(n=40):
    rows = []
    for i in range(n):
        p = round(0.6 * math.sin(i * 0.7) + 0.25 * math.cos(i * 1.9), 4)
        y = 2 if p > 0.3 else 0 if p < -0.3 else 1
        rows.append({"meeting_date": day("2021-01-14", 45 * i), "pressure": p, "y": 1 if i % 7 == 3 else y, "quality": 1.0})
    return rows


ROWS = bok_rows()
DATA = [(r["pressure"], r["y"]) for r in ROWS]
GOOD30 = L.refit(DATA[:30], ROWS[29]["meeting_date"], "2025-01-01")                 # 30번째 회의까지로 적합한 계수


def champion(params, status="seed", through=ROWS[29]["meeting_date"], version="v-old"):
    return {"version": version, "status": status, "promoted_on": through, "params": {**params, "trained_through": through}}


def test_bok_challenger_is_promoted_only_on_unseen_meetings():
    d = L.decide_bok(champion(GOOD30), None, ROWS, "2026-01-01")
    m = d["metrics"]
    assert d["action"] == "promote" and d["candidate"]["version"] == "ord_logit@learn-n40-20260101"
    assert (m["nTrain"], m["nOos"], m["walkForwardN"]) == (40, 10, 16)               # 현 모형이 보지 못한 회의 10회로만 견준다
    assert m["improvement"] >= L.BOK_MARGIN and m["tStat"] >= L.MIN_T and m["probShift"] <= L.MAX_PROB_SHIFT
    assert d["candidate"]["params"]["trained_through"] == ROWS[-1]["meeting_date"] and L.valid_params(d["candidate"]["params"])
    wf = L.bok_walk_forward(DATA)                                                    # i 번째 예측은 그 전 회의만 쓴다
    assert sorted(wf) == list(range(24, 40)) and wf[30] == L.bok_walk_forward(DATA[:31])[30]


def test_bok_holds_without_enough_samples():
    few = L.decide_bok(champion(GOOD30), None, ROWS[:20], "2026-01-01")
    assert few["action"] == "hold" and few["candidate"] is None and "24회보다 적다" in few["reason"]
    recent = L.decide_bok(champion(GOOD30, through=ROWS[37]["meeting_date"]), None, ROWS, "2026-01-01")
    assert recent["action"] == "hold" and recent["metrics"]["nOos"] == 2 and "2회로 4회보다 적다" in recent["reason"]
    assert recent["candidate"]["version"].startswith("ord_logit@learn-n40")          # 후보는 만들지만 승격하지 않는다
    low = [{**r, "quality": 0.2} for r in ROWS]                                      # 신호 품질이 낮은 회의는 적합에 쓰지 않는다
    assert L.decide_bok(champion(GOOD30), None, low, "2026-01-01")["metrics"]["nTrain"] == 0


def test_bok_guardrails_block_large_or_uneven_changes(monkeypatch):
    soft = {**GOOD30, "temperature": GOOD30["temperature"] * 2.2}                    # 훨씬 밋밋한 현 모형
    d = L.decide_bok(champion(soft), None, ROWS, "2026-01-01")
    assert d["action"] == "hold" and d["metrics"]["improvement"] >= L.BOK_MARGIN and d["metrics"]["probShift"] > L.MAX_PROB_SHIFT
    assert "자동 승격하지 않는다" in d["reason"]
    same = L.decide_bok(champion(L.refit(DATA, ROWS[-1]["meeting_date"], "2026-01-01"), through=ROWS[29]["meeting_date"]),
                        None, ROWS, "2026-01-01")
    assert same["action"] == "hold" and "기준 5% 에 못 미친다" in same["reason"]       # 폭이 모자라면 유지
    monkeypatch.setattr(L, "t_stat", lambda diffs: 0.5)
    uneven = L.decide_bok(champion(GOOD30), None, ROWS, "2026-01-01")
    assert uneven["action"] == "hold" and "고르지 않다" in uneven["reason"]            # 개선이 몇 회의에 몰려 있으면 유지


def test_bok_rolls_back_when_previous_version_does_better_after_promotion():
    flat = {**GOOD30, "beta": 0.5}                                                   # 승격됐지만 그 뒤 성적이 나쁜 버전
    previous = {"version": "v-prev", "params": {**GOOD30, "trained_through": ROWS[29]["meeting_date"]}}
    d = L.decide_bok(champion(flat, status="promoted", version="v-bad"), previous, ROWS, "2026-01-01")
    assert d["action"] == "rollback" and d["candidate"]["version"] == "v-prev"
    assert d["metrics"]["afterPromotionN"] == 10 and d["metrics"]["previousRps"] < d["metrics"]["currentRps"]
    for status in ("seed", "rollback"):                                              # 승격본이 아니면 자동으로 되돌리지 않는다
        assert L.decide_bok(champion(flat, status=status), previous, ROWS, "2026-01-01")["action"] == "hold"
    assert L.decide_bok(champion(flat, status="promoted"), None, ROWS, "2026-01-01")["action"] == "hold"


def test_versions_are_kept_and_rollback_restores_the_previous_one(tmp_path):
    db, params = tmp_path / "v.sqlite3", tmp_path / "params.json"
    assert L.active_params(db) is None and L.active_configs(db) == {} and not db.exists()     # 읽기만 한다: 파일을 만들지 않는다
    params.write_text(json.dumps({**{k: GOOD30[k] for k in L._PARAM_KEYS}, "model_version": "ord_logit@loo-n30",
                                  "period": "2021-01-14 ~ 2024-08-11", "n": 30}), encoding="utf-8")
    store = L.LearningStore(db)
    L.seed(store, "2026-01-01", params_path=params)
    L.seed(store, "2026-01-02", params_path=params)                                  # 두 번 불러도 한 번만 적는다
    first = store.active(L.BOK_KEY)
    assert (first["version"], first["status"], first["params"]["trained_through"], len(store.versions(L.BOK_KEY))) == \
        ("ord_logit@loo-n30", "seed", "2024-08-11", 1)
    assert L.active_params(db) == {**{k: GOOD30[k] for k in L._PARAM_KEYS}, "model_version": "ord_logit@loo-n30"}
    assert L.rollback(db, L.BOK_KEY, "2026-01-03") is None                           # 되돌릴 이전 버전이 없다
    d = L._apply(store, L.decide_bok(first, None, ROWS, "2026-01-05"), "2026-01-05", "2026-01-05T00:00:00Z")
    assert d["action"] == "promote" and L.active_params(db)["model_version"] == "ord_logit@learn-n40-20260105"
    assert L.previous_version(store, L.BOK_KEY)["version"] == "ord_logit@loo-n30"
    L._apply(store, d, "2026-01-05", "2026-01-05T00:00:01Z")                         # 같은 승격을 한 번 더 적용해도 버전이 늘지 않는다
    assert len(store.versions(L.BOK_KEY)) == 2
    back = L.rollback(db, L.BOK_KEY, "2026-01-06", "점검 중 되돌림")
    assert (back["status"], back["version"], back["reason"]) == ("rollback", "ord_logit@loo-n30", "점검 중 되돌림")
    assert L.active_params(db)["theta_cut"] == GOOD30["theta_cut"]
    assert [v["status"] for v in store.versions(L.BOK_KEY)] == ["seed", "promoted", "rollback"]   # 이력은 지우지 않는다
    # 되돌린 다음 날 판정: 같은 회의들로 다시 승격하지 않는다(되돌린 뒤 확정된 회의가 없다)
    again = L._apply(store, L.decide_bok(store.active(L.BOK_KEY), L.previous_version(store, L.BOK_KEY), ROWS, "2026-01-07"),
                     "2026-01-07", "2026-01-07T00:00:00Z")
    assert again["action"] == "hold" and again["metrics"]["nOos"] == 0 and "2026-01-06 에 되돌린 뒤" in again["reason"]
    assert "0회로 4회보다 적다" in again["reason"] and "자동 승격하지 않는다" in again["reason"]
    assert [v["status"] for v in store.versions(L.BOK_KEY)] == ["seed", "promoted", "rollback"]
    assert L.active_params(db)["model_version"] == "ord_logit@loo-n30"
    store.add_version(L.BOK_KEY, "broken", "promoted", {"theta_cut": 3, "theta_hold": 1, "beta": 1, "temperature": 1}, "2026-01-07", "x")
    assert L.active_params(db) is None                                               # 값이 깨진 버전은 내주지 않는다(파일 계수로 돌아간다)
    with pytest.raises(ValueError):
        store.add_version(L.BOK_KEY, "v", "deleted", {}, "2026-01-07", "x")
    assert L.active_configs(db)["USDKRW"] == {"window": 1825, "cond": "none"}
    store.add_version(L.base_key(USD), "bad", "promoted", {"window": 5}, "2026-01-07", "x")
    assert "USDKRW" not in L.active_configs(db) and L.active_configs(db)["FED"] == {"window": None, "cond": "dir"}
    assert L._config(USD, {"window": 5}) == baselines.default_config(USD)            # 주기도 깨진 설정 대신 기본 설정으로 돈다


def test_bok_after_rollback_only_meetings_after_the_rollback_count():
    """롤백으로 들어온 버전은 롤백일 뒤 회의만 표본 외 구간으로 본다(그 전 회의로는 다시 승격하지 않는다)."""
    rolled = {**champion(GOOD30, status="rollback"), "promoted_on": "2026-01-06"}
    same = {**rolled, "status": "seed"}                                              # 롤백본이 아니면 예전처럼 10회로 승격한다
    assert L.decide_bok(same, None, ROWS, "2026-01-07")["action"] == "promote"
    assert L.decide_bok(rolled, None, ROWS, "2026-01-07")["action"] == "hold"
    few = L.decide_bok(rolled, None, bok_rows(44), "2026-06-01")                     # 롤백 뒤 회의 3회(2026-02-02, 03-19, 05-03)
    assert few["action"] == "hold" and few["metrics"]["nOos"] == 3 and "3회로 4회보다 적다" in few["reason"]
    enough = L.decide_bok(rolled, None, bok_rows(46), "2026-09-01")                  # 롤백 뒤 회의 5회: 그 5회로만 판정한다
    assert enough["metrics"]["nOos"] == 5 and "보다 적다" not in enough["reason"]
    assert enough["action"] != "promote" or "2026-01-06 에 되돌린 뒤 결과가 확정된 회의 5회" in enough["reason"]


def test_seed_without_params_file_registers_the_prior(tmp_path):
    store = L.LearningStore(tmp_path / "p.sqlite3")
    L.seed(store, "2026-01-01", params_path=tmp_path / "missing.json")
    row = store.active(L.BOK_KEY)
    assert row["version"] == forecast.MODEL_VERSION and row["params"]["trained_through"] is None
    assert [store.active(L.base_key(t))["params"] for t in baselines.TARGETS] == [baselines.default_config(t) for t in baselines.TARGETS]


# ── (b)(c) 기준선 설정: 승격·유지·가드레일
def regime(flat_days, trend_days, rate=0.0008):
    """앞은 보합만(±0.5% 흔들림), 뒤는 꾸준히 오르는 환율."""
    out = [1000.0 + (5 if i % 2 else 0) for i in range(flat_days)]
    for _ in range(trend_days):
        out.append(out[-1] * (1 + rate))
    return out


def test_t_stat_measures_consistency_not_size():
    assert L.t_stat([]) == 0 and L.t_stat([0.3]) == 0
    assert L.t_stat([1, 2, 3, 4]) == pytest.approx(2.5 / (statistics_stdev([1, 2, 3, 4]) / 2))
    assert L.t_stat([0.1] * 5) == L.T_CAP and L.t_stat([-0.1] * 5) == 0 and L.t_stat([0.0] * 5) == 0
    assert L.t_stat([0.5, -0.4, 0.45, -0.5]) < 1 < L.t_stat([0.5, 0.4, 0.45, 0.5])


def statistics_stdev(xs):
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))


def _weekly(year_scores):
    """{연도: RPS} → 주 1회 시점별 점수."""
    return {"1M": {"by_date": {day(f"{y}-01-03", 7 * w): s for y, s in year_scores.items() for w in range(50)}}}


def test_compare_uses_year_blocks_as_samples():
    champ = _weekly({y: 0.20 for y in range(2021, 2026)})
    steady = L._compare(champ, _weekly({2021: 0.18, 2022: 0.185, 2023: 0.18, 2024: 0.19, 2025: 0.18}))
    assert steady["blocks"] == 5 and steady["wins"] == 5 and steady["tStat"] >= L.MIN_T and steady["improvement"] == pytest.approx(0.085)
    lucky = L._compare(champ, _weekly({2021: 0.10, 2022: 0.21, 2023: 0.21, 2024: 0.21, 2025: 0.21}))     # 한 해에만 크게 나음
    assert lucky["improvement"] >= L.BASE_MARGIN and lucky["wins"] == 1 and lucky["tStat"] < L.MIN_T
    assert set(lucky["blockDiffs"]) == {"2021", "2022", "2023", "2024", "2025"}
    assert L._compare(champ, _weekly({2021: 0.1})) is None                           # 같은 시점이 52개보다 적으면 견주지 않는다
    assert L._compare(champ, {}) is None
    assert steady["tiedBlocks"] == 0 and lucky["tiedBlocks"] == 0


def test_compare_leaves_out_years_where_both_configs_score_the_same():
    """두 설정이 같은 자료를 본 해(차이 0)는 표본이 아니다. 차이가 난 해가 3개뿐이면 블록 가드에 걸린다."""
    years = range(2019, 2026)
    champ = _weekly({y: 0.20 for y in years})
    three = L._compare(champ, _weekly({**{y: 0.20 for y in years}, 2023: 0.17, 2024: 0.16, 2025: 0.165}))
    assert three["improvement"] >= L.BASE_MARGIN and (three["blocks"], three["tiedBlocks"], three["wins"]) == (3, 4, 3)
    assert three["blocks"] < L.BASE_MIN_BLOCKS and three["tStat"] == round(L.t_stat([0.03, 0.04, 0.035]), 2)
    assert set(three["blockDiffs"]) == {str(y) for y in years} and three["blockDiffs"]["2019"] == 0     # 화면에는 그대로 싣는다
    four = L._compare(champ, _weekly({**{y: 0.20 for y in years}, 2022: 0.17, 2023: 0.17, 2024: 0.16, 2025: 0.165}))
    assert (four["blocks"], four["tiedBlocks"], four["wins"]) == (4, 3, 4) and four["tStat"] >= L.MIN_T
    same = L._compare(champ, champ)                                                  # 전부 같으면 표본이 0개다
    assert (same["blocks"], same["tiedBlocks"], same["wins"], same["tStat"], same["improvement"]) == (0, 7, 0, 0, 0)
    near = L._compare(champ, _weekly({**{y: 0.20 for y in years}, 2025: 0.20 - 1e-9}))        # 아주 작아도 실제 차이는 표본이다
    assert (near["blocks"], near["tiedBlocks"]) == (1, 6)


def test_baseline_holds_when_only_three_years_differ(monkeypatch):
    rows = as_rows(daily("2019-01-01", walk(1500)))
    years = range(2019, 2026)
    champ = _weekly({y: 0.20 for y in years})
    chal = _weekly({**{y: 0.20 for y in years}, 2023: 0.17, 2024: 0.16, 2025: 0.165})
    monkeypatch.setattr(L, "_wf_scores", lambda r, t, cfg: {"1M": {**(champ if cfg["window"] == 1825 else chal)["1M"],
                                                                 "rpsNoChange": 0.3, "rpsUniform": 0.3}})
    d = L.decide_baseline(USD, rows, {"window": 1825, "cond": "none"})
    assert d["action"] == "hold" and "과적합 가드" in d["reason"] and "점수가 같은 4개 연도는 뺌" in d["reason"]
    assert d["metrics"]["blocks"] == 3 and d["metrics"]["tiedBlocks"] == 4


def test_baseline_challenger_is_promoted_after_a_lasting_regime_change():
    d = L.decide_baseline(USD, as_rows(daily("2018-01-01", regime(1460, 1460))), {"window": 1825, "cond": "none"})
    m = d["metrics"]
    assert d["action"] == "promote" and d["candidate"] == {"version": "baseline:USDKRW@w730", "params": {"window": 730, "cond": "none"}}
    assert m["improvement"] >= L.BASE_MARGIN and m["blocks"] >= L.BASE_MIN_BLOCKS and m["tStat"] >= L.MIN_T
    assert m["probShift"] <= L.MAX_PROB_SHIFT and m["walkForward"]["n"] >= L.BASE_MIN_ORIGINS and "가드레일 통과" in d["reason"]


def test_baseline_holds_on_noise_and_short_history():
    for seed in (1, 2, 3):                                                           # 진짜 우위가 없는 무작위 보행
        d = L.decide_baseline(USD, as_rows(daily("2019-01-01", walk(2500, seed))), {"window": 1825, "cond": "none"})
        assert d["action"] == "hold" and d["champion"] == "baseline:USDKRW@w1825" and d["metrics"]["walkForward"]["rps"] > 0
    short = L.decide_baseline(USD, as_rows(daily("2019-01-01", walk(700))), {"window": 1825, "cond": "none"})
    assert short["action"] == "hold" and "표본이 부족" in short["reason"] and short["candidate"] is None
    none = L.decide_baseline(USD, [], {"window": 1825, "cond": "none"})
    assert none["action"] == "hold" and "과거 구간이 없다" in none["reason"] and none["metrics"] == {}


@pytest.mark.parametrize("patch, word", [
    ({"improvement": 0.01}, "기준 2% 에 못 미친다"),
    ({"tStat": 1.2}, "과적합 가드"),
    ({"blocks": 3}, "과적합 가드"),
])
def test_baseline_guardrails(monkeypatch, patch, word):
    ok = {"n": 200, "championRps": 0.25, "challengerRps": 0.22, "improvement": 0.12, "blocks": 6, "wins": 6, "tStat": 3.0, "blockDiffs": {}}
    rows = as_rows(daily("2019-01-01", walk(1500)))
    monkeypatch.setattr(L, "_compare", lambda a, c: dict(ok))
    assert L.decide_baseline(USD, rows, {"window": 1825, "cond": "none"})["action"] == "promote"
    monkeypatch.setattr(L, "_compare", lambda a, c: {**ok, **patch})
    d = L.decide_baseline(USD, rows, {"window": 1825, "cond": "none"})
    assert d["action"] == "hold" and word in d["reason"]


def test_baseline_guardrail_blocks_large_probability_shift(monkeypatch):
    ok = {"n": 200, "championRps": 0.25, "challengerRps": 0.22, "improvement": 0.12, "blocks": 6, "wins": 6, "tStat": 3.0, "blockDiffs": {}}
    monkeypatch.setattr(L, "_compare", lambda a, c: dict(ok))
    d = L.decide_baseline(USD, as_rows(daily("2018-01-01", regime(1460, 1100))), {"window": 1825, "cond": "none"})
    assert d["action"] == "hold" and d["metrics"]["probShift"] > L.MAX_PROB_SHIFT and "자동 승격하지 않는다" in d["reason"]


def test_baseline_is_not_promoted_again_while_the_rollback_hold_lasts():
    rows = as_rows(daily("2018-01-01", regime(1460, 1460)))                          # 승격 조건을 통과하는 자료
    cfg = {"window": 1825, "cond": "none"}
    assert L.BASE_ROLLBACK_HOLD_DAYS == 364
    held = L.decide_baseline(USD, rows, cfg, rolled_back_on="2025-12-31", today="2026-01-01")
    assert held["action"] == "hold" and held["candidate"]["version"] == "baseline:USDKRW@w730"
    assert "2025-12-31 에 되돌린 지 1일째" in held["reason"] and "364일 동안은 자동 승격하지 않는다" in held["reason"]
    assert held["metrics"]["rollbackHoldLeftDays"] == 363 and held["metrics"]["improvement"] >= L.BASE_MARGIN
    last = L.decide_baseline(USD, rows, cfg, rolled_back_on="2025-12-31", today=day("2025-12-31", 363))
    assert last["action"] == "hold" and last["metrics"]["rollbackHoldLeftDays"] == 1
    free = L.decide_baseline(USD, rows, cfg, rolled_back_on="2025-12-31", today=day("2025-12-31", 364))
    assert free["action"] == "promote" and "rollbackHoldLeftDays" not in free["metrics"]     # 기간이 지나면 다시 판정한다
    assert L.decide_baseline(USD, rows, cfg)["action"] == "promote"                           # 롤백본이 아니면 그대로
    with pytest.raises(ValueError):
        L.decide_baseline(USD, rows, cfg, rolled_back_on="2025/12/31", today="2026-01-01")


# ── 주기와 요약
def test_cycle_records_scores_logs_and_is_idempotent(db, tmp_path):
    assert L.build_learning(db, "2026-06-18") is None and L.build_learning(tmp_path / "none.sqlite3", "2026-06-18") is None
    assert not (tmp_path / "none.sqlite3").exists()
    first = L.cycle(db, "2026-06-18")                                                # 회의 자료가 없으면 한국은행 모형은 유지
    assert (first["skipped"], first["recorded"], first["scored"], first["total_scored"]) == (False, 12, 0, 0)
    decisions = {d["model"]: d for d in first["detail"]["decisions"]}
    assert set(decisions) == {L.BOK_KEY, *(L.base_key(t) for t in baselines.TARGETS)} and first["detail"]["errors"] == []
    assert all(d["action"] == "hold" and d["reason"] for d in decisions.values())
    assert "0회로 24회보다 적다" in decisions[L.BOK_KEY]["reason"] and "과거 구간이 없다" in decisions["BASELINE:KOSPI"]["reason"]
    assert L.active_params(db)["model_version"] == forecast.current_params(forecast.PARAMS_PATH)["model_version"]
    again = L.cycle(db, "2026-06-18")                                                # 같은 날 다시: 아무것도 바꾸지 않는다
    assert again["skipped"] is True and again["detail"] == first["detail"]
    assert (count(db, "predictions"), count(db, "learning_log"), count(db, "model_versions")) == (12, 1, 6)

    usd = L.LearningStore(db).predictions("WHERE pred_id = ?", ("USDKRW|1M|2026-06-18",))[0]["base_value"]
    fill(db, "USDKRW", daily("2026-06-19", [usd * 1.05] * 35), "원")
    fill(db, "FED_UPPER", daily("2026-06-19", [4.0] * 35))
    fill(db, "KR_BASE_RATE", daily("2026-06-19", [3.0] * 35))
    second = L.cycle(db, "2026-07-23", bok_rows=[])
    assert (second["recorded"], second["scored"], second["total_scored"]) == (12, 3, 3)
    recorded = L.LearningStore(db).predictions("WHERE pred_id = ?", ("USDKRW|1M|2026-06-18",))[0]["probs"]
    expected = round(model.rps([recorded[k] for k in baselines.LABELS], 2), 4)       # 기록해 둔 확률로 다시 계산한 RPS(실제 결과: 상승)
    assert 0 < expected < 1
    assert second["detail"]["live"]["byTarget"]["USDKRW"] == {"n": 1, "rps": expected, "rpsNoChange": 0.5, "rpsUniform": 0.2778}

    view = L.build_learning(db, "2026-07-23")
    assert view["cycles"] == 2 and view["firstCycle"] == "2026-06-18" and view["lastPromotion"] is None
    assert view["lastCycle"] == {"date": "2026-07-23", "recorded": 12, "scored": 3, "waiting": 0, "bokPending": 0,
                                 "promoted": [], "rolledBack": [], "errors": []}
    assert [t["date"] for t in view["trend"]] == ["2026-06-18", "2026-07-23"] and [t["totalScored"] for t in view["trend"]] == [0, 3]
    assert view["trend"][0]["liveRps"] is None and view["trend"][1]["liveRps"] > 0 and view["trend"][1]["baselineWalkForwardRps"] > 0
    assert view["scored"]["n"] == 3 and view["scored"]["bok"]["n"] == 0 and view["scored"]["baseline"]["n"] == 3
    assert view["nextScoring"]["baselineDue"] == "2026-08-22" and view["nextScoring"]["open"] == 21 and view["nextScoring"]["bokMeeting"] is None
    assert [m["key"] for m in view["models"]][0] == L.BOK_KEY and len(view["models"]) == 6
    assert all(m["status"] == "seed" and m["since"] == "2026-06-18" and m["lastDecision"]["action"] == "hold" for m in view["models"])
    assert any("연 8회" in s for s in view["limits"]) and view["rule"]["bokMinOos"] == L.BOK_MIN_OOS
    assert L.build_learning(db, "2026-06-17") is None                                # 그날까지의 기록만 본다
    assert L.build_learning(db, "2026-06-30")["cycles"] == 1
    json.dumps(view, ensure_ascii=False, allow_nan=False)


def test_cycle_promotes_baseline_config_and_uses_it_from_the_next_cycle(tmp_path):
    db = tmp_path / "promo.sqlite3"
    fill(db, "USDKRW", daily("2018-01-01", regime(1460, 1460)), "원")                 # 마지막 날 2025-12-29
    first = L.cycle(db, "2025-12-29", bok_rows=[])
    usd = next(d for d in first["detail"]["decisions"] if d["model"] == "BASELINE:USDKRW")
    assert usd["action"] == "promote" and L.active_configs(db)["USDKRW"] == {"window": 730, "cond": "none"}
    store = L.LearningStore(db)
    assert {p["model_version"] for p in store.predictions()} == {"baseline:USDKRW@w1825"}      # 오늘 예측은 승격 전 버전으로 남겼다
    fill(db, "USDKRW", [("2025-12-30", 3300.0)], "원")
    L.cycle(db, "2025-12-30", bok_rows=[])
    assert {p["model_version"] for p in store.predictions("WHERE made_on = '2025-12-30'")} == {"baseline:USDKRW@w730"}
    view = L.build_learning(db, "2025-12-30")
    model_view = next(m for m in view["models"] if m["key"] == "BASELINE:USDKRW")
    assert (model_view["version"], model_view["status"], model_view["promotions"], model_view["versions"]) == ("baseline:USDKRW@w730", "promoted", 1, 2)
    assert view["lastPromotion"]["model"] == "BASELINE:USDKRW" and view["lastPromotion"]["date"] == "2025-12-29"
    assert L.build_learning(db, "2025-12-29")["lastCycle"]["promoted"] == ["BASELINE:USDKRW"]
    assert L.active_selections(db) == {"USDKRW": {"selectedOn": "2025-12-29", "status": "promoted"}}   # 점수로 고른 설정과 그 선택일
    assert L.rollback(db, "BASELINE:USDKRW", "2025-12-31")["params"] == {"window": 1825, "cond": "none"}
    assert next(m for m in L.build_learning(db, "2025-12-31")["models"] if m["key"] == "BASELINE:USDKRW")["rollbacks"] == 1
    assert L.active_selections(db) == {}                                             # 기본 설정으로 돌아왔다(점수로 고른 설정이 아니다)
    # 되돌린 뒤의 주기: 같은 자료로 같은 후보(w730)가 다시 뽑히지만 승격하지 않는다
    fill(db, "USDKRW", [("2025-12-31", 3300.0)], "원")
    third = L.cycle(db, "2025-12-31", bok_rows=[])
    usd = next(d for d in third["detail"]["decisions"] if d["model"] == "BASELINE:USDKRW")
    assert usd["action"] == "hold" and usd["candidate"]["version"] == "baseline:USDKRW@w730" and "되돌린 지 0일째" in usd["reason"]
    assert L.active_configs(db)["USDKRW"] == {"window": 1825, "cond": "none"}
    assert [v["status"] for v in store.versions("BASELINE:USDKRW")] == ["seed", "promoted", "rollback"]
    view = L.build_learning(db, "2025-12-31")
    assert view["lastCycle"]["promoted"] == [] and view["rule"]["rollbackHoldDays"] == 364
    assert next(m for m in view["models"] if m["key"] == "BASELINE:USDKRW")["status"] == "rollback"
    assert any("되돌린" in s and "364일" in s for s in view["limits"])
    assert L.active_selections(tmp_path / "none.sqlite3") == {} and not (tmp_path / "none.sqlite3").exists()


def test_cycle_keeps_going_when_one_step_fails(db, monkeypatch):
    def boom(*a, **k):
        raise sqlite3.OperationalError("disk I/O error: /secret/path")
    monkeypatch.setattr(L, "score_bok", boom)
    out = L.cycle(db, "2026-06-18", bok_rows=[])
    assert out["detail"]["errors"] == ["bok: OperationalError"] and out["recorded"] == 12      # 종류만 적고 내용은 적지 않는다
    assert "secret" not in json.dumps(out, ensure_ascii=False) and len(out["detail"]["decisions"]) == 6
    with pytest.raises(ValueError):
        L.cycle(db, "2026/06/19")


def test_cli_runs_cycle_and_rollback(db, capsys):
    assert L.main(["--db", str(db), "--date", "2026-06-18"]) == 0
    assert "기록 12건" in capsys.readouterr().out
    assert L.main(["--db", str(db), "--date", "2026-06-18"]) == 0 and "건너뜀" in capsys.readouterr().out
    assert L.main(["--db", str(db), "--date", "2026-06-19", "--rollback", L.BOK_KEY]) == 2      # 되돌릴 버전이 없다


# ── 도전자 등록부: 입력 구성이 다른 후보(결합 모형)
SPEC = forecast.MARKET_SPEC


def rival_rows(n=40, *, market_good=True):
    """market_good: 결과가 시장 스프레드를 정확히 따라가고 압력 지수는 같은 신호에 잡음이 섞인 회의 표본(결합 지수가 더 정확하다).
    market_good=False 면 압력 지수가 정확하고 스프레드는 결과와 반대로 움직인다."""
    sig, junk = [0.9 * e for e in noise(n, 4)], noise(n, 11)
    rows = []
    for i in range(n):
        y = 0 if sig[i] < -0.35 else 2 if sig[i] > 0.35 else 1
        pressure = max(-1.0, min(1.0, sig[i] + 0.6 * junk[i])) if market_good else sig[i]
        rows.append({"meeting_date": day("2021-01-14", 45 * i), "pressure": round(pressure, 4), "y": y, "quality": 1.0,
                     "msb91_spread": round(0.25 * (sig[i] if market_good else -sig[i]), 4)})
    return rows


RIVAL = rival_rows()
PLAIN30 = L.refit([(r["pressure"], r["y"]) for r in RIVAL[:30]], RIVAL[29]["meeting_date"], "2025-01-01")
CALM = {"pressure": 0.0, "msb91_spread": 0.0}             # 오늘 입력: 두 모형 모두 동결 쪽
TENSE = {"pressure": 0.0, "msb91_spread": 0.25}           # 오늘 입력: 스프레드만 인상 쪽


def test_refit_with_index_keeps_the_spec_and_names_the_version():
    plain = L.refit(DATA, "2025-12-01", "2026-01-01")
    assert plain["model_version"] == "ord_logit@learn-n40-20260101" and "index" not in plain and L.index_of(plain) is None
    comb = L.refit(DATA, "2025-12-01", "2026-01-01", index=SPEC)
    assert comb["model_version"] == "combined_msb91-v1@learn-n40-20260101" and L.valid_params(comb)
    assert comb["index"] == {k: SPEC[k] for k in forecast.INDEX_KEYS} and L.index_of(comb)["weight"] == 0.5
    assert not L.valid_params({**comb, "index": {"id": "x"}})
    assert L._x({"pressure": 0.4, "msb91_spread": 0.125}, None) == 0.4
    assert L._x({"pressure": 0.4, "msb91_spread": 0.125}, SPEC) == pytest.approx(0.5 * 0.4 + 0.5 * 0.5)
    assert L._x({"pressure": 0.4}, SPEC) is None and L._x({"pressure": 0.4, "msb91_spread": 0.1}, {**SPEC, "indicator": "OTHER"}) is None


def test_registered_challenger_is_judged_by_the_same_guardrails():
    champ = champion(PLAIN30, through=RIVAL[29]["meeting_date"])
    alone = L.decide_bok(champ, None, RIVAL, "2026-01-01")                           # 등록 후보가 없으면 지금까지와 같다
    assert "challengers" not in alone["metrics"] and alone["candidate"]["version"].startswith("ord_logit@learn")
    d = L.decide_bok(champ, None, RIVAL, "2026-01-01", challengers=[SPEC], current=CALM)
    m = d["metrics"]
    assert d["action"] == "promote" and d["candidate"]["version"] == "combined_msb91-v1@learn-n40-20260101"
    assert d["candidate"]["params"]["index"]["id"] == SPEC["id"] and m["picked"] == SPEC["id"] and "등록 후보 combined_msb91@v1" in d["reason"]
    assert m["nOos"] == 10 and m["improvement"] >= L.BOK_MARGIN and m["tStat"] >= L.MIN_T and m["probShift"] <= L.MAX_PROB_SHIFT
    assert m["challengers"][0]["index"] == SPEC["id"] and m["challengers"][0]["nOos"] == 10
    assert m["walkForwardRps"] == alone["metrics"]["walkForwardRps"]                 # 추이에 쓰는 값은 현 구성 그대로다

    tense = L.decide_bok(champ, None, RIVAL, "2026-01-01", challengers=[SPEC], current=TENSE)     # 오늘 입력에서 확률이 크게 갈린다
    assert tense["action"] == "hold" and "지금 입력에서" in tense["reason"] and "자동 승격하지 않는다" in tense["reason"]
    assert tense["metrics"]["probShift"] > L.MAX_PROB_SHIFT
    few = L.decide_bok(champion(PLAIN30, through=RIVAL[37]["meeting_date"]), None, RIVAL, "2026-01-01", challengers=[SPEC], current=CALM)
    assert few["action"] == "hold" and "2회로 4회보다 적다" in few["reason"] and few["metrics"]["challengers"][0]["nOos"] == 2
    no_data = L.decide_bok(champ, None, [{k: v for k, v in r.items() if k != "msb91_spread"} for r in RIVAL], "2026-01-01",
                           challengers=[SPEC], current=CALM)                         # 시장금리 값이 없으면 등록 후보는 견주지 않는다
    assert "challengers" not in no_data["metrics"] and no_data["candidate"]["version"].startswith("ord_logit@learn")
    unknown = L.decide_bok(champ, None, RIVAL, "2026-01-01", challengers=[{**SPEC, "indicator": "OTHER"}], current=CALM)
    assert "challengers" not in unknown["metrics"]


def test_challenger_with_noise_signal_is_not_promoted():
    rows = rival_rows(market_good=False)                                             # 압력 지수가 맞고 스프레드는 반대로 움직인다
    champ = champion(L.refit([(r["pressure"], r["y"]) for r in rows[:30]], rows[29]["meeting_date"], "2025-01-01"),
                     through=rows[29]["meeting_date"])
    d = L.decide_bok(champ, None, rows, "2026-01-01", challengers=[SPEC], current=CALM)
    assert d["metrics"]["challengers"][0]["improvement"] < 0 and "picked" not in d["metrics"]
    assert d["candidate"]["version"].startswith("ord_logit@learn")


def test_promoted_challenger_is_rolled_back_when_the_previous_version_does_better():
    rows = rival_rows(market_good=False)
    good = L.refit([(r["pressure"], r["y"]) for r in rows[:30]], rows[29]["meeting_date"], "2025-01-01")
    comb = {"theta_cut": -2.0, "theta_hold": 2.0, "beta": 6.0, "temperature": 1.0, "index": {k: SPEC[k] for k in forecast.INDEX_KEYS},
            "trained_through": rows[29]["meeting_date"]}
    champ = {"version": "combined-bad", "status": "promoted", "promoted_on": rows[29]["meeting_date"], "params": comb}
    d = L.decide_bok(champ, {"version": "plain-good", "params": good}, rows, "2026-01-01")
    assert d["action"] == "rollback" and d["candidate"]["version"] == "plain-good" and d["metrics"]["afterPromotionN"] == 10
    assert d["metrics"]["previousRps"] < d["metrics"]["currentRps"]
    stale = L.decide_bok(champ, None, [{k: v for k, v in r.items() if k != "msb91_spread"} for r in rows], "2026-01-01")
    assert stale["action"] == "hold" and "시장금리 값 없음" in stale["reason"]        # 결합 계수인데 입력을 만들 수 없다


def test_active_params_carry_the_index_and_reject_broken_ones(tmp_path):
    db = tmp_path / "v.sqlite3"
    store = L.LearningStore(db)
    comb = L.refit(DATA, "2025-12-01", "2026-01-01", index=SPEC)
    store.add_version(L.BOK_KEY, comb["model_version"], "promoted", comb, "2026-01-01", "테스트")
    got = L.active_params(db)
    assert got["index"]["id"] == SPEC["id"] and got["model_version"] == comb["model_version"]
    assert forecast.current_params(db_path=db)["index"]["weight"] == 0.5
    store.add_version(L.BOK_KEY, "broken", "promoted", {**comb, "index": {"id": "x", "weight": 9}}, "2026-01-02", "테스트")
    assert L.active_params(db) is None                                               # 깨진 구성은 쓰지 않는다(파일 계수로 돌아간다)
    assert "index" not in forecast.current_params(db_path=db)


def _report(tmp_path, **combined):
    path = tmp_path / "bt.json"
    base = {"spec": dict(SPEC), "status": "evaluated", "passed": True, "formula": "x = 0.5·P + 0.5·m", "period": "2024-01-11 ~ 2026-11-26",
            "evaluations": 24, "criteria": [{"id": 1, "text": "t", "passed": True, "combined": 0.07, "reference": 0.1}],
            "rpss_vs_b2": {"value": 0.3}, "rpss_vs_ours": {"value": 0.1}}
    path.write_text(json.dumps({"combined": {**base, **combined}}, ensure_ascii=False), encoding="utf-8")
    return path


def test_challenger_registry_needs_a_passed_preregistered_evaluation(tmp_path):
    book = tmp_path / "params" / "challengers.json"
    assert L.registered_challengers(book) == []
    for bad in (_report(tmp_path, passed=False), _report(tmp_path, status="insufficient"), _report(tmp_path, spec={"id": "other@v1"}),
                tmp_path / "missing.json"):
        with pytest.raises(ValueError):
            L.register_challenger(SPEC["id"], "2026-11-30", report_path=bad, path=book)
    with pytest.raises(ValueError):
        L.register_challenger("unknown@v9", "2026-11-30", report_path=_report(tmp_path), path=book)
    assert not book.exists()
    entry = L.register_challenger(SPEC["id"], "2026-11-30", report_path=_report(tmp_path), path=book)
    assert entry["registered_on"] == "2026-11-30" and entry["evidence"]["criteria"][0]["passed"] is True
    again = L.register_challenger(SPEC["id"], "2026-12-05", report_path=_report(tmp_path), path=book)      # 이미 있으면 그대로
    assert again["registered_on"] == "2026-11-30" and len(json.loads(book.read_text(encoding="utf-8"))["challengers"]) == 1
    assert L.registered_challengers(book) == [dict(SPEC)]
    book.write_text(json.dumps({"challengers": [{"id": "unknown@v9"}, {"id": SPEC["id"]}, {"id": SPEC["id"]}]}), encoding="utf-8")
    assert L.registered_challengers(book) == [dict(SPEC)]                             # 모르는 id 와 중복은 뺀다
    book.write_text("{", encoding="utf-8")
    assert L.registered_challengers(book) == []
    assert L.main(["--register", "unknown@v9"]) == 2


def test_shipped_registry_matches_the_preregistered_spec():
    """저장소에 든 등록부: 사전 등록 A 를 통과한 결합 모형 하나. 운영 계수 파일과는 별개다."""
    assert L.registered_challengers() == [dict(SPEC)]
    entry = json.loads(L.CHALLENGERS_PATH.read_text(encoding="utf-8"))["challengers"][0]
    assert entry["id"] == "combined_msb91@v1" and all(c["passed"] for c in entry["evidence"]["criteria"])
    assert "index" not in forecast.current_params(forecast.PARAMS_PATH)


# ── 신호 출처별 병행 기록(규칙·LLM)
FEATS = {"centralbank": [{"id": "KR_BASE_RATE.level", "label": "기준금리", "value": 3.0, "unit": "%", "as_of": "2026-02-20"},
                         {"id": "KR_MSB1Y.spread_vs_base", "label": "스프레드", "value": 0.25, "unit": "%p", "as_of": "2026-02-20"}]}
PRM = {"theta_cut": -2.0, "theta_hold": 2.0, "beta": 4.0, "temperature": 1.0, "weights": forecast.DEFAULT_WEIGHTS}


def _track_snapshot(meeting, vintage, source, probs=None, **extra):
    rule = forecast.ordinal_probs(forecast.pressure_index(L.rules.signals(FEATS))[0], -2.0, 2.0, 4.0, 1.0)
    probs = probs or {k: round(v, 4) for k, v in rule.items()}
    return _snapshot(meeting, vintage, probs, signal_source=source, model_params=PRM, inputs={"features": FEATS}, **extra)


def test_rule_probs_recompute_from_sealed_inputs_without_llm():
    rec = _track_snapshot("2026-02-26", "2026-02-20", "llm", {"cut": 0.1, "hold": 0.6, "hike": 0.3})
    rule = L.rule_probs(rec)
    pressure, _ = forecast.pressure_index(L.rules.signals(FEATS))
    assert pressure > 0 and rule == forecast.ordinal_probs(pressure, -2.0, 2.0, 4.0, 1.0) and rule["hike"] > rule["cut"]
    comb = {**PRM, "index": {k: SPEC[k] for k in forecast.INDEX_KEYS}}
    assert L.rule_probs({**rec, "model_params": comb}) is None                       # 결합 계수인데 시장 입력이 기록에 없다
    with_market = L.rule_probs({**rec, "model_params": comb, "market_input": {"m": -1.0}})
    assert with_market["hike"] < rule["hike"]


def test_signal_tracks_are_recorded_side_by_side_and_scored_after_the_meeting(tmp_path):
    db = tmp_path / "tracks.sqlite3"
    fill(db, "KR_BASE_RATE", daily("2026-01-01", [3.0] * 56 + [3.25] * 13))          # 02-26 회의에서 인상, 마지막 03-10
    docs, snaps = meetings.DocStore(db), freeze.SnapshotStore(db)
    docs.add_meeting("2026-01-15", None, "t")
    docs.add_meeting("2026-02-26", None, "t")
    llm_probs = {"cut": 0.1, "hold": 0.6, "hike": 0.3}
    snaps.append(_track_snapshot("2026-01-15", "2026-01-13", "llm", llm_probs))      # 이미 지난 회의: 뒤늦게 채워 넣지 않는다
    snaps.append(_track_snapshot("2026-02-26", "2026-02-20", "llm", llm_probs))      # LLM 신호였던 날: 두 벌
    snaps.append(_track_snapshot("2026-02-26", "2026-02-23", "mixed", llm_probs))    # 일부만 LLM: LLM 쪽으로 남긴다
    snaps.append(_track_snapshot("2026-02-26", "2026-02-24", "rules"))               # 규칙 신호였던 날: 규칙 쪽만
    snaps.append(freeze.seal({"forecast_id": "fc_BOK_UNKNOWN_asof_20260222", "created_at": "2026-02-22T00:00:00Z", "inputs_hash": "sha256:x",
                              "meeting_date": None, "inputs_vintage": "2026-02-22", "probs": llm_probs, "model_version": "ord_logit@loo-n47",
                              "signal_source": "llm", "model_params": PRM, "inputs": {"features": FEATS}}))      # 회의 일정 없음
    snaps.append(_snapshot("2026-02-26", "2026-02-21", llm_probs))                   # 옛 형식(신호 출처 없음)
    broken = {**_track_snapshot("2026-02-26", "2026-02-19", "llm", llm_probs), "payload_hash": "sha256:bad"}
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO forecast_snapshots VALUES (?, ?, ?, ?, ?)",
                     (broken["forecast_id"], broken["created_at"], "sha256:x", "sha256:bad", json.dumps(broken)))
    store, obs = L.LearningStore(db), ObservationStore(db)
    assert L.record_signal_tracks(store, db, "2026-02-24") == {"recorded": 5, "rules": 3, "llm": 2, "skipped": 1}
    assert L.record_signal_tracks(store, db, "2026-02-24")["recorded"] == 0          # 다시 돌려도 한 번만 남는다
    preds = {p["pred_id"]: p for p in store.predictions("WHERE target LIKE 'BOK_RATE:%'")}
    assert set(preds) == {f"BOK_RATE:{n}|2026-02-26|2026-02-{d}" for n, d in (("rules", 20), ("rules", 23), ("rules", 24), ("llm", 20), ("llm", 23))}
    rule = preds["BOK_RATE:rules|2026-02-26|2026-02-20"]
    assert rule["probs"] == preds["BOK_RATE:rules|2026-02-26|2026-02-24"]["probs"] and store.verify(rule)
    assert rule["probs"]["up"] == round(L.rule_probs(_track_snapshot("2026-02-26", "2026-02-20", "llm"))["hike"], 6)
    assert preds["BOK_RATE:llm|2026-02-26|2026-02-20"]["probs"] == {"down": 0.1, "hold": 0.6, "up": 0.3}
    assert (rule["due_on"], rule["made_on"], rule["base_value"], rule["horizon"]) == ("2026-02-26", "2026-02-20", 3.0, "NEXT_MEETING")
    assert rule["model_version"] == "ord_logit@loo-n47+rules" and preds["BOK_RATE:llm|2026-02-26|2026-02-23"]["model_version"].endswith("+mixed")

    assert L.score_signal_tracks(store, obs, "2026-02-26") == {"scored": 0, "pending": 3, "broken": 0}     # 결과 미확정
    assert L.score_signal_tracks(store, obs, "2026-03-10") == {"scored": 3, "pending": 0, "broken": 0}
    assert L.score_signal_tracks(store, obs, "2026-03-11")["scored"] == 0
    scored = {r["pred_id"]: json.loads(r["detail"]) for r in store._all("SELECT * FROM prediction_scores")}
    # 규칙: 마지막 기록(02-24)과 두 출처가 함께 남긴 마지막 날(02-23)의 것. LLM: 02-23 하나(마지막이자 짝). 02-20 은 채점하지 않는다
    assert {k: (v["last"], v["paired"]) for k, v in scored.items()} == {
        "BOK_RATE:rules|2026-02-26|2026-02-24": (True, False), "BOK_RATE:rules|2026-02-26|2026-02-23": (False, True),
        "BOK_RATE:llm|2026-02-26|2026-02-23": (True, True)}
    view = L.signal_tracks_view(db, "2026-03-10")
    assert view["recorded"]["rules"] == {"n": 3, "first": "2026-02-20", "last": "2026-02-24"} and view["recorded"]["llm"]["n"] == 2
    assert view["scored"]["rules"]["n"] == 1 and view["scored"]["llm"]["n"] == 1 and view["paired"]["n"] == 1
    pair = view["paired"]["meetings"][0]
    assert (pair["meeting"], pair["madeOn"], pair["outcome"]) == ("2026-02-26", "2026-02-23", "up")
    assert pair["llmRps"] == round(model.rps([0.1, 0.6, 0.3], 2), 4) and view["paired"]["rpsDiff"] == round(pair["llmRps"] - pair["rulesRps"], 4)
    assert view["scored"]["llm"]["hits"] == 0 and "따로 부르지 않습니다" in view["note"]
    live = L._live(store, "2026-03-10")
    assert live["signalTracks"] == {"rules": {"n": 1, "rps": view["scored"]["rules"]["rps"]}, "llm": {"n": 1, "rps": pair["llmRps"]}}
    assert live["n"] == 0 and live["baseline"]["n"] == 0 and "BOK_RATE:rules" not in live["byTarget"]       # 누적 채점 수에는 넣지 않는다
    empty = L.signal_tracks_view(tmp_path / "none.sqlite3", "2026-03-10")
    assert empty["paired"]["n"] == 0 and empty["scored"]["rules"] == {"n": 0, "rps": None, "brier": None, "hits": 0}


def test_cycle_records_signal_tracks_and_summary_lists_challengers(db, tmp_path):
    docs, snaps = meetings.DocStore(db), freeze.SnapshotStore(db)
    docs.add_meeting("2026-07-16", None, "t")
    snaps.append(_track_snapshot("2026-07-16", "2026-06-18", "llm", {"cut": 0.1, "hold": 0.6, "hike": 0.3}))
    book = tmp_path / "challengers.json"
    L.register_challenger(SPEC["id"], "2026-06-01", report_path=_report(tmp_path), path=book)
    out = L.cycle(db, "2026-06-18", bok_rows=RIVAL, challengers_path=book)
    assert out["detail"]["errors"] == [] and out["recorded"] == 12                   # 기준선 기록 수는 그대로다
    assert out["detail"]["signalTracks"] == {"recorded": 2, "rules": 1, "llm": 1, "skipped": 0, "scored": 0, "pending": 0, "broken": 0}
    bok = next(d for d in out["detail"]["decisions"] if d["model"] == L.BOK_KEY)
    assert bok["metrics"]["challengers"][0]["index"] == SPEC["id"] and bok["action"] == "hold"      # 계수 파일의 seed 는 모든 회의를 이미 봤다
    view = L.build_learning(db, "2026-06-18", challengers_path=book)
    assert view["signalTracks"]["recorded"]["rules"]["n"] == 1 and view["signalTracks"]["paired"]["n"] == 0
    assert view["nextScoring"]["open"] == 12                                         # 병행 기록은 '채점을 기다리는 예측' 수에 넣지 않는다
    ch = view["challengers"][0]
    assert (ch["id"], ch["registeredOn"], ch["known"]) == (SPEC["id"], "2026-06-01", True) and ch["lastJudged"]["index"] == SPEC["id"]
    assert any("사전 등록" in s for s in view["limits"]) and view["scored"]["signalTracks"]["rules"] == {"n": 0, "rps": None}
    assert L.build_learning(db, "2026-06-18", challengers_path=tmp_path / "none.json")["challengers"] == []
    json.dumps(view, ensure_ascii=False, allow_nan=False)


def test_readable_turns_internal_version_names_into_words():
    """판정 사유 문장에 섞인 설정 이름을 화면용으로 풀어 쓴다(저장된 문장은 바꾸지 않는다)."""
    text = "가장 나은 도전자 baseline:BOK@all-dir_recent 의 표본 외 RPS 개선 +1.2% 이 기준 5% 에 못 미친다"
    out = L.readable(text)
    assert "baseline:" not in out and "@" not in out
    assert "가장 나은 도전자 '전체 기간·직전 변경 방향·경과 기간(182일) 조건' 설정의 표본 외 RPS 개선 +1.2%" in out
    assert L.readable("baseline:KOSPI@w730: 지금 확률이 30%p 바뀐다") == "'최근 730일·조건 없음' 설정: 지금 확률이 30%p 바뀐다"
    assert L.readable("baseline:FED@all-dir 로 되돌린다") == "'전체 기간·직전 변경 방향 조건' 설정 로 되돌린다"
    combined = L.readable("새 회의 4회에서 등록 후보 combined_msb91@v1: 표본 외 RPS +6.0% 개선(t=2.1), 가드레일 통과")
    assert "combined_msb91" not in combined and "결합 모형" in combined and "+6.0%" in combined
    assert L.readable("표본 외 RPS 개선 +0.0% 이 기준 5% 에 못 미친다") == "표본 외 RPS 개선 +0.0% 이 기준 5% 에 못 미친다"
    assert L.readable(None) is None
