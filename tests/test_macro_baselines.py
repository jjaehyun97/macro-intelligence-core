"""통계적 기준선(baselines): 경험 빈도, 워크포워드 채점, 전파 경로, 시나리오 가정 경로."""
import json
from datetime import date, timedelta

import pytest

from macro import baselines as b
from macro import realviews as rv
from macro.collect import period_end

USD, FED, KTB = b.TARGET_BY_ID["USDKRW"], b.TARGET_BY_ID["FED"], b.TARGET_BY_ID["KTB3Y"]
UNITS = {"USDKRW": "원", "KR_KOSPI": "지수", "KR_APT_SEOUL": "지수", "KR_CCSI": "지수", "KR_HOUSEHOLD_CREDIT": "십억원"}


class Obs:
    """get_as_of 만 흉내 낸 저장소. data: {지표: [(period, 값)]}. as_of 뒤에 끝나는 기간은 돌려주지 않는다."""

    def __init__(self, data):
        self.data = data

    def get_as_of(self, indicator, as_of, period=None):
        return [{"period": p, "value": v, "unit": UNITS.get(indicator, "%"), "source": "ecos",
                 "source_url": "https://ecos.bok.or.kr/api/SECRETKEY/x"}
                for p, v in self.data.get(indicator, []) if period_end(p).isoformat() <= as_of]


def daily(start, values):
    d0 = date.fromisoformat(start)
    return [((d0 + timedelta(days=i)).isoformat(), float(v)) for i, v in enumerate(values)]


def rows(pairs, indicator="USDKRW"):
    return rv._rows(Obs({indicator: pairs}), indicator, "2099-01-01")


def trend(n, rate=0.002, start=1000.0):
    return [start * (1 + rate) ** i for i in range(n)]


# 금리: 동결 400일 → 60일마다 인상 6번 → 동결 400일 → 60일마다 인하 6번 → 동결 400일
RATE_PATH = [1.0] * 400 + [1.0 + 0.25 * (k + 1) for k in range(6) for _ in range(60)] + [2.5] * 400 \
    + [2.5 - 0.25 * (k + 1) for k in range(6) for _ in range(60)] + [1.0] * 400


# ── 격자·분류·설정
def test_grid_fills_only_short_gaps():
    start, values = b.grid(rows([("2026-01-02", 1.0), ("2026-01-05", 2.0), ("2026-01-30", 3.0), ("2026-01-31", 3.5)]))
    assert start == date(2026, 1, 2) and values[:4] == [1.0, 1.0, 1.0, 2.0]          # 주말은 금요일 값
    assert values[13] == 2.0 and values[14] is None                                 # 10일보다 오래된 값은 쓰지 않는다
    assert values[28:] == [3.0, 3.5] and b.grid([]) == (None, [])


def test_change_and_classification_edges():
    assert b.change_of(USD, 1000, 1015) == 1.5 and b.classify(USD, 1.5) == 1        # 딱 보합 폭이면 보합
    assert (b.classify(USD, 1.5001), b.classify(USD, -1.5), b.classify(USD, -1.5001)) == (2, 1, 0)
    assert b.change_of(KTB, 3.0, 3.1) == 10.0 and (b.classify(KTB, 10.0), b.classify(KTB, 10.1)) == (1, 2)
    assert b.change_of(FED, 4.0, 4.25) == 25.0
    assert (b.classify(FED, 25.0), b.classify(FED, 0.0), b.classify(FED, -25.0)) == (2, 1, 0)
    assert b.change_of(USD, 0, 10) is None                                            # 0 으로 나누지 않는다


def test_config_validation_and_candidates():
    for bad in ({"cond": "x"}, {"window": 10}, {"window": True}, {"window": 1.5}, {"window": "730"}):
        with pytest.raises(ValueError):
            b.normalize(bad)
    assert b.normalize(None) == {"window": None, "cond": "none"}
    assert b.version_of(USD, {"window": 730}) == "baseline:USDKRW@w730"
    assert b.version_of(FED, b.default_config(FED)) == "baseline:FED@all-dir"
    assert all(b.default_config(t) in b.candidates(t) for t in b.TARGETS)
    assert {t.id for t in b.TARGETS if t.core} == {"BOK", "FED", "USDKRW"}          # 웹 mock.ts 의 전망 대상


# ── 경험 빈도
def test_probs_are_smoothed_empirical_frequencies():
    eng = b.Engine([1000.0] * 400, USD, 30)
    assert eng.probs(399) == [1 / 373, 371 / 373, 1 / 373]                           # 끝난 구간 370개가 모두 보합
    assert eng.probs(278) is None and eng.probs(279) is not None                     # 끝난 구간 250개부터 확률을 낸다
    assert eng.counts(399) == [[0, 370, 0]] and len(eng.sample(399)) == 370
    assert b.to_pct(eng.probs(399)) == {"down": 0, "hold": 100, "up": 0}
    assert b.to_pct([0.335, 0.335, 0.33]) == {"down": 34, "hold": 33, "up": 33}      # 합은 항상 100


def test_probs_use_only_intervals_that_already_ended():
    values = [1000.0 + (i % 7) for i in range(700)]
    later = values[:400] + [v * 3 for v in values[400:]]                             # 400일 뒤만 다른 두 세계
    a, c = b.Engine(values, USD, 30), b.Engine(later, USD, 30)
    assert a.probs(399) == c.probs(399) and a.probs(450) != c.probs(450)
    assert b._states(RATE_PATH[:700], "dir_recent")[0] == b._states(RATE_PATH, "dir_recent")[0][:700]


def test_window_limits_how_far_back_we_count():
    values = [1000.0] * 800 + trend(800)                                             # 앞은 보합만, 뒤는 30일에 +6%
    t = len(values) - 1
    whole, recent = b.Engine(values, USD, 30).probs(t), b.Engine(values, USD, 30, {"window": 300}).probs(t)
    assert 0.4 < whole[2] < 0.6 and recent[2] > 0.95 and abs(sum(recent) - 1) < 1e-12


def test_policy_rate_is_conditioned_on_last_change_direction():
    plain, cond = b.Engine(RATE_PATH, FED, 91), b.Engine(RATE_PATH, FED, 91, {"cond": "dir"})
    up_plain, up_cond = plain.probs(600)[2], cond.probs(600)[2]                      # 인상기 한복판
    assert up_cond > up_plain + 0.1 and abs(sum(cond.probs(600)) - 1) < 1e-12
    assert cond.probs(1360)[0] > plain.probs(1360)[0] + 0.1                          # 인하기 한복판
    t = len(RATE_PATH) - 1                                                           # 마지막 인하 뒤 459일
    recent = b.Engine(RATE_PATH, FED, 91, {"cond": "dir_recent"})
    assert recent.state[t] == 4 and recent.probs(t)[1] > cond.probs(t)[1]            # 오래 멈춘 상태를 따로 세면 동결이 늘어난다


def test_forecast_returns_none_for_horizons_without_history():
    out = b.forecast(rows(daily("2024-01-01", [1000.0] * 400)), USD)
    assert out["1M"] is not None and out["12M"] is None and abs(sum(out["1M"]) - 1) < 1e-12
    assert b.forecast([], USD) == {"1M": None, "3M": None, "6M": None, "12M": None}


# ── 워크포워드 채점
def test_walk_forward_says_so_when_baseline_loses_to_no_change():
    flat = b.walk_forward(rows(daily("2022-01-01", [1000.0] * 800)), USD, None, "1M")
    assert flat["rpsNoChange"] == 0 and flat["beatsNoChange"] is False and flat["skillVsNoChange"] is None   # 무변화 기준이 완벽한 경우
    assert all(i[1] > 0 for i in flat["items"])                                      # 기준선은 가산값만큼 틀린다
    assert flat["outcomeShare"] == {"down": 0.0, "hold": 100.0, "up": 0.0} and flat["beatsUniform"] is True
    up = b.walk_forward(rows(daily("2022-01-01", trend(800))), USD, None, "1M")
    assert up["rpsNoChange"] == 0.5 and up["beatsNoChange"] is True and up["skillVsNoChange"] > 0.9
    assert up["n"] == len(up["items"]) and up["from"] < up["to"] and up["nIndependent"] >= 1
    assert [i[0] for i in up["items"]] == sorted(i[0] for i in up["items"])           # 시간 순서
    assert b.walk_forward(rows(daily("2022-01-01", [1000.0] * 100)), USD, None, "1M") is None
    assert b.walk_forward([], USD, None, "1M") is None


def test_walk_forward_scores_each_origin_with_past_data_only():
    values = [1000.0] * 400 + trend(400)                                             # 보합만 보다가 갑자기 오른다
    wf = b.walk_forward(rows(daily("2022-01-01", values)), USD, None, "1M")
    first_up = next(i for i in wf["items"] if i[3] == 2)
    assert first_up[1] > 0.49                   # 그때까지 상승 사례가 없어 보합 100% 로 틀린다(미래를 미리 보지 않았다는 뜻)
    assert wf["items"][-1][1] < first_up[1]     # 사례가 쌓이면 나아진다


# ── 화면 묶음
def _targets_obs(extra=None):
    fed = [0.25] * 300 + [1.0] * 200 + [2.5] * 200 + [4.0] * 300 + [3.75] * 200
    wave = [1300 + 60 * ((i % 240) / 120 - 1 if i % 240 < 120 else 1 - (i % 240 - 120) / 120) + i * 0.05 for i in range(1200)]
    data = {"FED_UPPER": daily("2023-01-01", fed), "USDKRW": daily("2023-01-01", wave), "KR_KOSPI": daily("2026-01-01", [2600.0] * 100)}
    return Obs({**data, **(extra or {})}), "2026-04-14"


def test_build_targets_carries_period_source_and_scores():
    obs, as_of = _targets_obs()
    out = b.build_targets(obs, as_of)
    assert [t["id"] for t in out["targets"]] == ["FED", "USDKRW"]                    # 자료가 없거나 짧은 대상은 뺀다
    assert out["isBaseline"] is True and "기준선" in out["method"] and out["horizonDays"]["3M"] == 91
    for t in out["targets"]:
        assert t["isBaseline"] is True and t["period"] == as_of and t["source"] == "한국은행 ECOS" and t["core"]
        assert t["modelCovered"] is False and t["confidence"] is None and as_of in t["currentNote"]
        assert set(t["horizons"]) == {"1M", "3M", "6M", "12M"}
        assert all(sum(p.values()) == 100 for p in t["horizons"].values())
        assert all(s["n"] > 0 and s["rpsNoChange"] >= 0 and "items" not in s for s in t["score"].values())
        assert "무변화 기준보다" in t["verdict"] and t["signal"] in ("stable", "watch", "warning") and t["outcomeRule"]
    fed, usd = out["targets"]
    assert fed["current"] == "3.75%" and fed["version"] == "baseline:FED@all-dir" and fed["detail"]["3M"]["state"] == "직전 변경이 인하"
    assert usd["current"].endswith("원") and usd["detail"]["1M"]["p10"] <= usd["detail"]["1M"]["median"] <= usd["detail"]["1M"]["p90"]
    assert usd["detail"]["1M"]["levelP10"] <= usd["detail"]["1M"]["levelMedian"] <= usd["detail"]["1M"]["levelP90"]
    assert usd["weeklyChange"]["horizon"] == "3M" and usd["weeklyChange"]["label"].endswith("확률")
    text = json.dumps(out, ensure_ascii=False)                                       # NaN·Infinity 없이 JSON 이 된다
    assert "SECRETKEY" not in text and "source_url" not in text
    assert b.build_targets(Obs({}), as_of) is None


def test_build_targets_reports_baseline_worse_than_no_change():
    obs = Obs({"USDKRW": daily("2023-01-01", [1000.0] * 1200)})                      # 한 번도 움직이지 않은 환율
    usd = b.build_targets(obs, "2026-04-14")["targets"][0]
    assert all(s["beatsNoChange"] is False for s in usd["score"].values())
    assert "무변화 기준보다 나은 기간 없음, 못한 기간 1M·3M·6M·12M" in usd["verdict"]


def test_build_targets_uses_given_configs_and_optional_fed_range():
    lower = [(p, v - 0.25) for p, v in _targets_obs()[0].data["FED_UPPER"]]
    obs, as_of = _targets_obs({"FED_LOWER": lower})
    out = b.build_targets(obs, as_of, {"USDKRW": {"window": 730, "cond": "none"}, "FED": {"window": 5}})
    fed, usd = out["targets"]
    assert usd["version"] == "baseline:USDKRW@w730" and usd["config"]["window"] == 730
    assert fed["version"] == "baseline:FED@all-dir"                                  # 깨진 설정은 기본 설정으로
    assert fed["current"] == "3.50~3.75%"                                            # 하단을 수집하고 있을 때만 범위로 적는다


def test_value_on_waits_until_the_due_date_is_covered():
    r = rows([("2026-01-08", 1.0), ("2026-01-09", 2.0)])
    assert b.value_on(r, date(2026, 1, 10)) is None                                  # 토요일: 아직 뒤 관측이 없다
    r = rows([("2026-01-08", 1.0), ("2026-01-09", 2.0), ("2026-01-12", 3.0)])
    assert b.value_on(r, date(2026, 1, 10))[1:3] == ("2026-01-09", 2.0)              # 기한 이전 마지막 관측
    assert b.value_on(r, date(2026, 1, 12))[2] == 3.0 and b.value_on([], date(2026, 1, 1)) is None


# ── 전파 경로
def _transmission_obs():
    return Obs({
        "KR_BASE_RATE": daily("2026-05-01", [2.5] * 76 + [2.75] * 42 + [3.0] * 15),   # 07-16, 08-27 인상. 마지막 09-10
        "KR_CD91": daily("2026-05-01", [2.6] * 76 + [2.85] * 42 + [3.1] * 15),
        "KR_LOAN_RATE_HH": [("2026-05", 4.4), ("2026-06", 4.5), ("2026-07", 4.6), ("2026-08", 4.8)],
        "KR_APT_SEOUL": [("2026-06", 100.0), ("2026-08", 102.0)],
        "KR_CCSI": [("2026-06", 106.6), ("2026-09", 103.1)],
        "KR_HOUSEHOLD_CREDIT": [("2026Q1", 1000.0), ("2026Q2", 1010.0)],
    })


def _ind(view, ind):
    return next(i for s in view["stages"] for i in s["indicators"] if i["id"] == ind)


def test_transmission_compares_before_and_after_the_rate_change():
    tr = b.build_transmission(_transmission_obs(), "2026-09-30", ["2026-05-28", "2026-07-16", "2026-08-27"])
    assert tr["lastChange"] == {"date": "2026-08-27", "label": "hike", "bp": 25, "from": 2.75, "to": 3.0}
    assert tr["cycle"] == {"start": "2026-07-16", "label": "hike", "changes": 2, "totalBp": 50, "from": 2.5, "to": 3.0}
    assert tr["decisions"] == [{"date": "2026-07-16", "label": "hike"}, {"date": "2026-08-27", "label": "hike"}]
    assert tr["order"] == ["policy", "market", "lending", "credit", "housing", "consumption"]
    last, cyc = tr["sinceLastChange"], tr["sinceCycleStart"]
    base = _ind(last, "KR_BASE_RATE")
    assert base["before"] == {"value": 2.75, "period": "2026-08-26"} and base["latest"] == {"value": 3.0, "period": "2026-09-10"}
    assert (base["change"], base["unit"], base["move"], base["status"], base["source"]) == (25.0, "bp", "up", "ok", "한국은행 ECOS")
    loan = _ind(last, "KR_LOAN_RATE_HH")                    # 8월은 변경일(08-27) 전에 시작한 달이라 '변경 뒤 값'이 아니다
    assert loan["before"] == {"value": 4.6, "period": "2026-07"} and loan["latest"] is None
    assert loan["change"] is None and loan["status"] == "no_data_after"
    ccsi = _ind(last, "KR_CCSI")
    assert (ccsi["change"], ccsi["unit"], ccsi["move"]) == (-3.5, "p", "down") and ccsi["latest"]["period"] == "2026-09"
    assert _ind(cyc, "KR_LOAN_RATE_HH")["before"]["period"] == "2026-06" and _ind(cyc, "KR_LOAN_RATE_HH")["change"] == 30.0
    assert _ind(cyc, "KR_APT_SEOUL")["change"] == 2.0 and _ind(cyc, "KR_CD91")["change"] == 50.0
    assert _ind(cyc, "KR_HOUSEHOLD_CREDIT")["status"] == "no_data_after"            # 변경 뒤에 시작한 분기가 아직 없다
    assert (base["cycle"], loan["cycle"], _ind(cyc, "KR_HOUSEHOLD_CREDIT")["cycle"]) == ("D", "M", "Q")    # 주기는 기간 표기로 가른다
    assert [s["key"] for s in cyc["stages"]] == ["policy", "market", "lending", "credit", "housing", "consumption"]
    assert "no_data_after" not in tr["rule"] and "발표 전" in tr["rule"]                 # 설명 문장에는 내부 상태 이름을 쓰지 않는다
    assert "SECRETKEY" not in json.dumps(tr, ensure_ascii=False) and "단정할 수 없습니다" in tr["note"]


def test_transmission_handles_no_change_single_change_and_reversal():
    assert b.build_transmission(Obs({"KR_BASE_RATE": daily("2026-01-01", [3.0] * 50)}), "2026-03-01") is None
    assert b.build_transmission(Obs({}), "2026-03-01") is None
    one = b.build_transmission(Obs({"KR_BASE_RATE": daily("2026-01-01", [3.0] * 20 + [3.25] * 20)}), "2026-03-01")
    assert one["cycle"]["changes"] == 1 and one["sinceCycleStart"] is None
    turn = b.build_transmission(Obs({"KR_BASE_RATE": daily("2026-01-01", [2.5] * 10 + [2.75] * 10 + [2.5] * 10)}), "2026-03-01")
    assert turn["lastChange"]["label"] == "cut" and turn["cycle"] == {
        "start": "2026-01-21", "label": "cut", "changes": 1, "totalBp": -25, "from": 2.75, "to": 2.5}


# ── 시나리오
def test_scenarios_start_from_the_actual_rate_and_are_flagged_as_assumptions():
    sc = b.build_scenarios(Obs({"KR_BASE_RATE": daily("2026-01-01", [3.25] * 40)}), "2026-03-01")
    assert sc["currentRate"] == {"value": 3.25, "unit": "%", "period": "2026-02-09", "source": "한국은행 ECOS"}
    by = {s["id"]: s for s in sc["scenarios"]}
    assert set(by) == {"BASE", "HAWKISH", "DOVISH", "CRISIS"}
    assert all(s["isAssumption"] and s["pathMethod"] == "assumption" and s["ratePath"][0] == 3.25 and len(s["ratePath"]) == 13
               and "가정" in s["assumption"] for s in by.values())
    assert by["BASE"]["ratePath"] == [3.25] * 13 and by["HAWKISH"]["ratePath"][1] == 3.5 and by["DOVISH"]["ratePath"][1] == 3.0
    assert by["CRISIS"]["decision"] is None and sc["assetImpacts"] == [] and sc["impactDays"] is None
    assert "예측이 아닙니다" in sc["note"] and b.build_scenarios(Obs({}), "2026-03-01") is None
    # 시나리오 확률은 '모형의 값 그대로'가 아니다: 다음 회의 확률 × (1 − 금융 불안 확률), 금융 불안 확률은 규칙값
    pm = sc["probMethod"]
    assert pm["crisisByCount"] == {"none": 0.05, "one": 0.2, "multi": 0.6} and "(1 − 금융 불안 확률)" in pm["formula"]
    assert "규칙값" in pm["note"] and "0개 5%, 1개 20%, 2개 이상 60%" in pm["note"] and "3개월 확률이 아닙니다" in pm["note"]
    assert "그대로 씁니다" not in sc["note"] and "(1 − 금융 불안 확률)" in sc["note"]
    from macro import forecast
    assert pm["crisisByCount"] == {"none": forecast.crisis_prob({}), "one": forecast.crisis_prob({"a": True}),
                                   "multi": forecast.crisis_prob({"a": True, "b": True})}
    view = forecast.project_scenarios({"cut": 0.0, "hold": 0.61, "hike": 0.39}, pm["crisisByCount"]["one"])
    assert round(view["BASE"], 3) == 0.488 and round(view["HAWKISH"], 3) == 0.312 and view["CRISIS"] == 0.2


def test_scenario_asset_impacts_reuse_past_decision_moves():
    rate = [1.0] * 60 + [1.25] * 60 + [1.5] * 60 + [1.75] * 100                      # 인상 3번
    obs = Obs({"KR_BASE_RATE": daily("2025-01-01", rate), "KR_KOSPI": daily("2025-01-01", trend(280, 0.01)),
               "USDKRW": daily("2025-01-01", [1300.0] * 280)})
    sc = b.build_scenarios(obs, "2025-12-31")
    kospi, usd = (next(a for a in sc["assetImpacts"] if a["id"] == i) for i in ("KR_KOSPI", "USDKRW"))
    assert kospi["impacts"]["HAWKISH"]["decision"] == "hike" and kospi["impacts"]["HAWKISH"]["n"] == 3
    assert kospi["impacts"]["HAWKISH"]["move"] == "up" and kospi["impacts"]["HAWKISH"]["upShare"] == 100 and kospi["unit"] == "%"
    assert usd["impacts"]["HAWKISH"]["move"] == "flat"                              # 중앙값이 ±0.5% 안이면 flat
    assert kospi["impacts"]["BASE"] is None and kospi["impacts"]["DOVISH"] is None   # 사례가 3회 미만이면 비운다
    assert kospi["impacts"]["CRISIS"] is None and sc["impactDays"] == rv.EVENT_DAYS
    assert kospi["source"] == "한국은행 ECOS" and usd["source"] == "한국은행 ECOS"         # 자산마다 출처 기관을 싣는다


def test_build_returns_three_bundles():
    obs, as_of = _targets_obs({"KR_BASE_RATE": daily("2026-01-01", [3.0] * 50 + [3.25] * 54)})
    out = b.build(obs, as_of, [])
    assert set(out) == {"targets", "transmission", "scenarios"} and out["transmission"]["lastChange"]["bp"] == 25
    assert out["scenarios"]["currentRate"]["value"] == 3.25
    assert b.build(Obs({}), as_of) == {"targets": None, "transmission": None, "scenarios": None}


# ── 검수 반영: 정책금리 요약과 독립 사례 수, 점수로 고른 설정의 표시, 주기 표기
def test_policy_events_counts_changes_and_turns():
    assert b.policy_events([1, 1, 1.25, 1.5, None, 1.5, 1.25, 1.25, 1.5], 0, 8) == (4, 2)      # 인상 2 → 인하 1 → 인상 1
    assert b.policy_events([1, 1, 1.25, 1.5, 1.25], 3, 4) == (1, 0)                # 범위 안의 변경만 센다. 첫 방향은 전환이 아니다
    assert b.policy_events([1, 1, 1], 0, 2) == (0, 0) and b.policy_events([], 0, 10) == (0, 0)
    assert b.policy_events([None, None], 0, 1) == (0, 0) and b.policy_events([1, 2], -5, 99) == (1, 0)


def test_policy_headline_states_counted_share_not_adjusted_probability():
    obs, as_of = _targets_obs()                  # 미국 금리: 인상 3번 뒤 인하 1번, 인하 뒤 200일 동결
    fed = b.build_targets(obs, as_of)["targets"][0]
    d = fed["detail"]["3M"]
    eng = b.Engine(b.grid(rv._rows(obs, "FED_UPPER", as_of))[1], FED, 91, {"window": None, "cond": "dir"})
    own = eng.counts(len(eng.values) - 1)[eng.state[-1]]
    assert d["state"] == "직전 변경이 인하" and d["nState"] == sum(own) == 109 and (d["changes"], d["turns"]) == (4, 1)
    assert d["share"] == {"down": 0.0, "hold": 100.0, "up": 0.0}                     # 실제로 센 비율(보정 전)
    assert fed["horizons"]["3M"]["hold"] < 100                                       # 확률은 전체 빈도 쪽으로 당긴 값이라 다르다
    assert "직전 변경이 인하이던 과거 3개월 구간 109개 가운데 금리가 더 오른 비율 0%, 내린 비율 0%, 그대로인 비율 100%였습니다." in fed["headline"]
    assert "기준선 확률은 이 비율을 전체 빈도 쪽으로 보정한 값입니다." in fed["headline"]
    assert "금리 변경 4회·방향 전환 1회에서 나온 표본입니다" in fed["headline"] and fed["headlineHorizon"] == "3M"
    assert len(fed["headline"]) <= 400                                                # 웹 파서가 400자에서 자른다
    plain = b.target_view(obs, as_of, FED, {"window": None, "cond": "none"})         # 조건이 없으면 보정도 없다
    assert plain["headline"].startswith("과거 3개월 구간 ") and "보정한 값" not in plain["headline"]
    usd = b.build_targets(obs, as_of)["targets"][1]
    assert usd["headlineHorizon"] == "3M" and "changes" not in usd["detail"]["3M"]   # 가격 대상의 요약은 그대로다


def test_policy_headline_when_the_current_state_has_no_finished_window():
    obs = Obs({"FED_UPPER": daily("2024-01-01", [1.0] * 600 + [1.25] * 50)})          # 50일 전에 처음 올렸다
    fed = b.target_view(obs, "2025-10-11", FED)
    assert fed["detail"]["3M"]["nState"] == 0 and fed["detail"]["3M"]["share"] is None
    assert "직전 변경이 인상이던 과거 3개월 구간이 없어 전체 과거 구간의 빈도를 씁니다" in fed["headline"]
    assert fed["detail"]["3M"]["changes"] == 1 and fed["detail"]["3M"]["turns"] == 0


def test_selected_config_is_flagged_and_scored_after_the_selection_date():
    obs, as_of = _targets_obs()
    cfg = {"USDKRW": {"window": 730, "cond": "none"}}
    out = b.build_targets(obs, as_of, cfg, {"USDKRW": {"selectedOn": "2025-06-01", "status": "promoted"},
                                            "FED": {"selectedOn": "06/01", "status": "promoted"}})
    fed, usd = out["targets"]
    assert fed["selection"] is None                                                  # 날짜가 틀린 선택 정보는 쓰지 않는다
    sel = usd["selection"]
    assert sel["selectedOn"] == "2025-06-01" and sel["status"] == "promoted" and "순수한 표본 외 점수가 아닙니다" in sel["note"]
    wf = b.walk_forward(rv._rows(obs, "USDKRW", as_of), USD, cfg["USDKRW"], "1M")
    after = [i for i in wf["items"] if i[0] >= "2025-06-01"]
    one = sel["scoreAfter"]["1M"]
    assert 0 < one["n"] == len(after) < usd["score"]["1M"]["n"] and (one["from"], one["to"]) == (after[0][0], after[-1][0])
    assert one["rps"] == round(sum(i[1] for i in after) / len(after), 4) and one["from"] >= "2025-06-01"
    assert set(one) == {"n", "from", "to", "rps", "rpsNoChange", "rpsUniform"}
    assert sel["scoreAfter"]["12M"] is None                                          # 선택 뒤에 낸 12개월 예측은 아직 결과가 없다
    assert any("전체 이력 점수로 골랐습니다" in c and "원/달러 환율" in c for c in out["caveats"])
    words = ("nIndependent", "scoreAfter", "headline", "selection.", "changes·turns", "BOK ")          # 응답 필드 이름·대상 id
    texts = [*out["caveats"], out["method"], out["scoreMethod"], *(t["selection"]["note"] for t in out["targets"] if t["selection"])]
    assert len(out["caveats"]) <= 8 and not any(w in text for w in words for text in texts)                  # 웹은 주의 문구를 8개까지 싣는다
    plain = b.build_targets(obs, as_of)                                              # 선택 정보가 없으면(기본 설정) 표시도 없다
    assert all(t["selection"] is None for t in plain["targets"]) and not any("골랐습니다" in c for c in plain["caveats"])
    late = b.build_targets(obs, as_of, None, {"USDKRW": {"selectedOn": as_of, "status": "promoted"}})["targets"][1]["selection"]
    assert late["scoreAfter"] == {"1M": None, "3M": None, "6M": None, "12M": None}    # 선택 직후에는 채점된 시점이 없다
    assert b.build(obs, as_of, [], cfg, {"USDKRW": {"selectedOn": "2025-06-01"}})["targets"]["targets"][1]["selection"]["status"] is None
    json.dumps(out, ensure_ascii=False, allow_nan=False)


def test_cycle_of_reads_the_period_format():
    assert b.cycle_of("2026-09-10", True) == "D" and b.cycle_of("2026Q3", False) == "Q"
    assert b.cycle_of("2026-08", False) == "M" and b.cycle_of("2025", False) == "A" and b.cycle_of("2026-09-07", False) == "W"
