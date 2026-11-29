import math

import pytest

from macro import forecast as f
from macro.forecast import crisis_prob, ordinal_probs, pressure_index, project_scenarios


def sig(agent, direction, strength, abstain=False):
    return {"agent": agent, "direction": direction, "strength": strength, "abstain": abstain}


def test_pressure_index_weighted_average():
    p, quality = pressure_index([sig("inflation", "HAWKISH", 1.0), sig("growth", "DOVISH", 1.0)])
    assert p == pytest.approx((0.25 - 0.15) / 0.40)
    assert quality == pytest.approx(0.40)


def test_pressure_index_excludes_abstain_and_renormalizes():
    p, quality = pressure_index(
        [sig("inflation", "HAWKISH", 0.5), sig("growth", "DOVISH", 1.0, abstain=True)]
    )
    assert p == pytest.approx(0.5)
    assert quality == pytest.approx(0.25)


def test_pressure_index_all_abstain_is_zero():
    assert pressure_index([{"agent": "labor", "abstain": True}]) == (0.0, 0.0)
    assert pressure_index([]) == (0.0, 0.0)


@pytest.mark.parametrize("bad", [sig("labor", "UP", 0.5), sig("labor", "HAWKISH", 1.2)])
def test_pressure_index_rejects_bad_signal(bad):
    with pytest.raises(ValueError):
        pressure_index([bad])


@pytest.mark.parametrize("p", [-1.0, -0.4, 0.0, 0.3, 1.0])
def test_ordinal_probs_sum_to_one(p):
    probs = ordinal_probs(p)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(v >= 0 for v in probs.values())


def test_ordinal_probs_prior_and_monotonic():
    neutral = ordinal_probs(0.0)
    assert neutral["hold"] == pytest.approx(0.7616, abs=1e-3)
    assert neutral["cut"] == pytest.approx(neutral["hike"])
    assert ordinal_probs(0.5)["hike"] > neutral["hike"] > ordinal_probs(-0.5)["hike"]
    assert ordinal_probs(-0.5)["cut"] > neutral["cut"]


def test_temperature_flattens_distribution():
    assert ordinal_probs(0.0, temperature=2.0)["hold"] < ordinal_probs(0.0)["hold"]


@pytest.mark.parametrize(
    "kwargs", [{"pressure": 1.5}, {"pressure": math.nan}, {"pressure": 0.0, "temperature": 0.0},
               {"pressure": 0.0, "theta_cut": 2.0, "theta_hold": 2.0}]
)
def test_ordinal_probs_rejects_bad_input(kwargs):
    with pytest.raises(ValueError):
        ordinal_probs(**kwargs)


def test_crisis_prob_counts_only_true():
    assert crisis_prob({"a": False, "b": None, "c": False}) == 0.05
    assert crisis_prob({"a": True, "b": None}) == 0.20
    assert crisis_prob({"a": True, "b": True, "c": True}) == 0.60


def test_project_scenarios_sums_to_one():
    probs = {"cut": 0.35, "hold": 0.55, "hike": 0.10}
    s = project_scenarios(probs, 0.08)
    assert sum(s.values()) == pytest.approx(1.0)
    assert s["CRISIS"] == 0.08
    assert s["BASE"] == pytest.approx(0.506)


def test_project_scenarios_rejects_bad_input():
    with pytest.raises(ValueError):
        project_scenarios({"cut": 0.5, "hold": 0.5, "hike": 0.5}, 0.1)
    with pytest.raises(ValueError):
        project_scenarios({"cut": 0.2, "hold": 0.6, "hike": 0.2}, 1.2)


def test_current_params_falls_back_to_prior(tmp_path):
    import json
    from macro import forecast as f
    assert f.current_params(tmp_path / "none.json")["model_version"] == f.MODEL_VERSION
    bad = tmp_path / "bad.json"
    for payload in ['{"theta_cut": 1, "theta_hold": 0, "beta": 2, "temperature": 1}', '{"theta_cut": -1}', "not json",
                    '{"theta_cut": -1, "theta_hold": 1, "beta": -2, "temperature": 1}',
                    '{"theta_cut": -1, "theta_hold": 1, "beta": 2, "temperature": 0}']:
        bad.write_text(payload, encoding="utf-8")
        assert f.current_params(bad)["model_version"] == f.MODEL_VERSION
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"theta_cut": -1.5, "theta_hold": 2.5, "beta": 5, "temperature": 1.2,
                                "model_version": "ord_logit@loo-n40"}), encoding="utf-8")
    p = f.current_params(good)
    assert p == {"theta_cut": -1.5, "theta_hold": 2.5, "beta": 5.0, "temperature": 1.2, "model_version": "ord_logit@loo-n40"}
    probs = f.ordinal_probs(0.2, p["theta_cut"], p["theta_hold"], p["beta"], p["temperature"])
    assert abs(sum(probs.values()) - 1) < 1e-9


def test_current_params_prefers_registered_version_only_when_db_is_given(tmp_path, monkeypatch):
    from macro import forecast as f
    from macro import learning
    db = tmp_path / "learn.sqlite3"
    file_params = f.current_params()
    assert f.current_params(db_path=db) == file_params and not db.exists()       # 등록된 버전이 없으면 기존 동작, 파일도 만들지 않는다
    store = learning.LearningStore(db)
    assert f.current_params(db_path=db) == file_params                           # 표만 있고 버전이 없어도 같다
    new = {"theta_cut": -1.25, "theta_hold": 2.75, "beta": 5.5, "temperature": 1.1}
    store.add_version(learning.BOK_KEY, "ord_logit@learn-n51-20270401", "promoted", {**new, "trained_through": "2027-02-25"},
                      "2027-04-01", "표본 외 RPS 개선")
    assert f.current_params(db_path=db) == {**new, "model_version": "ord_logit@learn-n51-20270401"}
    assert f.current_params() == file_params                                     # db_path 를 주지 않은 호출은 그대로다
    good = tmp_path / "good.json"
    good.write_text('{"theta_cut": -1, "theta_hold": 1, "beta": 2, "temperature": 1, "model_version": "file@v"}', encoding="utf-8")
    assert f.current_params(good, db_path=db)["model_version"] == "file@v"       # path 를 준 호출은 파일만 읽는다
    store.add_version(learning.BOK_KEY, "broken", "promoted", {"theta_cut": 3, "theta_hold": 1, "beta": 1, "temperature": 1},
                      "2027-04-02", "x")
    assert f.current_params(db_path=db) == file_params                           # 깨진 버전은 쓰지 않는다
    monkeypatch.setattr(learning, "active_params", lambda db=None: (_ for _ in ()).throw(RuntimeError("boom")))
    assert f.current_params(db_path=db) == file_params                           # 읽다 실패해도 예측은 파일 계수로 계속한다


# ── 시장 신호, 결합 지수, 모형 입력, 기간별 가정 표시
class FakeObs:
    """get_as_of 만 흉내 낸다: vintage <= as_of 인 값만 period 오름차순으로."""

    def __init__(self, rows):
        self.rows = rows          # {지표: [(period, value, vintage)]}

    def get_as_of(self, indicator, as_of, period=None):
        out = [{"period": p, "value": v, "vintage": vt} for p, v, vt in self.rows.get(indicator, []) if vt <= as_of]
        return sorted((r for r in out if period is None or r["period"] == period), key=lambda r: r["period"])


def test_market_signal_clips_and_rejects_bad_input():
    assert f.market_signal(0.0) == 0.0 and f.market_signal(0.125) == 0.5
    assert f.market_signal(0.6) == 1.0 and f.market_signal(-3.0) == -1.0
    assert f.market_signal(0.3, center=0.1, width=0.4) == pytest.approx(0.5)
    for bad in ((float("nan"), 0.25), (0.1, 0.0), (0.1, -1.0)):
        with pytest.raises(ValueError):
            f.market_signal(bad[0], width=bad[1])


def test_market_spread_sees_only_published_values():
    obs = FakeObs({"KR_MSB91": [("2026-11-23", 3.20, "2026-11-24"), ("2026-11-24", 3.28, "2026-11-25"), ("2026-11-25", 3.50, "2026-11-26")],
                   "KR_BASE_RATE": [("2026-11-22", 3.0, "2026-11-22"), ("2026-11-24", 3.0, "2026-11-27"), ("2026-11-26", 3.25, "2026-11-27")]})
    got = f.market_spread(obs, "2026-11-25")                # 회의 전날: 통안증권은 11-24 종가까지만 보인다(11-25 값은 다음 날 공개)
    assert (got["period"], got["rate"], got["spread"], got["m"]) == ("2026-11-24", 3.28, 0.28, 1.0)
    assert (got["base"], got["base_period"]) == (3.0, "2026-11-22")      # 같은 날 기준금리가 아직 없으면 그 전 마지막 값
    assert f.market_spread(obs, "2026-11-24")["period"] == "2026-11-23"
    assert f.market_spread(obs, "2026-11-20") is None                     # 통안증권 값이 아직 없다
    assert f.market_spread(FakeObs({"KR_MSB91": [("2026-11-24", 3.28, "2026-11-25")]}), "2026-11-25") is None   # 기준금리가 없다
    assert f.market_spread(FakeObs({}), "2026-11-25") is None


def test_combined_index_and_spec_validation():
    assert f.combined_index(0.4, 1.0) == pytest.approx(0.7) and f.combined_index(0.4, 1.0, 0.0) == 0.4
    assert f.combined_index(-1.0, -1.0, 0.25) == -1.0
    with pytest.raises(ValueError):
        f.combined_index(0.1, 0.1, 1.5)
    assert f.valid_index(f.MARKET_SPEC) and f.INDEX_SPECS[f.MARKET_SPEC["id"]] is f.MARKET_SPEC
    assert (f.MARKET_SPEC["center"], f.MARKET_SPEC["width"], f.MARKET_SPEC["weight"]) == (0.0, 0.25, 0.5)    # 사전 등록한 값
    for bad in (None, {}, {**f.MARKET_SPEC, "width": 0}, {**f.MARKET_SPEC, "weight": 1.2}, {**f.MARKET_SPEC, "indicator": ""},
                {**f.MARKET_SPEC, "center": "x"}):
        assert not f.valid_index(bad)


def test_model_input_passes_through_without_index_and_falls_back_without_market_data(tmp_path, monkeypatch):
    plain = {"theta_cut": -2.0, "theta_hold": 2.0, "beta": 4.0, "temperature": 1.0, "model_version": "plain@v1"}
    assert f.model_input(plain, 0.3, FakeObs({}), "2026-11-25") == (0.3, plain, None, [])
    obs = FakeObs({"KR_MSB91": [("2026-11-24", 3.125, "2026-11-25")], "KR_BASE_RATE": [("2026-11-24", 3.0, "2026-11-24")]})
    combined = {**plain, "model_version": "combined@v1", "index": dict(f.MARKET_SPEC)}
    x, prm, market, warn = f.model_input(combined, 0.3, obs, "2026-11-25")
    assert x == pytest.approx(0.5 * 0.3 + 0.5 * 0.5) and prm["model_version"] == "combined@v1" and market["m"] == 0.5 and warn == []
    monkeypatch.setattr(f, "PARAMS_PATH", tmp_path / "none.json")           # 계수 파일도 없으면 사전값
    for broken in (combined, {**combined, "index": {"id": "x"}}):
        x, prm, market, warn = f.model_input(broken, 0.3, FakeObs({}) if broken is combined else obs, "2026-11-25")
        assert x == 0.3 and market is None and "index" not in prm and prm["model_version"] == f.MODEL_VERSION and len(warn) == 1


def test_horizon_assumption_marks_assumed_horizons_and_pairs_baseline():
    horizons = {"1M": {"up": 39, "hold": 61, "down": 0}, "3M": {"up": 63, "hold": 37, "down": 0},
                "12M": {"up": 98, "hold": 2, "down": 0}}
    meetings_n = {"1M": 1, "3M": 2, "6M": 4, "12M": 8}
    out = f.horizon_assumption(horizons, meetings_n)
    assert out["kind"] == "assumption" and out["assumption"] == "iid_meetings" and out["validated"] is False
    assert out["modelHorizons"] == ["1M"] and out["assumedHorizons"] == ["3M", "12M"] and out["meetings"] == {"1M": 1, "3M": 2, "12M": 8}
    assert out["baseline"] is None and out["gapPp"] is None and "독립" in out["note"]
    base = {"version": "baseline:BOK@all-dir", "period": "2026-11-27",
            "horizons": {"1M": {"up": 10, "hold": 85, "down": 5}, "3M": None, "12M": {"up": 45, "hold": 30, "down": 25}}}
    out = f.horizon_assumption(horizons, meetings_n, base)
    assert out["baseline"]["horizons"]["12M"] == {"up": 45, "hold": 30, "down": 25} and out["baseline"]["horizons"]["3M"] is None
    assert out["gapPp"] == {"1M": {"up": 29, "hold": -24, "down": -5}, "12M": {"up": 53, "hold": -28, "down": -25}}
    assert out["baseline"]["version"] == "baseline:BOK@all-dir" and out["baseline"]["isBaseline"] is True
    assert f.horizon_assumption(horizons, meetings_n, {"horizons": {}})["baseline"] is None
    assert f.horizon_assumption({}, meetings_n)["assumedHorizons"] == []
