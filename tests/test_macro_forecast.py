import math

import pytest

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
