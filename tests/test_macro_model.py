import math

import pytest

from macro import model as m
from macro.forecast import PRIOR_PARAMS

PRIOR = {k: PRIOR_PARAMS[k] for k in ("theta_cut", "theta_hold", "beta")}


def synthetic(n=60):
    """P 가 낮으면 인하, 높으면 인상, 가운데는 동결."""
    out = []
    for i in range(n):
        p = -0.9 + 1.8 * i / (n - 1)
        out.append((p, 0 if p < -0.45 else 2 if p > 0.45 else 1))
    return out


def test_nelder_mead_finds_quadratic_minimum():
    x = m.nelder_mead(lambda v: (v[0] - 1.5) ** 2 + (v[1] + 2.0) ** 2, [0.0, 0.0])
    assert x[0] == pytest.approx(1.5, abs=1e-3) and x[1] == pytest.approx(-2.0, abs=1e-3)


def test_fit_empty_returns_prior_and_rejects_bad_points():
    assert m.fit([]) == PRIOR
    for bad in [(1.5, 1), (0.0, 3), (0.0, -1)]:
        with pytest.raises(ValueError):
            m.fit([bad])


def test_fit_improves_likelihood_and_keeps_constraints():
    data = synthetic()
    p = m.fit(data, l2=0.1)
    assert p["theta_cut"] < p["theta_hold"] and p["beta"] > 0
    assert m.nll(data, p) < m.nll(data, PRIOR)
    assert m.probs_vec(-0.9, p)[0] > 0.8 and m.probs_vec(0.9, p)[2] > 0.8 and m.probs_vec(0.0, p)[1] > 0.8


def test_strong_l2_stays_near_prior():
    p = m.fit(synthetic(), l2=1e6)
    assert all(p[k] == pytest.approx(PRIOR[k], abs=1e-2) for k in PRIOR)


def test_fit_all_hold_does_not_diverge():
    p = m.fit([(0.0, 1)] * 30, l2=0.5)
    assert all(math.isfinite(v) for v in p.values()) and p["beta"] < 100
    assert sum(m.probs_vec(0.3, p)) == pytest.approx(1.0)


def test_temperature_softens_overconfident_and_sharpens_underconfident():
    sharp = {"theta_cut": -6.0, "theta_hold": 6.0, "beta": 30.0}
    noisy = [(0.5, 2), (0.5, 1), (0.5, 2), (0.5, 1), (-0.5, 0), (-0.5, 1), (-0.5, 0), (-0.5, 1)]
    assert m.fit_temperature([(p, sharp, y) for p, y in noisy]) > 1.5
    flat = {"theta_cut": -0.5, "theta_hold": 0.5, "beta": 1.0}
    clean = [(0.8, 2)] * 6 + [(-0.8, 0)] * 6 + [(0.0, 1)] * 6
    assert m.fit_temperature([(p, flat, y) for p, y in clean]) < 0.7
    assert m.fit_temperature([]) == 1.0


def test_loo_is_out_of_fold_and_ordered():
    data = synthetic(24)
    out = m.loo(data, l2=0.5)
    assert len(out) == 24
    assert all(sum(o["probs"]) == pytest.approx(1.0) and o["temperature"] > 0 for o in out)
    # 한 회차의 결과를 바꿔도 그 회차의 예측은 바뀌지 않는다(자기 정답을 보지 않는다)
    flipped = list(data)
    flipped[5] = (data[5][0], 2)
    assert m.loo(flipped, l2=0.5)[5]["params"] == out[5]["params"]


def test_rps_values_and_ordering_sensitivity():
    assert m.rps([0, 1, 0], 1) == 0
    assert m.rps([1, 0, 0], 2) == pytest.approx(1.0)       # 두 칸 틀림
    assert m.rps([0, 1, 0], 2) == pytest.approx(0.5)       # 한 칸 틀림
    assert m.rps([1 / 3, 1 / 3, 1 / 3], 1) == pytest.approx((1 / 9 + 1 / 9) / 2)


def test_brier_and_log_loss():
    assert m.brier([0, 1, 0], 1) == 0 and m.brier([1, 0, 0], 1) == 2
    assert m.log_loss([0.25, 0.5, 0.25], 1) == pytest.approx(math.log(2))
    assert math.isfinite(m.log_loss([0.0, 1.0, 0.0], 0))


def test_skill_and_bootstrap():
    assert m.skill([0.1, 0.1], [0.2, 0.2]) == pytest.approx(0.5)
    assert m.skill([0.3], [0.2]) == pytest.approx(-0.5)
    assert m.skill([], []) is None and m.skill([0.1], [0.0]) is None and m.skill([0.1], [0.1, 0.2]) is None
    model, base = [0.05, 0.1, 0.02, 0.2, 0.1, 0.03] * 5, [0.2, 0.25, 0.1, 0.3, 0.2, 0.15] * 5
    lo, hi = m.bootstrap_ci(model, base, n=500)
    assert lo < m.skill(model, base) < hi and lo > 0
    assert m.bootstrap_ci(model, base, n=500) == (lo, hi)   # 시드 고정 -> 재현
    assert m.bootstrap_ci([0.1], [0.2]) is None


def test_calibration_perfect_and_miscalibrated():
    ece, table = m.calibration([[0.0, 1.0, 0.0]] * 4, [1] * 4)
    assert ece == 0 and sum(r["count"] for r in table) == 12
    ece, _ = m.calibration([[0.0, 1.0, 0.0]] * 4, [0] * 4)
    assert ece == pytest.approx(2 / 3)
    assert m.calibration([], []) == (0.0, [])


def test_climatology_smoothing():
    assert m.climatology([]) == [1 / 3] * 3
    c = m.climatology([1] * 7 + [2] * 2)
    assert c == pytest.approx([1 / 12, 8 / 12, 3 / 12]) and min(c) > 0


# ── 워크포워드와 신뢰구간
def test_walk_forward_uses_only_earlier_points():
    data = synthetic(40)
    wf = m.walk_forward(data, min_train=24, temp_min=8)
    assert sorted(wf) == list(range(24, 40))
    assert all(abs(sum(o["probs"]) - 1) < 1e-9 for o in wf.values())
    changed = data[:30] + [(p, 2 - y) for p, y in data[30:]]                 # 뒤쪽 결과를 뒤집어도 앞쪽 예측은 그대로다
    again = m.walk_forward(changed, min_train=24, temp_min=8)
    assert all(wf[i] == again[i] for i in range(24, 31)) and wf[35]["params"] != again[35]["params"]
    assert wf[30] == m.walk_forward(data[:31], min_train=24, temp_min=8)[30]
    assert all(wf[i]["temperature"] == 1.0 for i in range(24, 32)) and wf[24]["params"] == m.fit(data[:24])


def test_walk_forward_boundaries():
    data = synthetic(10)
    assert m.walk_forward(data, min_train=10) == {} and m.walk_forward([], min_train=3) == {}
    assert sorted(m.walk_forward(data, min_train=9)) == [9]
    with pytest.raises(ValueError):
        m.walk_forward(data, min_train=0)


def test_wilson_interval_and_calibration_ci():
    assert m.wilson(0, 0) == (0.0, 1.0)
    lo, hi = m.wilson(5, 10)
    assert round(lo, 3) == 0.237 and round(hi, 3) == 0.763                   # 10건 중 5건의 Wilson 95% 구간
    lo, hi = m.wilson(0, 20)
    assert lo == 0.0 and 0 < hi < 0.2
    assert m.wilson(20, 20)[1] == 1.0
    _, table = m.calibration([[0.0, 1.0, 0.0]] * 4, [1] * 4)
    assert all(set(r) >= {"bin", "predicted", "observed", "count", "ci95", "within_ci"} for r in table)
    _, bad = m.calibration([[0.1, 0.8, 0.1]] * 30, [0] * 30)                 # 80% 라고 한 구간이 한 번도 맞지 않았다
    top = next(r for r in bad if r["bin"] == 0.9)
    assert top["observed"] == 0.0 and top["within_ci"] is False and top["ci95"][1] < 0.8
