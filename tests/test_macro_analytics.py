import math

import pytest

from macro import analytics as an


@pytest.mark.parametrize("p,n,expected", [
    ("2026-01", -1, "2025-12"), ("2026-12", 1, "2027-01"), ("2026-10", -12, "2025-10"), ("2026-03", 0, "2026-03"),
    ("2026Q1", -1, "2025Q4"), ("2026Q4", 1, "2027Q1"), ("2026Q3", -4, "2025Q3"),
])
def test_shift_period(p, n, expected):
    assert an.shift_period(p, n) == expected


@pytest.mark.parametrize("bad", ["2026-11-24", "2026", ""])
def test_shift_period_rejects_daily_or_malformed(bad):
    with pytest.raises(ValueError):
        an.shift_period(bad, 1)


def test_pct_change_and_guards():
    assert an.pct_change(110, 100) == pytest.approx(10.0)
    for new, old in [(1, 0), (1, -5), (None, 1), (1, None), (float("nan"), 1), (1, float("inf")), (True, 1)]:
        assert an.pct_change(new, old) is None


def test_yoy_mom_monthly_and_quarterly_do_not_mix_cycles():
    m = {"2025-10": 100.0, "2026-09": 103.0, "2026-10": 104.0}
    assert an.yoy(m, "2026-10") == pytest.approx(4.0)
    assert an.mom(m, "2026-10") == pytest.approx(100 * (104 / 103 - 1))
    assert an.yoy(m, "2026-09") is None                      # 1년 전 값 없음
    q = {"2025Q3": 200.0, "2026Q3": 210.0, "2026-09": 999.0}
    assert an.yoy(q, "2026Q3") == pytest.approx(5.0)        # 월 표기 값은 쓰지 않는다
    assert an.mom(q, "2026Q3") is None


def test_yoy_diff_and_diff():
    assert an.yoy_diff({"2025-10": 2.3, "2026-10": 2.0}, "2026-10") == pytest.approx(-0.3)
    assert an.diff(1.0, None) is None and an.diff(3, 1) == 2


def test_mean_min_n():
    assert an.mean([1.0, None, 3.0]) == 2.0
    assert an.mean([1.0, None, 3.0], min_n=3) is None
    assert an.mean([]) is None


def test_zscore():
    hist = [1.0, 2.0, 3.0] * 4
    assert an.zscore(3.0, hist) == pytest.approx(1.0 / math.sqrt(2 / 3))
    assert an.zscore(3.0, hist[:11]) is None                # 표본 부족
    assert an.zscore(1.0, [5.0] * 12) is None               # 분산 0
    assert an.zscore(None, hist) is None


def test_trend_and_acceleration():
    assert an.trend([1, 2, 3]) == "up" and an.trend([3, 1]) == "down" and an.trend([1, 1.05], tol=0.1) == "flat"
    assert an.trend([1]) is None
    assert an.acceleration([1, 2, 4]) == 1 and an.acceleration([1, 2]) is None


def test_surprise_requires_consensus():
    assert an.surprise(2.4, 2.1, 0.15) == pytest.approx(2.0)
    assert an.surprise(2.4, None, 0.15) is None and an.surprise(2.4, 2.1, 0) is None


def test_model_surprise():
    vals = [1.0, 1.1, 1.0, 1.1, 1.0, 1.1, 1.0, 1.5]
    assert an.model_surprise(vals) == pytest.approx(0.5 / 0.1, rel=1e-6)
    assert an.model_surprise(vals[:7]) is None               # 기간 부족
    assert an.model_surprise([1.0 + i for i in range(10)]) is None   # 이전 변화폭 분산 0


def test_clip():
    assert an.clip(2) == 1 and an.clip(-3) == -1 and an.clip(0.3) == 0.3
