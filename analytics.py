"""결정론 지표 연산 (tasks 3.1, 3.2). LLM 을 쓰지 않는 순수 함수만 둔다.

계산할 수 없는 경우(결측, 기간 부족, 0 으로 나누기)는 예외 대신 None 을 돌려준다.
호출 쪽은 None 인 피처를 건너뛰어 "없는 값을 지어내지 않는" 원칙을 지킨다.
"""
from __future__ import annotations

import math
import statistics
from typing import Mapping, Optional, Sequence


def _ok(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def shift_period(period: str, n: int) -> str:
    """월(YYYY-MM)·분기(YYYYQn) period 를 n 만큼 뒤(양수)·앞(음수)으로 옮긴다."""
    if "Q" in period:
        idx = int(period[:4]) * 4 + int(period[5]) - 1 + n
        return f"{idx // 4}Q{idx % 4 + 1}"
    if len(period) == 7:
        idx = int(period[:4]) * 12 + int(period[5:]) - 1 + n
        return f"{idx // 12}-{idx % 12 + 1:02d}"
    raise ValueError(f"월·분기 period 가 아니다: {period!r}")


def periods_per_year(period: str) -> int:
    return 4 if "Q" in period else 12


def pct_change(new: Optional[float], old: Optional[float]) -> Optional[float]:
    """변화율(%). old 가 0·음수·결측이면 None(지수·금액 계열 전용)."""
    if not _ok(new) or not _ok(old) or old <= 0:
        return None
    return (new / old - 1.0) * 100.0


def diff(new: Optional[float], old: Optional[float]) -> Optional[float]:
    return new - old if _ok(new) and _ok(old) else None


def yoy(series: Mapping[str, float], period: str) -> Optional[float]:
    """전년 동기 대비 변화율(%). 주기가 섞이지 않도록 같은 표기의 1년 전 period 만 쓴다."""
    return pct_change(series.get(period), series.get(shift_period(period, -periods_per_year(period))))


def mom(series: Mapping[str, float], period: str) -> Optional[float]:
    """직전 period 대비 변화율(%)."""
    return pct_change(series.get(period), series.get(shift_period(period, -1)))


def yoy_diff(series: Mapping[str, float], period: str) -> Optional[float]:
    """전년 동기 대비 차이(비율·인원 계열용)."""
    return diff(series.get(period), series.get(shift_period(period, -periods_per_year(period))))


def mean(values: Sequence[Optional[float]], min_n: int = 1) -> Optional[float]:
    xs = [v for v in values if _ok(v)]
    return statistics.fmean(xs) if len(xs) >= max(1, min_n) else None


def zscore(value: Optional[float], history: Sequence[float], min_n: int = 12) -> Optional[float]:
    """history 분포에서 value 의 표준점수. 표본 부족·분산 0 이면 None."""
    xs = [v for v in history if _ok(v)]
    if not _ok(value) or len(xs) < min_n:
        return None
    sd = statistics.pstdev(xs)
    return (value - statistics.fmean(xs)) / sd if sd > 0 else None


def trend(values: Sequence[float], tol: float = 0.0) -> Optional[str]:
    """최근 값들의 방향: 'up' | 'down' | 'flat'. 2개 미만이면 None."""
    xs = [v for v in values if _ok(v)]
    if len(xs) < 2:
        return None
    d = xs[-1] - xs[0]
    return "up" if d > tol else "down" if d < -tol else "flat"


def acceleration(values: Sequence[float]) -> Optional[float]:
    """마지막 세 값의 2차 차분: (x3 - x2) - (x2 - x1). 양수면 오름세가 빨라진다."""
    xs = [v for v in values if _ok(v)]
    return (xs[-1] - xs[-2]) - (xs[-2] - xs[-3]) if len(xs) >= 3 else None


def surprise(actual: Optional[float], consensus: Optional[float], history_std: Optional[float]) -> Optional[float]:
    """컨센서스 대비 서프라이즈(표준편차 단위). 컨센서스가 없으면 None -> model_surprise 를 쓴다."""
    if not _ok(actual) or not _ok(consensus) or not _ok(history_std) or history_std <= 0:
        return None
    return (actual - consensus) / history_std


def model_surprise(values: Sequence[float], min_n: int = 6) -> Optional[float]:
    """컨센서스가 없을 때의 대체 서프라이즈. 기대값을 "직전 값 유지"로 두고,
    마지막 변화폭을 그 이전 변화폭들의 표준편차로 나눈다."""
    xs = [v for v in values if _ok(v)]
    if len(xs) < min_n + 2:
        return None
    changes = [b - a for a, b in zip(xs, xs[1:])]
    sd = statistics.pstdev(changes[:-1])
    return changes[-1] / sd if sd > 0 else None


def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))
