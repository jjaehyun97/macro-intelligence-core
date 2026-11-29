"""저자유도 순서형 로짓 적합, LOO, Temperature Scaling, 성과 지표 (tasks 6.2, 7.2).

모형: P(Y<=k) = sigmoid((theta_k - beta*P) / T),  Y in {0: 인하, 1: 동결, 2: 인상}
- 자유 계수는 theta_cut, theta_hold, beta 3개뿐이다. 표본이 40여 회라 사전값 쪽으로 L2 벌점을 준다.
- LOO: 회차 i 를 빼고 적합한 계수로 i 를 예측한다(out-of-fold).
- T: out-of-fold 예측의 로그손실을 최소화하는 값. i 의 T 는 i 를 뺀 나머지로 구한다.
- 워크포워드: i 를 그 전 회차만으로 적합해 예측한다(walk_forward). 미래 회차가 적합에 들어가지 않는 표본 외 성적이다.
외부 최적화 라이브러리 없이 Nelder-Mead 를 직접 구현했다(의존성 추가 억제).
"""
from __future__ import annotations

import math
import random
from typing import Callable, Optional, Sequence

from .forecast import PRIOR_PARAMS, ordinal_probs

LABELS = ("cut", "hold", "hike")
EPS = 1e-12
Point = tuple[float, int]          # (압력 지수 P, 결과 y)


def _to_params(x: Sequence[float]) -> dict[str, float]:
    """제약 없는 벡터 -> 계수. theta_cut < theta_hold, beta > 0 이 항상 성립한다."""
    return {"theta_cut": x[0], "theta_hold": x[0] + math.exp(x[1]), "beta": math.exp(x[2])}


def _from_params(p: dict[str, float]) -> list[float]:
    return [p["theta_cut"], math.log(p["theta_hold"] - p["theta_cut"]), math.log(p["beta"])]


def probs_vec(pressure: float, params: dict[str, float], temperature: float = 1.0) -> list[float]:
    d = ordinal_probs(pressure, params["theta_cut"], params["theta_hold"], params["beta"], temperature)
    return [d[k] for k in LABELS]


def nll(data: Sequence[Point], params: dict[str, float], temperature: float = 1.0) -> float:
    return -sum(math.log(max(probs_vec(p, params, temperature)[y], EPS)) for p, y in data)


def nelder_mead(f: Callable[[Sequence[float]], float], x0: Sequence[float], *, step: float = 0.5,
                max_iter: int = 400, tol: float = 1e-7) -> list[float]:
    n = len(x0)
    simplex = [list(x0)] + [[x0[j] + (step if j == i else 0.0) for j in range(n)] for i in range(n)]
    vals = [f(x) for x in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex, vals = [simplex[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        centroid = [sum(x[j] for x in simplex[:-1]) / n for j in range(n)]
        worst = simplex[-1]
        refl = [centroid[j] + (centroid[j] - worst[j]) for j in range(n)]
        fr = f(refl)
        if fr < vals[0]:
            exp = [centroid[j] + 2.0 * (centroid[j] - worst[j]) for j in range(n)]
            fe = f(exp)
            simplex[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = refl, fr
        else:
            con = [centroid[j] + 0.5 * (worst[j] - centroid[j]) for j in range(n)]
            fc = f(con)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = con, fc
            else:
                best = simplex[0]
                simplex = [best] + [[best[j] + 0.5 * (x[j] - best[j]) for j in range(n)] for x in simplex[1:]]
                vals = [vals[0]] + [f(x) for x in simplex[1:]]
    return simplex[min(range(n + 1), key=lambda i: vals[i])]


def fit(data: Sequence[Point], *, l2: float = 0.5, prior: Optional[dict[str, float]] = None) -> dict[str, float]:
    """정규화 최대우도 적합. 표본이 없으면 사전값을 그대로 돌려준다."""
    prior = prior or {k: PRIOR_PARAMS[k] for k in ("theta_cut", "theta_hold", "beta")}
    for p, y in data:
        if not -1.0 <= p <= 1.0 or y not in (0, 1, 2):
            raise ValueError(f"잘못된 표본: {(p, y)}")
    if not data:
        return dict(prior)
    x_prior = _from_params(prior)

    def loss(x: Sequence[float]) -> float:
        if any(abs(v) > 8 for v in x):          # 발산 방지
            return 1e12
        return nll(data, _to_params(x)) + l2 * sum((a - b) ** 2 for a, b in zip(x, x_prior))

    return {k: round(v, 6) for k, v in _to_params(nelder_mead(loss, x_prior)).items()}


def fit_temperature(points: Sequence[tuple[float, dict[str, float], int]], lo: float = 0.3, hi: float = 5.0) -> float:
    """(P, 계수, y) 묶음의 로그손실을 최소화하는 T (로그 눈금 황금분할 탐색)."""
    if not points:
        return 1.0

    def loss(log_t: float) -> float:
        t = math.exp(log_t)
        return -sum(math.log(max(probs_vec(p, prm, t)[y], EPS)) for p, prm, y in points)

    a, b = math.log(lo), math.log(hi)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(60):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = loss(d)
    return round(math.exp((a + b) / 2), 4)


def loo(data: Sequence[Point], *, l2: float = 0.5) -> list[dict]:
    """회차별 out-of-fold 예측: [{probs, params, temperature}]. 입력 순서를 유지한다."""
    folds = [fit([d for j, d in enumerate(data) if j != i], l2=l2) for i in range(len(data))]
    out = []
    for i, (p, _y) in enumerate(data):
        t = fit_temperature([(data[j][0], folds[j], data[j][1]) for j in range(len(data)) if j != i])
        out.append({"probs": probs_vec(p, folds[i], t), "params": folds[i], "temperature": t})
    return out


def walk_forward(data: Sequence[Point], *, min_train: int, temp_min: int = 8, l2: float = 0.5) -> dict[int, dict]:
    """시간 순서 워크포워드(표본 외): i 번째 표본을 그 전 표본만으로 적합한 계수로 예측한다.

    반환: {i: {probs, params, temperature}} (i = min_train .. len(data)-1). Temperature 도 그때까지의 워크포워드
    예측으로만 맞추고, 그 예측이 temp_min 건보다 적으면 1.0 을 쓴다. LOO 와 달리 미래 표본이 적합에 들어가지 않는다."""
    if min_train < 1:
        raise ValueError("min_train 은 1 이상이어야 한다")
    out: dict[int, dict] = {}
    seen: list[tuple[float, dict[str, float], int]] = []
    for i in range(min_train, len(data)):
        params = fit(data[:i], l2=l2)
        t = fit_temperature(seen) if len(seen) >= temp_min else 1.0
        out[i] = {"probs": probs_vec(data[i][0], params, t), "params": params, "temperature": t}
        seen.append((data[i][0], params, data[i][1]))
    return out


# ── 성과 지표 (확률 벡터는 [cut, hold, hike] 순서)
def rps(probs: Sequence[float], y: int) -> float:
    """Ranked Probability Score(0=완벽, 낮을수록 좋음). 순서가 있는 3구간의 주지표."""
    cp = co = total = 0.0
    for k in range(len(probs) - 1):
        cp += probs[k]
        co += 1.0 if y == k else 0.0
        total += (cp - co) ** 2
    return total / (len(probs) - 1)


def brier(probs: Sequence[float], y: int) -> float:
    return sum((p - (1.0 if y == k else 0.0)) ** 2 for k, p in enumerate(probs))


def log_loss(probs: Sequence[float], y: int) -> float:
    return -math.log(max(probs[y], EPS))


def skill(model_scores: Sequence[float], base_scores: Sequence[float]) -> Optional[float]:
    """Skill Score = 1 - 모형 평균 / 기준선 평균. 양수면 기준선보다 낫다."""
    if not model_scores or len(model_scores) != len(base_scores):
        return None
    base = sum(base_scores) / len(base_scores)
    return None if base <= 0 else 1.0 - (sum(model_scores) / len(model_scores)) / base


def bootstrap_ci(model_scores: Sequence[float], base_scores: Sequence[float], *, n: int = 2000, seed: int = 20261125,
                 alpha: float = 0.05) -> Optional[tuple[float, float]]:
    """회차를 복원추출해 Skill Score 의 (1-alpha) 신뢰구간을 낸다."""
    m = len(model_scores)
    if m < 2 or m != len(base_scores):
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        s = skill([model_scores[i] for i in idx], [base_scores[i] for i in idx])
        if s is not None:
            vals.append(s)
    if not vals:
        return None
    vals.sort()
    return vals[int(alpha / 2 * len(vals))], vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]


def calibration(preds: Sequence[Sequence[float]], ys: Sequence[int], bins: int = 5) -> tuple[float, list[dict]]:
    """(ECE, 구간별 표). 3구간 확률을 모두 풀어(pooled) 예측 확률 대 실제 빈도를 본다.
    표의 ci95 는 실제 빈도의 Wilson 95% 신뢰구간이고, within_ci 는 평균 예측이 그 안에 드는지다(건수가 적은 구간은 구간이 넓다)."""
    cells: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for p, y in zip(preds, ys):
        for k, v in enumerate(p):
            cells[min(bins - 1, int(v * bins))].append((v, 1.0 if y == k else 0.0))
    total = sum(len(c) for c in cells)
    table, ece = [], 0.0
    for i, c in enumerate(cells):
        if not c:
            continue
        mean_p, freq = sum(v for v, _ in c) / len(c), sum(o for _, o in c) / len(c)
        ece += len(c) / total * abs(mean_p - freq)
        lo, hi = wilson(sum(o for _, o in c), len(c))
        table.append({"bin": round((i + 0.5) / bins, 3), "predicted": round(mean_p, 4), "observed": round(freq, 4), "count": len(c),
                      "ci95": [round(lo, 4), round(hi, 4)], "within_ci": lo <= mean_p <= hi})
    return (ece if total else 0.0), table


def wilson(hits: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """이항 비율의 Wilson 95% 신뢰구간(표본이 적을 때도 0~1 을 벗어나지 않는다). n 이 0 이면 (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = hits / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def climatology(ys: Sequence[int], smoothing: float = 1.0) -> list[float]:
    """경험 빈도 기준선(B1). 스무딩으로 0 확률을 피한다."""
    counts = [smoothing + sum(1 for y in ys if y == k) for k in range(3)]
    return [c / sum(counts) for c in counts]
