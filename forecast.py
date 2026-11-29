"""결정론 확률 산출 (LLM 미사용).

에이전트 신호(direction x strength) -> 정책 압력 지수 -> 순서형 로짓 3구간 확률.
Crisis 는 별도 축으로 산출하고, 4시나리오 뷰는 결합확률 투영으로 파생한다.

주의: v0 계수는 백테스트로 적합한 값이 아니라 사전(prior) 값이다.
백테스트(tasks 7) 이후 LOO 적합 계수와 T 로 교체한다.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Optional

DEFAULT_WEIGHTS: dict[str, float] = {
    "inflation": 0.25,
    "growth": 0.15,
    "labor": 0.15,
    "financial": 0.20,
    "global": 0.10,
    "centralbank": 0.15,
}
DIRECTION_SIGN = {"HAWKISH": 1.0, "NEUTRAL": 0.0, "DOVISH": -1.0}

# P = 0 일 때 [cut, hold, hike] = [0.12, 0.76, 0.12] (design.md B1 경험 빈도 예시와 같은 사전 분포)
PRIOR_PARAMS = {"theta_cut": -2.0, "theta_hold": 2.0, "beta": 4.0, "temperature": 1.0}
MODEL_VERSION = "prior_ord_logit@v0-uncalibrated"

# 충족된 Crisis 조건 수 -> 확률 (v0 규칙, 사후 판정으로 검증 예정)
CRISIS_PROB_BY_COUNT = {0: 0.05, 1: 0.20}
CRISIS_PROB_MULTI = 0.60


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def pressure_index(
    signals: Iterable[Mapping], weights: Mapping[str, float] = DEFAULT_WEIGHTS
) -> tuple[float, float]:
    """(압력 지수 P, 신호 품질) 반환. 결측(abstain) 에이전트는 가중치에서 제외한다.

    P 는 -1(완화) ~ +1(긴축). 신호 품질은 유효 에이전트 가중치 합 / 전체 가중치 합.
    """
    num = 0.0
    used = 0.0
    for sig in signals:
        agent = sig.get("agent")
        if sig.get("abstain") or agent not in weights:
            continue
        direction = sig.get("direction")
        if direction not in DIRECTION_SIGN:
            raise ValueError(f"알 수 없는 direction: {direction!r}")
        strength = float(sig.get("strength", 0.0))
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"strength 범위 오류: {strength}")
        num += weights[agent] * DIRECTION_SIGN[direction] * strength
        used += weights[agent]
    total = sum(weights.values())
    if used == 0.0:
        return 0.0, 0.0
    return num / used, used / total


def ordinal_probs(
    pressure: float,
    theta_cut: float = PRIOR_PARAMS["theta_cut"],
    theta_hold: float = PRIOR_PARAMS["theta_hold"],
    beta: float = PRIOR_PARAMS["beta"],
    temperature: float = PRIOR_PARAMS["temperature"],
) -> dict[str, float]:
    """순서형 로짓: P(Y<=k) = sigmoid((theta_k - beta*P) / T). 합은 항상 1."""
    if not math.isfinite(pressure) or not -1.0 <= pressure <= 1.0:
        raise ValueError(f"pressure 범위 오류: {pressure}")
    if temperature <= 0:
        raise ValueError("temperature 는 양수여야 한다")
    if theta_cut >= theta_hold:
        raise ValueError("theta_cut < theta_hold 여야 한다")
    p_le_cut = _sigmoid((theta_cut - beta * pressure) / temperature)
    p_le_hold = _sigmoid((theta_hold - beta * pressure) / temperature)
    probs = {"cut": p_le_cut, "hold": p_le_hold - p_le_cut, "hike": 1.0 - p_le_hold}
    if any((not math.isfinite(v)) or v < 0 for v in probs.values()):
        raise ValueError(f"확률 계산 오류: {probs}")
    return probs


def crisis_prob(conditions: Mapping[str, Optional[bool]]) -> float:
    """Crisis 조건(True/False/None=판정 불가) 충족 개수로 별도 축 확률을 낸다."""
    met = sum(1 for v in conditions.values() if v is True)
    return CRISIS_PROB_BY_COUNT.get(met, CRISIS_PROB_MULTI)


def project_scenarios(probs: Mapping[str, float], crisis: float) -> dict[str, float]:
    """3구간 + Crisis 2축을 4시나리오(합 1) 호환 뷰로 투영한다."""
    if not 0.0 <= crisis <= 1.0:
        raise ValueError(f"crisis 범위 오류: {crisis}")
    if abs(sum(probs.values()) - 1.0) > 1e-9:
        raise ValueError("3구간 확률 합이 1이 아니다")
    rest = 1.0 - crisis
    return {
        "BASE": probs["hold"] * rest,
        "HAWKISH": probs["hike"] * rest,
        "DOVISH": probs["cut"] * rest,
        "CRISIS": crisis,
    }


PARAMS_PATH = Path(__file__).with_name("params") / "bok_ord_logit.json"


def current_params(path: Optional[Path] = None, db_path: Optional[str | Path] = None) -> dict:
    """운영에 쓸 계수. 백테스트가 적합한 파일(macro/params/bok_ord_logit.json)이 있고 값이 유효하면 그것을,
    없거나 깨졌으면 사전값(v0, 미보정)을 돌려준다. 반환: theta_cut, theta_hold, beta, temperature, model_version.

    db_path 를 주고 path 를 주지 않으면 자기개선 루프가 등록한 운영 버전(learning.active_params)을 먼저 본다.
    등록된 버전이 없거나 읽지 못하면 위 순서(파일 → 사전값)로 돌아간다. path 를 준 호출은 그 파일만 읽는다."""
    if path is None and db_path is not None:
        try:
            from . import learning          # learning 이 이 모듈을 불러오므로 함수 안에서 가져온다(순환 방지)
            active = learning.active_params(db_path)
        except Exception:                   # 표가 깨졌거나 읽지 못해도 예측은 파일 계수로 계속한다
            active = None
        if active:
            return active
    prior = {**PRIOR_PARAMS, "model_version": MODEL_VERSION}
    try:
        data = json.loads((path or PARAMS_PATH).read_text(encoding="utf-8"))
        out = {k: float(data[k]) for k in ("theta_cut", "theta_hold", "beta", "temperature")}
        if not all(math.isfinite(v) for v in out.values()) or out["theta_cut"] >= out["theta_hold"] \
                or out["beta"] <= 0 or out["temperature"] <= 0:
            return prior
        return {**out, "model_version": str(data.get("model_version", "ord_logit@fitted"))}
    except (OSError, ValueError, KeyError, TypeError):
        return prior
