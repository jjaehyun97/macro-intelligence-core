"""규칙 기반 신호 (RuleBasedProvider, tasks 1.4, 7.3a).

LLM 없이 피처만으로 AgentSignal 을 만든다. 쓰임새는 두 가지다.
1. LLM 이 없거나 죽었을 때 결정론 파이프라인이 끝까지 돌게 한다(구성 E).
2. 백테스트의 주 성적. LLM 은 과거 금리 결정을 학습했을 수 있어(기억 누수),
   과거 회차 채점은 이 경로로 하고 LLM 경로는 따로 보고한다.

각 구성요소는 clip((값 - 중심) / 폭) * 부호 로 -1~+1 점수가 되고, 가중 평균이 에이전트 점수다.
중심·폭은 데이터로 적합한 값이 아니라 사전에 정한 값이다(자유도를 늘리지 않기 위해).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .analytics import clip

RULES_VERSION = "rules@v1"
NEUTRAL_BAND = 0.1

# 에이전트 -> [(feature_id, 중심, 폭, 부호(+1=값이 클수록 긴축 압력), 가중치)]
COMPONENTS: dict[str, list[tuple[str, float, float, int, float]]] = {
    "inflation": [
        ("KR_CPI.yoy", 2.0, 1.5, +1, 0.35),
        ("KR_CORE_CPI.yoy", 2.0, 1.5, +1, 0.30),
        ("KR_CPI.yoy_chg_3m", 0.0, 0.6, +1, 0.20),
        ("KR_IMPORT_PRICE.yoy", 0.0, 15.0, +1, 0.15),
    ],
    "growth": [
        ("KR_GDP_YOY.level", 2.0, 2.0, +1, 0.35),
        ("KR_EXPORTS.yoy_3m_avg", 0.0, 15.0, +1, 0.20),
        ("KR_IP.yoy", 1.5, 4.0, +1, 0.15),
        ("KR_RETAIL.yoy", 0.0, 4.0, +1, 0.15),
        ("KR_CCSI.level", 100.0, 10.0, +1, 0.15),
    ],
    "labor": [
        ("KR_UNEMP_SA.level", 3.0, 0.8, -1, 0.50),
        ("KR_UNEMP_SA.chg_3m", 0.0, 0.4, -1, 0.20),
        ("KR_EMPLOYED.chg_1y", 200.0, 300.0, +1, 0.30),
    ],
    "financial": [
        ("KR_HOUSING_LOAN.yoy", 4.0, 4.0, +1, 0.30),
        ("KR_HOUSE_PRICE.yoy", 1.0, 4.0, +1, 0.30),
        ("USDKRW.chg_1m", 0.0, 3.0, +1, 0.25),
        ("KR_KTB3Y.spread_vs_base", 0.2, 0.5, +1, 0.15),
    ],
    "global": [
        ("FED_UPPER.chg_3m", 0.0, 0.5, +1, 0.35),
        ("KR_US.policy_gap", -1.0, 1.0, -1, 0.25),
        ("WTI.chg_1m", 0.0, 15.0, +1, 0.15),
        ("VIX.z_1y", 1.0, 2.0, -1, 0.25),
    ],
    "centralbank": [
        ("KR_MSB1Y.spread_vs_base", 0.15, 0.35, +1, 0.50),
        ("KR_CD91.spread_vs_base", 0.15, 0.25, +1, 0.20),
        ("KR_BASE_RATE.chg_3m", 0.0, 0.5, +1, 0.30),
    ],
}


def score(agent: str, features: Sequence[Mapping[str, Any]]) -> tuple[Optional[float], list[dict[str, Any]]]:
    """(점수 -1~+1 또는 None, 사용한 구성요소). 쓸 수 있는 구성요소가 없으면 None."""
    if agent not in COMPONENTS:
        raise ValueError(f"알 수 없는 에이전트: {agent}")
    by_id = {f["id"]: f["value"] for f in features}
    num = den = 0.0
    used = []
    for fid, center, width, sign, weight in COMPONENTS[agent]:
        if fid not in by_id:
            continue
        part = clip((by_id[fid] - center) / width) * sign
        num += weight * part
        den += weight
        used.append({"feature_id": fid, "value": by_id[fid], "contribution": round(part, 4)})
    return (num / den if den else None), used


def signal(agent: str, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """AgentSignal 형식(agents.run_agent 와 같은 필드)의 규칙 기반 신호."""
    base = {"agent": agent, "prompt_version": RULES_VERSION}
    s, used = score(agent, features)
    if s is None:
        return {**base, "abstain": True, "warnings": ["규칙에 쓸 입력 지표 없음"]}
    direction = "HAWKISH" if s > NEUTRAL_BAND else "DOVISH" if s < -NEUTRAL_BAND else "NEUTRAL"
    top = max(used, key=lambda u: abs(u["contribution"]))
    return {**base, "direction": direction, "strength": round(abs(s), 4), "trend": "STABLE",
            "key_drivers": [{"feature_id": u["feature_id"], "value": u["value"]} for u in used],
            "rationale": f"규칙 기반 점수 {s:+.2f} (가장 큰 요인: {top['feature_id']})",
            "abstain": False, "warnings": [], "score": round(s, 4)}


def signals(features_by_agent: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    return [signal(a, features_by_agent.get(a, [])) for a in COMPONENTS]
