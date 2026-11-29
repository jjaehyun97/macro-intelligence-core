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
from typing import Any, Iterable, Mapping, Optional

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


# ── 시장 내재 신호와 결합 지수. 중심·폭·섞는 비율은 자료로 적합한 값이 아니라 사전 등록에서 정한 값이다
#    (docs/macro/backtest-report.md "사전 등록 A"). 바꾸려면 id 를 올리고 새로 사전 등록한다.
MARKET_SPEC: dict[str, Any] = {"id": "combined_msb91@v1", "indicator": "KR_MSB91", "base": "KR_BASE_RATE",
                               "center": 0.0, "width": 0.25, "weight": 0.5}


def market_signal(spread: float, center: float = MARKET_SPEC["center"], width: float = MARKET_SPEC["width"]) -> float:
    """단기 스프레드(%p) -> 시장 신호 m(-1 완화 ~ +1 긴축). m = clip((스프레드 - 중심) / 폭)."""
    if not math.isfinite(spread) or width <= 0:
        raise ValueError(f"스프레드·폭 오류: {spread}, {width}")
    return max(-1.0, min(1.0, (spread - center) / width))


def market_spread(obs: Any, as_of: str, spec: Mapping[str, Any] = MARKET_SPEC) -> Optional[dict[str, Any]]:
    """as_of 에 공개돼 있던 마지막 시장금리 관측과 그날의 기준금리: {period, rate, base, base_period, spread, m}. 없으면 None.
    공개 지연(lag_days 1) 때문에 as_of 가 회의 전날이면 회의 2영업일 전 종가가 잡힌다.
    기준금리는 계단 모양이라, 같은 날 값이 아직 저장소에 없으면(수집 지연) 그날 이전의 마지막 값을 쓴다."""
    rows = obs.get_as_of(spec["indicator"], as_of)
    if not rows:
        return None
    last = rows[-1]
    base = [r for r in obs.get_as_of(spec["base"], as_of) if r["period"] <= last["period"]]
    if not base:
        return None
    spread = float(last["value"]) - float(base[-1]["value"])
    return {"period": last["period"], "rate": float(last["value"]), "base": float(base[-1]["value"]),
            "base_period": base[-1]["period"], "spread": round(spread, 4),
            "m": round(market_signal(spread, spec["center"], spec["width"]), 4)}


def combined_index(pressure: float, m: float, weight: float = MARKET_SPEC["weight"]) -> float:
    """결합 지수 x = (1 - w)·P + w·m. 둘 다 -1~+1 이므로 결과도 -1~+1 이다."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight 범위 오류: {weight}")
    return (1.0 - weight) * pressure + weight * m


INDEX_SPECS: dict[str, dict[str, Any]] = {MARKET_SPEC["id"]: MARKET_SPEC}     # 사전 등록한 지수 구성(도전자 등록부가 id 로 가리킨다)
INDEX_KEYS = ("id", "indicator", "base", "center", "width", "weight")


def valid_index(idx: Any) -> bool:
    """계수에 딸린 지수 구성이 쓸 수 있는 모양인지(결합 지수를 계산하는 데 필요한 값이 모두 있고 범위 안인지)."""
    try:
        return (all(isinstance(idx[k], str) and idx[k] for k in ("id", "indicator", "base"))
                and all(math.isfinite(float(idx[k])) for k in ("center", "width", "weight"))
                and float(idx["width"]) > 0 and 0.0 <= float(idx["weight"]) <= 1.0)
    except (KeyError, TypeError, ValueError):
        return False


def model_input(prm: Mapping[str, Any], pressure: float, obs: Any, as_of: str) -> tuple[float, dict[str, Any], Optional[dict[str, Any]], list[str]]:
    """운영 계수가 요구하는 모형 입력: (지수, 실제로 쓸 계수, 시장 입력 요약 또는 None, 경고).

    계수에 지수 구성(index)이 없으면 압력 지수를 그대로 쓴다(지금까지의 동작). 있으면 결합 지수를 만든다.
    결합 계수인데 시장금리 값이 없거나 구성이 깨졌으면, 결합 계수를 압력 지수에 잘못 적용하지 않도록
    계수 파일(없으면 사전값)의 압력 지수용 계수로 돌아가고 경고를 남긴다."""
    idx = prm.get("index")
    if idx is None:
        return pressure, dict(prm), None, []
    mk = market_spread(obs, as_of, idx) if valid_index(idx) else None
    if mk is None:
        return pressure, current_params(PARAMS_PATH), None, ["model: 시장금리 입력이 없어 규칙 신호만 쓰는 계수로 대신했다"]
    return combined_index(pressure, mk["m"], float(idx["weight"])), dict(prm), mk, []


HORIZON_ASSUMPTION_NOTE = ("모형이 직접 예측하는 것은 다음 회의 하나입니다. 그보다 긴 기간의 값은 '회의마다 같은 확률이 서로 독립으로 "
                           "반복된다'고 가정해 누적한 계산값입니다. 한쪽 확률이 조금만 높아도 기간이 길수록 그쪽으로 크게 쏠리고, "
                           "실제 금통위 결정은 독립이 아닙니다. 이 값은 과거 자료로 검증한 적이 없습니다.")
HORIZON_BASELINE_NOTE = "기준선은 과거 같은 길이 기간에 기준금리가 실제로 오르내린 비율입니다(통계적 기준선, 전망 모형 아님)."


def horizon_assumption(horizons: Mapping[str, Mapping[str, Any]], meetings_by_horizon: Mapping[str, int],
                       baseline: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """기간별(1M·3M·6M·12M) 확률 가운데 어느 것이 모형 예측이고 어느 것이 가정의 계산값인지 밝히는 묶음.

    horizons 는 화면에 싣는 기간별 확률({기간: {up, hold, down}} 정수 %), meetings_by_horizon 은 기간마다 누적한 회의 수다.
    baseline 은 같은 대상의 통계적 기준선 항목(real.targets.targets 의 BOK. horizons·version·period 를 읽는다)이며,
    주면 기간별 기준선 확률과 모형 계산값의 차이(%p)를 나란히 싣는다. 숫자를 새로 만들지 않고 받은 값을 옮기기만 한다."""
    assumed = [h for h in horizons if meetings_by_horizon.get(h, 1) > 1]
    out: dict[str, Any] = {
        "kind": "assumption", "assumption": "iid_meetings", "label": "가정에 따른 계산값(모형 예측 아님)",
        "modelHorizons": [h for h in horizons if meetings_by_horizon.get(h, 1) == 1], "assumedHorizons": assumed,
        "meetings": {h: meetings_by_horizon[h] for h in horizons if h in meetings_by_horizon},
        "validated": False, "note": HORIZON_ASSUMPTION_NOTE, "baseline": None, "gapPp": None,
    }
    base = (baseline or {}).get("horizons") or {}
    if any(base.get(h) for h in horizons):
        out["baseline"] = {"horizons": {h: base.get(h) for h in horizons}, "version": (baseline or {}).get("version"),
                           "period": (baseline or {}).get("period"), "isBaseline": True, "note": HORIZON_BASELINE_NOTE}
        out["gapPp"] = {h: {k: horizons[h][k] - base[h][k] for k in ("up", "hold", "down") if k in horizons[h] and k in base[h]}
                        for h in horizons if base.get(h)}
    return out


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
