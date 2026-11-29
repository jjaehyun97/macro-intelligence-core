"""금통위 스냅샷 백테스트와 4층 성과 지표 (tasks 7.1~7.4, 6.4).

    python -m macro.backtest [--start 2021-01-01]   # 보고서(JSON·문서)를 다시 만든다. 운영 계수 파일은 건드리지 않는다
    python -m macro.backtest --no-write             # 파일을 쓰지 않고 요약만
    python -m macro.backtest --write-params         # 다시 적합한 계수를 운영 계수 파일에도 쓴다(명시할 때만)
    python -m macro.backtest --fetch-extended       # 확장 표본(2008-03 ~ 2020-12) 자료를 다시 받아 파일로 저장한다

회의마다 전날(T-1)을 as_of 로 피처 -> 규칙 기반 신호 -> 압력 지수를 만들고, 순서형 로짓의 표본 외 확률을 채점한다.
성적은 두 가지 방식으로 낸다.
- LOO: 회차를 하나씩 빼고 적합한다. 표본을 모두 쓰지만 미래 회의가 적합에 들어간다.
- 워크포워드: 첫 24회 뒤부터, 각 회의를 그 전 회의만으로 적합해 예측한다. 운영과 같은 조건이라 더 엄격하다.

주 성적은 LLM 을 쓰지 않는 결정론 경로다. LLM 은 과거 금리 결정을 학습했을 수 있어
과거 회차 채점에 쓰면 성적이 부풀 수 있다(기억 누수, tasks 7.3a).

기준선
- B1 경험 빈도: LOO 에서는 해당 회차를 뺀 나머지, 워크포워드에서는 그 전 회차의 결과 빈도(스무딩 적용).
- B2 시장 내재: 단기 시장금리 스프레드(중앙은행 규칙 점수)만으로 같은 모형을 적합.
- v0 사전 계수: 적합하지 않고 손으로 정한 계수.

사전 등록한 평가(PREREG): 결합 모형(규칙 신호 + 통안증권 91일 스프레드)과 확장 표본 견고성 점검.
방법과 통과 조건은 결과를 보기 전에 적었고, 이 모듈은 그 조건을 그대로 계산해 통과 여부를 싣는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from . import features, forecast, meetings, model, rules
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
REPORT_JSON = ROOT / "data" / "backtest" / "backtest_BOK.json"
REPORT_MD = ROOT / "docs" / "macro" / "backtest-report.md"
PARAMS_PATH = Path(__file__).resolve().parent / "params" / "bok_ord_logit.json"
EXT_PATH = Path(__file__).resolve().parent / "params" / "bok_extended_2008_2020.json"
EXT_START, EXT_END = "2008-03-01", "2020-12-31"      # 기준금리 제도 시작 ~ 주 표본 직전
Y = {"cut": 0, "hold": 1, "hike": 2}
KO = {"cut": "인하", "hold": "동결", "hike": "인상"}
MIN_QUALITY = 0.5      # 유효 에이전트 가중치가 절반 미만이면 채점에서 뺀다
WF_MIN_TRAIN = 24      # 워크포워드를 시작하기 전에 쌓는 회의 수(learning.BOK_MIN_TRAIN 과 같다)
WF_TEMP_MIN = 8        # 워크포워드 예측이 이만큼 쌓인 뒤부터 Temperature 를 맞춘다(learning.BOK_TEMP_MIN 과 같다)
MARGIN = 0.05          # 사전 등록 A 의 조건 2: 현행 모형 대비 워크포워드 RPS 개선 폭(learning.BOK_MARGIN 과 같다)
SENSITIVITY = (0.25, 0.75)   # 사전 등록 A 에서 '보고만 한다'고 적은 섞는 비율
CAVEATS = [
    "한국 지표는 최초 발표치가 아니라 현재 수정치다. 발표 시점은 추정 발표일로 맞췄다.",
    "규칙의 중심·폭·가중치는 사전에 정한 값이며, 정한 사람이 과거 흐름을 알고 있어 사후 편향이 섞였을 수 있다.",
    "표본이 수십 회라 신뢰구간이 넓다. 신뢰구간이 0 을 포함하면 기준선보다 낫다고 말할 수 없다.",
    "Temperature 는 out-of-fold 예측으로 구하지만, 다른 회차의 계수 적합에는 해당 회차가 들어가 있다(근사).",
    "LOO 성적은 미래 회의가 적합에 들어간 값이다. 워크포워드 성적이 운영 조건에 더 가깝고, 채점 회의 수는 절반이다.",
    "금리 변경 회의는 표본이 십여 회뿐이다. 그 성적은 방향만 참고하고 크기를 믿지 않는다.",
]

# 사전 등록 원문. docs/macro/backtest-report.md 에 2026-11-30 00:21 KST 에 먼저 적은 글과 같다. 결과를 본 뒤에 고치지 않는다.
PREREG = """## 사전 등록 (2026-11-30 00:21 KST 작성, 결과를 보기 전)

아래 두 평가는 방법·기준·통과 조건을 먼저 적고 그 뒤에 돌렸다. 결과가 나빠도 그대로 싣는다. 통과하지 못했을 때 λ·중심·폭을 바꿔 다시 돌려 통과시키지 않는다(다시 하려면 새로 사전 등록한다). 이 절은 `macro/backtest.py` 의 `PREREG` 와 같은 글이고 보고서를 다시 만들어도 바뀌지 않는다. 커밋으로 봉인하지는 못했다(커밋 권한이 없는 작업 단계). 같은 작업 안에서 이 절을 먼저 쓰고 그 뒤에 통안증권 91일 자료를 받아 계산했다.

### A. 결합 모형: 규칙 신호 + 통안증권 91일 스프레드

- 시장 신호 `m = clip((통안증권 91일 수익률 − 기준금리) / 0.25, −1, +1)`. 두 값은 기준일(as_of)에 공개돼 있던 마지막 통안증권 91일 관측과 같은 날의 기준금리다. 중심 0, 폭 0.25%p(기준금리 한 번 조정폭)는 자료로 적합하지 않고 개발자가 정한 값이다.
- 결합 지수 `x = 0.5·P + 0.5·m`. `P` 는 지금 쓰는 압력 지수(rules@v1, 기본 가중치)다. 섞는 비율 0.5 도 적합하지 않고 정한 값이다.
- 확률 모형은 지금과 같다: 순서형 로짓(계수 3개, 사전값 쪽 L2 0.5) + Temperature.
- 기준일은 회의 전날이다. 통안증권 91일의 공개 지연이 1일이라 실제로 쓰이는 값은 회의 2영업일 전 종가다(운영의 07:30 실행이 볼 수 있는 값과 같다).
- 표본: 2021-01-15 ~ 2026-11-26 회의 48회(신호 품질 0.5 이상). 통안증권 91일 값이 없는 회의는 모든 모형의 비교에서 빼고 그 수를 적는다.
- 주 지표: 워크포워드 표본 외 RPS. 첫 24회로 시작해, 각 회의를 그 전 회의만으로 적합한 계수로 예측한다. Temperature 는 그때까지의 워크포워드 예측이 8건 이상일 때부터 맞춘다(`learning.bok_walk_forward` 와 같은 절차). 채점 회의는 25~48번째 24회다.
- 같은 절차·같은 회의로 견줄 대상: M0 현행(P 만), B2 시장 내재(중앙은행 규칙 점수만), B1 경험 빈도(그 전 회의까지, 스무딩 1), S 스프레드 단독(m 만).
- 통과 조건(셋 모두):
  1. 결합 모형의 워크포워드 RPS < B2 의 워크포워드 RPS
  2. 결합 모형의 워크포워드 RPS ≤ M0 의 워크포워드 RPS × 0.95 (자기개선 루프의 승격 폭 5% 와 같다)
  3. 워크포워드 구간의 금리 변경 회의(전환점)만 본 평균 RPS 가 M0 보다 크지 않다
- 보고만 하는 것(통과 조건 아님): Skill 의 부트스트랩 95% 신뢰구간(회의 복원추출 2,000회), LOO 48회 성적, λ = 0.25·0.75 민감도, S 의 성적.
- 통과의 뜻: 운영 계수를 바꾸지 않고 자기개선 루프의 도전자로 등록한다. 운영 반영은 기존 가드레일(새 회의 4건 이상, 표본 외 RPS 5% 이상 개선, t ≥ 2, 확률 변화 25%p 이하)이 판단한다. 통과하지 못하면 결과와 이유만 싣고 등록하지 않는다.
- 미리 밝히는 편향: 이 변수는 같은 48회에서 회의 전날 스프레드 평균(인하 −0.24·동결 −0.03·인상 +0.20%p)과 문턱 규칙 적중 34/48 을 조사 보고서로 본 뒤에 골랐다. 변수 선택 자체가 표본 안에서 이뤄졌다. 그래서 B 를 함께 본다.

### B. 확장 표본 견고성 점검: 스프레드 단독, 2008-03 ~ 2020-12

- 표본: 기준금리 제도가 시작된 2008-03 부터 2020-12 까지 한국은행 일정 페이지에 올라 있는 통화정책방향 결정회의. A 의 표본과 겹치지 않는다.
- 결과: ECOS 기준금리 일별 값의 회의 전날 대 다음 날 비교(지금과 같은 규칙).
- 입력: A 의 시장 신호 m 하나. 시점 규칙도 A 와 같다(회의 2영업일 전 종가).
- 절차: 스프레드 단독 순서형 로짓(S)의 워크포워드(첫 24회 뒤부터) RPS 를 같은 회의의 B1 경험 빈도와 견준다.
- 판정: S 의 Skill(B1 대비) 95% 신뢰구간 하한이 0 보다 크면 "스프레드 정보는 2021년 이전에도 유효했다"고 적는다. 아니면 "2021~2026 표본에 한정된 결과일 수 있다"고 적는다.
- 전이 검증(보고만): 2008-03 ~ 2020-12 로만 적합한 S 의 계수를 고정해 2021~2026 48회를 채점한다. S 에게는 완전한 표본 외다.
- 지금 모형 전체(6대 규칙 신호)의 확장 백테스트는 이번에 하지 않는다. 입력 자료가 일별 2020-01, 월별 2018-06 부터만 있고, 2016년 이전에는 물가목표가 2% 가 아니어서 피처·규칙(`features.py`·`rules.py`)을 시기별로 바꿔야 하기 때문이다. 필요한 자료와 순서는 결과 절에 계획으로 적는다."""

# 지금 모형 전체를 2008년까지 넓히려면 필요한 것(이번에는 하지 않았다).
EXTENSION_PLAN = [
    "입력 백필: 규칙이 쓰는 일별 7개(원/달러, 국고채 3년, 통안 1년, CD 91일, 기준금리, 회사채 AA-, KOSPI)와 월·분기 13개를 2007-01 부터. "
    "ECOS 샘플 키(요청당 10행)로는 일별만 약 2,300~3,300건이라 인증키를 받은 뒤에 한다. 미국 지표는 FRED 로 1회씩이면 된다.",
    "시기별 물가목표: 물가목표 2% 는 2016년부터다. 그 전에는 목표 수준과 허용 폭이 달랐으므로 한국은행 물가안정목표제 운영 이력에서 "
    "시기별 값을 확인해 `features.INFLATION_TARGET`(상수 2.0)과 `rules.COMPONENTS` 의 물가 중심값(2.0)을 회의 시점의 목표로 바꿔야 한다.",
    "없는 입력: 소비자심리지수는 2008-07 부터, 주택관련대출은 2005-12 부터다. 그 전 회의는 해당 구성요소 없이 점수를 낸다(신호 품질이 낮아진다).",
    "제도 차이: 2008-03 이전은 콜금리 목표제라 뺀다. 2016년까지는 회의가 연 12회라 '다음 회의' 기간이 지금(연 8회)보다 짧다.",
    "순서: 인증키 → 백필 → 시기별 물가목표를 받는 피처·규칙 → 같은 절차로 워크포워드. 규칙의 중심·폭은 2021년 이후를 보고 정한 값이라 "
    "그 전 구간이 규칙에는 표본 외가 된다.",
]


def input_row(obs: ObservationStore, as_of: str) -> dict[str, Any]:
    """as_of 시점의 모형 입력: 규칙 신호의 압력 지수·신호 품질과 시장 신호(사전 등록 A 의 통안증권 91일 스프레드).
    msb91_spread·market_signal 은 통안증권 91일 값이 없으면 None 이다."""
    fs = features.build(obs, as_of)
    sigs = rules.signals(fs["features"])
    pressure, quality = forecast.pressure_index(sigs)
    cb = next(s for s in sigs if s["agent"] == "centralbank")
    mk = forecast.market_spread(obs, as_of)
    return {
        "as_of": as_of, "pressure": round(pressure, 4), "quality": round(quality, 4),
        "market_pressure": None if cb["abstain"] else cb["score"],
        "msb91_spread": mk and mk["spread"], "msb91_period": mk and mk["period"], "market_signal": mk and mk["m"],
        "scores": {s["agent"]: (None if s["abstain"] else s["score"]) for s in sigs},
        "crisis_prob": forecast.crisis_prob(fs["crisis_conditions"]),
    }


def build_rows(obs: ObservationStore, docs: meetings.DocStore, start: str, end: str) -> list[dict[str, Any]]:
    """결과가 확정된 회의마다 T-1 시점 피처·신호·압력 지수(input_row)와 실제 결과를 만든다."""
    rates = obs.get_as_of("KR_BASE_RATE", end)
    rows = []
    for mt in docs.meetings(start, end):
        out = meetings.outcome(rates, mt["meeting_date"])
        if out is None:
            continue
        as_of = (date.fromisoformat(mt["meeting_date"]) - timedelta(days=1)).isoformat()
        rows.append({"meeting_date": mt["meeting_date"], "label": out["label"], "y": Y[out["label"]],
                     "change_bp": out["change_bp"], "rate_before": out["rate_before"], **input_row(obs, as_of)})
    return rows


# ── 채점 도우미 ────────────────────────────────────────────────────────────
def _scores(preds: Sequence[Sequence[float]], ys: Sequence[int]) -> dict[str, list[float]]:
    return {"rps": [model.rps(p, y) for p, y in zip(preds, ys)],
            "brier": [model.brier(p, y) for p, y in zip(preds, ys)],
            "log_loss": [model.log_loss(p, y) for p, y in zip(preds, ys)],
            "hit": [1.0 if max(range(3), key=lambda k: p[k]) == y else 0.0 for p, y in zip(preds, ys)],
            "prob_actual": [p[y] for p, y in zip(preds, ys)]}


def _summary(name: str, kind: str, preds: Sequence[Sequence[float]], ys: Sequence[int], key: Optional[str] = None) -> dict[str, Any]:
    s = _scores(preds, ys)
    n = len(ys)
    return {"name": name, "kind": kind, "key": key or kind, "rps": round(sum(s["rps"]) / n, 4), "brier": round(sum(s["brier"]) / n, 4),
            "log_loss": round(sum(s["log_loss"]) / n, 4), "accuracy": round(sum(s["hit"]) / n, 4),
            "prob_actual": round(sum(s["prob_actual"]) / n, 4), "_scores": s, "_preds": [list(p) for p in preds]}


def _public(m: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def _mean_of(m: Mapping[str, Any], metric: str, idx: Optional[Sequence[int]] = None) -> Optional[float]:
    xs = m["_scores"][metric] if idx is None else [m["_scores"][metric][i] for i in idx]
    return sum(xs) / len(xs) if xs else None


def _sub(m: Mapping[str, Any], idx: Sequence[int]) -> dict[str, Any]:
    """모형 성적을 일부 회의(idx)로만 다시 낸다."""
    def avg(metric: str) -> Optional[float]:
        v = _mean_of(m, metric, idx)
        return None if v is None else round(v, 4)
    return {"key": m["key"], "name": m["name"], "kind": m["kind"], "rps": avg("rps"), "brier": avg("brier"),
            "accuracy": avg("hit"), "prob_actual": avg("prob_actual")}


def _skill(ours: dict, base: dict, metric: str, idx: Optional[Sequence[int]] = None) -> dict[str, Any]:
    a, b = ours["_scores"][metric], base["_scores"][metric]
    if idx is not None:
        a, b = [a[i] for i in idx], [b[i] for i in idx]
    val = model.skill(a, b)
    ci = model.bootstrap_ci(a, b)
    return {"value": None if val is None else round(val, 4), "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
            "significant": bool(ci and ci[0] > 0)}


def _turning(ys: Sequence[int], dates: Sequence[str], models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """금리 변경 회의만의 성적. changes = 금리가 바뀐 회의 전부, first_moves = 직전 회의와 결과가 다른 변경 회의
    (동결 뒤 첫 인상·인하, 방향 전환). holds = 동결 회의. 표본의 첫 회의는 직전 결과를 몰라 first_moves 에서 뺀다."""
    changes = [i for i, y in enumerate(ys) if y != 1]
    firsts = [i for i in changes if i > 0 and ys[i - 1] != ys[i]]
    holds = [i for i, y in enumerate(ys) if y == 1]

    def block(idx: Sequence[int], with_dates: bool) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(idx), "models": [_sub(m, idx) for m in models] if idx else []}
        if with_dates:
            out["meetings"] = [dates[i] for i in idx]
        return out

    return {"changes": block(changes, True), "first_moves": block(firsts, True), "holds": block(holds, False)}


def _counts(ys: Sequence[int]) -> dict[str, int]:
    return {k: list(ys).count(v) for k, v in Y.items()}


def _history(rows: Sequence[Mapping[str, Any]], m: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"meeting_date": r["meeting_date"], "actual": r["label"], "change_bp": r["change_bp"],
             "probs": {k: round(p[i], 4) for i, k in enumerate(model.LABELS)}, "rps": round(s, 4)}
            for r, p, s in zip(rows, m["_preds"], m["_scores"]["rps"])]


class _Fits:
    """같은 표본의 워크포워드·LOO 적합을 한 번만 한다(결합 모형 평가가 같은 계열을 여러 번 쓴다)."""

    def __init__(self, l2: float) -> None:
        self.l2, self.cache = l2, {}

    def wf(self, xs: Sequence[float], ys: Sequence[int]) -> list[dict]:
        key = ("wf", tuple(xs), tuple(ys))
        if key not in self.cache:
            out = model.walk_forward(list(zip(xs, ys)), min_train=WF_MIN_TRAIN, temp_min=WF_TEMP_MIN, l2=self.l2)
            self.cache[key] = [out[i] for i in sorted(out)]
        return self.cache[key]

    def loo(self, xs: Sequence[float], ys: Sequence[int]) -> list[dict]:
        key = ("loo", tuple(xs), tuple(ys))
        if key not in self.cache:
            self.cache[key] = model.loo(list(zip(xs, ys)), l2=self.l2)
        return self.cache[key]


def _prior() -> dict[str, float]:
    return {k: forecast.PRIOR_PARAMS[k] for k in ("theta_cut", "theta_hold", "beta")}


def _b2x(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    return [r["market_pressure"] or 0.0 for r in rows]


# ── 워크포워드 성적 ────────────────────────────────────────────────────────
def walk_forward_report(used: Sequence[Mapping[str, Any]], fits: _Fits) -> Optional[dict[str, Any]]:
    """시간 순서 워크포워드 성적(현행 모형·B1·B2·사전 계수). 회의가 WF_MIN_TRAIN 회 이하면 None."""
    n = len(used)
    if n <= WF_MIN_TRAIN:
        return None
    ys_all = [r["y"] for r in used]
    tail = used[WF_MIN_TRAIN:]
    ys = ys_all[WF_MIN_TRAIN:]
    ps = [r["pressure"] for r in used]
    ours = _summary("Macro Intelligence(규칙 신호 + 순서형 로짓, 워크포워드)", "ours", [o["probs"] for o in fits.wf(ps, ys_all)], ys, "ours")
    b1 = _summary("B1 경험 빈도(그 전 회의까지)", "baseline", [model.climatology(ys_all[:i]) for i in range(WF_MIN_TRAIN, n)], ys, "b1")
    b2 = _summary("B2 시장 내재(단기 스프레드, 워크포워드)", "baseline", [o["probs"] for o in fits.wf(_b2x(used), ys_all)], ys, "b2")
    v0 = _summary("v0 사전 계수(미보정)", "reference", [model.probs_vec(p, _prior()) for p in ps[WF_MIN_TRAIN:]], ys, "prior")
    models = [ours, b1, b2, v0]
    ece, table = model.calibration(ours["_preds"], ys)
    return {
        "method": f"첫 {WF_MIN_TRAIN}회로 시작해 각 회의를 그 전 회의만으로 적합한 계수로 예측(Temperature 는 워크포워드 예측 {WF_TEMP_MIN}건부터)",
        "min_train": WF_MIN_TRAIN, "evaluations": len(ys), "period": f"{tail[0]['meeting_date']} ~ {tail[-1]['meeting_date']}",
        "class_counts": _counts(ys), "models": [_public(m) for m in models],
        "rpss_vs_b1": _skill(ours, b1, "rps"), "rpss_vs_b2": _skill(ours, b2, "rps"), "rpss_vs_prior": _skill(ours, v0, "rps"),
        "bss_vs_b1": _skill(ours, b1, "brier"), "bss_vs_b2": _skill(ours, b2, "brier"), "bss_vs_prior": _skill(ours, v0, "brier"),
        "turning_points": _turning(ys, [r["meeting_date"] for r in tail], models),
        "ece": round(ece, 4), "calibration": table, "history": _history(tail, ours),
    }


# ── 사전 등록 A: 결합 모형 ──────────────────────────────────────────────────
def combined_report(used: Sequence[Mapping[str, Any]], fits: _Fits) -> dict[str, Any]:
    """결합 모형(규칙 신호 + 통안증권 91일 스프레드)을 사전 등록한 조건대로 평가한다.
    status: evaluated(평가함) | insufficient(시장 신호가 있는 회의가 부족). passed 는 세 조건을 모두 통과했는지다."""
    spec = forecast.MARKET_SPEC
    rows = [r for r in used if r.get("market_signal") is not None]
    out: dict[str, Any] = {
        "prereg": "사전 등록 A", "spec": dict(spec),
        "formula": f"x = {1 - spec['weight']:g}·P + {spec['weight']:g}·m,  m = clip((통안증권 91일 − 기준금리 − {spec['center']:g}) / {spec['width']:g})",
        "total": len(used), "missing_market": len(used) - len(rows), "passed": False,
    }
    if len(rows) <= WF_MIN_TRAIN:
        return {**out, "status": "insufficient",
                "note": f"통안증권 91일 값이 있는 회의가 {len(rows)}회뿐이라(워크포워드에 {WF_MIN_TRAIN}회 초과 필요) 평가하지 못했다."}
    ys_all = [r["y"] for r in rows]
    n = len(rows)
    tail, ys = rows[WF_MIN_TRAIN:], ys_all[WF_MIN_TRAIN:]
    ps, ms = [r["pressure"] for r in rows], [r["market_signal"] for r in rows]

    def mix(w: float) -> list[float]:
        return [round(forecast.combined_index(p, m, w), 6) for p, m in zip(ps, ms)]

    def wf(name: str, kind: str, key: str, xs: Sequence[float]) -> dict[str, Any]:
        return _summary(name, kind, [o["probs"] for o in fits.wf(xs, ys_all)], ys, key)

    w = spec["weight"]
    comb = wf(f"결합 모형(규칙 신호 {1 - w:g} + 통안 91일 스프레드 {w:g})", "candidate", "combined", mix(w))
    ours = wf("M0 현행(규칙 신호만)", "ours", "ours", ps)
    b2 = wf("B2 시장 내재(중앙은행 규칙 점수만)", "baseline", "b2", _b2x(rows))
    b1 = _summary("B1 경험 빈도(그 전 회의까지)", "baseline", [model.climatology(ys_all[:i]) for i in range(WF_MIN_TRAIN, n)], ys, "b1")
    spread = wf("S 스프레드 단독(통안 91일)", "reference", "spread", ms)
    models = [comb, ours, b2, b1, spread]
    turning = _turning(ys, [r["meeting_date"] for r in tail], models)
    changes = [i for i, y in enumerate(ys) if y != 1]
    c_rps, o_rps, b_rps = _mean_of(comb, "rps"), _mean_of(ours, "rps"), _mean_of(b2, "rps")
    c_turn, o_turn = _mean_of(comb, "rps", changes), _mean_of(ours, "rps", changes)
    criteria = [
        {"id": 1, "text": "결합 모형의 워크포워드 RPS < B2 의 워크포워드 RPS",
         "passed": c_rps < b_rps, "combined": round(c_rps, 4), "reference": round(b_rps, 4)},
        {"id": 2, "text": f"결합 모형의 워크포워드 RPS ≤ M0 의 워크포워드 RPS × {1 - MARGIN:g}",
         "passed": c_rps <= o_rps * (1 - MARGIN), "combined": round(c_rps, 4), "reference": round(o_rps * (1 - MARGIN), 4)},
        {"id": 3, "text": "워크포워드 구간의 금리 변경 회의만 본 평균 RPS 가 M0 보다 크지 않다",
         "passed": bool(changes) and c_turn <= o_turn, "combined": None if c_turn is None else round(c_turn, 4),
         "reference": None if o_turn is None else round(o_turn, 4), "n": len(changes)},
    ]
    loo_ys = ys_all
    loo = [_public(_summary(name, kind, [o["probs"] for o in fits.loo(xs, loo_ys)], loo_ys, key)) for name, kind, key, xs in (
        ("결합 모형", "candidate", "combined", mix(w)), ("M0 현행", "ours", "ours", ps),
        ("B2 시장 내재", "baseline", "b2", _b2x(rows)), ("S 스프레드 단독", "reference", "spread", ms))]
    data = list(zip(mix(w), ys_all))
    final = model.fit(data, l2=fits.l2)
    temperature = model.fit_temperature([(x, o["params"], y) for (x, y), o in zip(data, fits.loo(mix(w), ys_all))])
    passed = all(c["passed"] for c in criteria)
    failed = [str(c["id"]) for c in criteria if not c["passed"]]
    sk_b2, sk_ours = _skill(comb, b2, "rps"), _skill(comb, ours, "rps")
    s_rps = _mean_of(spread, "rps")
    notes = [f"채점 회의가 {len(ys)}회(금리 변경 {len(changes)}회)뿐이다. 통과 조건은 평균의 크기만 본 것이다."]
    if not (sk_b2["significant"] and sk_ours["significant"]):
        notes.append("B2·M0 대비 Skill 의 95% 신뢰구간이 0 을 포함한다. 이 표본으로는 개선이 우연이 아니라고 말할 수 없다.")
    if s_rps <= c_rps:
        notes.append(f"스프레드 단독(S)의 RPS({s_rps:.4f})가 결합 모형({c_rps:.4f})보다 높지 않다. 이 구간에서는 규칙 신호를 섞어 얻은 것이 없다.")
    notes.append("변수와 그 형태(통안증권 91일, 중심 0)는 같은 48회를 본 뒤에 골랐다. 워크포워드는 계수의 표본 외 성적일 뿐 변수 선택의 표본 외 성적이 아니다.")
    return {
        **out, "status": "evaluated", "passed": passed,
        "verdict": "세 조건을 모두 통과했다. 운영 계수는 그대로 두고 자기개선 루프의 도전자로 등록한다." if passed else
                   f"조건 {', '.join(failed)} 을 통과하지 못했다. 도전자로 등록하지 않는다.",
        "criteria": criteria, "evaluations": len(ys), "period": f"{tail[0]['meeting_date']} ~ {tail[-1]['meeting_date']}",
        "class_counts": _counts(ys), "models": [_public(m) for m in models],
        "rpss_vs_b2": sk_b2, "rpss_vs_ours": sk_ours, "rpss_vs_b1": _skill(comb, b1, "rps"),
        "turning_points": turning, "loo": loo, "notes": notes,
        "sensitivity": [{"weight": sw, "rps": round(_mean_of(wf(f"결합 모형(λ={sw:g})", "candidate", f"combined_{sw:g}", mix(sw)), "rps"), 4)}  # type: ignore[arg-type]
                        for sw in SENSITIVITY],
        "params": {**final, "temperature": temperature, "l2": fits.l2, "n": n, "trained_through": rows[-1]["meeting_date"],
                   "index": {"id": spec["id"], "weight": w, "center": spec["center"], "width": spec["width"], "indicator": spec["indicator"]}},
        "history": [{**h, "pressure": r["pressure"], "msb91_spread": r["msb91_spread"], "market_signal": r["market_signal"]}
                    for h, r in zip(_history(tail, comb), tail)],
    }


# ── 사전 등록 B: 확장 표본(스프레드 단독) ─────────────────────────────────────
def load_extended(path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """확장 표본 자료(회의별 결과와 통안증권 91일 스프레드). 파일이 없거나 깨졌으면 None."""
    try:
        data = json.loads(Path(path or EXT_PATH).read_text(encoding="utf-8"))
        return data if isinstance(data.get("rows"), list) else None
    except (OSError, ValueError, AttributeError):
        return None


def extended_report(dataset: Optional[Mapping[str, Any]], main_rows: Sequence[Mapping[str, Any]], fits: _Fits) -> Optional[dict[str, Any]]:
    """확장 표본에서 스프레드 단독 모형(S)을 워크포워드로 채점하고, 그 계수를 고정해 주 표본을 채점한다(전이 검증).
    dataset 은 load_extended 결과, main_rows 는 주 표본 가운데 시장 신호가 있는 회의다. 자료가 없으면 None."""
    if not dataset:
        return None
    spec = forecast.MARKET_SPEC
    rows = sorted((r for r in dataset["rows"] if r.get("msb91") is not None and r.get("base_at_msb91") is not None
                   and r.get("label") in Y), key=lambda r: r["meeting_date"])
    base = {"prereg": "사전 등록 B", "source": dataset.get("sources"), "retrieved_at": dataset.get("retrieved_at"),
            "total": len(dataset["rows"]), "missing_market": len(dataset["rows"]) - len(rows),
            "off_meeting_changes": dataset.get("off_meeting_changes", []), "plan": EXTENSION_PLAN}
    if len(rows) <= WF_MIN_TRAIN:
        return {**base, "status": "insufficient", "note": "확장 표본의 회의 수가 부족해 평가하지 못했다."}
    xs = [round(forecast.market_signal(r["msb91"] - r["base_at_msb91"], spec["center"], spec["width"]), 4) for r in rows]
    ys_all = [Y[r["label"]] for r in rows]
    n = len(rows)
    tail, ys = rows[WF_MIN_TRAIN:], ys_all[WF_MIN_TRAIN:]
    wf = fits.wf(xs, ys_all)
    s = _summary("S 스프레드 단독(통안 91일, 워크포워드)", "reference", [o["probs"] for o in wf], ys, "spread")
    b1 = _summary("B1 경험 빈도(그 전 회의까지)", "baseline", [model.climatology(ys_all[:i]) for i in range(WF_MIN_TRAIN, n)], ys, "b1")
    skill = _skill(s, b1, "rps")
    out = {
        **base, "status": "evaluated", "period": f"{rows[0]['meeting_date']} ~ {rows[-1]['meeting_date']}", "meetings": n,
        "evaluations": len(ys), "scored_period": f"{tail[0]['meeting_date']} ~ {tail[-1]['meeting_date']}",
        "class_counts": _counts(ys_all), "scored_class_counts": _counts(ys),
        "models": [_public(s), _public(b1)], "rpss_vs_b1": skill, "bss_vs_b1": _skill(s, b1, "brier"),
        "valid_before_2021": skill["significant"],
        "verdict": "스프레드 정보는 2021년 이전에도 유효했다(Skill 의 95% 신뢰구간 하한이 0 보다 크다)." if skill["significant"] else
                   "2021~2026 표본에 한정된 결과일 수 있다(Skill 의 95% 신뢰구간이 0 을 포함한다).",
        "turning_points": _turning(ys, [r["meeting_date"] for r in tail], [s, b1]),
        "notes": ["금리가 바뀐 회의만 보면 S 도 변경을 미리 맞히지 못했다(아래 표). 전체 성적의 우위는 주로 동결 회의에서 나온다."]
                 if (_mean_of(s, "prob_actual", [i for i, y in enumerate(ys) if y != 1]) or 0.0) < 0.5 else [],
    }
    if main_rows:
        # 전이 검증: 확장 표본만으로 적합한 계수와, 확장 표본의 워크포워드 예측으로 맞춘 Temperature 를 고정해 주 표본을 채점한다
        data = list(zip(xs, ys_all))
        params = model.fit(data, l2=fits.l2)
        temperature = model.fit_temperature([(x, o["params"], y) for (x, y), o in zip(data[WF_MIN_TRAIN:], wf)])
        m_ys = [r["y"] for r in main_rows]
        fixed = _summary("S 스프레드 단독(2008-03 ~ 2020-12 계수 고정)", "reference",
                         [model.probs_vec(r["market_signal"], params, temperature) for r in main_rows], m_ys, "spread_fixed")
        hist = _summary("B1 경험 빈도(2008-03 부터 그 전 회의까지)", "baseline",
                        [model.climatology(ys_all + m_ys[:i]) for i in range(len(m_ys))], m_ys, "b1")
        t_skill = _skill(fixed, hist, "rps")
        if not t_skill["significant"]:
            out["notes"].append("전이 검증에서는 유의하지 않다. 2008~2020년에 적합한 계수를 그대로 2021~2026년에 쓰면 경험 빈도와 구별되지 않는다. "
                                "스프레드에 정보는 있지만 그 크기(계수)가 시기에 따라 달라, 계수를 최근 회의로 계속 다시 적합해야 한다.")
        out["transfer"] = {
            "evaluations": len(m_ys), "period": f"{main_rows[0]['meeting_date']} ~ {main_rows[-1]['meeting_date']}",
            "params": {**params, "temperature": temperature, "n": n},
            "models": [_public(fixed), _public(hist)], "rpss_vs_b1": t_skill,
            "turning_points": _turning(m_ys, [r["meeting_date"] for r in main_rows], [fixed, hist]),
            "note": "Temperature 는 확장 표본의 워크포워드 예측으로 맞춘 값이다. 주 표본의 회의는 계수·Temperature 어디에도 들어가지 않았다.",
        }
    return out


def fetch_extended(*, years: Sequence[int] = tuple(range(2008, 2021)), list_fn: Optional[Callable[[int], list]] = None,
                   series_fn: Optional[Callable[[str, date, date], list]] = None, sleep: Callable[[float], None] = time.sleep,
                   log: Callable[[str], None] = lambda s: None, now: Optional[datetime] = None) -> dict[str, Any]:
    """확장 표본 자료를 받는다: 한국은행 일정 페이지(연 1회 요청)와 ECOS 기준금리·통안증권 91일(회의마다 10일 창 1회씩).
    운영 저장소(observations·meetings)에는 넣지 않는다. 드문드문한 과거 값이 기준선·화면 계산에 섞이지 않게 파일로만 둔다.

    회의마다: 결과는 전날·다음 날 기준금리 비교(meetings.outcome), 스프레드는 회의 이틀 전까지의 마지막 통안증권 91일 값과
    그날의 기준금리(사전 등록의 시점 규칙). list_fn(year) 과 series_fn(지표 ID, 시작일, 끝일) 은 테스트에서 바꿔 넣는다."""
    if series_fn is None:
        from . import catalog, collect
        cat = catalog.load()

        def series_fn(ind_id: str, a: date, b: date) -> list:      # noqa: F811
            return collect.fetch_ecos(cat[ind_id], a, b)
    list_fn = list_fn or meetings.fetch_year
    spec = forecast.MARKET_SPEC
    rows, skipped = [], []
    for year in years:
        for mt in list_fn(year):
            md = mt["meeting_date"]
            if not EXT_START <= md <= EXT_END:
                continue
            d = date.fromisoformat(md)
            rates = series_fn(spec["base"], d - timedelta(days=7), d + timedelta(days=2))
            out = meetings.outcome(rates, md)
            if out is None:
                skipped.append({"meeting_date": md, "reason": "기준금리 값 없음"})
                continue
            cut = (d - timedelta(days=2)).isoformat()
            msb = [r for r in series_fn(spec["indicator"], d - timedelta(days=11), d - timedelta(days=2)) if r["period"] <= cut]
            last = msb[-1] if msb else None
            base = [r for r in rates if last and r["period"] <= last["period"]]
            rows.append({"meeting_date": md, "label": out["label"], "change_bp": out["change_bp"],
                         "rate_before": out["rate_before"], "rate_after": out["rate_after"],
                         "msb91": last and last["value"], "msb91_period": last and last["period"],
                         "base_at_msb91": base[-1]["value"] if base else (out["rate_before"] if last else None)})
            log(f"{md} {out['label']:<4} {out['change_bp']:+4d}bp  통안91일 {last and last['value']}")
            sleep(0.2)
    rows.sort(key=lambda r: r["meeting_date"])
    gaps = [{"after": a["meeting_date"], "before": b["meeting_date"], "change_bp": round((b["rate_before"] - a["rate_after"]) * 100)}
            for a, b in zip(rows, rows[1:]) if abs(b["rate_before"] - a["rate_after"]) > 1e-9]
    return {
        "schema": 1, "retrieved_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period": f"{EXT_START} ~ {EXT_END}",
        "sources": {"meetings": "한국은행 통화정책방향 결정회의 일정(연도별 목록)", "rate": "한국은행 ECOS 722Y001/0101000 기준금리(일)",
                    "msb91": "한국은행 ECOS 817Y002/010400000 통안증권 91일(일)"},
        "rule": "결과 = 회의 전날 대 다음 날 기준금리. 스프레드 = 회의 이틀 전까지의 마지막 통안증권 91일 − 그날의 기준금리.",
        "rows": rows, "skipped": skipped,
        # 목록에 없는 날의 금리 변경(임시 회의 등): 이웃한 두 회의 사이에 기준금리가 달라진 구간. 어느 회의의 결과로도 세지 않는다
        "off_meeting_changes": gaps,
    }


# ── 전체 평가 ─────────────────────────────────────────────────────────────
def evaluate(rows: Sequence[dict[str, Any]], *, l2: float = 0.5, min_n: int = 8,
             extended: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """LOO 채점 + 워크포워드·전환점·보정표 + 사전 등록한 두 평가. 표본이 min_n 미만이면 ValueError.
    extended 는 load_extended 결과다(없으면 확장 표본 절은 None)."""
    used = [r for r in rows if r["quality"] >= MIN_QUALITY]
    if len(used) < min_n:
        raise ValueError(f"채점할 회차가 부족하다: {len(used)} < {min_n}")
    fits = _Fits(l2)
    ys = [r["y"] for r in used]
    ps = [r["pressure"] for r in used]
    main_data = list(zip(ps, ys))

    oof = fits.loo(ps, ys)
    ours = _summary("Macro Intelligence(규칙 신호 + 순서형 로짓, LOO)", "ours", [o["probs"] for o in oof], ys, "ours")
    b1 = _summary("B1 경험 빈도", "baseline", [model.climatology(ys[:i] + ys[i + 1:]) for i in range(len(ys))], ys, "b1")
    b2 = _summary("B2 시장 내재(단기 스프레드, LOO)", "baseline", [o["probs"] for o in fits.loo(_b2x(used), ys)], ys, "b2")
    v0 = _summary("v0 사전 계수(미보정)", "reference", [model.probs_vec(p, _prior()) for p in ps], ys, "prior")

    final = model.fit(main_data, l2=l2)
    temperature = model.fit_temperature([(p, o["params"], y) for (p, y), o in zip(main_data, oof)])
    ece, table = model.calibration([o["probs"] for o in oof], ys)
    models = [ours, b1, b2, v0]
    combined = combined_report(used, fits)
    report = {
        "target": "BOK_RATE", "period": f"{used[0]['meeting_date']} ~ {used[-1]['meeting_date']}",
        "evaluations": len(used), "excluded": len(rows) - len(used),
        "class_counts": _counts(ys),
        "primary_metric": "rps",
        "rpss_vs_b1": _skill(ours, b1, "rps"), "rpss_vs_b2": _skill(ours, b2, "rps"), "rpss_vs_prior": _skill(ours, v0, "rps"),
        "bss_vs_b1": _skill(ours, b1, "brier"), "bss_vs_b2": _skill(ours, b2, "brier"), "bss_vs_prior": _skill(ours, v0, "brier"),
        "ece": round(ece, 4), "calibration": table,
        "models": [_public(m) for m in models],
        "always_hold_accuracy": round(ys.count(1) / len(ys), 4),
        "turning_points": _turning(ys, [r["meeting_date"] for r in used], models),
        "walk_forward": walk_forward_report(used, fits),
        "combined": combined,
        "extended": extended_report(extended, [r for r in used if r.get("market_signal") is not None], fits),
        "params": {**final, "temperature": temperature, "l2": l2, "n": len(used),
                   "model_version": f"ord_logit@loo-n{len(used)}", "rules_version": rules.RULES_VERSION,
                   "weights": forecast.DEFAULT_WEIGHTS},
        "history": [{"meeting_date": r["meeting_date"], "actual": r["label"], "change_bp": r["change_bp"],
                     "pressure": r["pressure"], "probs": {k: round(o["probs"][i], 4) for i, k in enumerate(model.LABELS)},
                     "rps": round(model.rps(o["probs"], r["y"]), 4), "temperature": o["temperature"]}
                    for r, o in zip(used, oof)],
        "llm_used": False, "caveats": CAVEATS,
    }
    return report


# ── 화면·API 용 추가 필드 ───────────────────────────────────────────────────
_UI = {"cut": "down", "hold": "hold", "hike": "up"}


def _pct3(probs: Mapping[str, float]) -> dict[str, int]:
    """확률 3개를 합이 100 인 정수 % 로(최대 잔여법. views.to_pct 와 같은 규칙)."""
    raw = {k: float(v) * 100 / sum(probs.values()) for k, v in probs.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - out[k], k), reverse=True)[: 100 - sum(out.values())]:
        out[k] += 1
    return {_UI[k]: out[k] for k in ("cut", "hold", "hike")}


def _camel_models(models: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"key": m.get("key"), "name": m["name"], "kind": m["kind"], "rps": m["rps"], "brier": m["brier"],
             "accuracy": m["accuracy"], "probActual": m.get("prob_actual")} for m in models]


def _camel_turning(tp: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    if not tp:
        return None
    return {name: {"n": tp[key]["n"], "meetings": tp[key].get("meetings"), "models": _camel_models(tp[key]["models"])}
            for name, key in (("changes", "changes"), ("firstMoves", "first_moves"), ("holds", "holds"))}


def _camel_calibration(table: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"bin": c["bin"], "predicted": c["predicted"], "observed": c["observed"], "count": c["count"],
             "ci95": c.get("ci95"), "withinCi": c.get("within_ci")} for c in table]


def view_extras(report: Mapping[str, Any]) -> dict[str, Any]:
    """신뢰도 검증 화면에 더할 필드(camelCase). views.backtest_view 가 `**backtest.view_extras(report)` 로 펼쳐 넣는다.
    옛 보고서 파일(새 키가 없는 것)을 줘도 예외 없이 None·빈 값으로 돌려준다. 값은 모두 보고서 JSON 에서 그대로 옮긴다."""
    wf, comb, ext = report.get("walk_forward"), report.get("combined"), report.get("extended")
    ours = (report.get("models") or [{}])[0]
    out: dict[str, Any] = {
        "brier": ours.get("brier"), "accuracy": ours.get("accuracy"), "alwaysHoldAccuracy": report.get("always_hold_accuracy"),
        "skillVsPrior": {"rps": report.get("rpss_vs_prior"), "brier": report.get("bss_vs_prior")},
        "calibrationDetail": _camel_calibration(report.get("calibration") or []),
        "turningPoints": _camel_turning(report.get("turning_points")),
        "method": {"main": "LOO: 회차를 하나씩 빼고 적합(미래 회의가 적합에 들어간다)",
                   "walkForward": wf["method"] if wf else None, "metric": "RPS(0 이 완벽, 낮을수록 좋음)"},
        "walkForward": None, "combined": None, "extended": None,
    }
    if wf:
        out["walkForward"] = {
            "period": wf["period"], "evaluations": wf["evaluations"], "minTrain": wf["min_train"], "classCounts": wf["class_counts"],
            "rps": wf["models"][0]["rps"], "brier": wf["models"][0]["brier"], "accuracy": wf["models"][0]["accuracy"],
            "models": _camel_models(wf["models"]),
            "skill": {k: wf[k] for k in ("rpss_vs_b1", "rpss_vs_b2", "rpss_vs_prior", "bss_vs_b1", "bss_vs_b2", "bss_vs_prior")},
            "ece": wf["ece"], "calibration": _camel_calibration(wf["calibration"]), "turningPoints": _camel_turning(wf["turning_points"]),
            "history": [{"label": h["meeting_date"], "actual": _UI[h["actual"]], "probs": _pct3(h["probs"])} for h in wf["history"]],
        }
    if comb:
        out["combined"] = {
            "specId": comb["spec"]["id"], "formula": comb["formula"], "status": comb["status"], "passed": comb["passed"],
            "verdict": comb.get("verdict") or comb.get("note"), "missingMarket": comb["missing_market"],
            "criteria": [{"id": c["id"], "text": c["text"], "passed": c["passed"], "combined": c["combined"], "reference": c["reference"]}
                         for c in comb.get("criteria", [])],
            "period": comb.get("period"), "evaluations": comb.get("evaluations"), "models": _camel_models(comb.get("models", [])),
            "skill": {k: comb.get(k) for k in ("rpss_vs_b2", "rpss_vs_ours", "rpss_vs_b1")},
            "turningPoints": _camel_turning(comb.get("turning_points")),
            "sensitivity": comb.get("sensitivity", []), "loo": _camel_models(comb.get("loo", [])),
            "notes": comb.get("notes", []), "preregistered": True,
        }
    if ext:
        tr = ext.get("transfer")
        out["extended"] = {
            "status": ext["status"], "period": ext.get("period"), "meetings": ext.get("meetings"), "evaluations": ext.get("evaluations"),
            "scoredPeriod": ext.get("scored_period"), "classCounts": ext.get("class_counts"),
            "models": _camel_models(ext.get("models", [])), "skill": {"rpss_vs_b1": ext.get("rpss_vs_b1"), "bss_vs_b1": ext.get("bss_vs_b1")},
            "validBefore2021": ext.get("valid_before_2021"), "verdict": ext.get("verdict") or ext.get("note"),
            "turningPoints": _camel_turning(ext.get("turning_points")),
            "transfer": tr and {"period": tr["period"], "evaluations": tr["evaluations"], "models": _camel_models(tr["models"]),
                                "skill": {"rpss_vs_b1": tr["rpss_vs_b1"]}, "turningPoints": _camel_turning(tr["turning_points"]),
                                "note": tr["note"]},
            "sources": list((ext.get("source") or {}).values()), "missingMarket": ext.get("missing_market"),
            "offMeetingChanges": len(ext.get("off_meeting_changes") or []), "plan": ext.get("plan", []),
            "notes": ext.get("notes", []), "preregistered": True,
        }
    return out


# ── 문서 ──────────────────────────────────────────────────────────────────
def _sk(s: Optional[Mapping[str, Any]]) -> str:
    if not s or s["value"] is None:
        return "산출 불가"
    ci = f" (95% CI {s['ci95'][0]:+.3f} ~ {s['ci95'][1]:+.3f})" if s["ci95"] else ""
    return f"{s['value']:+.3f}{ci} — " + ("기준선보다 유의하게 나음" if s["significant"] else "유의하지 않음(신뢰구간이 0 포함)")


def _num(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.4f}"


def _model_table(models: Sequence[Mapping[str, Any]]) -> list[str]:
    def f(v: Optional[float], pct: bool = False) -> str:
        return "-" if v is None else (f"{v:.1%}" if pct else f"{v:.4f}")
    return ["| 모형 | RPS | Brier | 정확도 | 실제 결과에 준 확률 |", "| --- | --- | --- | --- | --- |"] + [
        f"| {m['name']} | {f(m['rps'])} | {f(m['brier'])} | {f(m['accuracy'], True)} | {f(m.get('prob_actual'), True)} |" for m in models]


def _calibration_table(table: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["| 예측 확률 구간 | 평균 예측 | 실제 빈도 | 건수 | 실제 빈도의 95% 구간 | 평균 예측이 구간 안 |", "| --- | --- | --- | --- | --- | --- |"]
    for r in table:
        ci = r.get("ci95")
        lines.append(f"| {r['bin']:.1f} | {r['predicted']:.3f} | {r['observed']:.3f} | {r['count']} | "
                     + (f"{ci[0]:.3f} ~ {ci[1]:.3f} | {'예' if r.get('within_ci') else '아니오'} |" if ci else "- | - |"))
    return lines


def _turning_lines(tp: Mapping[str, Any], keys: Sequence[str] = ("changes", "first_moves", "holds")) -> list[str]:
    lines = []
    for key, title in (("changes", "금리가 바뀐 회의 전부"), ("first_moves", "직전 회의와 결과가 달라진 변경 회의(첫 인상·인하, 방향 전환)"),
                       ("holds", "동결 회의")):
        if key not in keys:
            continue
        blk = tp[key]
        lines += ["", f"**{title}: {blk['n']}회**" + (f" ({', '.join(blk['meetings'])})" if blk.get("meetings") else ""), ""]
        lines += _model_table(blk["models"]) if blk["n"] else ["해당 회의 없음"]
    return lines


def render_markdown(rep: dict[str, Any], generated_at: str) -> str:
    def sk(key: str) -> str:
        return _sk(rep.get(key))

    cc = rep["class_counts"]
    lines = [
        "# 백테스트 리포트 v2 — 한국은행 기준금리 3구간",
        "",
        f"생성 시각: {generated_at} · 코드: `python -m macro.backtest` · 원자료: `data/backtest/backtest_BOK.json`",
        "",
        "## 요약",
        "",
        f"- 평가 구간: {rep['period']}, 회의 {rep['evaluations']}회(제외 {rep['excluded']}회)",
        f"- 결과 분포: 인하 {cc['cut']} · 동결 {cc['hold']} · 인상 {cc['hike']} (항상 동결이라고 답하면 정확도 {rep.get('always_hold_accuracy', 0):.1%})",
        f"- RPS Skill(B1 경험 빈도 대비): {sk('rpss_vs_b1')}",
        f"- RPS Skill(B2 시장 내재 대비): {sk('rpss_vs_b2')}",
        f"- RPS Skill(v0 사전 계수 대비): {sk('rpss_vs_prior')}",
        f"- Brier Skill(B1 대비): {sk('bss_vs_b1')}",
        f"- Brier Skill(B2 대비): {sk('bss_vs_b2')}",
        f"- 보정 오차(ECE): {rep['ece']:.3f}",
        "- LLM 사용: 없음(결정론 경로). 기억 누수를 피하기 위해 과거 회차는 규칙 기반 신호로 채점했다.",
    ]
    wf = rep.get("walk_forward")
    if wf:
        lines.append(f"- 워크포워드({wf['period']}, {wf['evaluations']}회): RPS {wf['models'][0]['rps']:.4f}. "
                     f"B1 대비 {_sk(wf['rpss_vs_b1'])}. B2 대비 {_sk(wf['rpss_vs_b2'])}")
    comb = rep.get("combined")
    if comb:
        lines.append(f"- 사전 등록 A(결합 모형): {comb.get('verdict') or comb.get('note')}")
    ext = rep.get("extended")
    if ext:
        lines.append(f"- 사전 등록 B(확장 표본): {ext.get('verdict') or ext.get('note')}")
    lines += ["", "## 모형별 성적 — LOO (낮을수록 좋음, 정확도와 확률은 높을수록 좋음)", "",
              "회차를 하나씩 빼고 적합한 성적이다. 미래 회의가 적합에 들어가 있다.", ""]
    lines += _model_table(rep["models"])
    if wf:
        lines += ["", f"## 워크포워드 성적 — {wf['period']}, {wf['evaluations']}회", "",
                  f"{wf['method']}. 결과 분포: 인하 {wf['class_counts']['cut']} · 동결 {wf['class_counts']['hold']} · 인상 {wf['class_counts']['hike']}.", ""]
        lines += _model_table(wf["models"])
        lines += ["", f"- RPS Skill(B1 대비): {_sk(wf['rpss_vs_b1'])}", f"- RPS Skill(B2 대비): {_sk(wf['rpss_vs_b2'])}",
                  f"- RPS Skill(v0 사전 계수 대비): {_sk(wf['rpss_vs_prior'])}", f"- Brier Skill(B1 대비): {_sk(wf['bss_vs_b1'])}",
                  f"- Brier Skill(B2 대비): {_sk(wf['bss_vs_b2'])}", f"- 보정 오차(ECE): {wf['ece']:.3f}"]
    else:
        lines += ["", "## 워크포워드 성적", "", f"회의가 {WF_MIN_TRAIN}회 이하라 워크포워드 성적을 내지 못했다."]
    lines += ["", "## 금리가 바뀐 회의만의 성적 (전환점)", "", "### LOO"] + _turning_lines(rep["turning_points"])
    if wf:
        lines += ["", "### 워크포워드"] + _turning_lines(wf["turning_points"])
    p = rep["params"]
    op = rep.get("operating_params")
    lines += ["", "## 적합 계수", "",
              f"이번 표본으로 다시 적합한 값(참고): `theta_cut={p['theta_cut']}`, `theta_hold={p['theta_hold']}`, `beta={p['beta']}`, "
              f"`T={p['temperature']}` (L2={p['l2']}, n={p['n']}, {p['model_version']})", ""]
    if op:
        lines += [f"운영 계수 파일(`macro/params/bok_ord_logit.json`, 이 실행으로 바꾸지 않았다): `theta_cut={op['theta_cut']}`, "
                  f"`theta_hold={op['theta_hold']}`, `beta={op['beta']}`, `T={op['temperature']}` ({op['model_version']})", ""]
    lines += ["운영 계수를 바꾸는 일은 자기개선 루프(`macro/learning.py`)의 승격 가드레일이 맡는다. `--write-params` 를 줄 때만 파일에 쓴다.",
              "", "## 보정 곡선 — LOO (3구간 확률을 모두 풀어 계산)", "",
              "실제 빈도의 95% 구간은 Wilson 구간이다. 건수가 적은 구간은 구간이 넓어 어긋남을 단정하기 어렵다.", ""]
    lines += _calibration_table(rep["calibration"])
    if wf:
        lines += ["", "### 워크포워드 구간의 보정 곡선", ""] + _calibration_table(wf["calibration"])
    lines += ["", PREREG]
    if comb:
        lines += ["", "## 사전 등록 A 결과 — 결합 모형", ""]
        if comb["status"] != "evaluated":
            lines += [comb["note"]]
        else:
            lines += [f"**판정: {comb['verdict']}**", "",
                      f"- 식: `{comb['formula']}`", f"- 채점 회의: {comb['period']}, {comb['evaluations']}회"
                      f"(인하 {comb['class_counts']['cut']} · 동결 {comb['class_counts']['hold']} · 인상 {comb['class_counts']['hike']}). "
                      f"통안증권 91일 값이 없어 뺀 회의 {comb['missing_market']}회.", "",
                      "| 조건 | 결합 모형 | 기준값 | 통과 |", "| --- | --- | --- | --- |"]
            lines += [f"| {c['id']}. {c['text']} | {_num(c['combined'])} | {_num(c['reference'])} | {'예' if c['passed'] else '아니오'} |"
                      for c in comb["criteria"]]
            lines += ["", "워크포워드 성적(같은 회의):", ""] + _model_table(comb["models"])
            lines += ["", f"- RPS Skill(B2 대비): {_sk(comb['rpss_vs_b2'])}", f"- RPS Skill(M0 현행 대비): {_sk(comb['rpss_vs_ours'])}",
                      f"- RPS Skill(B1 대비): {_sk(comb['rpss_vs_b1'])}",
                      "- λ 민감도(보고만, 고르는 데 쓰지 않았다): " + ", ".join(f"λ={s['weight']:g} → RPS {s['rps']:.4f}" for s in comb["sensitivity"])]
            lines += ["", "읽을 때 주의:", ""] + [f"- {t}" for t in comb.get("notes", [])]
            lines += ["", "금리가 바뀐 회의와 동결 회의로 나눈 성적(워크포워드 구간):"] + _turning_lines(comb["turning_points"], ("changes", "holds"))
            lines += ["", "LOO 성적(보고만, 같은 48회):", ""] + _model_table(comb["loo"])
            cp = comb["params"]
            lines += ["", f"전체 표본으로 적합한 결합 모형 계수(참고): `theta_cut={cp['theta_cut']}`, `theta_hold={cp['theta_hold']}`, "
                          f"`beta={cp['beta']}`, `T={cp['temperature']}` (n={cp['n']})"]
    if ext:
        lines += ["", "## 사전 등록 B 결과 — 확장 표본(스프레드 단독)", ""]
        if ext["status"] != "evaluated":
            lines += [ext["note"]]
        else:
            ec = ext["class_counts"]
            lines += [f"**판정: {ext['verdict']}**", "",
                      f"- 표본: {ext['period']}, 회의 {ext['meetings']}회(인하 {ec['cut']} · 동결 {ec['hold']} · 인상 {ec['hike']}). "
                      f"통안증권 91일 값이 없어 뺀 회의 {ext['missing_market']}회.",
                      f"- 채점: {ext['scored_period']}, {ext['evaluations']}회(첫 {WF_MIN_TRAIN}회는 적합에만 쓴다).",
                      f"- 목록에 없는 날의 금리 변경: {len(ext['off_meeting_changes'])}건"
                      + ("(" + ", ".join(f"{g['after']}~{g['before']} 사이 {g['change_bp']:+d}bp" for g in ext["off_meeting_changes"]) + "). "
                         "임시 회의 등으로 보이며 어느 회의의 결과로도 세지 않았다." if ext["off_meeting_changes"] else "."),
                      f"- 자료: {', '.join((ext.get('source') or {}).values())} (받은 시각 {ext.get('retrieved_at')})", ""]
            lines += _model_table(ext["models"])
            lines += ["", f"- RPS Skill(B1 대비): {_sk(ext['rpss_vs_b1'])}", f"- Brier Skill(B1 대비): {_sk(ext['bss_vs_b1'])}"]
            if ext.get("notes"):
                lines += ["", "읽을 때 주의:", ""] + [f"- {t}" for t in ext["notes"]]
            lines += ["", "금리가 바뀐 회의와 동결 회의로 나눈 성적:"] + _turning_lines(ext["turning_points"], ("changes", "holds"))
            tr = ext.get("transfer")
            if tr:
                tp = tr["params"]
                lines += ["", f"### 전이 검증 — 확장 표본의 계수를 고정해 {tr['period']} {tr['evaluations']}회를 채점", "",
                          f"계수: `theta_cut={tp['theta_cut']}`, `theta_hold={tp['theta_hold']}`, `beta={tp['beta']}`, `T={tp['temperature']}` "
                          f"(n={tp['n']}). {tr['note']}", ""]
                lines += _model_table(tr["models"])
                lines += ["", f"- RPS Skill(B1 대비): {_sk(tr['rpss_vs_b1'])}"]
                lines += ["", "금리가 바뀐 회의와 동결 회의로 나눈 성적:"] + _turning_lines(tr["turning_points"], ("changes", "holds"))
        lines += ["", "### 지금 모형 전체의 확장 백테스트 계획 (하지 않음)", ""] + [f"{i}. {t}" for i, t in enumerate(ext.get("plan", []), 1)]
    lines += ["", "## 회차별 out-of-fold 예측 (LOO)", "",
              "| 회의일 | 실제 | 압력 지수 | 인하 | 동결 | 인상 | RPS |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {h['meeting_date']} | {KO[h['actual']]} ({h['change_bp']:+d}bp) | {h['pressure']:+.3f} | "
              f"{h['probs']['cut']:.1%} | {h['probs']['hold']:.1%} | {h['probs']['hike']:.1%} | {h['rps']:.4f} |"
              for h in rep["history"]]
    if wf:
        by = {h["meeting_date"]: h for h in (comb or {}).get("history", [])}
        lines += ["", "## 회차별 워크포워드 예측", "",
                  "| 회의일 | 실제 | 현행 모형 인하/동결/인상 | RPS | 통안 91일 스프레드 | 결합 모형 인하/동결/인상 | RPS |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for h in wf["history"]:
            c = by.get(h["meeting_date"])
            probs = "/".join(f"{h['probs'][k]:.0%}" for k in model.LABELS)
            extra = (f"{c['msb91_spread']:+.3f}%p | " + "/".join(f"{c['probs'][k]:.0%}" for k in model.LABELS) + f" | {c['rps']:.4f}") if c else "- | - | -"
            lines.append(f"| {h['meeting_date']} | {KO[h['actual']]} ({h['change_bp']:+d}bp) | {probs} | {h['rps']:.4f} | {extra} |")
    lines += ["", "## 해석할 때 주의할 점", ""] + [f"- {c}" for c in rep["caveats"]] + [""]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="금통위 스냅샷 백테스트")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--no-write", action="store_true", help="파일을 쓰지 않고 요약만 출력")
    ap.add_argument("--write-params", action="store_true",
                    help="다시 적합한 계수를 운영 계수 파일(macro/params/bok_ord_logit.json)에도 쓴다. 주지 않으면 그 파일은 그대로다")
    ap.add_argument("--fetch-extended", action="store_true",
                    help="확장 표본(2008-03 ~ 2020-12) 자료를 한국은행·ECOS 에서 다시 받아 저장하고 끝낸다(요청 약 300건)")
    ap.add_argument("--extended", default=str(EXT_PATH), help="확장 표본 자료 파일")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.fetch_extended:
        data = fetch_extended(log=lambda s: print(s, flush=True))
        Path(args.extended).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"저장: {args.extended} (회의 {len(data['rows'])}회, 건너뜀 {len(data['skipped'])}회, 목록 밖 변경 {len(data['off_meeting_changes'])}건)")
        return 0
    end = args.end or datetime.now(timezone(timedelta(hours=9))).date().isoformat()
    rows = build_rows(ObservationStore(args.db), meetings.DocStore(args.db), args.start, end)
    try:
        rep = evaluate(rows, extended=load_extended(Path(args.extended)))
    except ValueError as e:
        print(f"중단: {e}")
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rep["generated_at"] = stamp
    op = forecast.current_params(PARAMS_PATH)
    rep["operating_params"] = {k: op[k] for k in ("theta_cut", "theta_hold", "beta", "temperature", "model_version")}
    for m in rep["models"]:
        print(f"{m['name']:<48} RPS {m['rps']:.4f}  Brier {m['brier']:.4f}  정확도 {m['accuracy']:.1%}")
    print(f"RPSS vs B1 {rep['rpss_vs_b1']}\nRPSS vs B2 {rep['rpss_vs_b2']}\nECE {rep['ece']}  params {rep['params']}")
    wf, comb, ext = rep["walk_forward"], rep["combined"], rep["extended"]
    if wf:
        print(f"워크포워드 {wf['period']} {wf['evaluations']}회: " + ", ".join(f"{m['key']} {m['rps']:.4f}" for m in wf["models"]))
    print(f"사전 등록 A: {comb.get('verdict') or comb.get('note')}")
    if ext:
        print(f"사전 등록 B: {ext.get('verdict') or ext.get('note')}")
    if not args.no_write:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_MD.parent.mkdir(parents=True, exist_ok=True)       # 운영 서버처럼 문서 폴더가 없는 곳에서도 돌 수 있게
        REPORT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        REPORT_MD.write_text(render_markdown(rep, stamp), encoding="utf-8", newline="\n")
        print(f"저장: {REPORT_JSON}, {REPORT_MD}")
        if args.write_params:
            PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
            PARAMS_PATH.write_text(json.dumps({**rep["params"], "fitted_at": stamp, "period": rep["period"]},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"운영 계수 파일을 바꿨다: {PARAMS_PATH}")
        else:
            print(f"운영 계수 파일은 그대로 뒀다: {PARAMS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
