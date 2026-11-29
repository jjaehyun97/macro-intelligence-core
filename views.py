"""API 응답 조립 (tasks 8.1~8.3, 9.1). 저장된 예측·관측값을 화면이 쓰는 모양으로 바꾼다.

여기서는 LLM 을 부르지 않는다. 숫자는 전부 저장소에서 읽은 값이거나 그 값의 결정론 변환이다.
모형이 직접 예측하지 않는 항목(다음 회의 이후의 기간별 확률, 시나리오별 금리 경로)은
가정을 method 필드에 적어 화면이 "가정에 따른 값"으로 표시할 수 있게 한다.
"""
from __future__ import annotations

import json
import math
import re
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import backtest as bt
from . import catalog, features, forecast, meetings
from .agents import AGENT_ROLES
from .store import ObservationStore

DISCLAIMERS = [
    "본 정보는 투자 권유가 아니며, 투자 판단과 그 결과의 책임은 이용자에게 있습니다.",
    "확률은 통계 모형의 추정치이며 실제 결과와 다를 수 있습니다.",
    "AI 가 생성한 설명이 포함되어 있습니다.",
    "지표는 발표 기관의 수정에 따라 바뀔 수 있습니다.",
    "과거 성과가 미래 결과를 보장하지 않습니다.",
]
AGENT_NAMES = {"inflation": "물가", "growth": "성장", "labor": "고용", "financial": "금융환경",
               "global": "대외·지정학", "centralbank": "중앙은행"}
HORIZON_MEETINGS = {"1M": 1, "3M": 2, "6M": 4, "12M": 8}       # 금통위는 연 8회
SCENARIO_META = {
    "BASE": ("Base", "동결 지속", [0] * 12),
    "HAWKISH": ("Hawkish", "추가 인상", [25, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 0]),
    "DOVISH": ("Dovish", "인하 전환", [-25, 0, 0, -25, 0, 0, 0, 0, 0, 0, 0, 0]),
    "CRISIS": ("Crisis", "금융 불안", [-50, 0, -25, 0, 0, -25, 0, 0, 0, 0, 0, 0]),
}

# ── 화면 문장에 쓰는 이름과 설명 ────────────────────────────────────────────
# 금융 불안(Crisis) 조건의 사람이 읽는 이름. 문턱값은 features.py 의 상수를 그대로 읽는다.
CRISIS_LABELS = {
    "vix_ge_30_last_5d": f"VIX {features.VIX_CRISIS:g} 이상(최근 5거래일 최고값)",
    "usdkrw_daily_move_ge_2pct_last_5d": f"원/달러 환율 하루 변동 {features.FX_CRISIS_PCT:g}% 이상(최근 5영업일)",
    "short_spread_z_ge_2_5": f"CD 91일물 − 기준금리 스프레드의 표준점수 {features.SPREAD_CRISIS_Z:g} 이상(최근 1년 대비)",
}
CRISIS_NOTE = (
    f"금융 불안 확률은 모형 추정치가 아니라 규칙값입니다. 조건 {len(CRISIS_LABELS)}개 가운데 충족이 0개면 "
    f"{forecast.CRISIS_PROB_BY_COUNT[0] * 100:.0f}%, 1개면 {forecast.CRISIS_PROB_BY_COUNT[1] * 100:.0f}%, "
    f"2개 이상이면 {forecast.CRISIS_PROB_MULTI * 100:.0f}%로 둡니다. 조건의 문턱값과 이 확률은 공식 기준이 아니라 개발자가 정한 값입니다.")
SIGNAL_SOURCE_LABELS = {"llm": "LLM 에이전트 6개", "rules": "규칙 기반 신호",
                        "mixed": "LLM + 규칙(LLM 이 답하지 못한 에이전트만 규칙으로 대체)"}
OFFICIAL_NOTE = ("그날 처음 저장된 기록이 그날의 공식 예측입니다. 예약된 일일 실행이 하루 한 번 저장하고, 저장된 기록은 고치지 않습니다. "
                 "'지금 새로 조회'는 지표·뉴스·정책 발표만 다시 수집하며 예측은 다시 만들지 않습니다.")
# targets[].confidence 는 예측의 신뢰도가 아니라 신호 충족률(signal_quality)이다. 값의 뜻을 응답에 함께 싣는다.
COVERAGE_LABEL = "신호 충족률"
COVERAGE_NOTE = ("에이전트 6개 가운데 판단을 낸(결측이 아닌) 에이전트의 가중치 비중입니다. 100%는 여섯 에이전트가 모두 신호를 냈다는 뜻이며, "
                 "예측이 맞을 확률이나 모형의 신뢰도가 아닙니다. 예측을 얼마나 믿을지는 신뢰도 검증의 백테스트와 실현 채점으로 판단하세요.")
AGREEMENT_NOTES = {
    "llm": "LLM 을 여러 번 실행했을 때 점수가 얼마나 일치했는지입니다(1 − 실행별 점수의 최대·최소 차). 예측이 맞을 확률이 아닙니다.",
    "rules": "규칙 기반 신호는 같은 입력에 항상 같은 값을 내므로 1.00입니다. 예측이 맞을 확률이 아닙니다.",
    "abstain": "입력 지표가 없어 판단을 보류했습니다(0.00).",
}
_PREFIX_NAMES = {**AGENT_NAMES, "crisis": "금융 불안 조건", "model": "모형"}
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)?")


def crisis_label(key: str) -> str:
    """금융 불안 조건의 내부 이름 -> 사람이 읽는 이름. 모르는 이름은 그대로 둔다."""
    return CRISIS_LABELS.get(key, key)


def feature_labels(record: Mapping[str, Any]) -> dict[str, str]:
    """예측 기록에 담긴 피처 id -> 이름(예: KR_EXPORTS.yoy_3m_avg -> 수출금액 전년동기비 3개월 평균)."""
    feats = (record.get("inputs") or {}).get("features") or {}
    return {f["id"]: f["label"] for items in feats.values() for f in items if f.get("id") and f.get("label")}


def humanize(text: str, labels: Optional[Mapping[str, str]] = None) -> str:
    """서버 문장 속 내부 식별자를 사람이 읽는 이름으로 바꾼다(피처 id, 금융 불안 조건 이름, 'growth:' 같은 접두어).

    봉인된 예측 기록은 건드리지 않고 화면용 문장만 바꾼다. 낱말 전체가 일치할 때만 바꾸므로 다른 글자는 달라지지 않는다.
    기록에 이름이 없는 피처 id 는 카탈로그의 지표 이름으로 바꾸고, 그것도 없으면 그대로 둔다."""
    names = {**(labels or {}), **CRISIS_LABELS}

    def swap(m: re.Match[str]) -> str:
        token = m.group(0)
        if token in names:
            return names[token]
        base, dot, _ = token.partition(".")
        cat = catalog.load() if dot else {}
        return cat[base].name if base in cat else token

    out = _TOKEN.sub(swap, text)
    head, sep, rest = out.partition(": ")
    return f"{_PREFIX_NAMES[head]}: {rest}" if sep and head in _PREFIX_NAMES else out


def to_pct(values: Mapping[str, float]) -> dict[str, int]:
    """확률(합 1) -> 정수 %(합 100). 최대 잔여법으로 반올림 오차를 없앤다.

    결과는 키 순서와 무관하다(합은 fsum, 잔여가 같으면 키 이름 순). 같은 예측 기록이 방금 만든 것(만든 순서)이든
    DB 에서 읽은 것(정렬된 순서)이든 화면·진단·리포트에 같은 정수 % 가 나오게 하기 위해서다."""
    total = math.fsum(values.values())
    if total <= 0:
        raise ValueError("확률 합이 0 이하다")
    raw = {k: v / total * 100 for k, v in values.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - out[k], k), reverse=True)[: 100 - sum(out.values())]:
        out[k] += 1
    return out


def horizon_probs(probs: Mapping[str, float], n_meetings: int) -> dict[str, float]:
    """n 회 회의 뒤 기준금리가 지금보다 높을/같을/낮을 확률.

    가정: 회의마다 독립이고 확률이 같다. 모형이 직접 예측하는 것은 다음 회의(n=1)뿐이다."""
    if n_meetings < 1:
        raise ValueError("n_meetings 는 1 이상")
    dist = {0: 1.0}
    for _ in range(n_meetings):
        nxt: dict[int, float] = {}
        for (net, p), (step, q) in product(dist.items(), ((-1, probs["cut"]), (0, probs["hold"]), (1, probs["hike"]))):
            nxt[net + step] = nxt.get(net + step, 0.0) + p * q
        dist = nxt
    return {"hike": sum(p for n, p in dist.items() if n > 0), "hold": dist.get(0, 0.0),
            "cut": sum(p for n, p in dist.items() if n < 0)}


def rate_path(current: float, steps_bp: Sequence[int]) -> list[float]:
    path, rate = [round(current, 2)], current
    for bp in steps_bp:
        rate = max(0.0, rate + bp / 100)
        path.append(round(rate, 2))
    return path


def _fmt(value: float, unit: str) -> str:
    text = f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.1f}"
    return f"{text}{unit}" if unit in ("%", "%p", "σ", "p") else f"{text} {unit}"


def _series(obs: ObservationStore, indicator: str, as_of: str, n: int = 12) -> list[float]:
    cat = catalog.load()
    if indicator not in cat:
        return []
    rows = obs.get_as_of(indicator, as_of)
    if cat[indicator].cycle == "D":
        rows = rows[-n * 21::21] if len(rows) > n * 21 else rows[:: max(1, len(rows) // n)]
    return [r["value"] for r in rows[-n:]]


def _source_name(meta: Optional[Mapping[str, Any]]) -> str:
    """예측 기록의 입력 요약(inputs.inputs[지표])에 적힌 출처를 기관 이름으로. 모르면 빈 문자열."""
    from .realviews import SOURCE_NAMES          # realviews 쪽 묶음이 이 모듈을 불러오므로 함수 안에서 가져온다
    return SOURCE_NAMES.get(str((meta or {}).get("source") or "").split(":")[0], "")


def agent_cards(record: Mapping[str, Any], obs: Optional[ObservationStore] = None) -> list[dict[str, Any]]:
    feats = record["inputs"]["features"]
    used = record["inputs"].get("inputs") or {}          # 지표별 입력 요약(기준 시점·출처). 봉인된 기록을 읽기만 한다
    labels = feature_labels(record)
    cards = []
    for sig in record["agent_signals"]:
        a = sig["agent"]
        by_base: dict[str, dict[str, Any]] = {}
        for f in feats.get(a, []):
            base, _, kind = f["id"].partition(".")
            item = by_base.setdefault(base, {"id": base, "name": f["label"], "value": _fmt(f["value"], f["unit"]),
                                             "change": "", "as_of": f["as_of"], "source": _source_name(used.get(base)),
                                             "details": []})
            item["details"].append({"id": f["id"], "label": f["label"], "value": f["value"], "unit": f["unit"]})
            if kind.startswith("z_"):
                item["zscore"] = f["value"]
            elif kind.startswith(("chg", "mom", "yoy_chg")) and not item["change"]:
                item["change"] = f"{f['value']:+g}{f['unit']}"
        for base, item in by_base.items():
            item["series"] = _series(obs, base, record["inputs_vintage"]) if obs else []
        cards.append({
            "id": a, "name": AGENT_NAMES[a], "role": AGENT_ROLES[a].split(". ")[0],
            "abstain": bool(sig["abstain"]), "source": sig.get("source"),
            "direction": sig.get("direction", "NEUTRAL"), "strength": sig.get("strength", 0.0),
            "confidence": 0.0 if sig["abstain"] else round(max(0.0, 1.0 - sig.get("dispersion", 0.0)), 2),
            # confidence 는 실행 간 일치도다(예측이 맞을 확률이 아니다). 뜻을 함께 싣는다
            "confidenceKind": "run_agreement",
            "confidenceNote": AGREEMENT_NOTES["abstain" if sig["abstain"] else "llm" if sig.get("source") == "llm" else "rules"],
            "trend": sig.get("trend", "STABLE"), "weight": forecast.DEFAULT_WEIGHTS[a],
            "summary": humanize(sig["rationale"], labels) if sig.get("rationale") else "입력 지표가 없어 판단을 보류했습니다.",
            "keyDrivers": [{**d, "label": labels.get(str(d.get("feature_id")), humanize(str(d.get("feature_id") or "")))}
                           for d in sig.get("key_drivers", [])],
            "warnings": [humanize(str(w), labels) for w in sig.get("warnings", [])],
            "indicators": list(by_base.values()),
        })
    return cards


def bok_target(record: Mapping[str, Any], week_ago: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    feats = {f["id"]: f for f in record["inputs"]["features"].get("centralbank", [])}
    rate = feats.get("KR_BASE_RATE.level", {}).get("value")
    probs = record["probs"]
    horizons = {}
    for h, n in HORIZON_MEETINGS.items():
        hp = to_pct(horizon_probs(probs, n))
        horizons[h] = {"up": hp["hike"], "hold": hp["hold"], "down": hp["cut"]}
    top = max(probs, key=lambda k: probs[k])
    ko = {"cut": "인하", "hold": "동결", "hike": "인상"}
    delta = None
    if week_ago and week_ago.get("meeting_date") == record.get("meeting_date"):
        delta = round((probs[top] - week_ago["probs"][top]) * 100, 1)
    signal = "warning" if record["crisis_prob"] >= 0.2 else "watch" if probs["hold"] < 0.6 else "stable"
    return {
        "id": "BOK", "name": "한국은행 기준금리", "current": None if rate is None else f"{rate:.2f}%", "currentRate": rate,
        "currentNote": f"다음 회의 {record['meeting_date']}" if record.get("meeting_date") else "다음 회의 일정 미확보",
        "labels": {"up": "인상", "hold": "동결", "down": "인하"}, "shortLabels": {"up": "인상", "hold": "동결", "down": "인하"},
        "horizons": horizons,
        "horizonMethod": "1M 은 다음 회의에 대한 모형 확률. 3M·6M·12M 은 회의마다 같은 확률이 독립으로 반복된다는 가정의 누적값",
        # confidence 는 옛 이름이다. 값은 신호 충족률(signal_quality)이며 예측의 신뢰도가 아니다. 같은 값을 뜻에 맞는 이름으로도 싣는다
        "confidence": record["signal_quality"], "signalCoverage": record["signal_quality"],
        "confidenceKind": "signal_coverage", "confidenceLabel": COVERAGE_LABEL, "confidenceNote": COVERAGE_NOTE,
        "weeklyChange": {"label": ko[top], "deltaPp": delta},
        "signal": signal,
        "headline": f"다음 회의 {ko[top]} 확률 {to_pct(probs)[top]}% (압력 지수 {record['pressure_index']:+.2f})",
        "outcomeRule": "회의 전날과 다음 날의 ECOS 기준금리 값을 비교해 인하·동결·인상으로 판정",
    }


def scenarios(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    feats = {f["id"]: f for f in record["inputs"]["features"].get("centralbank", [])}
    rate = feats.get("KR_BASE_RATE.level", {}).get("value") or 0.0
    pct = to_pct(record["scenarios"])
    drivers = {s["agent"]: s for s in record["agent_signals"] if not s["abstain"]}
    hawk = [AGENT_NAMES[a] for a, s in drivers.items() if s["direction"] == "HAWKISH"]
    dove = [AGENT_NAMES[a] for a, s in drivers.items() if s["direction"] == "DOVISH"]
    notes = {
        "BASE": "기준금리가 현 수준에서 유지되는 경로",
        "HAWKISH": "긴축 압력 요인: " + (", ".join(hawk) if hawk else "현재 뚜렷한 요인 없음"),
        "DOVISH": "완화 압력 요인: " + (", ".join(dove) if dove else "현재 뚜렷한 요인 없음"),
        "CRISIS": "금융 불안 조건 충족: " + (", ".join(crisis_label(k) for k, v in record["crisis_conditions"].items() if v) or "없음"),
    }
    return [{"id": sid, "name": name, "ko": ko, "prob": pct[sid], "summary": notes[sid], "triggers": [],
             "ratePath": rate_path(rate, steps), "pathMethod": "illustrative(시나리오 정의에 따른 예시 경로, 모형 예측 아님)"}
            for sid, (name, ko, steps) in SCENARIO_META.items()]


def backtest_view(report: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """백테스트 JSON -> 신뢰도 검증 화면 모양."""
    if not report:
        return None
    kind = {"ours": "ours", "baseline": "baseline", "reference": "baseline"}
    return {
        "period": report["period"], "evaluations": report["evaluations"], "classCounts": report["class_counts"],
        "rps": report["models"][0]["rps"], "bss": report["bss_vs_b1"]["value"], "ece": report["ece"],
        "skill": {k: report[k] for k in ("rpss_vs_b1", "rpss_vs_b2", "bss_vs_b1", "bss_vs_b2")},
        "models": [{"name": m["name"], "brier": m["brier"], "rps": m["rps"], "accuracy": m["accuracy"],
                    "kind": kind.get(m["kind"], "baseline")} for m in report["models"]],
        "calibration": [{"bin": c["bin"], "predicted": c["predicted"], "observed": c["observed"], "count": c["count"]}
                        for c in report["calibration"]],
        "history": [{"label": h["meeting_date"], "actual": {"cut": "down", "hold": "hold", "hike": "up"}[h["actual"]],
                     "probs": dict(zip(("down", "hold", "up"), (lambda p: (p["cut"], p["hold"], p["hike"]))(to_pct(h["probs"]))))}
                    for h in report["history"]],
        # 주의 문구에 섞인 내부 표기는 뺀다(뜻은 문장에 이미 있다)
        "llmUsed": report.get("llm_used", False), "caveats": [str(c).replace("(revised_fallback)", "") for c in report.get("caveats", [])],
        "generatedAt": report.get("generated_at"),
        # 워크포워드·전환점·보정표 구간·사전 등록 결합 모형·확장 표본(보고서 JSON 의 값을 그대로 옮긴다. 옛 보고서면 None)
        **bt.view_extras(report),
    }


def load_backtest(path: Path) -> Optional[dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def meeting_history(obs: ObservationStore, docs: meetings.DocStore, as_of: str) -> list[dict[str, Any]]:
    rates = obs.get_as_of("KR_BASE_RATE", as_of)
    out = []
    for m in docs.meetings(end=as_of):
        res = meetings.outcome(rates, m["meeting_date"])
        out.append({"meeting_date": m["meeting_date"], "statement_url": m["statement_url"],
                    "outcome": res and {k: res[k] for k in ("label", "change_bp", "rate_after")}})
    return out


def indicator_list(obs: ObservationStore, as_of: str, agent: Optional[str] = None) -> list[dict[str, Any]]:
    out = []
    for ind in catalog.load().values():
        if agent and ind.agent != agent:
            continue
        rows = obs.get_as_of(ind.id, as_of) if ind.active else []
        last = rows[-1] if rows else None
        out.append({"id": ind.id, "name": ind.name, "source": ind.source, "cycle": ind.cycle, "unit": ind.unit,
                    "agent": ind.agent, "status": ind.status if ind.active and last else ("planned" if not ind.active else "missing"),
                    "period": last and last["period"], "value": last and last["value"], "vintage": last and last["vintage"],
                    "revised_fallback": bool(last and last["source"].endswith(":revised_fallback")), "terms": ind.terms})
    return out


_UI_LABEL = {"hike": "up", "hold": "hold", "cut": "down"}
_KO_LABEL = {"hike": "인상", "hold": "동결", "cut": "인하"}
_BRIEF_TITLES = (("domestic", "국내 경기"), ("inflation", "물가"), ("financial", "금융·외환시장"),
                 ("global", "세계경제"), ("outlook", "향후 정책 방향"))


def latest_decision(obs: ObservationStore, docs: meetings.DocStore, as_of: str) -> Optional[dict[str, Any]]:
    """가장 최근에 끝난 금통위의 결과와 의결문 원문 발췌. 결과가 아직 판정되지 않았으면 None.

    배경 설명은 요약·해석 없이 의결문 문단을 주제별로 나눈 것이다(meetings.statement_brief).
    """
    from . import live_score          # 순환 참조를 피하려고 여기서 불러온다
    rates = obs.get_as_of("KR_BASE_RATE", as_of)
    for m in reversed(docs.meetings(end=as_of)):
        res = live_score.resolve_outcome(rates, m["meeting_date"])
        if res is None:
            continue
        doc = next((d for d in docs.latest_before(_next_day(m["meeting_date"]))
                    if d["doc_date"] == m["meeting_date"]), None)
        brief = meetings.statement_brief(doc["body"]) if doc else {"sections": {}, "rate_path": None}
        sec = brief["sections"]
        return {
            "meetingDate": m["meeting_date"], "label": _UI_LABEL[res["label"]], "labelKo": _KO_LABEL[res["label"]],
            "changeBp": res["change_bp"], "rateBefore": res["rate_before"], "rateAfter": res["rate_after"],
            "status": res["status"], "statementUrl": doc["source_url"] if doc else m.get("statement_url"),
            "summary": sec.get("decision"), "vote": sec.get("vote"),
            "sections": [{"topic": k, "title": t, "text": sec[k]} for k, t in _BRIEF_TITLES if k in sec],
            "ratePath": brief["rate_path"],
            "sourceNote": "한국은행 통화정책방향 결정문 원문 발췌. 줄바꿈을 이으면서 띄어쓰기가 원문과 다를 수 있음",
        }
    return None


def _next_day(day: str) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def next_meeting_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """다음 금통위 한 번에 대한 모형 확률. 일정이 아직 공개되지 않았으면 date 는 None."""
    pct = to_pct(record["probs"])
    top = max(record["probs"], key=lambda k: record["probs"][k])
    md = record.get("meeting_date")
    return {"date": md, "probs": {"up": pct["hike"], "hold": pct["hold"], "down": pct["cut"]},
            "top": _UI_LABEL[top], "topKo": _KO_LABEL[top], "modelVersion": record["model_version"],
            "note": None if md else "한국은행이 다음 연도 회의 일정을 아직 공개하지 않았습니다. 일정이 나오면 날짜가 채워집니다.",
            "method": "모형이 직접 예측하는 값은 이 다음 회의 한 번의 결과다. 기간별(3M·6M·12M) 확률은 이 값에서 가정으로 만든 누적값이다."}


def expert_view(items: Sequence[Mapping[str, Any]], meeting_date: Optional[str]) -> Optional[dict[str, Any]]:
    """회의 전 전문가 설문(뉴스 제목에서 추출). 대상 회의가 없거나 설문이 없으면 None."""
    from . import newsfeed
    if not meeting_date:
        return None
    con = newsfeed.consensus(items, meeting_date)
    if not con["surveys"]:
        return None
    return {"meetingDate": meeting_date, "windowDays": con["window_days"], "top": _UI_LABEL[con["top"]],
            "topKo": _KO_LABEL[con["top"]], "agree": con["agree"],
            "surveys": [{"title": s["title"], "url": s["url"], "source": s["source"], "published": s["published"],
                         "label": _UI_LABEL[s["label"]], "labelKo": _KO_LABEL[s["label"]],
                         "sharePct": round(s["share"] * 100, 1), "n": s["n"], "reports": s["reports"]} for s in con["surveys"][:8]],
            "note": "뉴스 제목의 설문 수치를 자동으로 읽은 참고 정보입니다. 모형 확률의 입력으로 쓰지 않습니다."}


def dashboard(record: Mapping[str, Any], *, obs: Optional[ObservationStore] = None, week_ago: Optional[Mapping[str, Any]] = None,
              alerts: Sequence[Mapping[str, Any]] = (), backtest: Optional[Mapping[str, Any]] = None,
              docs: Optional[meetings.DocStore] = None, news: Sequence[Mapping[str, Any]] = (),
              today: Optional[str] = None, policies: Sequence[Mapping[str, Any]] = (),
              real: Optional[Mapping[str, Any]] = None, official: bool = True) -> dict[str, Any]:
    """웹 화면이 한 번에 받는 묶음(대시보드·근거 탐색·시나리오·시뮬레이터·신뢰도 검증).

    record 는 저장된(봉인된) 그날의 공식 예측이다. API·정적 스냅샷은 저장된 기록만 넘긴다.
    저장하지 않은 미리보기 기록을 넘길 때만 official=False 로 부른다(forecast.official·storedAt 에 반영된다).

    real 은 수집 지표로 만든 세계·자산시장·가계·스트레스·진단 묶음이다(realviews.build, 없으면 None).
    policies(정책 발표 목록)와 today 를 주면 분야별 실제 정책 발표를 `policies` 키에 싣는다(없으면 None).

    docs·news·today 를 주면 최근 결정, 전문가 설문, 날짜별 뉴스를 함께 싣는다(없으면 해당 키는 None·빈 목록).
    """
    from . import newsfeed, policyfeed
    pct = to_pct(record["probs"])
    labels = feature_labels(record)
    decision = latest_decision(obs, docs, today) if obs is not None and docs is not None and today else None
    # 전문가 설문은 다음 회의 것이 있으면 그것을, 없으면 방금 끝난 회의 것을 보여 준다
    experts = expert_view(news, record.get("meeting_date")) or (expert_view(news, decision["meetingDate"]) if decision else None)
    # 기간별 확률 가운데 가정으로 만든 계산값을 밝히고, 같은 대상의 통계적 기준선(real.targets)을 나란히 싣는다
    target = bok_target(record, week_ago)
    bok_base = next((t for t in ((real or {}).get("targets") or {}).get("targets") or [] if t.get("id") == "BOK"), None)
    target["horizonAssumption"] = forecast.horizon_assumption(target["horizons"], HORIZON_MEETINGS, bok_base)
    return {
        "latestDecision": decision,
        "nextMeeting": next_meeting_view(record),
        "expertViews": experts,
        "news": newsfeed.by_date(news)[:30],
        "policies": policyfeed.view(list(policies), today) if policies and today else None,
        "real": dict(real) if real else None,
        "asOf": {"generatedAt": record["created_at"], "vintage": record["inputs_vintage"], "runId": record["run_id"]},
        "dataSource": record.get("data_source", "live"), "country": "KR",
        "forecast": {"forecastId": record["forecast_id"], "meetingDate": record["meeting_date"],
                     "probs": {"up": pct["hike"], "hold": pct["hold"], "down": pct["cut"]},
                     "crisisProb": record["crisis_prob"], "crisisConditions": record["crisis_conditions"],
                     "pressureIndex": record["pressure_index"], "signalQuality": record["signal_quality"],
                     "modelVersion": record["model_version"], "signalSource": record.get("signal_source"),
                     "llmModel": record.get("llm_model"), "payloadHash": record["payload_hash"],
                     "inputsHash": record["inputs_hash"], "warnings": [humanize(str(w), labels) for w in record["warnings"]],
                     # 공식 저장분 표시: 저장 여부·저장 시각·신호 출처 이름. pendingToday 는 오늘 공식 예측이 아직 없는지(today 를 모르면 None)
                     "official": official, "storedAt": record["created_at"] if official else None,
                     "signalSourceLabel": SIGNAL_SOURCE_LABELS.get(str(record.get("signal_source"))),
                     "pendingToday": (record["inputs_vintage"] < today) if today else None, "officialNote": OFFICIAL_NOTE,
                     "crisisConditionLabels": {k: crisis_label(k) for k in record["crisis_conditions"]},
                     "crisisNote": CRISIS_NOTE},
        "targets": [target],
        "agents": agent_cards(record, obs),
        "scenarios": scenarios(record),
        "alerts": list(alerts),
        "backtest": backtest_view(backtest),
        "disclaimers": DISCLAIMERS,
    }
