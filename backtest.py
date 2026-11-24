"""금통위 스냅샷 백테스트와 4층 성과 지표 (tasks 7.1~7.4, 6.4).

    python -m macro.backtest [--start 2021-01-01]

회의마다 전날(T-1)을 as_of 로 피처 -> 규칙 기반 신호 -> 압력 지수를 만들고,
순서형 로짓을 LOO 로 적합해 out-of-fold 확률을 채점한다.

주 성적은 LLM 을 쓰지 않는 결정론 경로다. LLM 은 과거 금리 결정을 학습했을 수 있어
과거 회차 채점에 쓰면 성적이 부풀 수 있다(기억 누수, tasks 7.3a).

기준선
- B1 경험 빈도: 해당 회차를 뺀 나머지 회차의 결과 빈도(스무딩 적용).
- B2 시장 내재: 단기 시장금리 스프레드(중앙은행 규칙 점수)만으로 같은 모형을 LOO 적합.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from . import features, forecast, meetings, model, rules
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
REPORT_JSON = ROOT / "data" / "backtest" / "backtest_BOK.json"
REPORT_MD = ROOT / "docs" / "macro" / "backtest-report.md"
PARAMS_PATH = Path(__file__).resolve().parent / "params" / "bok_ord_logit.json"
Y = {"cut": 0, "hold": 1, "hike": 2}
MIN_QUALITY = 0.5      # 유효 에이전트 가중치가 절반 미만이면 채점에서 뺀다
CAVEATS = [
    "한국 지표는 최초 발표치가 아니라 현재 수정치다(revised_fallback). 발표 시점은 추정 발표일로 맞췄다.",
    "규칙의 중심·폭·가중치는 사전에 정한 값이며, 정한 사람이 과거 흐름을 알고 있어 사후 편향이 섞였을 수 있다.",
    "표본이 수십 회라 신뢰구간이 넓다. 신뢰구간이 0 을 포함하면 기준선보다 낫다고 말할 수 없다.",
    "Temperature 는 out-of-fold 예측으로 구하지만, 다른 회차의 계수 적합에는 해당 회차가 들어가 있다(근사).",
]


def build_rows(obs: ObservationStore, docs: meetings.DocStore, start: str, end: str) -> list[dict[str, Any]]:
    """결과가 확정된 회의마다 T-1 시점 피처·신호·압력 지수를 만든다."""
    rates = obs.get_as_of("KR_BASE_RATE", end)
    rows = []
    for mt in docs.meetings(start, end):
        out = meetings.outcome(rates, mt["meeting_date"])
        if out is None:
            continue
        as_of = (date.fromisoformat(mt["meeting_date"]) - timedelta(days=1)).isoformat()
        fs = features.build(obs, as_of)
        sigs = rules.signals(fs["features"])
        pressure, quality = forecast.pressure_index(sigs)
        cb = next(s for s in sigs if s["agent"] == "centralbank")
        rows.append({
            "meeting_date": mt["meeting_date"], "as_of": as_of, "label": out["label"], "y": Y[out["label"]],
            "change_bp": out["change_bp"], "rate_before": out["rate_before"],
            "pressure": round(pressure, 4), "quality": round(quality, 4),
            "market_pressure": None if cb["abstain"] else cb["score"],
            "scores": {s["agent"]: (None if s["abstain"] else s["score"]) for s in sigs},
            "crisis_prob": forecast.crisis_prob(fs["crisis_conditions"]),
        })
    return rows


def _scores(preds: Sequence[Sequence[float]], ys: Sequence[int]) -> dict[str, list[float]]:
    return {"rps": [model.rps(p, y) for p, y in zip(preds, ys)],
            "brier": [model.brier(p, y) for p, y in zip(preds, ys)],
            "log_loss": [model.log_loss(p, y) for p, y in zip(preds, ys)]}


def _summary(name: str, kind: str, preds: Sequence[Sequence[float]], ys: Sequence[int]) -> dict[str, Any]:
    s = _scores(preds, ys)
    n = len(ys)
    hits = sum(1 for p, y in zip(preds, ys) if max(range(3), key=lambda k: p[k]) == y)
    return {"name": name, "kind": kind, "rps": round(sum(s["rps"]) / n, 4), "brier": round(sum(s["brier"]) / n, 4),
            "log_loss": round(sum(s["log_loss"]) / n, 4), "accuracy": round(hits / n, 4), "_scores": s}


def _skill(ours: dict, base: dict, metric: str) -> dict[str, Any]:
    val = model.skill(ours["_scores"][metric], base["_scores"][metric])
    ci = model.bootstrap_ci(ours["_scores"][metric], base["_scores"][metric])
    return {"value": None if val is None else round(val, 4), "ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
            "significant": bool(ci and ci[0] > 0)}


def evaluate(rows: Sequence[dict[str, Any]], *, l2: float = 0.5, min_n: int = 8) -> dict[str, Any]:
    """LOO 채점. 표본이 min_n 미만이면 ValueError."""
    used = [r for r in rows if r["quality"] >= MIN_QUALITY]
    if len(used) < min_n:
        raise ValueError(f"채점할 회차가 부족하다: {len(used)} < {min_n}")
    ys = [r["y"] for r in used]
    main_data = [(r["pressure"], r["y"]) for r in used]
    mkt_data = [(r["market_pressure"] or 0.0, r["y"]) for r in used]

    oof = model.loo(main_data, l2=l2)
    ours = _summary("Macro Intelligence(규칙 신호 + 순서형 로짓, LOO)", "ours", [o["probs"] for o in oof], ys)
    b1 = _summary("B1 경험 빈도", "baseline", [model.climatology(ys[:i] + ys[i + 1:]) for i in range(len(ys))], ys)
    b2 = _summary("B2 시장 내재(단기 스프레드, LOO)", "baseline", [o["probs"] for o in model.loo(mkt_data, l2=l2)], ys)
    prior = {k: forecast.PRIOR_PARAMS[k] for k in ("theta_cut", "theta_hold", "beta")}
    v0 = _summary("v0 사전 계수(미보정)", "reference", [model.probs_vec(p, prior) for p, _ in main_data], ys)

    final = model.fit(main_data, l2=l2)
    temperature = model.fit_temperature([(p, o["params"], y) for (p, y), o in zip(main_data, oof)])
    ece, table = model.calibration([o["probs"] for o in oof], ys)
    models = [ours, b1, b2, v0]
    report = {
        "target": "BOK_RATE", "period": f"{used[0]['meeting_date']} ~ {used[-1]['meeting_date']}",
        "evaluations": len(used), "excluded": len(rows) - len(used),
        "class_counts": {k: ys.count(v) for k, v in Y.items()},
        "primary_metric": "rps",
        "rpss_vs_b1": _skill(ours, b1, "rps"), "rpss_vs_b2": _skill(ours, b2, "rps"),
        "bss_vs_b1": _skill(ours, b1, "brier"), "bss_vs_b2": _skill(ours, b2, "brier"),
        "ece": round(ece, 4), "calibration": table,
        "models": [{k: v for k, v in m.items() if k != "_scores"} for m in models],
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


def render_markdown(rep: dict[str, Any], generated_at: str) -> str:
    def sk(key: str) -> str:
        s = rep[key]
        if s["value"] is None:
            return "산출 불가"
        ci = f" (95% CI {s['ci95'][0]:+.3f} ~ {s['ci95'][1]:+.3f})" if s["ci95"] else ""
        return f"{s['value']:+.3f}{ci} — " + ("기준선보다 유의하게 나음" if s["significant"] else "유의하지 않음(신뢰구간이 0 포함)")

    lines = [
        "# 백테스트 리포트 v1 — 한국은행 기준금리 3구간",
        "",
        f"생성 시각: {generated_at} · 코드: `python -m macro.backtest` · 원자료: `data/backtest/backtest_BOK.json`",
        "",
        "## 요약",
        "",
        f"- 평가 구간: {rep['period']}, 회의 {rep['evaluations']}회(제외 {rep['excluded']}회)",
        f"- 결과 분포: 인하 {rep['class_counts']['cut']} · 동결 {rep['class_counts']['hold']} · 인상 {rep['class_counts']['hike']}",
        f"- RPS Skill(B1 경험 빈도 대비): {sk('rpss_vs_b1')}",
        f"- RPS Skill(B2 시장 내재 대비): {sk('rpss_vs_b2')}",
        f"- Brier Skill(B1 대비): {sk('bss_vs_b1')}",
        f"- Brier Skill(B2 대비): {sk('bss_vs_b2')}",
        f"- 보정 오차(ECE): {rep['ece']:.3f}",
        "- LLM 사용: 없음(결정론 경로). 기억 누수를 피하기 위해 과거 회차는 규칙 기반 신호로 채점했다.",
        "",
        "## 모형별 성적 (낮을수록 좋음, 정확도만 높을수록 좋음)",
        "",
        "| 모형 | RPS | Brier | 로그손실 | 정확도 |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {m['name']} | {m['rps']:.4f} | {m['brier']:.4f} | {m['log_loss']:.4f} | {m['accuracy']:.1%} |" for m in rep["models"]]
    p = rep["params"]
    lines += ["", "## 적합 계수 (전체 표본, 운영 반영용)", "",
              f"`theta_cut={p['theta_cut']}`, `theta_hold={p['theta_hold']}`, `beta={p['beta']}`, `T={p['temperature']}` "
              f"(L2={p['l2']}, n={p['n']}, {p['model_version']})",
              "", "## 보정 곡선 (3구간 확률을 모두 풀어 계산)", "",
              "| 예측 확률 구간 | 평균 예측 | 실제 빈도 | 건수 |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['bin']:.1f} | {r['predicted']:.3f} | {r['observed']:.3f} | {r['count']} |" for r in rep["calibration"]]
    lines += ["", "## 회차별 out-of-fold 예측", "",
              "| 회의일 | 실제 | 압력 지수 | 인하 | 동결 | 인상 | RPS |", "| --- | --- | --- | --- | --- | --- | --- |"]
    ko = {"cut": "인하", "hold": "동결", "hike": "인상"}
    lines += [f"| {h['meeting_date']} | {ko[h['actual']]} ({h['change_bp']:+d}bp) | {h['pressure']:+.3f} | "
              f"{h['probs']['cut']:.1%} | {h['probs']['hold']:.1%} | {h['probs']['hike']:.1%} | {h['rps']:.4f} |"
              for h in rep["history"]]
    lines += ["", "## 해석할 때 주의할 점", ""] + [f"- {c}" for c in rep["caveats"]] + [""]
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="금통위 스냅샷 백테스트")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--no-write", action="store_true", help="파일을 쓰지 않고 요약만 출력")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    end = args.end or datetime.now(timezone(timedelta(hours=9))).date().isoformat()
    rows = build_rows(ObservationStore(args.db), meetings.DocStore(args.db), args.start, end)
    try:
        rep = evaluate(rows)
    except ValueError as e:
        print(f"중단: {e}")
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rep["generated_at"] = stamp
    for m in rep["models"]:
        print(f"{m['name']:<48} RPS {m['rps']:.4f}  Brier {m['brier']:.4f}  정확도 {m['accuracy']:.1%}")
    print(f"RPSS vs B1 {rep['rpss_vs_b1']}\nRPSS vs B2 {rep['rpss_vs_b2']}\nECE {rep['ece']}  params {rep['params']}")
    if not args.no_write:
        REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        REPORT_MD.write_text(render_markdown(rep, stamp), encoding="utf-8")
        PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        PARAMS_PATH.write_text(json.dumps({**rep["params"], "fitted_at": stamp, "period": rep["period"]},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"저장: {REPORT_JSON}, {REPORT_MD}, {PARAMS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
