"""Live Track Record 채점 (tasks 7.3).

회의 전에 동결한 스냅샷(docs/live-track-record/snap_*.json)을 실제 결과와 대조해 채점한다.
스냅샷 파일은 읽기만 한다. 결과물(scores.json, SCORES.md)은 언제든 다시 만들 수 있는 파생물이다.

    python -m macro.live_score              # 채점 결과를 쓰고 요약을 출력한다
    python -m macro.live_score --no-write   # 출력만

결과 판정은 meetings.outcome(회의 전날·다음 날 기준금리 비교)을 따른다. 다음 날 값이 아직 없으면
회의 당일 값이 전날과 다를 때만 "잠정(provisional)"으로 채점한다. 당일 값이 같으면 동결인지
익일 적용인지 구분할 수 없으므로 "대기(pending)"로 둔다.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import freeze, meetings, model
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
RECORD_DIR = ROOT / "docs" / "live-track-record"
LABELS = ("cut", "hold", "hike")
Y = {k: i for i, k in enumerate(LABELS)}
KST = timezone(timedelta(hours=9))    # 기준일은 한국 날짜(pipeline 과 같다)
HISTORY_START = "2021-01-01"   # 백테스트와 같은 구간으로 B1(경험 빈도)을 만든다


def resolve_outcome(rates: Sequence[Mapping[str, Any]], meeting_date: str) -> Optional[dict[str, Any]]:
    """확정 결과, 없으면 잠정 결과, 그것도 없으면 None."""
    out = meetings.outcome(rates, meeting_date)
    if out is not None:
        return {**out, "status": "confirmed"}
    before = [r for r in rates if r["period"] < meeting_date]
    same = [r for r in rates if r["period"] == meeting_date]
    if not before or not same:
        return None
    b, a = float(before[-1]["value"]), float(same[0]["value"])
    bp = round((a - b) * 100)
    if bp == 0:
        return None
    return {"meeting_date": meeting_date, "label": "hike" if bp > 0 else "cut", "change_bp": bp,
            "rate_before": b, "rate_after": a, "status": "provisional"}


def _metrics(probs: Sequence[float], y: int) -> dict[str, float]:
    return {"rps": round(model.rps(probs, y), 4), "brier": round(model.brier(probs, y), 4),
            "log_loss": round(model.log_loss(probs, y), 4)}


def score_record(record: Mapping[str, Any], outcome: Optional[Mapping[str, Any]],
                 base_probs: Optional[Sequence[float]] = None) -> dict[str, Any]:
    """스냅샷 1건 채점. 봉인이 깨졌으면 채점하지 않는다(seal_ok=False)."""
    probs = [float(record["probs"][k]) for k in LABELS]
    out: dict[str, Any] = {
        "forecast_id": record.get("forecast_id"), "meeting_date": record["meeting_date"],
        "created_at": record.get("created_at"), "model_version": record.get("model_version"),
        "probs": dict(zip(LABELS, probs)), "top": LABELS[max(range(3), key=lambda i: probs[i])],
        "seal_ok": freeze.verify(record), "payload_hash": record.get("payload_hash"),
        "status": "pending", "outcome": None,
    }
    if abs(sum(probs) - 1.0) > 1e-6 or any(p < 0 for p in probs):
        raise ValueError(f"확률이 올바르지 않다: {record.get('forecast_id')}")
    if outcome is None or not out["seal_ok"]:
        return out
    y = Y[outcome["label"]]
    out.update(status=outcome["status"], hit=out["top"] == outcome["label"],
               outcome={k: outcome[k] for k in ("label", "change_bp", "rate_before", "rate_after")},
               prob_of_outcome=round(probs[y], 4), **_metrics(probs, y))
    if base_probs is not None:
        out["b1"] = {"probs": dict(zip(LABELS, (round(p, 4) for p in base_probs))), **_metrics(base_probs, y)}
    return out


def build(record_dir: Path, rates: Sequence[Mapping[str, Any]], meeting_dates: Sequence[str]) -> dict[str, Any]:
    """폴더의 모든 스냅샷을 채점한다. meeting_dates 는 B1 을 만들 과거 회의일 목록."""
    past = {d: meetings.outcome(rates, d) for d in meeting_dates}
    items = []
    for path in sorted(Path(record_dir).glob("snap_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        md = record["meeting_date"]
        ys = [Y[o["label"]] for d, o in past.items() if o is not None and d < md]
        base = model.climatology(ys) if ys else None
        items.append({"file": path.name, **score_record(record, resolve_outcome(rates, md), base)})
    scored = [i for i in items if i["status"] != "pending"]
    return {"items": items, "scored": len(scored), "pending": len(items) - len(scored),
            "mean_rps": round(sum(i["rps"] for i in scored) / len(scored), 4) if scored else None}


def render_markdown(rep: Mapping[str, Any], generated_at: str) -> str:
    ko = {"cut": "인하", "hold": "동결", "hike": "인상"}
    lines = ["# Live Track Record 채점", "",
             f"- 생성 시각(UTC): {generated_at}",
             f"- 채점 {rep['scored']}건, 대기 {rep['pending']}건. 스냅샷 원본은 수정하지 않는다.",
             "- RPS는 0이 완벽이고 낮을수록 좋다. B1은 그 회의 전까지의 경험 빈도 기준선이다.",
             "- 같은 회의에 스냅샷이 여러 개면 서로 독립된 표본이 아니다. 건수로 성적을 부풀리지 않는다.", "",
             "| 파일 | 회의일 | 모형 | 인하/동결/인상 | 실제 | 상태 | 적중 | RPS | B1 RPS | 봉인 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i in rep["items"]:
        p = i["probs"]
        probs = "/".join(f"{p[k] * 100:.1f}%" for k in LABELS)
        o = i["outcome"]
        actual = f"{ko[o['label']]}({o['change_bp']:+d}bp)" if o else "-"
        status = {"confirmed": "확정", "provisional": "잠정", "pending": "대기"}[i["status"]]
        hit = "-" if o is None else ("O" if i["hit"] else "X")
        lines.append(f"| `{i['file']}` | {i['meeting_date']} | `{i['model_version']}` | {probs} | {actual} | {status} | {hit} "
                     f"| {i.get('rps', '-')} | {i.get('b1', {}).get('rps', '-')} | {'정상' if i['seal_ok'] else '깨짐'} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Live Track Record 채점")
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--dir", default=str(RECORD_DIR))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    today = now.astimezone(KST).date().isoformat()
    rates = ObservationStore(args.db).get_as_of("KR_BASE_RATE", today)
    dates = [m["meeting_date"] for m in meetings.DocStore(args.db).meetings(HISTORY_START, today)]
    rep = build(Path(args.dir), rates, dates)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    md = render_markdown(rep, stamp)
    if not args.no_write:
        out = Path(args.dir)
        (out / "scores.json").write_text(json.dumps({"generated_at": stamp, **rep}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out / "SCORES.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
