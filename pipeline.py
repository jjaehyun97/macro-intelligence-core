"""일일 예측 파이프라인 (tasks 2.5, 4.x, 6.x, 8.2): 저장소 -> 피처 -> 신호 -> 확률 -> 봉인·저장.

    python -m macro.pipeline                 # 수집 없이, 저장된 데이터로 오늘 예측을 만든다
    python -m macro.pipeline --collect       # 최근 구간 수집 후 예측
    python -m macro.pipeline --no-llm        # 규칙 기반 신호만
    python -m macro.pipeline --freeze        # 다음 회의용 스냅샷을 docs/live-track-record 에도 한 번만 쓴다

신호는 LLM 6대 에이전트(k회 실행 중앙값)가 기본이고, LLM 이 없거나 어떤 에이전트가 결측이면
그 에이전트만 규칙 기반 신호로 대체한다. 그래서 LLM 장애가 예측을 멈추지 않는다.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from . import agents, features, forecast, freeze, meetings, rules
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
RECORD_DIR = ROOT / "docs" / "live-track-record"
KST = timezone(timedelta(hours=9))
ALERT_DELTA = 0.10          # 직전 스냅샷 대비 확률 변화가 이 값 이상이면 조기경보
LLM = Callable[[str, str], str]


def next_meeting(docs: meetings.DocStore, as_of: str) -> Optional[str]:
    """as_of 보다 뒤에 있는 가장 가까운 회의일."""
    rows = docs.meetings(start=(date.fromisoformat(as_of) + timedelta(days=1)).isoformat())
    return rows[0]["meeting_date"] if rows else None


def build_signals(fs: dict[str, Any], documents: list[dict[str, Any]], llm: Optional[LLM], k: int,
                  workers: int = 1) -> tuple[list[dict], str]:
    """(에이전트 신호 6개, 신호 출처 llm|rules|mixed).

    workers > 1 이면 에이전트별 LLM 호출을 스레드로 동시에 보낸다(에이전트끼리 입력이 독립이라 결과는 같다).
    결과 순서는 항상 AGENT_ROLES 순서다."""
    def ask(agent: str) -> Optional[dict]:
        feats = fs["features"].get(agent, [])
        if llm is None or not feats:
            return None
        return agents.run_agent_k(agent, feats, llm, documents if agent == "centralbank" else (), k)

    roles = list(agents.AGENT_ROLES)
    if llm is not None and workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(roles))) as pool:
            llm_sigs = dict(zip(roles, pool.map(ask, roles)))
    else:
        llm_sigs = {a: ask(a) for a in roles}

    out, used = [], set()
    for agent in roles:
        feats = fs["features"].get(agent, [])
        rule = rules.signal(agent, feats)
        sig = llm_sigs[agent]
        if sig is None or sig["abstain"]:
            note = [] if sig is None else ["LLM 결측 -> 규칙 기반 신호로 대체"] + sig.get("warnings", [])
            sig = {**rule, "source": "rules", "warnings": rule.get("warnings", []) + note}
        else:
            sig = {**sig, "source": "llm", "rule_score": None if rule["abstain"] else rule["score"]}
        used.add(sig["source"] if not sig["abstain"] else "none")
        out.append(sig)
    used.discard("none")
    return out, ("mixed" if len(used) > 1 else next(iter(used), "rules"))


def build_record(obs: ObservationStore, docs: meetings.DocStore, *, as_of: str, now: datetime,
                 llm: Optional[LLM] = None, llm_model: Optional[str] = None, k: int = agents.DEFAULT_RUNS,
                 params: Optional[dict[str, Any]] = None, workers: int = 1) -> dict[str, Any]:
    """as_of 시점의 예측 레코드를 만들어 봉인한다(저장은 하지 않는다)."""
    if now.tzinfo is None:
        raise ValueError("now 는 시간대가 있어야 한다")
    fs = features.build(obs, as_of)
    stmts = docs.latest_before((date.fromisoformat(as_of) + timedelta(days=1)).isoformat(), n=1)
    documents = [{"id": d["doc_id"], "date": d["doc_date"], "text": d["body"]} for d in stmts]
    signals, source = build_signals(fs, documents, llm, k, workers)
    pressure, quality = forecast.pressure_index(signals)
    prm = params or forecast.current_params()
    probs = forecast.ordinal_probs(pressure, prm["theta_cut"], prm["theta_hold"], prm["beta"], prm["temperature"])
    crisis = forecast.crisis_prob(fs["crisis_conditions"])
    meeting = next_meeting(docs, as_of)
    inputs = {"features": fs["features"], "inputs": fs["inputs"],
              "documents": [{"id": d["doc_id"], "date": d["doc_date"], "sha256": d["sha256"], "source_url": d["source_url"]}
                            for d in stmts]}
    warnings = list(fs["warnings"])
    if prm["model_version"] == forecast.MODEL_VERSION:
        warnings.append("model: 계수는 백테스트 적합값이 아닌 사전값(v0, 미보정)이다")
    if not documents:
        warnings.append("centralbank: 직전 의결문 없음")
    if meeting is None:
        warnings.append("다음 회의 일정 미확보")
    tag = (meeting or "UNKNOWN").replace("-", "")
    return freeze.seal({
        "schema_version": "2.1",
        "forecast_id": f"fc_BOK_{tag}_asof_{as_of.replace('-', '')}",
        "run_id": f"run_BOK_{as_of.replace('-', '')}",
        "target": "BOK_RATE", "horizon": "NEXT_MEETING", "meeting_date": meeting,
        "created_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs_vintage": as_of, "inputs_hash": freeze.sha256_of(inputs),
        "probs": {k_: round(v, 4) for k_, v in probs.items()},
        "crisis_prob": crisis, "crisis_conditions": fs["crisis_conditions"],
        "scenarios": {k_: round(v, 4) for k_, v in forecast.project_scenarios(probs, crisis).items()},
        "pressure_index": round(pressure, 4), "signal_quality": round(quality, 4),
        "temperature": prm["temperature"], "model_version": prm["model_version"],
        "model_params": {**{k_: prm[k_] for k_ in ("theta_cut", "theta_hold", "beta", "temperature")},
                         "weights": forecast.DEFAULT_WEIGHTS},
        "signal_source": source, "llm_model": llm_model if source != "rules" else None,
        "prompt_version": agents.PROMPT_VERSION, "rules_version": rules.RULES_VERSION,
        "agent_signals": signals, "data_source": "live", "warnings": warnings, "inputs": inputs,
    })


def latest_records(db_path: str | Path, limit: int = 2, before: Optional[str] = None) -> list[dict[str, Any]]:
    """저장된 예측을 최신순으로 돌려준다(payload 전체)."""
    import json
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT payload FROM forecast_snapshots ORDER BY created_at DESC LIMIT 200").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()
    recs = [json.loads(r[0]) for r in rows]
    recs = [r for r in recs if before is None or r.get("inputs_vintage", "") < before]
    return sorted(recs, key=lambda r: (r.get("inputs_vintage", ""), r.get("created_at", "")), reverse=True)[:limit]


def alerts(current: dict[str, Any], previous: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """조기경보: 직전 스냅샷 대비 확률이 10%p 이상 움직였거나 Crisis 조건이 새로 충족된 경우."""
    out = []
    ko = {"cut": "인하", "hold": "동결", "hike": "인상"}
    if previous and previous.get("meeting_date") == current.get("meeting_date"):
        for key, label in ko.items():
            delta = current["probs"][key] - previous["probs"].get(key, 0.0)
            if abs(delta) >= ALERT_DELTA:
                out.append({"level": "warning", "target": "BOK", "kind": "prob_shift", "delta_pp": round(delta * 100, 1),
                            "title": f"{label} 확률 {delta * 100:+.1f}%p",
                            "detail": f"{previous['inputs_vintage']} 대비 {current['inputs_vintage']} 기준"})
    prev_cond = (previous or {}).get("crisis_conditions", {})
    for name, met in current["crisis_conditions"].items():
        if met is True and prev_cond.get(name) is not True:
            out.append({"level": "warning", "target": "BOK", "kind": "crisis_condition", "delta_pp": None,
                        "title": f"Crisis 조건 충족: {name}", "detail": f"{current['inputs_vintage']} 기준"})
    return out


def run(db_path: str | Path, *, now: Optional[datetime] = None, llm: Optional[LLM] = None,
        llm_model: Optional[str] = None, k: int = agents.DEFAULT_RUNS, freeze_dir: Optional[Path] = None,
        workers: int = 1) -> dict[str, Any]:
    """예측을 만들어 저장하고 {record, alerts, stored, frozen_path} 를 돌려준다. 같은 날 다시 돌리면 저장을 건너뛴다."""
    now = now or datetime.now(timezone.utc)
    as_of = now.astimezone(KST).date().isoformat()
    obs, docs = ObservationStore(db_path), meetings.DocStore(db_path)
    # 계수는 자기개선 루프가 등록한 운영 버전을 먼저 쓴다(없으면 파일 → 사전값. forecast.current_params)
    record = build_record(obs, docs, as_of=as_of, now=now, llm=llm, llm_model=llm_model, k=k, workers=workers,
                          params=forecast.current_params(db_path=db_path))
    previous = latest_records(db_path, limit=1, before=as_of)
    try:
        freeze.SnapshotStore(db_path).append(record)
        stored = True
    except sqlite3.IntegrityError:
        stored = False          # 오늘 예측이 이미 있다(append-only 라 덮어쓰지 않는다)
    frozen: Optional[Path] = None
    if freeze_dir is not None and record["meeting_date"] and as_of < record["meeting_date"]:
        path = freeze_dir / f"snap_BOK_{record['meeting_date'].replace('-', '')}_asof_{as_of.replace('-', '')}.json"
        try:
            frozen = freeze.write_once(path, record)
        except FileExistsError:
            frozen = None
    return {"record": record, "alerts": alerts(record, previous[0] if previous else None), "stored": stored,
            "frozen_path": str(frozen) if frozen else None}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="일일 예측 파이프라인")
    ap.add_argument("--collect", action="store_true", help="먼저 최근 구간을 수집한다")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--runs", type=int, default=agents.DEFAULT_RUNS)
    ap.add_argument("--freeze", action="store_true", help="Live Track Record 용 JSON 도 쓴다")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    if args.collect:
        from . import collect
        today = datetime.now(KST).date()
        res = collect.run(ObservationStore(args.db), start=None, today=today)
        print(f"수집: {sum(r['ok'] for r in res)}/{len(res)} 성공")
        meetings.sync(meetings.DocStore(args.db), [today.year])
    llm, model = None, None
    if not args.no_llm:
        from .llm import make_llm
        llm, model, warn = make_llm(args.model)
        if warn:
            print(f"! {warn}")
    out = run(args.db, llm=llm, llm_model=model, k=args.runs, freeze_dir=RECORD_DIR if args.freeze else None)
    from . import sink
    try:   # 감사 로그(SQLite)와 Elasticsearch 색인. 여기서 실패해도 예측 결과는 이미 저장돼 있다
        pub = sink.publish_run(args.db, out, sink=sink.EsSink.from_env())
        print(f"감사 로그 기록, Elasticsearch 색인 {'사용' if pub['enabled'] else '미설정(MACRO_ES_URL)'}"
              + "".join(f" {k}={v['indexed']}" + ("" if v["ok"] else "(실패)") for k, v in pub["results"].items()))
    except (ValueError, OSError) as e:
        print(f"! 감사 로그·색인 건너뜀({type(e).__name__})")
    r = out["record"]
    print(f"{r['forecast_id']}  회의 {r['meeting_date']}  신호 {r['signal_source']}  모형 {r['model_version']}")
    print(f"probs {r['probs']}  crisis {r['crisis_prob']}  P {r['pressure_index']}  품질 {r['signal_quality']}")
    for s in r["agent_signals"]:
        state = "ABSTAIN" if s["abstain"] else f"{s['direction']} {s['strength']}"
        print(f"  - {s['agent']:<12} [{s.get('source', '-')}] {state}  {s.get('rationale', '')}")
    for a in out["alerts"]:
        print(f"  ! 경보: {a['title']} ({a['detail']})")
    print(f"저장 {'완료' if out['stored'] else '건너뜀(오늘 예측이 이미 있음)'}"
          + (f", 동결 {out['frozen_path']}" if out["frozen_path"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
