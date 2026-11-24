"""감사 로그 Dual-Write 와 BI·관제용 색인 (tasks 11.3, 7.4a, 11.4n, 요구사항 36.2·36.5·36.7).

- 1차 기록은 항상 SQLite `audit_log`(추가 전용)다. 이것이 기준이다.
- 2차로 Elasticsearch 에 같은 내용을 색인한다. 원격의 Superset·Grafana 는 NCP 서버의 SQLite 파일을
  읽을 수 없으므로, 두 도구는 이 색인을 데이터 소스로 쓴다.
- Elasticsearch 가 죽어 있어도 예외를 올리지 않는다(비차단). 실패는 결과에만 남긴다.

색인: macro_forecasts, macro_indicators, macro_backtest, macro_audit_logs
문서 ID 를 내용에서 정하므로 같은 문서를 다시 보내도 중복되지 않는다.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlparse

import requests

from . import catalog, integrations
from .store import ObservationStore

IDX_FORECAST, IDX_INDICATOR, IDX_BACKTEST, IDX_AUDIT = "macro_forecasts", "macro_indicators", "macro_backtest", "macro_audit_logs"
_AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, event TEXT NOT NULL, ref TEXT, detail TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def audit(db_path: str | Path, *, at: str, event: str, ref: Optional[str], detail: Mapping[str, Any]) -> dict[str, Any]:
    """SQLite 감사 로그에 한 줄 추가하고, Elasticsearch 로 보낼 문서를 돌려준다. detail 에 비밀값을 넣지 않는다."""
    if not event or not at:
        raise ValueError("event 와 at 은 필수다")
    body = json.dumps(dict(detail), ensure_ascii=False, sort_keys=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_AUDIT_SCHEMA)
        with conn:
            cur = conn.execute("INSERT INTO audit_log (at, event, ref, detail) VALUES (?, ?, ?, ?)", (at, event, ref, body))
        return {"_id": f"audit-{at}-{cur.lastrowid}", "@timestamp": at, "event": event, "ref": ref, **dict(detail)}
    finally:
        conn.close()


def forecast_doc(record: Mapping[str, Any]) -> dict[str, Any]:
    """예측 레코드 -> 평평한 색인 문서(대시보드 패널에서 바로 쓰는 필드)."""
    doc: dict[str, Any] = {
        "_id": record["forecast_id"], "@timestamp": record["created_at"], "forecast_id": record["forecast_id"],
        "meeting_date": record["meeting_date"], "inputs_vintage": record["inputs_vintage"],
        "prob_cut": record["probs"]["cut"], "prob_hold": record["probs"]["hold"], "prob_hike": record["probs"]["hike"],
        "crisis_prob": record["crisis_prob"], "pressure_index": record["pressure_index"],
        "signal_quality": record["signal_quality"], "signal_source": record.get("signal_source"),
        "model_version": record["model_version"], "llm_model": record.get("llm_model"),
        "payload_hash": record["payload_hash"], "inputs_hash": record["inputs_hash"],
        "warning_count": len(record.get("warnings", [])),
    }
    for s in record["agent_signals"]:
        sign = {"HAWKISH": 1.0, "NEUTRAL": 0.0, "DOVISH": -1.0}.get(s.get("direction"), 0.0)
        doc[f"agent_{s['agent']}_score"] = None if s["abstain"] else round(sign * s.get("strength", 0.0), 4)
        doc[f"agent_{s['agent']}_abstain"] = bool(s["abstain"])
    return doc


def indicator_docs(obs: ObservationStore, as_of: str) -> list[dict[str, Any]]:
    """지표별 최신 관측값 문서(데이터 품질 패널: 신선도, 수정치 여부)."""
    out = []
    for ind in catalog.active():
        rows = obs.get_as_of(ind.id, as_of)
        if not rows:
            continue
        r = rows[-1]
        out.append({"_id": f"{ind.id}-{r['period']}-{r['vintage']}", "@timestamp": r["retrieved_at"], "indicator": ind.id,
                    "name": ind.name, "agent": ind.agent, "source": ind.source, "cycle": ind.cycle, "unit": ind.unit,
                    "period": r["period"], "vintage": r["vintage"], "value": r["value"], "as_of": as_of,
                    "revised_fallback": r["source"].endswith(":revised_fallback")})
    return out


def backtest_docs(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """백테스트 회차별 문서 + 요약 문서 1건."""
    stamp = report.get("generated_at")
    docs = [{"_id": f"bt-{h['meeting_date']}", "@timestamp": stamp, "kind": "meeting", "meeting_date": h["meeting_date"],
             "actual": h["actual"], "prob_cut": h["probs"]["cut"], "prob_hold": h["probs"]["hold"],
             "prob_hike": h["probs"]["hike"], "rps": h["rps"], "pressure": h["pressure"]} for h in report["history"]]
    docs.append({"_id": "bt-summary", "@timestamp": stamp, "kind": "summary", "evaluations": report["evaluations"],
                 "rps": report["models"][0]["rps"], "brier": report["models"][0]["brier"], "ece": report["ece"],
                 "rpss_vs_b1": report["rpss_vs_b1"]["value"], "rpss_vs_b2": report["rpss_vs_b2"]["value"],
                 "bss_vs_b1": report["bss_vs_b1"]["value"], "bss_vs_b2": report["bss_vs_b2"]["value"]})
    return docs


class EsSink:
    """Elasticsearch `_bulk` 색인기. TLS 인증서 검증은 localhost 가 아니면 항상 켠다."""

    def __init__(self, url: str, *, api_key: str = "", username: str = "", password: str = "",
                 http: Callable[..., Any] = requests.post, timeout: float = 20.0) -> None:
        parsed = urlparse(url)
        self.local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if parsed.scheme not in ("https", "http") or not parsed.hostname:
            raise ValueError("Elasticsearch 주소가 올바르지 않다")
        if parsed.scheme == "http" and not self.local:
            raise ValueError("원격 Elasticsearch 는 https 만 허용한다")
        self.url, self._api_key, self._auth = url.rstrip("/"), api_key, ((username, password) if username else None)
        self._http, self.timeout = http, timeout

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **kw: Any) -> Optional["EsSink"]:
        env = os.environ if env is None else env
        url = (env.get("MACRO_ES_URL") or "").strip()
        if not url:
            return None
        return cls(url, api_key=(env.get("ELASTICSEARCH_API_KEY") or "").strip(),
                   username=(env.get("ELASTICSEARCH_USERNAME") or "").strip(),
                   password=(env.get("ELASTICSEARCH_PASSWORD") or "").strip(), **kw)

    def bulk(self, index: str, docs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not docs:
            return {"success": True, "indexed": 0}
        lines = []
        for d in docs:
            body = {k: v for k, v in d.items() if k != "_id"}
            lines += [json.dumps({"index": {"_index": index, "_id": d["_id"]}}), json.dumps(body, ensure_ascii=False)]
        headers = {"Content-Type": "application/x-ndjson"}
        if self._api_key:
            headers["Authorization"] = f"ApiKey {self._api_key}"
        resp = self._http(f"{self.url}/_bulk", data=("\n".join(lines) + "\n").encode("utf-8"), headers=headers,
                          auth=self._auth, timeout=self.timeout, verify=True)
        if resp.status_code != 200:
            return {"success": False, "status": resp.status_code}
        data = resp.json()
        return {"success": not data.get("errors", False), "indexed": len(data.get("items", []))}


def publish(sink: Optional[EsSink], batches: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """색인별 문서를 보낸다. sink 가 없거나 실패해도 예외를 올리지 않는다."""
    if sink is None:
        return {"enabled": False, "results": {}}
    results = {}
    for index, docs in batches.items():
        res = integrations.call("elastic", lambda i=index, d=docs: sink.bulk(i, d))
        results[index] = {"ok": res.ok, "indexed": (res.value or {}).get("indexed", 0) if res.ok else 0, "error": res.error}
    return {"enabled": True, "results": results}


def publish_run(db_path: str | Path, out: Mapping[str, Any], *, sink: Optional[EsSink] = None,
                backtest: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """파이프라인 실행 결과를 감사 로그(SQLite)에 남기고 Elasticsearch 로 내보낸다."""
    rec = out["record"]
    event = audit(db_path, at=rec["created_at"], event="forecast_run", ref=rec["forecast_id"], detail={
        "stored": out["stored"], "signal_source": rec.get("signal_source"), "model_version": rec["model_version"],
        "payload_hash": rec["payload_hash"], "alerts": len(out.get("alerts", [])), "warnings": len(rec.get("warnings", []))})
    batches: dict[str, Sequence[Mapping[str, Any]]] = {
        IDX_AUDIT: [event], IDX_FORECAST: [forecast_doc(rec)],
        IDX_INDICATOR: indicator_docs(ObservationStore(db_path), rec["inputs_vintage"])}
    if backtest:
        batches[IDX_BACKTEST] = backtest_docs(backtest)
    return publish(sink, batches)
