"""7대 개발지원도구 일일 동기화 (요구사항 36.2·36.5·36.7·36.8).

    python -m macro.toolsync                 # DB 의 값으로 도구를 갱신하고 도구별 결과를 출력
    python -m macro.toolsync --from-api      # 운영 공개 API 의 값으로 갱신(DB 가 없는 PC 에서)
    python -m macro.toolsync --provision     # 없는 원격 리소스(Grafana 대시보드, n8n 감시)까지 만든다

run(db) 한 번이 하는 일
- Elasticsearch : 예측·지표·백테스트 문서를 색인한다(MACRO_ES_URL 이 있을 때만. sink 의 문서 형식 그대로).
- Grafana       : 'Macro Intelligence' 대시보드에 담긴 스냅샷 값을 오늘 값으로 바꾼다.
- n8n           : 감시 워크플로 두 개가 켜져 있는지, 마지막 실행 상태가 무엇인지 본다.
- Airbyte·Superset·Sim AI·Appsmith : 연결 상태와 리소스 수만 본다(만들지 않고, 과금되는 동기화·실행도 하지 않는다).

원칙
- 어떤 도구가 실패해도 예외를 올리지 않는다. 도구별 결과를 dict 로 돌려준다(integrations.call).
- 숫자를 만들지 않는다. 대시보드에 싣는 값은 저장된 예측·수집 지표·백테스트 결과 그대로다.
  새로 계산하는 값은 '경과일'과 '실현된 결과에 준 확률' 둘뿐이고 식을 화면에 적는다.
- 결과에는 이름·개수·상태만 담는다. 주소·토큰·ID·오류 본문은 담지 않는다.
- 원격 리소스를 새로 만드는 일은 run() 이 하지 않는다. provision=True 일 때만 만든다.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import io
import json
import os
import re
import statistics
import sys
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlparse

import requests

from . import integrations, pipeline, realviews, sink, views
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
KST = timezone(timedelta(hours=9))
PUBLIC_API = "https://211-233-203-16.sslip.io"     # 인증 없이 열려 있는 조회 주소(비밀값 아님)
HISTORY = 30                                        # 대시보드·색인에 싣는 최근 예측 수

DASHBOARD_UID, DASHBOARD_TITLE = "macro-intelligence", "Macro Intelligence"
DATASOURCE_UID, DATASOURCE_NAME = "macro-intelligence-snapshot", "Macro Intelligence Snapshot"
DATASOURCE_TYPE = "grafana-testdata-datasource"     # Grafana 내장. 패널에 적어 둔 CSV 를 그대로 돌려준다(자격증명 없음)
HEARTBEAT_NAME = "Macro Intelligence - API heartbeat"
WATCH_NAME = "Macro Intelligence - Daily dashboard watch"
WATCH_HOUR = 8                                      # 매일 08:00 KST. 서버의 일일 실행(07:30)이 끝난 뒤다

_KO = {"cut": "인하", "hold": "동결", "hike": "인상"}
_CYCLE = {"D": "일간", "W": "주간", "M": "월간", "Q": "분기", "A": "연간"}


# ---------------------------------------------------------------- 값 묶음(스냅샷)

def snapshot(db: str | Path, *, today: Optional[str] = None, backtest_path: Optional[str | Path] = None) -> dict[str, Any]:
    """DB 에서 대시보드에 실을 값을 읽는다. 모양은 공개 API(/v1/forecasts/history, /v1/indicators, /v1/backtest/summary)와 같다."""
    today = today or datetime.now(KST).date().isoformat()
    if not Path(db).is_file():                       # ObservationStore 는 없는 파일을 새로 만든다. 여기서는 만들지 않는다
        return {"as_of": today, "origin": "none", "forecasts": [], "indicators": [], "backtest": None}
    recs = pipeline.latest_records(db, limit=HISTORY)
    bt = views.load_backtest(Path(backtest_path or ROOT / "data" / "backtest" / "backtest_BOK.json"))
    return {"as_of": today, "origin": "db", "forecasts": [{k: v for k, v in r.items() if k != "inputs"} for r in recs],
            "indicators": views.indicator_list(ObservationStore(db), today), "backtest": views.backtest_view(bt)}


def snapshot_from_api(base: str = PUBLIC_API, *, http: Callable[..., Any] = requests.get, timeout: float = 30.0) -> dict[str, Any]:
    """운영 공개 API 에서 같은 모양의 값을 읽는다. 인증서 검증은 항상 켠다."""
    u = urlparse(base)
    if u.scheme != "https" and u.hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("공개 API 주소는 https 만 허용한다")

    def get(path: str, **params: Any) -> Any:
        resp = http(f"{base.rstrip('/')}{path}", params=params or None, timeout=timeout, verify=True)
        if resp.status_code != 200:
            raise RuntimeError(f"{path} HTTP {resp.status_code}")
        return resp.json()

    ind = get("/v1/indicators")
    try:
        bt = get("/v1/backtest/summary")
    except RuntimeError:                             # 백테스트가 아직 없으면 503. 그 구역만 비운다
        bt = None
    return {"as_of": ind["asOf"], "origin": "api", "forecasts": get("/v1/forecasts/history", limit=HISTORY)["items"],
            "indicators": ind["items"], "backtest": bt}


def period_end(period: Optional[str]) -> Optional[date]:
    """시점 문자열의 마지막 날. YYYY-MM-DD / YYYY-MM(말일) / YYYYQn(분기 말일) / YYYY(12월 31일)."""
    p = period or ""
    try:
        if m := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", p):
            return date(int(m[1]), int(m[2]), int(m[3]))
        if m := re.fullmatch(r"(\d{4})-(\d{2})", p):
            return date(int(m[1]), int(m[2]), calendar.monthrange(int(m[1]), int(m[2]))[1])
        if m := re.fullmatch(r"(\d{4})Q([1-4])", p):
            month = int(m[2]) * 3
            return date(int(m[1]), month, calendar.monthrange(int(m[1]), month)[1])
        if m := re.fullmatch(r"(\d{4})", p):
            return date(int(m[1]), 12, 31)
    except ValueError:
        return None
    return None


def age_days(period: Optional[str], as_of: str) -> Optional[int]:
    """경과일 = 기준일 - 최신 시점의 마지막 날(음수면 0)."""
    end = period_end(period)
    return None if end is None else max(0, (date.fromisoformat(as_of) - end).days)


# ---------------------------------------------------------------- Elasticsearch

def es_batches(db: str | Path, as_of: str, backtest_path: Optional[str | Path] = None) -> dict[str, list[dict[str, Any]]]:
    """DB -> 색인별 문서. 문서 형식은 sink 의 것을 그대로 쓴다(새 형식을 만들지 않는다)."""
    forecasts = []
    for rec in pipeline.latest_records(db, limit=HISTORY):
        try:
            forecasts.append(sink.forecast_doc(rec))
        except (KeyError, TypeError):                # 초기 형식의 기록은 필드가 모자라다. 건너뛴다
            continue
    out = {sink.IDX_FORECAST: forecasts, sink.IDX_INDICATOR: sink.indicator_docs(ObservationStore(db), as_of)}
    report = views.load_backtest(Path(backtest_path or ROOT / "data" / "backtest" / "backtest_BOK.json"))
    if report:
        try:
            out[sink.IDX_BACKTEST] = sink.backtest_docs(report)
        except (KeyError, TypeError, IndexError):
            pass
    return out


def _sync_elastic(db: Optional[str | Path], as_of: str, es: Optional[sink.EsSink], backtest_path: Any) -> dict[str, Any]:
    if es is None:
        return {"ok": False, "status": "skipped", "reason": "MACRO_ES_URL 미설정"}
    if db is None or not Path(db).is_file():
        return {"ok": False, "status": "skipped", "reason": "DB 없음"}
    pub = sink.publish(es, es_batches(db, as_of, backtest_path))
    indexed = {idx: r["indexed"] for idx, r in pub["results"].items()}
    ok = all(r["ok"] for r in pub["results"].values())
    return {"ok": ok, "status": "ok" if ok else "failed", "indexed": indexed}


# ---------------------------------------------------------------- Grafana

def _csv(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for row in rows:
        w.writerow(["" if v is None else v for v in row])
    return buf.getvalue()


def _panel(pid: int, kind: str, title: str, grid: tuple[int, int, int, int], *, table: Optional[tuple[Sequence[str], Sequence[Sequence[Any]]]] = None,
           options: Optional[dict[str, Any]] = None, defaults: Optional[dict[str, Any]] = None, description: str = "") -> dict[str, Any]:
    x, y, w, h = grid
    panel: dict[str, Any] = {"id": pid, "type": kind, "title": title, "description": description,
                             "gridPos": {"x": x, "y": y, "w": w, "h": h}, "options": options or {},
                             "fieldConfig": {"defaults": defaults or {}, "overrides": []}}
    if table is not None:
        ds = {"type": DATASOURCE_TYPE, "uid": DATASOURCE_UID}
        panel.update(datasource=ds, targets=[{"refId": "A", "datasource": ds, "scenarioId": "csv_content",
                                              "csvContent": _csv(*table)}])
    return panel


def _kst(stamp: Optional[str]) -> str:
    try:
        return datetime.fromisoformat((stamp or "").replace("Z", "+00:00")).astimezone(KST).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return stamp or ""


def _pct(v: Any) -> Optional[float]:
    return round(float(v) * 100, 2) if isinstance(v, (int, float)) else None


_STAT = {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}, "colorMode": "none",
         "graphMode": "none", "textMode": "value_and_name", "justifyMode": "center", "orientation": "auto"}
_TABLE = {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}}
_BARS = {"stacking": "none", "orientation": "auto", "showValue": "auto", "groupWidth": 0.7, "barWidth": 0.9,
         "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True}, "tooltip": {"mode": "multi", "sort": "none"}}


def forecast_panels(forecasts: Sequence[Mapping[str, Any]], y: int) -> list[dict[str, Any]]:
    """예측 구역: 최신 확률, 저장된 예측별 확률 추이, 예측 목록."""
    rows = [f for f in forecasts if isinstance(f.get("probs"), Mapping)]
    if not rows:
        return [_panel(10, "text", "예측", (0, y, 24, 3), options={"mode": "markdown", "content": "저장된 예측이 없습니다."})]
    latest = rows[0]
    trend = [(_kst(f.get("created_at")), *(_pct(f["probs"].get(k)) for k in _KO)) for f in reversed(rows)]
    listing = [(f.get("inputs_vintage"), _kst(f.get("created_at")), f.get("meeting_date") or "일정 미확보",
                *(_pct(f["probs"].get(k)) for k in _KO), f.get("pressure_index"), f.get("signal_source") or "",
                f.get("model_version") or "", f.get("forecast_id")) for f in rows]
    pct = {"unit": "percent", "decimals": 1, "min": 0, "max": 100}
    return [
        _panel(10, "stat", f"최신 예측 확률 · 기준일 {latest.get('inputs_vintage')}", (0, y, 8, 6),
               table=(list(_KO.values()), [[_pct(latest["probs"].get(k)) for k in _KO]]), options=_STAT, defaults=pct,
               description="한국은행 기준금리 결정(인하·동결·인상)에 대한 통계 모형(순서형 로짓) 출력. 저장된 최신 예측 1건."),
        _panel(11, "barchart", "예측 확률 추이(저장된 예측별, %)", (8, y, 16, 6),
               table=(["생성 시각(KST)", *_KO.values()], trend), options={**_BARS, "xField": "생성 시각(KST)", "stacking": "normal"},
               defaults={**pct, "color": {"mode": "palette-classic"}, "custom": {"fillOpacity": 80}},
               description="저장된 예측을 생성 시각 순으로 놓았다. 예측은 하루에 한 번 저장되고 저장 뒤에는 바뀌지 않는다."),
        _panel(12, "table", "저장된 예측 목록", (0, y + 6, 24, 7),
               table=(["기준일", "생성 시각(KST)", "대상 회의", "인하(%)", "동결(%)", "인상(%)", "압력 지수", "신호 출처", "모형 버전", "예측 ID"], listing),
               options=_TABLE, description="신호 출처: rules=규칙, llm=언어모형, mixed=혼합. 확률 계산은 항상 통계 모형이 한다."),
    ]


def freshness_panels(indicators: Sequence[Mapping[str, Any]], as_of: str, y: int) -> list[dict[str, Any]]:
    """수집 신선도 구역: 요약, 지표별·출처별·주기별 표."""
    if not indicators:
        return [_panel(20, "text", "수집 신선도", (0, y, 24, 3), options={"mode": "markdown", "content": "지표 목록이 없습니다."})]
    have = [i for i in indicators if i.get("period")]
    rows = sorted(((i.get("name"), realviews.SOURCE_NAMES.get(i.get("source"), i.get("source")), _CYCLE.get(i.get("cycle"), i.get("cycle")),
                    i.get("period"), i.get("vintage"), age_days(i.get("period"), as_of), i.get("id")) for i in have),
                  key=lambda r: (-(r[5] if r[5] is not None else -1), str(r[6])))
    by_source: dict[str, list[Mapping[str, Any]]] = {}
    for i in indicators:
        by_source.setdefault(realviews.SOURCE_NAMES.get(i.get("source"), str(i.get("source"))), []).append(i)
    sources = sorted(((name, len(items), sum(1 for i in items if i.get("period")), sum(1 for i in items if not i.get("period")),
                      max((i.get("vintage") or "" for i in items), default="") or "없음") for name, items in by_source.items()),
                     key=lambda r: (-r[1], r[0]))
    by_cycle: dict[str, list[int]] = {}
    for i in have:
        if (age := age_days(i.get("period"), as_of)) is not None:
            by_cycle.setdefault(_CYCLE.get(i.get("cycle"), str(i.get("cycle"))), []).append(age)
    order = list(_CYCLE.values())                    # 일간 -> 연간 순
    cycles = [(name, len(ages), statistics.median(ages), max(ages))
              for name, ages in sorted(by_cycle.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))]
    today_n = sum(1 for i in have if i.get("vintage") == as_of)
    formula = "경과일 = 기준일 − 최신 시점의 마지막 날(월간은 그 달 말일, 분기는 분기 말일, 연간은 12월 31일)."
    return [
        _panel(20, "stat", f"수집 현황 · 기준일 {as_of}", (0, y, 24, 4),
               table=(["전체 지표", "값이 있는 지표", "값이 없는 지표", "기준일에 새 값이 들어온 지표"],
                      [[len(indicators), len(have), len(indicators) - len(have), today_n]]), options=_STAT, defaults={"decimals": 0},
               description="지표 카탈로그 기준. '값이 없는 지표'는 수집을 아직 붙이지 않았거나 받지 못한 지표다."),
        _panel(21, "table", "지표별 수집 신선도(경과일이 긴 순)", (0, y + 4, 14, 11),
               table=(["지표", "출처 기관", "주기", "최신 시점", "수집일", "경과일", "지표 ID"], rows), options=_TABLE,
               description=formula + " 발표 주기가 긴 통계는 원래 경과일이 길다."),
        _panel(22, "table", "출처 기관별", (14, y + 4, 10, 6),
               table=(["출처 기관", "지표 수", "값 있음", "값 없음", "가장 최근 수집일"], sources), options=_TABLE),
        _panel(23, "table", "주기별 경과일", (14, y + 10, 10, 5),
               table=(["주기", "지표 수", "경과일 중앙값", "경과일 최댓값"], cycles), options=_TABLE, description=formula),
    ]


def score_panels(bt: Optional[Mapping[str, Any]], y: int) -> list[dict[str, Any]]:
    """채점 구역: 백테스트 점수, 기준선 비교, 회의별 결과."""
    if not bt:
        return [_panel(30, "text", "채점 점수", (0, y, 24, 3), options={"mode": "markdown", "content": "백테스트 결과가 없습니다."})]
    models = bt.get("models") or []
    ours = next((m for m in models if m.get("kind") == "ours"), models[0] if models else {})
    skill = bt.get("skill") or {}
    names = {"rpss_vs_b1": "RPSS · 기준선 B1 대비", "rpss_vs_b2": "RPSS · 기준선 B2 대비",
             "bss_vs_b1": "BSS · 기준선 B1 대비", "bss_vs_b2": "BSS · 기준선 B2 대비"}
    skills = [(names[k], v.get("value"), (v.get("ci95") or [None, None])[0], (v.get("ci95") or [None, None])[1],
               "예" if v.get("significant") else "아니오") for k, v in ((k, skill.get(k)) for k in names) if isinstance(v, Mapping)]
    hist = [(h.get("label"), (h.get("probs") or {}).get(h.get("actual"))) for h in bt.get("history") or []]
    caveats = "\n".join(f"- {c}" for c in bt.get("caveats") or [])
    return [
        _panel(30, "stat", f"백테스트 점수 · {bt.get('period')}", (0, y, 12, 5),
               table=(["평가 회의 수", "RPS", "Brier", "ECE", "적중률(0~1)"],
                      [[bt.get("evaluations"), bt.get("rps"), ours.get("brier"), bt.get("ece"), ours.get("accuracy")]]),
               options=_STAT, description="과거 금통위 회의에 대한 백테스트(LOO) 점수. RPS·Brier·ECE 는 낮을수록 좋다. 실현 채점(Live Track Record)은 싣지 않았다."),
        _panel(31, "table", "기준선과의 비교", (12, y, 12, 5), table=(["모형", "구분", "RPS", "Brier", "적중률(0~1)"],
               [(m.get("name"), "우리 모형" if m.get("kind") == "ours" else "기준선", m.get("rps"), m.get("brier"), m.get("accuracy")) for m in models]),
               options=_TABLE, description="B1 경험 빈도, B2 시장 내재 확률은 비교용 기준선이다."),
        _panel(32, "table", "기준선 대비 기술 점수(95% 신뢰구간)", (0, y + 5, 12, 6),
               table=(["비교", "값", "하한", "상한", "유의"], skills), options=_TABLE,
               description="0 보다 크면 기준선보다 낫다. 신뢰구간이 0 을 포함하면('유의' 아니오) 낫다고 말할 수 없다."),
        _panel(33, "text", "백테스트의 한계", (12, y + 5, 12, 6), options={"mode": "markdown", "content": caveats or "기록된 한계가 없습니다."}),
        _panel(34, "barchart", "회의별: 실현된 결과에 준 확률(%)", (0, y + 11, 24, 7),
               table=(["회의일", "실현된 결과에 준 확률"], hist),
               options={**_BARS, "xField": "회의일", "xTickLabelRotation": -45, "legend": {"showLegend": False, "displayMode": "list", "placement": "bottom"}},
               defaults={"unit": "percent", "min": 0, "max": 100, "decimals": 0, "custom": {"fillOpacity": 80}},
               description="회의마다 실제로 나온 결정(인하·동결·인상)에 모형이 미리 준 확률. 높을수록 맞게 본 것이다. 정수 % 로 반올림된 값이다."),
    ]


def grafana_dashboard(bundle: Mapping[str, Any], *, now: Optional[datetime] = None) -> dict[str, Any]:
    """값 묶음 -> Grafana 대시보드 JSON. 값은 패널의 CSV 로 들어간다(Grafana 가 서버를 직접 조회하지 않는다)."""
    made = (now or datetime.now(timezone.utc)).astimezone(KST).strftime("%Y-%m-%d %H:%M KST")
    origin = {"db": "실행한 서버의 DB(SQLite)", "api": "Macro Intelligence 공개 API(/v1/forecasts/history, /v1/indicators, /v1/backtest/summary)"}.get(
        str(bundle.get("origin")), "없음")
    intro = "\n".join([
        f"**기준일 {bundle['as_of']}** · 갱신 {made} · 값의 원천: {origin}", "",
        "- 이 화면의 숫자는 Macro Intelligence 가 저장한 예측, 수집한 지표, 백테스트 결과를 옮겨 담은 **스냅샷**이다. "
        "Grafana 가 운영 서버를 직접 조회하지 않으므로 `python -m macro.toolsync` 를 실행한 시점의 값이다.",
        "- 확률은 한국은행 기준금리 결정(인하·동결·인상)에 대한 통계 모형 출력이고 결과를 보장하지 않는다.",
        "- 지표 값은 각 출처 기관의 발표값이다. 표의 '최신 시점'이 그 값의 기준 시점이다.",
        "- 화면에서 고친 내용은 다음 갱신 때 덮인다. 패널을 바꾸려면 `macro/toolsync.py` 를 고친다."])
    panels = [_panel(1, "text", "기준과 출처", (0, 0, 24, 5), options={"mode": "markdown", "content": intro})]
    panels += forecast_panels(bundle.get("forecasts") or [], 5)
    panels += freshness_panels(bundle.get("indicators") or [], bundle["as_of"], 18)
    panels += score_panels(bundle.get("backtest"), 33)
    return {"uid": DASHBOARD_UID, "title": DASHBOARD_TITLE, "tags": ["macro-intelligence", "snapshot"], "timezone": "Asia/Seoul",
            "schemaVersion": 39, "editable": True, "graphTooltip": 0, "refresh": "", "time": {"from": "now-6h", "to": "now"},
            "timepicker": {"hidden": True}, "panels": panels}


def _sync_grafana(client: Any, bundle: Mapping[str, Any], provision: bool, now: Optional[datetime]) -> dict[str, Any]:
    ds, dash = client.get_datasource(DATASOURCE_UID), client.get_dashboard(DASHBOARD_UID)
    for res in (ds, dash):                            # 404(없음)가 아닌 실패는 상태를 모르는 것이다. 아무것도 만들지 않는다
        if not res.get("success") and res.get("http_status") != 404:
            raise RuntimeError("Grafana 조회 실패")
    have_ds, have_dash = bool(ds.get("success")), bool(dash.get("success"))
    if not provision and not (have_ds and have_dash):
        return {"ok": False, "status": "missing", "datasource": have_ds, "dashboard": have_dash,
                "reason": "--provision 으로 한 번 만들어야 한다"}
    if not (bundle.get("forecasts") or bundle.get("indicators")):
        return {"ok": False, "status": "skipped", "reason": "실을 값이 없음(기존 대시보드를 빈 값으로 덮지 않는다)"}
    created = []
    if not have_ds:
        if not client.create_datasource(DATASOURCE_NAME, DATASOURCE_TYPE, DATASOURCE_UID).get("success"):
            raise RuntimeError("Grafana 데이터 소스 생성 실패")
        created.append(DATASOURCE_NAME)
    board = grafana_dashboard(bundle, now=now)
    if not client.upsert_dashboard(board, message=f"toolsync {bundle['as_of']}").get("success"):
        raise RuntimeError("Grafana 대시보드 저장 실패")
    if not have_dash:
        created.append(DASHBOARD_TITLE)
    return {"ok": True, "status": "ok", "dashboard": DASHBOARD_TITLE, "as_of": bundle["as_of"], "panels": len(board["panels"]),
            "created": created}


# ---------------------------------------------------------------- n8n

WATCH_JS = "\n".join([
    "const d = $input.first().json || {};",
    "const day = (ms) => new Date(ms + 9 * 3600 * 1000).toISOString().slice(0, 10);   // KST 날짜",
    "const now = Date.now();",
    "const today = day(now), yesterday = day(now - 86400 * 1000);",
    "const problems = [];",
    "const vintage = d.asOf ? d.asOf.vintage : null;",
    "if (vintage !== today) problems.push('asOf.vintage=' + vintage + ' (expected ' + today + ')');",
    "const diag = d.real && d.real.diagnosis ? d.real.diagnosis.asOf : null;",
    "if (typeof diag !== 'string' || diag < yesterday) problems.push('real.diagnosis.asOf=' + diag + ' (expected >= ' + yesterday + ')');",
    "if (problems.length) throw new Error('Macro Intelligence daily watch: ' + problems.join(' | '));",
    "return [{ json: { ok: true, today, vintage, diagnosisAsOf: diag, dataSource: d.dataSource, stale: d.stale } }];",
])


def n8n_watch_workflow(api_base: str = PUBLIC_API) -> dict[str, Any]:
    """매일 08:00 KST 에 공개 대시보드 응답을 읽어, 오늘 예측이 없거나 진단이 그제 이전이면 실행을 실패로 끝내는 워크플로.

    공개 주소만 읽는다. 자격증명·비밀값이 없다. 실패는 n8n 실행 기록에 error 로 남는다.
    """
    if urlparse(api_base).scheme != "https":
        raise ValueError("감시 대상 주소는 https 여야 한다")
    names = ("Every day 08:00 KST", "GET /v1/dashboard/KR", "Check asOf and diagnosis")
    params: tuple[dict[str, Any], ...] = (
        {"rule": {"interval": [{"field": "days", "daysInterval": 1, "triggerAtHour": WATCH_HOUR, "triggerAtMinute": 0}]}},
        {"method": "GET", "url": f"{api_base.rstrip('/')}/v1/dashboard/KR", "options": {"timeout": 60000}},
        {"jsCode": WATCH_JS})
    types = (("n8n-nodes-base.scheduleTrigger", 1.2), ("n8n-nodes-base.httpRequest", 4.2), ("n8n-nodes-base.code", 2))
    nodes = [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{WATCH_NAME}/{name}")), "name": name, "type": t, "typeVersion": v,
              "position": [240 * i, 0], "parameters": p} for i, (name, (t, v), p) in enumerate(zip(names, types, params))]
    link = lambda to: {"main": [[{"node": to, "type": "main", "index": 0}]]}     # noqa: E731
    return {"name": WATCH_NAME, "nodes": nodes, "connections": {names[0]: link(names[1]), names[1]: link(names[2])},
            "settings": {"timezone": "Asia/Seoul", "executionOrder": "v1"}}


def _sync_n8n(client: Any, provision: bool, api_base: str) -> dict[str, Any]:
    flows: dict[str, dict[str, Any]] = {}
    created = []
    for name in (HEARTBEAT_NAME, WATCH_NAME):
        found = client.find_workflow(name)
        if not found.get("success"):
            raise RuntimeError("n8n 조회 실패")
        wf = found.get("workflow")
        if wf is None and provision and name == WATCH_NAME:
            made = client.create_workflow(**n8n_watch_workflow(api_base))
            if not made.get("success"):
                raise RuntimeError("n8n 워크플로 생성 실패")
            wf = made["workflow"]
            wf["active"] = bool(client.activate_workflow(wf["id"]).get("active"))
            created.append(name)
        if wf is None:
            flows[name] = {"exists": False}
            continue
        runs = client.list_executions(workflow_id=wf["id"], limit=1)
        last = (runs.get("executions") or [None])[0] if runs.get("success") else None
        flows[name] = {"exists": True, "active": bool(wf.get("active")), "last_status": last and last.get("status"),
                       "last_started": last and last.get("startedAt")}
    ok = all(f.get("exists") and f.get("active") for f in flows.values())
    alerts = [name for name, f in flows.items() if f.get("last_status") == "error"]
    return {"ok": ok, "status": "ok" if ok else "missing", "workflows": flows, "alerts": alerts, "created": created}


# ---------------------------------------------------------------- 상태만 보는 도구

def _items(res: Mapping[str, Any]) -> Optional[int]:
    """Airbyte 목록 응답의 항목 수. 실패면 None."""
    if not res.get("success"):
        return None
    data = res.get("data")
    return len(data.get("data") or []) if isinstance(data, Mapping) else None


def _sync_airbyte(client: Any) -> dict[str, Any]:
    """리소스 수만 센다. 동기화(trigger_sync)는 크레딧을 쓰므로 여기서 절대 부르지 않는다."""
    counts = {"workspaces": _items(client.list_workspaces()), "sources": _items(client.list_sources()),
              "destinations": _items(client.list_destinations()), "connections": _items(client.list_connections())}
    ok = counts["workspaces"] is not None
    return {"ok": ok, "status": "ok" if ok else "failed", **counts, "sync_triggered": False}


def _sync_superset(client: Any) -> dict[str, Any]:
    dbs, boards = client.list_databases(), client.list_dashboards()
    ok = bool(dbs.get("success") and boards.get("success"))
    return {"ok": ok, "status": "ok" if ok else "failed", "databases": dbs.get("count") if dbs.get("success") else None,
            "dashboards": boards.get("count") if boards.get("success") else None}


def _sync_sim(client: Any) -> dict[str, Any]:
    """워크스페이스·워크플로 수만 센다. 워크플로 실행은 LLM 사용량이 들므로 부르지 않는다."""
    ws = client.list_workspaces()
    if not ws.get("success"):
        return {"ok": False, "status": "failed", "workspaces": None}
    flows = [w for space in ws.get("data") or [] for w in (client.list_workflows(workspace_id=space.get("id")).get("workflows") or [])]
    return {"ok": True, "status": "ok", "workspaces": len(ws.get("data") or []), "workflows": len(flows),
            "deployed": sum(1 for w in flows if w.get("isDeployed")), "executed": False}


def _sync_appsmith(client: Any) -> dict[str, Any]:
    """서버 상태와 API 접근 가능 여부만 본다(앱 목록 API 는 SSO 세션이 있어야 JSON 을 준다)."""
    ok = client.check_health().get("status") == "healthy"
    api = str(client.list_applications().get("status"))
    return {"ok": ok, "status": "ok" if ok else "failed", "api": "ok" if api == "success" else "sso_required" if api == "partial" else api}


# ---------------------------------------------------------------- 실행

def _step(tool: str, fn: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    """도구 한 개의 작업. 예외는 integrations.call 이 유형만 남기고 삼킨다."""
    res = integrations.call(tool, lambda: {"detail": fn()})     # 감싸 두면 is_ok 가 안쪽 status 를 실패로 읽지 않는다
    if not res.ok or not isinstance(res.value, Mapping):
        return {"ok": False, "status": "failed", "error": res.error or "결과 없음"}
    return dict(res.value["detail"])


def run(db: Optional[str | Path] = None, *, loader: Callable[[str], Any] = integrations.load_client,
        sink_factory: Callable[[], Optional[sink.EsSink]] = sink.EsSink.from_env, bundle: Optional[Mapping[str, Any]] = None,
        today: Optional[str] = None, backtest_path: Optional[str | Path] = None, provision: bool = False,
        api_base: str = PUBLIC_API, now: Optional[datetime] = None) -> dict[str, Any]:
    """도구별 결과 요약을 돌려준다. 어떤 도구가 실패해도 예외를 올리지 않는다.

    반환: {"as_of", "origin", "tools": {도구: {"ok", "status", ...}}, "ok": [...], "skipped": [...], "failed": [...]}
    status 는 ok / skipped(할 일이 없거나 설정이 없음) / missing(원격 리소스가 없음) / failed 중 하나다.
    """
    error = None
    if bundle is None:
        try:
            bundle = snapshot(db, today=today, backtest_path=backtest_path) if db is not None else None
        except Exception as e:                          # DB 가 깨져 있어도 상태 점검은 계속한다
            error = type(e).__name__
    if bundle is None:
        bundle = {"as_of": today or datetime.now(KST).date().isoformat(), "origin": "none", "forecasts": [], "indicators": [], "backtest": None}
    as_of = str(bundle["as_of"])
    tools = {
        "elastic": _step("elastic", lambda: _sync_elastic(db, as_of, sink_factory(), backtest_path)),
        "grafana": _step("grafana", lambda: _sync_grafana(loader("grafana"), bundle, provision, now)),
        "n8n": _step("n8n", lambda: _sync_n8n(loader("n8n"), provision, api_base)),
        "airbyte": _step("airbyte", lambda: _sync_airbyte(loader("airbyte"))),
        "superset": _step("superset", lambda: _sync_superset(loader("superset"))),
        "sim": _step("sim", lambda: _sync_sim(loader("sim"))),
        "appsmith": _step("appsmith", lambda: _sync_appsmith(loader("appsmith"))),
    }
    out: dict[str, Any] = {"as_of": as_of, "origin": bundle.get("origin"), "tools": tools,
                           "ok": [t for t, r in tools.items() if r.get("ok")],
                           "skipped": [t for t, r in tools.items() if r.get("status") == "skipped"],
                           "failed": [t for t, r in tools.items() if not r.get("ok") and r.get("status") != "skipped"]}
    if error:
        out["snapshot_error"] = error
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="7대 개발지원도구 일일 동기화")
    ap.add_argument("--db", default=os.getenv("MACRO_DB_PATH") or str(ROOT / "data" / "macro.sqlite3"))
    ap.add_argument("--from-api", nargs="?", const=PUBLIC_API, default=None, metavar="URL",
                    help="DB 대신 운영 공개 API 의 값을 싣는다(주소를 생략하면 운영 주소)")
    ap.add_argument("--provision", action="store_true", help="없는 원격 리소스(Grafana 대시보드·데이터 소스, n8n 감시 워크플로)를 만든다")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    bundle = None
    if args.from_api:
        try:
            bundle = snapshot_from_api(args.from_api)
        except (requests.RequestException, RuntimeError, ValueError, KeyError) as e:
            print(f"! 공개 API 조회 실패({type(e).__name__}). 값 갱신 없이 상태만 점검한다")
            bundle = {"as_of": datetime.now(KST).date().isoformat(), "origin": "none", "forecasts": [], "indicators": [], "backtest": None}
    out = run(None if args.from_api else args.db, bundle=bundle, provision=args.provision,
              api_base=args.from_api or PUBLIC_API)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
