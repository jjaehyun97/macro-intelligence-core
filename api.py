"""REST API `/v1/...` (tasks 8.3). 읽기 전용 조회 + 인증된 실행 훅 1개.

    uvicorn macro.api:app --host 127.0.0.1 --port 8000

환경변수
- MACRO_DB_PATH         : SQLite 경로(기본 data/macro.sqlite3)
- MACRO_CORS_ORIGINS    : 허용할 웹 출처(쉼표 구분). 없으면 CORS 헤더를 내지 않는다
- MACRO_WEBHOOK_SECRET  : n8n 등이 파이프라인을 깨울 때 쓰는 공유 시크릿. 없으면 실행 훅은 503
- MACRO_RATE_LIMIT      : IP 당 분당 요청 수(기본 120). 운영에서는 Nginx limit_req 와 함께 쓴다
- MACRO_ASK_RATE_LIMIT  : `/v1/ask` 의 IP 당 분당 요청 수(기본 10)
- MACRO_ASK_DAILY_SESSION / MACRO_ASK_DAILY_IP / MACRO_ASK_DAILY_TOTAL : 질의응답 일일 상한(기본 50 / 200 / 5000)
- MACRO_GROUNDING_DAILY : 웹 검색 보조(유료 호출)의 일일 상한(기본 100)
- MACRO_GROUNDING_URL / MACRO_GROUNDING_SECRET : 웹 검색 보조 브리지. 없으면 기능이 꺼진다(grounding.py)
- MACRO_REFRESH_COOLDOWN : `/v1/refresh` 가 수집을 다시 돌리는 최소 간격(초, 기본 600)
- MACRO_REFRESH_DAILY   : `/v1/refresh` 가 하루(KST)에 수집을 다시 돌리는 횟수 상한(기본 6, 개발자가 정한 값). 넘으면 429
- MACRO_API_DOCS        : `0`(또는 false·off·no)이면 `/v1/docs`·`/v1/openapi.json`·`/redoc` 을 끈다. 없으면 켜 둔다(기본)

공식 예측: 그날의 예측 기록은 실행 훅(`/v1/hooks/run`, 시크릿 필요)만 저장한다. 누구나 누를 수 있는 `/v1/refresh` 는
지표·뉴스·정책 발표만 다시 수집하고 예측·진단(LLM)은 돌리지 않는다. 그래서 모든 응답의 예측은 저장된 기록 하나에서 나온다.

보안: 모든 조회는 매개변수 바인딩을 쓰고, 식별자는 카탈로그·형식 검사로 제한한다.
오류 응답에는 내부 경로·예외 메시지를 넣지 않는다.
"""
from __future__ import annotations

import hmac
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import sqlite3

from . import (catalog, diagnosis, grounding, guard, integrations, learning, meetings, newsfeed, pipeline, policyfeed,
               realviews, report, sink, toolsync, views)
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
KST = timezone(timedelta(hours=9))
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class RateLimiter:
    """IP 별 고정 창(1분) 요청 수 제한. 프로세스 메모리에만 둔다(단일 인스턴스 전제)."""

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.per_minute, self.clock = per_minute, clock
        self.hits: dict[str, tuple[int, int]] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        window = int(self.clock() // 60)
        with self.lock:
            if len(self.hits) > 10_000:           # 메모리 보호
                self.hits = {k: v for k, v in self.hits.items() if v[0] == window}
            start, count = self.hits.get(key, (window, 0))
            if start != window:
                start, count = window, 0
            self.hits[key] = (start, count + 1)
            return count + 1 <= self.per_minute


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=report.MAX_QUESTION)
    web: bool = False          # 웹 검색 보조 근거를 함께 요청(유료 호출이라 별도 상한)


class ReportBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=report.MAX_QUESTION)
    reason: str = Field(..., min_length=1, max_length=500)
    forecast_id: Optional[str] = Field(None, max_length=80, pattern=r"^[A-Za-z0-9_.:\-]+$")


DAILY_DEFAULTS = {"session": 50, "ip": 200, "total": 5000, "grounding": 100}
_DAILY_ENV = {"session": "MACRO_ASK_DAILY_SESSION", "ip": "MACRO_ASK_DAILY_IP", "total": "MACRO_ASK_DAILY_TOTAL",
              "grounding": "MACRO_GROUNDING_DAILY"}
_UNSET: Any = object()
REFRESH_DAILY_DEFAULT = 6      # '지금 새로 조회'가 하루에 수집을 다시 돌리는 횟수 상한. 공식 기준이 아니라 개발자가 정한 값이다
DOCS_ENV = "MACRO_API_DOCS"


def docs_enabled() -> bool:
    """API 문서 경로(/v1/docs, /v1/openapi.json, /redoc)를 열어 둘지. 환경변수가 0·false·off·no 일 때만 끈다."""
    return guard.env_str(DOCS_ENV, "1").lower() not in ("0", "false", "off", "no")


def create_app(*, db_path: Optional[str | Path] = None, backtest_path: Optional[str | Path] = None,
               webhook_secret: Optional[str] = None, rate_limit: Optional[int] = None,
               ask_rate_limit: Optional[int] = None, cors_origins: Optional[list[str]] = None, runner: Optional[Callable[[], dict[str, Any]]] = None,
               today: Callable[[], str] = lambda: datetime.now(KST).date().isoformat(),
               daily_limits: Optional[dict[str, int]] = None,
               grounder: Any = _UNSET, breaker: Optional[guard.CircuitBreaker] = None,
               refresh_cooldown: Optional[int] = None, clock: Callable[[], float] = time.monotonic,
               spawn: Optional[Callable[[Callable[[], None]], None]] = None,
               refresh_runner: Optional[Callable[[], Any]] = None, refresh_daily: Optional[int] = None,
               now: Callable[[], datetime] = lambda: datetime.now(KST), api_docs: Optional[bool] = None) -> FastAPI:
    """runner 는 실행 훅(공식 일일 실행: 수집 → 예측 저장 → 진단 → 학습)이, refresh_runner 는 '지금 새로 조회'(수집만)가 쓴다.
    둘은 서로 대신하지 않는다. refresh_runner 가 없으면 새로 조회는 아무것도 돌리지 않고 저장된 최신 결과만 준다."""
    guard.install_log_masking()
    limits = {k: (daily_limits or {}).get(k) or guard.env_int(_DAILY_ENV[k], v) for k, v in DAILY_DEFAULTS.items()}
    ground = grounding.make_client() if grounder is _UNSET else grounder
    ground_breaker = breaker or guard.CircuitBreaker()
    db = Path(db_path or os.getenv("MACRO_DB_PATH") or ROOT / "data" / "macro.sqlite3")
    bt_path = Path(backtest_path or ROOT / "data" / "backtest" / "backtest_BOK.json")
    secret = (webhook_secret if webhook_secret is not None else os.getenv("MACRO_WEBHOOK_SECRET", "")).strip()
    limiter = RateLimiter(rate_limit or int(os.getenv("MACRO_RATE_LIMIT", "120")))
    ask_limiter = RateLimiter(ask_rate_limit or int(os.getenv("MACRO_ASK_RATE_LIMIT", "10")))
    origins = cors_origins if cors_origins is not None else [
        o.strip() for o in os.getenv("MACRO_CORS_ORIGINS", "").split(",") if o.strip()]

    if api_docs if api_docs is not None else docs_enabled():
        app = FastAPI(title="Macro Intelligence API", version="1.0", docs_url="/v1/docs", openapi_url="/v1/openapi.json")
    else:          # 문서 경로를 모두 끈다(openapi 가 없으면 /v1/docs·/redoc 도 생기지 않는다)
        app = FastAPI(title="Macro Intelligence API", version="1.0", docs_url=None, redoc_url=None, openapi_url=None)
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-Macro-Secret", "X-Session-Id"])
    usage = guard.UsageCounter(db)
    cooldown = refresh_cooldown if refresh_cooldown is not None else guard.env_int("MACRO_REFRESH_COOLDOWN", 600)
    refresh_cap = refresh_daily if refresh_daily is not None else guard.env_int("MACRO_REFRESH_DAILY", REFRESH_DAILY_DEFAULT)
    refresh_state: dict[str, Any] = {"at": None, "running": False, "reason": None, "finished": None}
    refresh_lock = threading.Lock()

    def audit(event: str, ref: Optional[str], detail: dict[str, Any]) -> None:
        """감사 기록 실패가 응답을 막지 않게 한다."""
        try:
            sink.audit(db, at=datetime.now(KST).isoformat(timespec="seconds"), event=event, ref=ref, detail=detail)
        except sqlite3.Error:
            pass

    @app.middleware("http")
    async def http_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            return JSONResponse({"error": "rate_limited", "message": "요청이 너무 많습니다. 잠시 후 다시 시도하세요."},
                                status_code=429, headers={"Retry-After": "60"})
        try:
            response = await call_next(request)
        except Exception:
            return JSONResponse({"error": "internal", "message": "요청을 처리하지 못했습니다."}, status_code=500)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store" if request.method != "GET" else "public, max-age=60"
        return response

    def obs() -> ObservationStore:
        return ObservationStore(db)

    def docs() -> meetings.DocStore:
        return meetings.DocStore(db)

    def latest() -> dict[str, Any]:
        """저장된 최신 예측(공식 기록). 모든 응답이 이 기록 하나에서 확률을 읽는다."""
        recs = pipeline.latest_records(db, limit=1)
        if not recs:
            raise HTTPException(503, detail={"error": "no_forecast", "message": "아직 생성된 예측이 없습니다."})
        return recs[0]

    def stale(record: dict[str, Any]) -> bool:
        return record["inputs_vintage"] < (datetime.fromisoformat(today()) - timedelta(days=3)).date().isoformat()

    def week_ago(record: dict[str, Any]) -> Optional[dict[str, Any]]:
        cut = (datetime.fromisoformat(record["inputs_vintage"]) - timedelta(days=6)).date().isoformat()
        older = pipeline.latest_records(db, limit=1, before=cut)
        return older[0] if older else None

    def current_alerts(record: dict[str, Any]) -> list[dict[str, Any]]:
        prev = pipeline.latest_records(db, limit=1, before=record["inputs_vintage"])
        return pipeline.alerts(record, prev[0] if prev else None)

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        recs = pipeline.latest_records(db, limit=1)
        rec = recs[0] if recs else None
        return {"status": "ok" if rec and not stale(rec) else "stale" if rec else "empty",
                "latest_vintage": rec and rec["inputs_vintage"], "latest_run": rec and rec["run_id"],
                "data_source": rec["data_source"] if rec else None, "model_version": rec and rec["model_version"]}

    @app.get("/v1/health/tools")
    def health_tools() -> dict[str, Any]:
        """7대 지원 도구 상태. 도구가 죽어 있어도 이 API 는 200 을 준다(코어 비종속).
        누구나 볼 수 있는 경로라 도구마다 되는지(ok)와 상태(ok|error)만 낸다. 실패 사유(예외 이름 등)는 서버 로그에만 남는다."""
        return {"tools": {name: {"ok": bool(t.get("ok")), "status": "ok" if t.get("ok") else "error"}
                          for name, t in integrations.health().items()}}

    @app.get("/v1/forecasts/latest")
    def forecast_latest() -> dict[str, Any]:
        rec = latest()
        return {**{k: v for k, v in rec.items() if k != "inputs"}, "stale": stale(rec), "disclaimers": views.DISCLAIMERS,
                "official": True, "stored_at": rec.get("created_at")}

    @app.get("/v1/forecasts/history")
    def forecast_history(limit: int = Query(30, ge=1, le=200)) -> dict[str, Any]:
        """저장된 예측 이력. 저장된 기록이 곧 그날의 공식 예측이므로 official 은 항상 true 이고 stored_at 은 저장 시각이다."""
        keys = ("forecast_id", "meeting_date", "inputs_vintage", "created_at", "probs", "crisis_prob", "pressure_index",
                "signal_source", "model_version", "payload_hash")
        return {"items": [{**{k: r.get(k) for k in keys}, "official": True, "stored_at": r.get("created_at"),
                           "signal_source_label": views.SIGNAL_SOURCE_LABELS.get(str(r.get("signal_source")))}
                          for r in pipeline.latest_records(db, limit=limit)]}

    @app.get("/v1/agents/latest")
    def agents_latest() -> dict[str, Any]:
        rec = latest()
        return {"asOf": rec["inputs_vintage"], "pressureIndex": rec["pressure_index"],
                "signalQuality": rec["signal_quality"], "agents": views.agent_cards(rec, obs())}

    @app.get("/v1/alerts")
    def alerts() -> dict[str, Any]:
        rec = latest()
        return {"asOf": rec["inputs_vintage"], "alerts": current_alerts(rec)}

    @app.get("/v1/indicators")
    def indicators(agent: Optional[str] = Query(None)) -> dict[str, Any]:
        if agent is not None and agent not in catalog.AGENTS:
            raise HTTPException(400, detail={"error": "bad_agent", "message": "알 수 없는 agent 입니다."})
        return {"asOf": today(), "items": views.indicator_list(obs(), today(), agent)}

    @app.get("/v1/indicators/{indicator_id}/series")
    def series(indicator_id: str, limit: int = Query(120, ge=1, le=2000), as_of: Optional[str] = Query(None)) -> dict[str, Any]:
        cat = catalog.load()
        if indicator_id not in cat:
            raise HTTPException(404, detail={"error": "unknown_indicator", "message": "카탈로그에 없는 지표입니다."})
        if as_of is not None and not _DATE.match(as_of):
            raise HTTPException(400, detail={"error": "bad_date", "message": "as_of 는 YYYY-MM-DD 형식입니다."})
        rows = obs().get_as_of(indicator_id, as_of or today())[-limit:]
        ind = cat[indicator_id]
        return {"id": ind.id, "name": ind.name, "unit": ind.unit, "cycle": ind.cycle, "source": ind.source,
                "points": [{"period": r["period"], "value": r["value"], "vintage": r["vintage"]} for r in rows]}

    @app.get("/v1/meetings")
    def meeting_list() -> dict[str, Any]:
        return {"items": views.meeting_history(obs(), docs(), today()),
                "next": pipeline.next_meeting(docs(), today())}

    @app.get("/v1/documents/search")
    def search(q: str = Query(..., min_length=1, max_length=100), limit: int = Query(5, ge=1, le=20)) -> dict[str, Any]:
        return {"query": q, "items": docs().search(q, as_of=(datetime.fromisoformat(today()) + timedelta(days=1)).date().isoformat(),
                                                   limit=limit)}

    @app.get("/v1/backtest/summary")
    def backtest_summary() -> dict[str, Any]:
        view = views.backtest_view(views.load_backtest(bt_path))
        if view is None:
            raise HTTPException(503, detail={"error": "no_backtest", "message": "백테스트 결과가 아직 없습니다."})
        return view

    def news_items() -> list[dict[str, Any]]:
        start = (datetime.fromisoformat(today()) - timedelta(days=45)).date().isoformat()
        try:
            return newsfeed.NewsStore(db).items(start=start)
        except sqlite3.Error:
            return []

    def policy_items() -> list[dict[str, Any]]:
        start = (datetime.fromisoformat(today()) - timedelta(days=60)).date().isoformat()
        try:
            return policyfeed.PolicyStore(db).items(start=start)
        except sqlite3.Error:
            return []

    real_cache: dict[str, Any] = {"key": None, "value": None}

    def real_bundle(rec: dict[str, Any]) -> Optional[dict[str, Any]]:
        """실제 지표 묶음 + 저장된 진단 + 자기개선 요약. 같은 날·같은 예측이고 그 사이 새 관측값도 운영 버전 변경(승격·롤백)도
        없으면 다시 계산하지 않는다. 실패하면 None(화면은 예시로 남는다). 진단과 자기개선 요약은 매번 저장된 최신 것을 읽는다."""
        key = (today(), rec.get("forecast_id"), rec.get("created_at"), observation_stamp(db), version_stamp(db))
        if real_cache["key"] != key:
            try:
                real = build_real(db, today())
            except (sqlite3.Error, ValueError, KeyError):
                real = None
            real_cache.update(key=key, value=real)
        real = real_cache["value"]
        if real is None:
            return None
        try:      # 인용한 모형 확률이 그날 저장된 예측과 다른 진단은 내보내지 않는다(diagnosis.latest_view)
            diag = diagnosis.latest_view(db, today())
        except sqlite3.Error:
            diag = None
        return {**real, "diagnosis": diag, "learning": learning_view(db, today()), "policy": policy_view(db, today())}

    def dashboard_of(rec: dict[str, Any]) -> dict[str, Any]:
        out = views.dashboard(rec, obs=obs(), week_ago=week_ago(rec), alerts=current_alerts(rec),
                              backtest=views.load_backtest(bt_path), docs=docs(), news=news_items(), today=today(),
                              policies=policy_items(), real=real_bundle(rec))
        return {**out, "stale": stale(rec)}

    @app.get("/v1/dashboard/KR")
    def dashboard() -> dict[str, Any]:
        return dashboard_of(latest())

    @app.get("/v1/news")
    def news(days: int = Query(30, ge=1, le=90)) -> dict[str, Any]:
        """날짜별 뉴스 근거(제목·링크·매체). 본문은 저장하지 않는다."""
        start = (datetime.fromisoformat(today()) - timedelta(days=days)).date().isoformat()
        try:
            items = newsfeed.NewsStore(db).items(start=start, limit=1000)
        except sqlite3.Error:
            items = []
        return {"days": newsfeed.by_date(items), "count": len(items)}

    def _utc_now() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _refresh_used() -> int:
        """오늘(KST) 새로 조회가 수집을 다시 돌린 횟수. 세지 못하면 상한에 닿은 것으로 본다(장애로 한도가 풀리지 않게)."""
        try:
            return usage.count(today(), "refresh", "all")
        except sqlite3.Error:
            return refresh_cap

    def _refresh_limits() -> dict[str, Any]:
        """다음에 다시 돌릴 수 있을 때까지 남은 시간. 간격(cooldown)과 일일 상한을 함께 본다.
        상한에 닿았으면 다음 날 0시(KST)까지 기다려야 한다. 잠금을 쥔 채로 부른다."""
        used = _refresh_used()
        wait = 0 if refresh_state["at"] is None else max(0, int(cooldown - (clock() - refresh_state["at"])))
        if used >= refresh_cap:
            midnight = datetime.fromisoformat(today()).replace(tzinfo=KST) + timedelta(days=1)
            wait = max(wait, 1, int((midnight - now()).total_seconds()))
        at = (now() + timedelta(seconds=wait)).astimezone(KST).isoformat(timespec="seconds") if wait else None
        return {"retryAfterSec": wait, "nextAllowedAt": at, "dailyLimit": refresh_cap, "dailyUsed": used}

    def _refresh_work() -> None:
        """수집 1회. 잠금 밖에서 돌고 끝난 뒤에만 상태를 바꾼다. 예외는 밖으로 내보내지 않는다."""
        summary, reason = None, "run_failed"
        try:
            summary, reason = refresh_runner(), "ok"      # type: ignore[misc]
        except Exception:
            pass
        with refresh_lock:
            refresh_state.update(running=False, reason=reason, finished=_utc_now())
        if reason == "ok":
            collected = summary.get("collected") if isinstance(summary, dict) else None
            audit("refresh", None, {"scope": "collect", **({"collected": collected} if isinstance(collected, dict) else {})})

    @app.post("/v1/refresh")
    def refresh() -> dict[str, Any]:
        """화면의 '지금 새로 조회' 버튼. 지표·뉴스·정책 발표를 다시 수집하게 하고 화면 묶음을 준다.

        예측은 다시 만들지 않는다. 응답의 예측은 언제나 저장된 공식 기록이다(그날의 예측 자리는 실행 훅만 채운다).
        누구나 누를 수 있으므로 전체 공용 간격(cooldown)과 일일 상한을 함께 둔다.
        - 간격 안에 다시 오면 돌리지 않고 최신 결과를 준다(200, reason=cooldown).
        - 간격은 지났는데 오늘 상한을 다 썼으면 429 와 다음 가능 시각(retryAfterSec, nextAllowedAt, Retry-After 헤더)을 준다.
        spawn 이 있으면(운영) 실행을 백그라운드로 넘기고 바로 답한다(reason=started, running=true).
        화면은 GET /v1/refresh/status 로 끝났는지 본 뒤 GET /v1/dashboard/KR 을 다시 읽는다.
        spawn 이 없으면 끝날 때까지 기다렸다가 결과를 준다(reason=ok|run_failed).
        실행기가 없거나 실패해도 저장된 최신 예측으로 응답한다(refreshed=false).
        """
        start, reason, limited = False, "cooldown", None
        with refresh_lock:
            tick = clock()
            if refresh_runner is None:
                reason = "runner_unavailable"
            elif refresh_state["running"]:
                reason = "running"
            elif refresh_state["at"] is None or tick - refresh_state["at"] >= cooldown:
                if _refresh_used() < refresh_cap:
                    try:                                 # 먼저 세고 돌린다. 실패한 실행도 횟수에 든다
                        start = usage.hit(today(), "refresh", "all", refresh_cap)
                    except sqlite3.Error:
                        start = False                    # 세지 못하면 돌리지 않는다(장애로 한도가 풀리지 않게)
                if start:
                    refresh_state["at"] = tick           # 실패해도 간격을 지킨다(연속 재시도로 외부 API 를 두드리지 않게)
                    refresh_state["running"] = True
                else:
                    limited = _refresh_limits()
        if limited is not None:
            limited["retryAfterSec"] = max(1, limited["retryAfterSec"])
            raise HTTPException(429, headers={"Retry-After": str(limited["retryAfterSec"])}, detail={
                "error": "refresh_daily_limit", "message": "오늘 새로 조회 횟수가 한도에 도달했습니다. 내일 다시 이용해 주세요.", **limited})
        if start:
            (spawn or (lambda work: work()))(_refresh_work)
        with refresh_lock:
            running = bool(refresh_state["running"])
            if start:
                reason = "started" if running else refresh_state["reason"]
            limits = _refresh_limits()
        return {**dashboard_of(latest()), "refresh": {"refreshed": start and reason == "ok", "reason": reason, "running": running,
                                                     "servedAt": _utc_now(), "scope": "collect", **limits}}

    @app.get("/v1/refresh/status")
    def refresh_status() -> dict[str, Any]:
        """백그라운드 새로 조회가 끝났는지. lastReason 은 마지막 실행 결과(ok|run_failed), 없으면 null."""
        with refresh_lock:
            return {"running": bool(refresh_state["running"]), "lastReason": refresh_state["reason"],
                    "finishedAt": refresh_state["finished"], **_refresh_limits()}

    @app.get("/v1/reports/latest")
    def report_latest() -> dict[str, Any]:
        """최신 예측의 리포트(결정론적 본문 + 출력 검증 결과 + 면책 고지)."""
        rec = latest()
        return {**report.build_report(rec, backtest=views.backtest_view(views.load_backtest(bt_path))), "stale": stale(rec)}

    @app.post("/v1/ask")
    def ask(body: AskBody, request: Request, x_session_id: Optional[str] = Header(None)) -> dict[str, Any]:
        """근거 기반 질의응답. 본문은 LLM 을 부르지 않는다. 남용을 막으려 분당·일일 한도를 둔다.

        순서: 분당 한도 -> 일일 한도(전체 -> IP -> 세션) -> 답변 -> (요청 시) 웹 검색 보조 -> 감사 기록."""
        client = request.client.host if request.client else "unknown"
        if not ask_limiter.allow(client):
            raise HTTPException(429, detail={"error": "rate_limited", "message": "질문이 너무 많습니다. 잠시 후 다시 시도하세요."})
        day, sess = today(), guard.session_key(x_session_id)
        # 전체 상한을 넘으면 질의응답만 멈춘다(조회 API 는 계속 동작)
        if not usage.hit(day, "total", "all", limits["total"]):
            raise HTTPException(503, detail={"error": "ask_paused", "message": "오늘 질의응답 사용량이 한도에 도달했습니다. 내일 다시 이용해 주세요."})
        if not usage.hit(day, "ip", guard.ip_key(client), limits["ip"]) or (
                sess is not None and not usage.hit(day, "session", sess, limits["session"])):
            raise HTTPException(429, detail={"error": "daily_limit", "message": "오늘 질문 한도에 도달했습니다. 내일 다시 이용해 주세요."})
        rec = latest()
        try:
            out = report.answer(body.question, rec, backtest=views.backtest_view(views.load_backtest(bt_path)),
                                search=lambda q: docs().search(q, as_of=rec["inputs_vintage"], limit=3),
                                recent_search=lambda q: docs().search(q, as_of=rec["inputs_vintage"], limit=3, recent=True))
        except ValueError:
            raise HTTPException(422, detail={"error": "bad_question", "message": "질문 형식이 올바르지 않습니다."}) from None

        signals = guard.injection_signals(out["question"])
        web, web_status = None, "not_requested"
        if body.web:
            if ground is None:
                web_status = "off"
            elif out["intent"] == "advice" or signals:
                web_status = "blocked"        # 투자 권유 질문·인젝션 시도는 외부 모델로 보내지 않는다
            elif not ground_breaker.allow():
                web_status = "paused"
            elif not usage.hit(day, "grounding", "all", limits["grounding"]):
                web_status = "limit"
            else:
                web = ground(out["question"])
                ground_breaker.record(web is not None)
                web_status = "ok" if web is not None else "unavailable"
        audit("ask", rec["forecast_id"], {"question": guard.mask(out["question"]), "intent": out["intent"],
                                          "refused_advice": out["refused_advice"], "injection": signals,
                                          "out_of_scope": out["intent"] == "search", "web": web_status, "session": sess})
        return {**out, "stale": stale(rec), "grounding": web, "grounding_status": web_status}

    @app.post("/v1/ask/report")
    def ask_report(body: ReportBody, request: Request) -> dict[str, Any]:
        """답변 신고. 검토 큐(answer_reports)에 마스킹해서 쌓는다."""
        client = request.client.host if request.client else "unknown"
        if not ask_limiter.allow(client):
            raise HTTPException(429, detail={"error": "rate_limited", "message": "요청이 너무 많습니다. 잠시 후 다시 시도하세요."})
        try:
            question, reason = report.clean_question(body.question), report.clean_question(body.reason[:report.MAX_QUESTION])
        except ValueError:
            raise HTTPException(422, detail={"error": "bad_report", "message": "신고 형식이 올바르지 않습니다."}) from None
        at = datetime.now(KST).isoformat(timespec="seconds")
        rid = usage.add_report(at=at, forecast_id=body.forecast_id, question=question, reason=reason)
        audit("ask_report", body.forecast_id, {"report_id": rid})
        return {"received": True, "report_id": rid}

    @app.post("/v1/hooks/run")
    def hook_run(x_macro_secret: Optional[str] = Header(None)) -> dict[str, Any]:
        """스케줄러(cron·n8n)가 수집·예측을 깨우는 훅. 공유 시크릿이 맞아야 한다(LLM 비용 보호).
        그날의 공식 예측을 저장하는 유일한 API 경로다. 응답의 probs 는 언제나 저장된 기록의 값이다
        (오늘 기록이 이미 있으면 다시 만들지 않고 stored=false 로 그 기록을 준다)."""
        if not secret:
            raise HTTPException(503, detail={"error": "hook_disabled", "message": "실행 훅이 설정되지 않았습니다."})
        if not x_macro_secret or not hmac.compare_digest(x_macro_secret.encode(), secret.encode()):
            raise HTTPException(401, detail={"error": "unauthorized", "message": "인증에 실패했습니다."})
        if runner is None:
            raise HTTPException(503, detail={"error": "hook_disabled", "message": "실행기가 연결되지 않았습니다."})
        out = runner()
        rec = out["record"]
        return {"forecast_id": rec["forecast_id"], "stored": out["stored"], "probs": rec["probs"],
                "alerts": out["alerts"], "signal_source": rec["signal_source"],
                "official": bool(out.get("official", True)), "stored_at": rec.get("created_at"),
                **({"after": out["after"]} if "after" in out else {})}       # 진단·학습 주기·도구 동기화 요약(일일 로그용)

    return app


DIAGNOSIS_TRIES = 2
DIAGNOSIS_TIMEOUT = 180.0      # 진단은 입력·출력이 길어 에이전트 호출(60초)보다 오래 걸린다


def build_real(db: str | Path, today: str) -> dict[str, Any]:
    """수집 지표로 만든 실데이터 묶음(세계·자산시장·가계·스트레스·직업군·기준선·전파 경로·시나리오).
    기준선은 자기개선 루프가 등록한 운영 설정을 쓴다(없으면 기본 설정). 점수로 고른 설정이면 그 선택일도 함께 넘긴다."""
    docs = meetings.DocStore(db)
    dates = [m["meeting_date"] for m in docs.meetings(end=today)]
    upcoming = [m["meeting_date"] for m in docs.meetings(start=today)]       # 앞으로의 금통위(세계 현황의 다음 회의일)
    try:
        configs, selections = learning.active_configs(db), learning.active_selections(db)
    except (sqlite3.Error, ValueError, KeyError, TypeError):
        configs, selections = {}, {}
    return realviews.build(ObservationStore(db), today, dates, configs=configs, selections=selections, upcoming=upcoming)


def policy_view(db: str | Path, today: str) -> Optional[dict[str, Any]]:
    """정책 발표 묶음(real.policy): 한국은행 결정문의 전망 수정폭과 최근 결정문·FOMC 성명의 본문 발췌.
    저장된 발표를 읽기만 한다. 읽지 못하거나 실을 것이 없으면 None(다른 묶음은 그대로 나간다)."""
    start = (datetime.fromisoformat(today) - timedelta(days=realviews.POLICY_WINDOW_DAYS)).date().isoformat()
    try:
        return realviews.policy(policyfeed.PolicyStore(db).items(start=start), today)
    except (sqlite3.Error, ValueError, KeyError, TypeError):
        return None


def learning_view(db: str | Path, today: str) -> Optional[dict[str, Any]]:
    """자기개선 루프 요약(real.learning). 주기 기록이 없거나 읽지 못하면 None(다른 묶음은 그대로 나간다)."""
    try:
        return learning.build_learning(db, today)
    except Exception as e:
        logging.getLogger(__name__).warning("자기개선 요약 실패(%s)", type(e).__name__)
        return None


def _last_row(db: str | Path, sql: str) -> Optional[int]:
    """추가 전용 표의 마지막 행 번호. 파일이나 표가 없으면 None."""
    if not Path(db).is_file():          # sqlite3.connect 는 없는 파일을 새로 만든다. 여기서는 만들지 않는다
        return None
    try:
        conn = sqlite3.connect(db)
        try:
            return conn.execute(sql).fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return None


def observation_stamp(db: str | Path) -> Optional[int]:
    """관측값 표의 마지막 행 번호. 관측값은 추가만 되므로 이 값이 바뀌면 새 값이 들어온 것이다(화면 묶음 캐시 갱신 기준)."""
    return _last_row(db, "SELECT MAX(rowid) FROM observations")


def version_stamp(db: str | Path) -> Optional[int]:
    """모형 버전 표의 마지막 행 번호. 승격·롤백은 행을 덧붙이므로 이 값이 바뀌면 운영 설정이 바뀐 것이다.
    화면 묶음 캐시가 옛 설정의 기준선을 계속 보여 주지 않게 캐시 키에 넣는다. 표가 아직 없으면 None."""
    return _last_row(db, "SELECT MAX(id) FROM model_versions")


TOOLSYNC_ENV = "MACRO_TOOLSYNC"      # "1" 일 때만 일일 실행 뒤에 지원 도구 동기화를 돈다


def toolsync_enabled() -> bool:
    """지원 도구 동기화를 일일 실행에 붙일지. 도구 클라이언트와 자격증명이 있는 환경에서만 MACRO_TOOLSYNC=1 로 켠다.
    운영 서버에는 클라이언트가 없어, 켜 두면 도구 6개가 날마다 failed 로 남아 실제 장애와 구분할 수 없다."""
    return os.getenv(TOOLSYNC_ENV, "").strip() == "1"


def after_run(db: str | Path, today: str) -> dict[str, Any]:
    """예측 뒤에 붙는 두 작업: 자기개선 주기(채점 → 예측 기록 → 승격 판정)와 지원 도구 동기화.

    어느 쪽이 실패해도 예외를 올리지 않는다(예측 응답은 그대로 나간다). 실패 사유는 예외 종류만 로그에 남기고,
    요약(건수·도구 이름)을 돌려준다. 승격된 계수·설정은 다음 예측부터 쓰인다.
    도구 동기화는 MACRO_TOOLSYNC=1 일 때만 돈다. 꺼져 있으면 부르지 않고 {"enabled": False} 를 싣는다."""
    log = logging.getLogger(__name__)
    out: dict[str, Any] = {"learning": None, "toolsync": None}
    try:
        res = learning.cycle(db, today)
        out["learning"] = {"skipped": bool(res.get("skipped")), "recorded": res["recorded"], "scored": res["scored"],
                           "promoted": [d["model"] for d in res["detail"]["decisions"] if d["action"] == "promote"],
                           "rolledBack": [d["model"] for d in res["detail"]["decisions"] if d["action"] == "rollback"],
                           "errors": res["detail"]["errors"]}
        if res["detail"]["errors"]:
            log.warning("학습 주기 일부 실패: %s", ", ".join(res["detail"]["errors"])[:300])
    except Exception as e:
        out["learning"] = {"error": type(e).__name__}
        log.warning("학습 주기 실패(%s)", type(e).__name__)
    if not toolsync_enabled():
        out["toolsync"] = {"enabled": False}
        return out
    try:
        res = toolsync.run(db, today=today)
        out["toolsync"] = {k: list(res.get(k) or []) for k in ("ok", "skipped", "failed")}
        if res.get("failed"):
            log.warning("도구 동기화 실패 도구: %s", ", ".join(res["failed"]))
    except Exception as e:
        out["toolsync"] = {"error": type(e).__name__}
        log.warning("도구 동기화 실패(%s)", type(e).__name__)
    return out


def write_diagnosis(db: str | Path, record: dict[str, Any], llm: Any, model: Optional[str], today: str) -> bool:
    """실제 지표·의결문·정책 발표로 정책 진단을 만들어 저장한다. 만들지 못하면 False(이전 진단이 남는다).
    record 는 그날 저장된 공식 예측이어야 한다(pipeline.run 의 record). 진단 문장의 모형 확률은 이 기록에서만 나온다."""
    if llm is None:
        return False
    try:
        docs = meetings.DocStore(db).latest_before(today)
        sections = meetings.statement_brief(docs[0]["body"])["sections"] if docs else {}
        statement = {k: sections[k] for k in ("decision", "outlook") if k in sections}
        start = (datetime.fromisoformat(today) - timedelta(days=30)).date().isoformat()
        # 한국은행 통계 보도자료(kind=stats)는 정책 발표가 아니라 뺀다(넣으면 제목 20건에서 정부 발표가 밀려난다)
        policies = [p for p in policyfeed.PolicyStore(db).items(start=start) if p.get("area") and p.get("kind") != "stats"][:20]
        real = build_real(db, today)
    except (sqlite3.Error, ValueError, KeyError) as e:
        logging.getLogger(__name__).warning("정책 진단 준비 실패(%s)", type(e).__name__)
        return False
    for attempt in range(DIAGNOSIS_TRIES):          # LLM 호출 실패(시간 초과 등)는 한 번 더 해 본다
        try:
            diagnosis.run(db, real, record, llm, model=model, as_of=today, statement=statement, policies=policies)
            return True
        except diagnosis.DiagnosisError as e:        # 검증 탈락 사유는 응답 내용이 아니라 규칙 이름이라 기록해도 된다
            logging.getLogger(__name__).warning("정책 진단 검증 실패: %s", str(e)[:200])
            return False
        except RuntimeError as e:
            logging.getLogger(__name__).warning("정책 진단 LLM 호출 실패(%s, %d번째)", str(e)[:60], attempt + 1)
        except (sqlite3.Error, ValueError, KeyError) as e:
            logging.getLogger(__name__).warning("정책 진단 저장 실패(%s)", type(e).__name__)
            return False
    return False


NEXT_YEAR_FROM_MONTH = 11      # 이 달부터는 다음 해 금통위 일정도 함께 확인한다(개발자가 정한 값)


def meeting_years(today: Any) -> list[int]:
    """회의 일정을 받을 연도. 연말에는 다음 해 것도 본다: 올해 회의가 모두 끝나면 다음 회의는 다음 해 일정에 있고,
    한국은행이 그 일정을 올리는 날 바로 받아야 예측 대상 회의일과 '다음 회의'가 채워진다. 아직 안 올라왔으면 0건이다."""
    return [today.year] + ([today.year + 1] if today.month >= NEXT_YEAR_FROM_MONTH else [])


def collect_inputs(db: str | Path, today: Any) -> dict[str, int]:
    """지표 수집 -> 회의 일정 갱신 -> 뉴스 -> 정책 발표. 공식 일일 실행과 '지금 새로 조회'가 함께 쓴다.
    LLM 을 부르지 않고 예측 기록도 건드리지 않는다. 돌려주는 값은 지표 수집 건수(ok·total)다."""
    from . import collect
    res = collect.run(ObservationStore(db), start=None, today=today)
    meetings.sync(meetings.DocStore(db), meeting_years(today))
    try:
        newsfeed.sync(newsfeed.NewsStore(db))          # 뉴스가 실패해도 계속한다
    except (newsfeed.NewsError, sqlite3.Error):
        pass
    try:
        policyfeed.sync(policyfeed.PolicyStore(db))    # 정책 발표 목록. 실패해도 계속한다
    except sqlite3.Error:
        pass
    return {"ok": sum(1 for r in res if r.get("ok")), "total": len(res)}


def _db_path() -> Path:
    return Path(os.getenv("MACRO_DB_PATH") or ROOT / "data" / "macro.sqlite3")


def _default_runner() -> dict[str, Any]:
    """공식 일일 실행(실행 훅): 수집 -> 회의 일정 갱신 -> 예측 -> 정책 진단 -> 자기개선 주기
    -> (MACRO_TOOLSYNC=1 일 때만) 지원 도구 동기화. LLM 이 없으면 규칙 기반 신호로 돈다.

    그날의 공식 예측은 여기서만 저장된다. 오늘 기록이 이미 있으면 pipeline.run 이 그 기록을 그대로 돌려주므로,
    진단은 언제나 저장된 기록의 확률을 인용한다."""
    from .llm import make_llm
    db = _db_path()
    today = datetime.now(KST).date()
    collect_inputs(db, today)
    llm, model, _ = make_llm(None)
    out = pipeline.run(db, llm=llm, llm_model=model, workers=6)      # 에이전트 6개의 LLM 호출을 동시에
    diag_llm, diag_model, _ = make_llm(None)                            # 진단용: 같은 모델, 더 긴 제한 시간
    if diag_llm is not None and hasattr(diag_llm, "timeout"):
        diag_llm.timeout = DIAGNOSIS_TIMEOUT
    diagnosed = write_diagnosis(db, out["record"], diag_llm, diag_model, today.isoformat())   # 진단이 실패해도 예측 결과는 그대로 준다
    return {**out, "after": {"diagnosis": diagnosed, **after_run(db, today.isoformat())}}      # 학습 주기·도구 동기화도 마찬가지다


def _refresh_runner() -> dict[str, Any]:
    """화면의 '지금 새로 조회': 수집만 다시 한다. 예측·진단(LLM)·학습 주기는 돌리지 않는다.
    새 관측값이 들어오면 화면 묶음(real)은 다음 조회 때 다시 만들어진다(observation_stamp)."""
    return {"collected": collect_inputs(_db_path(), datetime.now(KST).date())}


def _spawn_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name="macro-refresh", daemon=True).start()


app = create_app(runner=_default_runner, refresh_runner=_refresh_runner, spawn=_spawn_thread)
