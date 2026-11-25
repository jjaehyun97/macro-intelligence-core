"""REST API `/v1/...` (tasks 8.3). 읽기 전용 조회 + 인증된 실행 훅 1개.

    uvicorn macro.api:app --host 127.0.0.1 --port 8000

환경변수
- MACRO_DB_PATH         : SQLite 경로(기본 data/macro.sqlite3)
- MACRO_CORS_ORIGINS    : 허용할 웹 출처(쉼표 구분). 없으면 CORS 헤더를 내지 않는다
- MACRO_WEBHOOK_SECRET  : n8n 등이 파이프라인을 깨울 때 쓰는 공유 시크릿. 없으면 실행 훅은 503
- MACRO_RATE_LIMIT      : IP 당 분당 요청 수(기본 120). 운영에서는 Nginx limit_req 와 함께 쓴다
- MACRO_ASK_RATE_LIMIT  : `/v1/ask` 의 IP 당 분당 요청 수(기본 10)

보안: 모든 조회는 매개변수 바인딩을 쓰고, 식별자는 카탈로그·형식 검사로 제한한다.
오류 응답에는 내부 경로·예외 메시지를 넣지 않는다.
"""
from __future__ import annotations

import hmac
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

from . import catalog, integrations, meetings, pipeline, report, views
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


def create_app(*, db_path: Optional[str | Path] = None, backtest_path: Optional[str | Path] = None,
               webhook_secret: Optional[str] = None, rate_limit: Optional[int] = None,
               ask_rate_limit: Optional[int] = None, cors_origins: Optional[list[str]] = None, runner: Optional[Callable[[], dict[str, Any]]] = None,
               today: Callable[[], str] = lambda: datetime.now(KST).date().isoformat()) -> FastAPI:
    db = Path(db_path or os.getenv("MACRO_DB_PATH") or ROOT / "data" / "macro.sqlite3")
    bt_path = Path(backtest_path or ROOT / "data" / "backtest" / "backtest_BOK.json")
    secret = (webhook_secret if webhook_secret is not None else os.getenv("MACRO_WEBHOOK_SECRET", "")).strip()
    limiter = RateLimiter(rate_limit or int(os.getenv("MACRO_RATE_LIMIT", "120")))
    ask_limiter = RateLimiter(ask_rate_limit or int(os.getenv("MACRO_ASK_RATE_LIMIT", "10")))
    origins = cors_origins if cors_origins is not None else [
        o.strip() for o in os.getenv("MACRO_CORS_ORIGINS", "").split(",") if o.strip()]

    app = FastAPI(title="Macro Intelligence API", version="1.0", docs_url="/v1/docs", openapi_url="/v1/openapi.json")
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-Macro-Secret"])

    @app.middleware("http")
    async def guard(request: Request, call_next):  # type: ignore[no-untyped-def]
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
        """7대 지원 도구 상태. 도구가 죽어 있어도 이 API 는 200 을 준다(코어 비종속)."""
        return {"tools": integrations.health()}

    @app.get("/v1/forecasts/latest")
    def forecast_latest() -> dict[str, Any]:
        rec = latest()
        return {**{k: v for k, v in rec.items() if k != "inputs"}, "stale": stale(rec), "disclaimers": views.DISCLAIMERS}

    @app.get("/v1/forecasts/history")
    def forecast_history(limit: int = Query(30, ge=1, le=200)) -> dict[str, Any]:
        keys = ("forecast_id", "meeting_date", "inputs_vintage", "created_at", "probs", "crisis_prob", "pressure_index",
                "signal_source", "model_version", "payload_hash")
        return {"items": [{k: r.get(k) for k in keys} for r in pipeline.latest_records(db, limit=limit)]}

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

    @app.get("/v1/dashboard/KR")
    def dashboard() -> dict[str, Any]:
        rec = latest()
        out = views.dashboard(rec, obs=obs(), week_ago=week_ago(rec), alerts=current_alerts(rec),
                              backtest=views.load_backtest(bt_path))
        return {**out, "stale": stale(rec)}

    @app.get("/v1/reports/latest")
    def report_latest() -> dict[str, Any]:
        """최신 예측의 리포트(결정론적 본문 + 출력 검증 결과 + 면책 고지)."""
        rec = latest()
        return {**report.build_report(rec, backtest=views.backtest_view(views.load_backtest(bt_path))), "stale": stale(rec)}

    @app.post("/v1/ask")
    def ask(body: AskBody, request: Request) -> dict[str, Any]:
        """근거 기반 질의응답. LLM 을 부르지 않으므로 비용이 들지 않지만, 남용을 막으려 별도 한도를 둔다."""
        client = request.client.host if request.client else "unknown"
        if not ask_limiter.allow(client):
            raise HTTPException(429, detail={"error": "rate_limited", "message": "질문이 너무 많습니다. 잠시 후 다시 시도하세요."})
        rec = latest()
        try:
            out = report.answer(body.question, rec, backtest=views.backtest_view(views.load_backtest(bt_path)),
                                search=lambda q: docs().search(q, as_of=rec["inputs_vintage"], limit=3))
        except ValueError:
            raise HTTPException(422, detail={"error": "bad_question", "message": "질문 형식이 올바르지 않습니다."}) from None
        return {**out, "stale": stale(rec)}

    @app.post("/v1/hooks/run")
    def hook_run(x_macro_secret: Optional[str] = Header(None)) -> dict[str, Any]:
        """스케줄러(n8n)가 수집·예측을 깨우는 훅. 공유 시크릿이 맞아야 한다(LLM 비용 보호)."""
        if not secret:
            raise HTTPException(503, detail={"error": "hook_disabled", "message": "실행 훅이 설정되지 않았습니다."})
        if not x_macro_secret or not hmac.compare_digest(x_macro_secret.encode(), secret.encode()):
            raise HTTPException(401, detail={"error": "unauthorized", "message": "인증에 실패했습니다."})
        if runner is None:
            raise HTTPException(503, detail={"error": "hook_disabled", "message": "실행기가 연결되지 않았습니다."})
        out = runner()
        rec = out["record"]
        return {"forecast_id": rec["forecast_id"], "stored": out["stored"], "probs": rec["probs"],
                "alerts": out["alerts"], "signal_source": rec["signal_source"]}

    return app


def _default_runner() -> dict[str, Any]:
    """수집 -> 회의 일정 갱신 -> 예측. LLM 이 없으면 규칙 기반 신호로 돈다."""
    from . import collect
    from .llm import make_llm
    db = Path(os.getenv("MACRO_DB_PATH") or ROOT / "data" / "macro.sqlite3")
    today = datetime.now(KST).date()
    collect.run(ObservationStore(db), start=None, today=today)
    meetings.sync(meetings.DocStore(db), [today.year])
    llm, model, _ = make_llm(None)
    return pipeline.run(db, llm=llm, llm_model=model)


app = create_app(runner=_default_runner)
