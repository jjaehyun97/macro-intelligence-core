import json
from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from macro import api, meetings, pipeline, views
from macro.store import ObservationStore

NOW = datetime(2026, 11, 24, 22, 0, tzinfo=timezone.utc)      # KST 2026-11-25
TODAY = "2026-11-25"


def seed(path, days=130):
    obs, docs = ObservationStore(path), meetings.DocStore(path)
    rows = []
    for i in range(days):
        d = (date(2026, 11, 24) - timedelta(days=i)).isoformat()
        rows += [("KR_BASE_RATE", d, 3.0), ("KR_MSB1Y", d, 3.6), ("KR_CD91", d, 3.4)]
    for i in range(16):
        idx = 2026 * 12 + 9 - i
        rows.append(("KR_CPI", f"{idx // 12}-{idx % 12 + 1:02d}", 120.0 - 0.3 * i))
    for ind, period, value in rows:
        vintage = period if len(period) == 10 else f"{period}-28"
        obs.add({"indicator": ind, "period": period, "vintage": vintage, "value": value, "source": "ecos:revised_fallback",
                 "retrieved_at": "t"})
    docs.add_meeting("2026-10-22", "https://www.bok.or.kr/fileSrc/a.pdf", "t")
    docs.add_meeting("2026-11-26", None, "t")
    docs.add_document(doc_id="BOK_STMT_20261022", kind="bok_statement", doc_date="2026-10-22", title="결정문",
                      source_url="https://www.bok.or.kr/fileSrc/a.pdf", body="물가 오름세를 점검하며 기준금리를 유지", retrieved_at="t")


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("api") / "a.sqlite3"
    seed(path)
    pipeline.run(path, now=NOW - timedelta(days=1))
    pipeline.run(path, now=NOW)
    return path


def client(db, **kw):
    kw.setdefault("today", lambda: TODAY)
    kw.setdefault("backtest_path", db.parent / "none.json")
    return TestClient(api.create_app(db_path=db, **kw))


# ── views (순수 함수)
@pytest.mark.parametrize("probs", [{"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}, {"a": 0.018, "b": 0.482, "c": 0.5}, {"a": 0.0, "b": 1.0, "c": 0.0}])
def test_to_pct_sums_to_100(probs):
    out = views.to_pct(probs)
    assert sum(out.values()) == 100 and all(isinstance(v, int) and v >= 0 for v in out.values())


def test_to_pct_rejects_zero_total():
    with pytest.raises(ValueError):
        views.to_pct({"a": 0.0, "b": 0.0})


def test_to_pct_does_not_depend_on_key_order():
    """같은 기록은 방금 만든 것이든 DB 에서 읽은 것(키가 정렬됨)이든 같은 정수 % 가 나와야 한다."""
    import itertools
    for probs in ({"cut": 0.005, "hold": 0.605, "hike": 0.39}, {"cut": 0.0, "hold": 0.5, "hike": 0.5},
                  {"cut": 1 / 3, "hold": 1 / 3, "hike": 1 / 3}, {"cut": 0.0026, "hold": 0.6061, "hike": 0.3913}):
        seen = {tuple(sorted(views.to_pct(dict(order)).items())) for order in itertools.permutations(probs.items())}
        assert len(seen) == 1 and sum(dict(next(iter(seen))).values()) == 100
    assert views.to_pct({"cut": 0.0026, "hold": 0.6061, "hike": 0.3913}) == {"cut": 0, "hold": 61, "hike": 39}


# ── 화면 문장: 내부 이름을 사람이 읽는 이름으로
def test_humanize_replaces_internal_names_only():
    labels = {"KR_EXPORTS.yoy_3m_avg": "수출금액 전년동기비 3개월 평균", "KR_CPI.yoy": "소비자물가 전년동기비",
              "KR_CPI.yoy_chg_3m": "소비자물가 상승률의 3개월 변화"}
    assert views.humanize("규칙 기반 점수 +0.69 (가장 큰 요인: KR_EXPORTS.yoy_3m_avg)", labels) == \
        "규칙 기반 점수 +0.69 (가장 큰 요인: 수출금액 전년동기비 3개월 평균)"
    assert views.humanize("KR_CPI.yoy_chg_3m 이 KR_CPI.yoy보다 크다.", labels) == "소비자물가 상승률의 3개월 변화 이 소비자물가 전년동기비보다 크다."
    assert views.humanize("crisis: vix_ge_30_last_5d 판정 불가(이력 부족)") == "금융 불안 조건: VIX 30 이상(최근 5거래일 최고값) 판정 불가(이력 부족)"
    assert views.humanize("growth: 입력 지표 없음 -> 결측 처리") == "성장: 입력 지표 없음 -> 결측 처리"
    assert views.humanize("model: 계수는 사전값이다") == "모형: 계수는 사전값이다"
    assert views.humanize("KR_CPI.level 은 이름표가 없다") == "소비자물가지수 은 이름표가 없다"      # 기록에 이름이 없으면 카탈로그 이름
    for same in ("물가가 3.25%에서 2.82%로 내렸다", "NOPE_X.yoy 는 모르는 이름", "다음 회의 일정 미확보", "", "note: 설명"):
        assert views.humanize(same, labels) == same                                   # 모르는 이름·숫자·보통 문장은 그대로
    assert views.crisis_label("vix_ge_30_last_5d").startswith("VIX 30") and views.crisis_label("new_rule") == "new_rule"
    assert set(views.CRISIS_LABELS) == {"vix_ge_30_last_5d", "usdkrw_daily_move_ge_2pct_last_5d", "short_spread_z_ge_2_5"}


def test_backtest_view_drops_internal_marker_from_caveats():
    from macro import backtest as bt
    from macro.tests.test_macro_backtest import informative
    rep = {**bt.evaluate(informative()), "caveats": ["한국 지표는 현재 수정치다(revised_fallback). 발표 시점은 추정했다.", "표본이 작다"]}
    assert views.backtest_view(rep)["caveats"] == ["한국 지표는 현재 수정치다. 발표 시점은 추정했다.", "표본이 작다"]


def test_horizon_probs():
    p = {"cut": 0.1, "hold": 0.6, "hike": 0.3}
    assert views.horizon_probs(p, 1) == pytest.approx({"hike": 0.3, "hold": 0.6, "cut": 0.1})
    two = views.horizon_probs(p, 2)
    assert two["hold"] == pytest.approx(0.6 * 0.6 + 2 * 0.1 * 0.3) and sum(two.values()) == pytest.approx(1.0)
    assert views.horizon_probs({"cut": 0, "hold": 1, "hike": 0}, 8)["hold"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        views.horizon_probs(p, 0)


def test_rate_path_has_13_points_and_floor():
    assert views.rate_path(3.0, [25, 0, -25] + [0] * 9) == [3.0, 3.25, 3.25, 3.0] + [3.0] * 9
    assert min(views.rate_path(0.25, [-50] * 12)) == 0.0


def test_backtest_view_none_and_shape():
    assert views.backtest_view(None) is None and views.load_backtest("no/such/file.json") is None
    from macro import backtest as bt
    from macro.tests.test_macro_backtest import informative
    v = views.backtest_view(bt.evaluate(informative()))
    assert v["evaluations"] == 30 and v["models"][0]["kind"] == "ours"
    assert all(sum(h["probs"].values()) == 100 and h["actual"] in ("up", "hold", "down") for h in v["history"])


# ── API
def test_health_and_forecast(db):
    c = client(db)
    h = c.get("/v1/health").json()
    assert h["status"] == "ok" and h["latest_vintage"] == TODAY and h["data_source"] == "live"
    f = c.get("/v1/forecasts/latest")
    body = f.json()
    assert f.status_code == 200 and "inputs" not in body and body["stale"] is False
    assert abs(sum(body["probs"].values()) - 1) < 1e-3 and len(body["disclaimers"]) == 5
    assert f.headers["x-content-type-options"] == "nosniff"
    assert len(c.get("/v1/forecasts/history").json()["items"]) == 2


def test_stale_flag_when_data_is_old(db):
    c = client(db, today=lambda: "2026-12-05")
    assert c.get("/v1/health").json()["status"] == "stale"
    assert c.get("/v1/dashboard/KR").json()["stale"] is True


def test_empty_db_returns_503_not_500(tmp_path):
    c = client(tmp_path / "empty.sqlite3")
    assert c.get("/v1/health").json()["status"] == "empty"
    r = c.get("/v1/forecasts/latest")
    assert r.status_code == 503 and r.json()["detail"]["error"] == "no_forecast"
    assert c.get("/v1/backtest/summary").status_code == 503


def test_dashboard_matches_screen_contract(db):
    d = client(db).get("/v1/dashboard/KR").json()
    assert d["dataSource"] == "live" and d["asOf"]["vintage"] == TODAY
    t = d["targets"][0]
    assert t["id"] == "BOK" and t["current"] == "3.00%" and set(t["horizons"]) == {"1M", "3M", "6M", "12M"}
    assert all(sum(h.values()) == 100 for h in t["horizons"].values())
    assert sum(d["forecast"]["probs"].values()) == 100
    assert sum(s["prob"] for s in d["scenarios"]) == 100 and all(len(s["ratePath"]) == 13 for s in d["scenarios"])
    assert [a["id"] for a in d["agents"]] == ["inflation", "growth", "labor", "financial", "global", "centralbank"]
    assert abs(sum(a["weight"] for a in d["agents"]) - 1) < 1e-9
    cpi = next(i for i in d["agents"][0]["indicators"] if i["id"] == "KR_CPI")
    assert cpi["source"] == "한국은행 ECOS"                    # 지표마다 출처 기관 이름을 싣는다(기록의 입력 요약에서 읽는다)
    assert all("source" in i and "source_url" not in i for a in d["agents"] for i in a["indicators"])
    assert cpi["series"] and cpi["details"]
    assert d["backtest"] is None and len(d["disclaimers"]) == 5


INTERNAL_ID = __import__("re").compile(r"[A-Z][A-Z0-9]*_[A-Z0-9_]+\.[a-z0-9_]+|[a-z]+_(?:ge|le)_[a-z0-9_]+")


def test_dashboard_marks_the_official_forecast_and_explains_its_numbers(db):
    rec = pipeline.latest_records(db, limit=1)[0]
    c = client(db)
    d = c.get("/v1/dashboard/KR").json()
    f = d["forecast"]
    assert f["official"] is True and f["storedAt"] == rec["created_at"] and f["pendingToday"] is False
    assert f["signalSource"] == "rules" and f["signalSourceLabel"] == "규칙 기반 신호" and "새로 조회" in f["officialNote"]
    assert f["crisisConditionLabels"] == {k: views.CRISIS_LABELS[k] for k in f["crisisConditions"]}
    assert "개발자가 정한 값" in f["crisisNote"] and "5%" in f["crisisNote"] and "60%" in f["crisisNote"]
    assert client(db, today=lambda: "2026-11-26").get("/v1/dashboard/KR").json()["forecast"]["pendingToday"] is True   # 오늘 기록이 아직 없다
    # targets[].confidence 는 예측 신뢰도가 아니라 신호 충족률이다. 값은 두고 뜻을 함께 싣는다
    t = d["targets"][0]
    assert t["confidence"] == t["signalCoverage"] == rec["signal_quality"]
    assert t["confidenceKind"] == "signal_coverage" and t["confidenceLabel"] == "신호 충족률" and "신뢰도가 아닙니다" in t["confidenceNote"]
    # 문장에 내부 이름이 없다
    cards = {a["id"]: a for a in d["agents"]}
    assert cards["inflation"]["summary"].startswith("규칙 기반 점수") and "소비자물가" in cards["inflation"]["summary"]
    texts = [a["summary"] for a in d["agents"]] + [w for a in d["agents"] for w in a["warnings"]] + f["warnings"] + \
        [s["summary"] for s in d["scenarios"]] + [a["title"] for a in d["alerts"]]
    assert texts and not [x for x in texts if INTERNAL_ID.search(x)]
    assert all(k["label"] and not INTERNAL_ID.search(k["label"]) and k["feature_id"] for a in d["agents"] for k in a["keyDrivers"])
    assert any(w.startswith("성장: ") for w in f["warnings"])                        # 원문 "growth: 입력 지표 없음 ..."
    assert cards["inflation"]["confidenceKind"] == "run_agreement" and "규칙 기반" in cards["inflation"]["confidenceNote"]
    assert cards["growth"]["abstain"] is True and "보류" in cards["growth"]["confidenceNote"]
    assert d["scenarios"][3]["summary"] == "금융 불안 조건 충족: 없음"
    # 저장된 기록(봉인)은 그대로다: 원문은 /v1/forecasts/latest 에 남아 있다
    raw = c.get("/v1/forecasts/latest").json()
    assert raw["payload_hash"] == rec["payload_hash"] and raw["warnings"] == rec["warnings"]
    assert raw["official"] is True and raw["stored_at"] == rec["created_at"]
    hist = c.get("/v1/forecasts/history").json()["items"]
    assert all(h["official"] is True and h["stored_at"] == h["created_at"] and h["signal_source_label"] == "규칙 기반 신호" for h in hist)


def test_views_show_met_crisis_conditions_by_name_and_preview_flag(db):
    rec = pipeline.latest_records(db, limit=1)[0]
    met = {**rec, "crisis_conditions": {"vix_ge_30_last_5d": True, "usdkrw_daily_move_ge_2pct_last_5d": False, "short_spread_z_ge_2_5": None}}
    assert views.scenarios(met)[3]["summary"] == "금융 불안 조건 충족: VIX 30 이상(최근 5거래일 최고값)"
    llm_rec = {**rec, "signal_source": "llm", "agent_signals": [{**s, "source": "llm", "dispersion": 0.25} for s in rec["agent_signals"]]}
    card = views.agent_cards(llm_rec)[0]
    assert card["confidence"] == 0.75 and "여러 번 실행" in card["confidenceNote"]
    preview = views.dashboard(rec, official=False)["forecast"]                    # 저장하지 않은 미리보기를 넘길 때
    assert preview["official"] is False and preview["storedAt"] is None and preview["pendingToday"] is None
    assert views.dashboard({**rec, "signal_source": "mixed"})["forecast"]["signalSourceLabel"].startswith("LLM + 규칙")
    assert views.dashboard({**rec, "signal_source": None})["forecast"]["signalSourceLabel"] is None


def test_agents_alerts_meetings_indicators(db):
    c = client(db)
    assert len(c.get("/v1/agents/latest").json()["agents"]) == 6
    assert c.get("/v1/alerts").json()["alerts"] == []
    m = c.get("/v1/meetings").json()
    assert m["next"] == "2026-11-26" and m["items"][0]["outcome"]["label"] == "hold"
    items = {i["id"]: i for i in c.get("/v1/indicators").json()["items"]}
    assert items["KR_CPI"]["status"] == "active" and items["KR_CPI"]["revised_fallback"] is True
    assert items["KR_CARD_LOAN"]["status"] == "planned" and items["VIX"]["status"] == "missing"
    assert all(i["agent"] == "labor" for i in c.get("/v1/indicators?agent=labor").json()["items"])
    assert c.get("/v1/indicators?agent=hacker").status_code == 400


def test_series_validation_and_as_of(db):
    c = client(db)
    assert len(c.get("/v1/indicators/KR_CPI/series?limit=3").json()["points"]) == 3
    old = c.get("/v1/indicators/KR_CPI/series?as_of=2026-01-01").json()["points"]
    assert old and old[-1]["period"] == "2025-12"
    assert c.get("/v1/indicators/NOPE/series").status_code == 404
    assert c.get("/v1/indicators/KR_CPI'; DROP TABLE observations;--/series").status_code == 404
    assert c.get("/v1/indicators/KR_CPI/series?as_of=20260101").status_code == 400
    assert c.get("/v1/indicators/KR_CPI/series?limit=999999").status_code == 422
    assert len(c.get("/v1/indicators/KR_CPI/series").json()["points"]) == 16      # 테이블은 그대로다


def test_document_search(db):
    c = client(db)
    assert c.get("/v1/documents/search?q=물가").json()["items"][0]["doc_id"] == "BOK_STMT_20261022"
    assert c.get('/v1/documents/search?q=") OR 1=1 --').json()["items"] == []
    assert c.get("/v1/documents/search").status_code == 422
    assert c.get("/v1/documents/search?q=" + "가" * 101).status_code == 422


def test_backtest_summary_served_from_file(db, tmp_path):
    from macro import backtest as bt
    from macro.tests.test_macro_backtest import informative
    path = tmp_path / "bt.json"
    path.write_text(json.dumps(bt.evaluate(informative()), ensure_ascii=False), encoding="utf-8")
    c = client(db, backtest_path=path)
    assert c.get("/v1/backtest/summary").json()["evaluations"] == 30
    assert c.get("/v1/dashboard/KR").json()["backtest"]["models"][0]["kind"] == "ours"


def test_hook_requires_secret(db):
    calls = []

    def runner():
        calls.append(1)
        return pipeline.run(db, now=NOW)

    assert client(db, webhook_secret="", runner=runner).post("/v1/hooks/run").status_code == 503
    c = client(db, webhook_secret="s3cret", runner=runner)
    assert c.post("/v1/hooks/run").status_code == 401
    assert c.post("/v1/hooks/run", headers={"X-Macro-Secret": "wrong"}).status_code == 401
    assert calls == []
    ok = c.post("/v1/hooks/run", headers={"X-Macro-Secret": "s3cret"})
    assert ok.status_code == 200 and ok.json()["stored"] is False and calls == [1]
    assert "s3cret" not in ok.text and ok.headers["cache-control"] == "no-store"


def test_internal_error_is_generic(db):
    def boom():
        raise RuntimeError("C:/secret/path token=abc")

    c = TestClient(api.create_app(db_path=db, webhook_secret="k", runner=boom, today=lambda: TODAY), raise_server_exceptions=False)
    r = c.post("/v1/hooks/run", headers={"X-Macro-Secret": "k"})
    assert r.status_code == 500 and "secret" not in r.text and "token" not in r.text


def test_rate_limit(db):
    c = client(db, rate_limit=3)
    codes = [c.get("/v1/health").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    t = [0.0]
    rl = api.RateLimiter(2, clock=lambda: t[0])
    assert [rl.allow("a"), rl.allow("a"), rl.allow("a"), rl.allow("b")] == [True, True, False, True]
    t[0] = 61.0
    assert rl.allow("a") is True


def test_cors_only_for_configured_origins(db):
    c = client(db, cors_origins=["https://macro-intelligence-demo.vercel.app"])
    ok = c.get("/v1/health", headers={"Origin": "https://macro-intelligence-demo.vercel.app"})
    assert ok.headers.get("access-control-allow-origin") == "https://macro-intelligence-demo.vercel.app"
    assert "access-control-allow-origin" not in c.get("/v1/health", headers={"Origin": "https://evil.example"}).headers
    assert "access-control-allow-origin" not in client(db).get("/v1/health", headers={"Origin": "https://x.example"}).headers


def test_tools_health_never_fails(db, monkeypatch):
    monkeypatch.setattr(api.integrations, "health", lambda: {"airbyte": {"ok": False, "status": "error", "error": "ConnectionError"}})
    r = client(db).get("/v1/health/tools")
    assert r.status_code == 200 and r.json()["tools"]["airbyte"]["ok"] is False


def test_tools_health_shows_status_only(db, monkeypatch):
    """공개 경로라 실패 사유(예외 이름, 도구가 돌려준 상태 문자열)를 내보내지 않는다."""
    adapter = api.integrations.health                                               # 바꿔 끼우기 전의 실제 어댑터
    monkeypatch.setattr(api.integrations, "health", lambda: {
        "airbyte": {"ok": False, "status": "error", "error": "ModuleNotFoundError"},
        "elastic": {"ok": False, "status": "red: node es-internal-01 down", "error": "ConnectionError; 폴백 실패(KeyError)"},
        "n8n": {"ok": True, "status": "healthy", "error": None}})
    r = client(db).get("/v1/health/tools")
    assert r.json() == {"tools": {"airbyte": {"ok": False, "status": "error"}, "elastic": {"ok": False, "status": "error"},
                                  "n8n": {"ok": True, "status": "ok"}}}
    assert "Error" not in r.text and "es-internal" not in r.text
    # 실제 어댑터를 거쳐도 같다. 클라이언트 모듈이 없는 운영 서버를 흉내 낸다(시험에서 실제 도구를 부르지 않게 loader 를 바꾼다)
    def missing(tool):
        raise ModuleNotFoundError(f"No module named '{tool}_client'")

    assert adapter(loader=missing)["airbyte"]["error"] == "ModuleNotFoundError"      # 어댑터는 예외 이름을 남긴다
    monkeypatch.setattr(api.integrations, "health", lambda: adapter(loader=missing))
    real = client(db).get("/v1/health/tools")
    assert real.status_code == 200 and set(real.json()["tools"]) == set(api.integrations.TOOLS)
    assert all(t == {"ok": False, "status": "error"} for t in real.json()["tools"].values()) and "Error" not in real.text


def test_api_docs_can_be_switched_off(db, monkeypatch):
    paths = ("/v1/docs", "/v1/openapi.json", "/redoc")
    monkeypatch.delenv("MACRO_API_DOCS", raising=False)
    assert api.docs_enabled() is True                                               # 기본은 지금처럼 열려 있다
    assert [client(db).get(p).status_code for p in paths] == [200, 200, 200]
    off = client(db, api_docs=False)
    assert [off.get(p).status_code for p in paths] == [404, 404, 404] and off.get("/v1/health").status_code == 200
    for value in ("0", "false", "OFF", " no "):
        monkeypatch.setenv("MACRO_API_DOCS", value)
        assert api.docs_enabled() is False and client(db).get("/v1/openapi.json").status_code == 404
    for value in ("1", "true", "", "anything"):
        monkeypatch.setenv("MACRO_API_DOCS", value)
        assert api.docs_enabled() is True
    assert client(db, api_docs=False).get("/v1/dashboard/KR").status_code == 200     # 다른 경로는 그대로다


def test_hook_reports_the_stored_forecast_not_a_rebuilt_one(db):
    """같은 날 훅을 다시 불러도 응답의 확률은 저장된 공식 기록의 것이다(LLM 신호로 다시 만들지 않는다)."""
    stored = pipeline.latest_records(db, limit=1)[0]
    calls = []

    def llm(system, user):
        calls.append(1)
        raise AssertionError("저장된 기록이 있으면 LLM 을 부르지 않는다")

    c = client(db, webhook_secret="k", runner=lambda: pipeline.run(db, now=NOW, llm=llm, llm_model="m", k=1))
    body = c.post("/v1/hooks/run", headers={"X-Macro-Secret": "k"}).json()
    assert body["stored"] is False and body["official"] is True and calls == []
    assert body["probs"] == stored["probs"] and body["signal_source"] == stored["signal_source"]
    assert body["forecast_id"] == stored["forecast_id"] and body["stored_at"] == stored["created_at"]


# ── 정적 스냅샷 내보내기
def test_export_builds_same_shape_as_api_and_writes_atomically(db, tmp_path):
    from macro import export
    payload = export.build(db, backtest_path=tmp_path / "none.json", today=TODAY)
    api_body = client(db).get("/v1/dashboard/KR").json()
    assert payload == api_body
    out = export.write(payload, tmp_path / "pub" / "dashboard-KR.json")
    assert json.loads(out.read_text(encoding="utf-8"))["asOf"]["vintage"] == TODAY
    assert not out.with_suffix(".json.tmp").exists()
    assert export.build(db, backtest_path=tmp_path / "none.json", today="2026-12-10")["stale"] is True


def test_export_without_forecast_writes_nothing(tmp_path):
    from macro import export
    assert export.build(tmp_path / "empty.sqlite3") is None
    assert export.main(["--out", str(tmp_path / "x.json"), "--db", str(tmp_path / "empty.sqlite3")]) == 2
    assert not (tmp_path / "x.json").exists()


# ── 화면 묶음의 새 키(직업군·기준선·전파 경로·시나리오·자기개선)와 일일 실행 뒤 작업
def test_real_bundle_carries_new_keys_and_learning_summary(tmp_path):
    path = tmp_path / "r.sqlite3"
    seed(path)
    ObservationStore(path).add({"indicator": "KR_INDLOAN_F", "period": "2026Q2", "vintage": "2026-09-01", "value": 100400.0,
                                "unit": "십억원", "source": "ecos", "retrieved_at": "t"})
    pipeline.run(path, now=NOW)
    c = client(path)
    real = c.get("/v1/dashboard/KR").json()["real"]
    assert set(real) == {"world", "markets", "household", "stress", "sectors", "targets", "transmission", "scenarios",
                         "diagnosis", "learning", "policy"}
    assert real["learning"] is None and real["transmission"] is None            # 주기 기록 없음, 기준금리 변경 이력 없음
    assert real["scenarios"]["currentRate"]["value"] == 3.0 and [s["id"] for s in real["scenarios"]["scenarios"]] == \
        ["BASE", "HAWKISH", "DOVISH", "CRISIS"]
    assert real["sectors"]["baseRate"]["value"] == 3.0 and len(real["sectors"]["groups"]) == 10
    assert api.learning.cycle(path, TODAY, bok_rows=[])["skipped"] is False
    learn = c.get("/v1/dashboard/KR").json()["real"]["learning"]                 # 캐시 밖이라 재시작 없이 바로 보인다
    assert learn["cycles"] == 1 and learn["lastCycle"]["date"] == TODAY and learn["models"][0]["key"] == api.learning.BOK_KEY


def test_real_bundle_survives_broken_learning_summary(tmp_path, monkeypatch):
    path = tmp_path / "b.sqlite3"
    seed(path)
    pipeline.run(path, now=NOW)

    def boom(db, as_of):
        raise KeyError("detail")

    monkeypatch.setattr(api.learning, "build_learning", boom)
    monkeypatch.setattr(api.learning, "active_configs", lambda db: (_ for _ in ()).throw(ValueError("bad")))
    real = client(path).get("/v1/dashboard/KR").json()["real"]
    assert real["learning"] is None and real["world"] is not None and real["scenarios"] is not None


def test_real_cache_is_rebuilt_when_new_observations_arrive(tmp_path, monkeypatch):
    path = tmp_path / "c.sqlite3"
    seed(path)
    pipeline.run(path, now=NOW)
    calls, build = [], api.build_real
    monkeypatch.setattr(api, "build_real", lambda db, today: calls.append(1) or build(db, today))
    c = client(path)
    c.get("/v1/dashboard/KR"), c.get("/v1/dashboard/KR")
    assert len(calls) == 1                                                       # 새 관측값이 없으면 다시 만들지 않는다
    stamp = api.observation_stamp(path)
    ObservationStore(path).add({"indicator": "KR_BASE_RATE", "period": TODAY, "vintage": TODAY, "value": 3.25,
                                "source": "ecos", "retrieved_at": "t"})
    assert api.observation_stamp(path) == stamp + 1
    body = c.get("/v1/dashboard/KR").json()
    assert len(calls) == 2 and body["real"]["scenarios"]["currentRate"]["value"] == 3.25
    assert api.observation_stamp(tmp_path / "none" / "x.sqlite3") is None        # 없는 DB 는 None(파일을 만들지 않는다)
    assert api.version_stamp(tmp_path / "none" / "x.sqlite3") is None and not (tmp_path / "none").exists()


def test_real_cache_is_rebuilt_when_the_operating_config_changes(tmp_path):
    """기준선 설정이 승격·롤백되면 새 관측값이 없어도 real.targets 를 다시 만든다(real.learning 과 어긋나지 않게)."""
    import sqlite3
    from contextlib import closing
    path = tmp_path / "v.sqlite3"
    seed(path)
    d0 = date.fromisoformat(TODAY) - timedelta(days=1299)
    wave = [1300 + 60 * ((i % 240) / 120 - 1 if i % 240 < 120 else 1 - (i % 240 - 120) / 120) for i in range(1300)]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany("INSERT INTO observations (indicator, period, vintage, value, unit, retrieved_at, source) "
                         "VALUES ('USDKRW', ?, ?, ?, '원', 't', 'ecos')",
                         [((d0 + timedelta(days=i)).isoformat(), (d0 + timedelta(days=i)).isoformat(), v) for i, v in enumerate(wave)])
    pipeline.run(path, now=NOW)
    assert api.version_stamp(path) is None                                       # 학습 표가 아직 없다
    c = client(path)

    def usd():
        return next(t for t in c.get("/v1/dashboard/KR").json()["real"]["targets"]["targets"] if t["id"] == "USDKRW")

    first = usd()
    assert first["version"] == "baseline:USDKRW@w1825" and first["selection"] is None
    store = api.learning.LearningStore(path)
    store.add_version("BASELINE:USDKRW", "baseline:USDKRW@w730", "promoted", {"window": 730, "cond": "none"}, TODAY, "시험 승격")
    assert api.version_stamp(path) == 1
    second = usd()                                                               # 같은 프로세스의 다음 응답에 바로 반영된다
    assert second["version"] == "baseline:USDKRW@w730" and second["selection"]["selectedOn"] == TODAY
    store.add_version("BASELINE:USDKRW", "baseline:USDKRW@w1825", "rollback", {"window": 1825, "cond": "none"}, TODAY, "시험 롤백")
    third = usd()
    assert third["version"] == "baseline:USDKRW@w1825" and third["selection"] is None and api.version_stamp(path) == 2


def test_after_run_reports_and_never_raises(tmp_path, monkeypatch, caplog):
    calls = []
    monkeypatch.setattr(api.learning, "cycle", lambda db, today: calls.append(("learning", today)) or {
        "skipped": False, "recorded": 20, "scored": 3,
        "detail": {"decisions": [{"model": "BASELINE:USDKRW", "action": "promote"}, {"model": "BOK_ORD_LOGIT", "action": "hold"}],
                   "errors": []}})
    monkeypatch.setattr(api.toolsync, "run", lambda db, today=None: calls.append(("toolsync", today)) or {
        "ok": ["grafana"], "skipped": ["elastic"], "failed": ["n8n"], "tools": {"n8n": {"error": "secret-detail"}}})
    monkeypatch.delenv("MACRO_TOOLSYNC", raising=False)
    with caplog.at_level("WARNING"):
        off = api.after_run(tmp_path / "x.sqlite3", TODAY)
    assert calls == [("learning", TODAY)] and off["toolsync"] == {"enabled": False}      # 켜지 않으면 도구를 부르지 않는다
    assert off["learning"]["recorded"] == 20 and "도구 동기화" not in caplog.text
    for value in ("0", "true", ""):                                              # "1" 만 켠 것으로 본다
        monkeypatch.setenv("MACRO_TOOLSYNC", value)
        assert api.toolsync_enabled() is False and api.after_run(tmp_path / "x.sqlite3", TODAY)["toolsync"] == {"enabled": False}
    calls.clear()
    caplog.clear()
    monkeypatch.setenv("MACRO_TOOLSYNC", "1")
    assert api.toolsync_enabled() is True
    with caplog.at_level("WARNING"):
        out = api.after_run(tmp_path / "x.sqlite3", TODAY)
    assert calls == [("learning", TODAY), ("toolsync", TODAY)]                   # 학습 주기 다음에 도구 동기화
    assert out == {"learning": {"skipped": False, "recorded": 20, "scored": 3, "promoted": ["BASELINE:USDKRW"], "rolledBack": [],
                                "errors": []},
                   "toolsync": {"ok": ["grafana"], "skipped": ["elastic"], "failed": ["n8n"]}}
    assert "도구 동기화 실패 도구: n8n" in caplog.text and "secret-detail" not in caplog.text

    def boom(*a, **k):
        raise RuntimeError("token=abc C:/secret/path")

    caplog.clear()
    monkeypatch.setattr(api.learning, "cycle", boom)
    monkeypatch.setattr(api.toolsync, "run", boom)
    with caplog.at_level("WARNING"):
        out = api.after_run(tmp_path / "x.sqlite3", TODAY)
    assert out == {"learning": {"error": "RuntimeError"}, "toolsync": {"error": "RuntimeError"}}
    assert "학습 주기 실패(RuntimeError)" in caplog.text and "도구 동기화 실패(RuntimeError)" in caplog.text
    assert "secret" not in caplog.text and "token" not in caplog.text


def test_default_runner_runs_learning_and_toolsync_after_forecast(db, monkeypatch):
    import sqlite3
    from macro import collect, llm
    order = []
    rec = pipeline.latest_records(db, limit=1)[0]
    monkeypatch.setenv("MACRO_DB_PATH", str(db))
    monkeypatch.setattr(collect, "run", lambda store, **kw: order.append("collect") or [])
    monkeypatch.setattr(api.meetings, "sync", lambda *a, **k: order.append("meetings"))
    monkeypatch.setattr(api.newsfeed, "sync", lambda *a, **k: order.append("news"))
    monkeypatch.setattr(api.policyfeed, "sync", lambda *a, **k: order.append("policy"))
    monkeypatch.setattr(llm, "make_llm", lambda model: (None, None, None))
    monkeypatch.setattr(api.pipeline, "run", lambda path, **kw: order.append("forecast") or {"record": rec, "alerts": [], "stored": False,
                                                                                            "frozen_path": None})

    def cycle(path, today):
        order.append("learning")
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(api.learning, "cycle", cycle)
    monkeypatch.setattr(api.toolsync, "run", lambda path, today=None: order.append("toolsync") or {"ok": [], "skipped": ["elastic"],
                                                                                                    "failed": ["grafana"]})
    cited = []
    monkeypatch.setattr(api, "write_diagnosis", lambda path, record, llm_, model, today: cited.append(record) or False)
    monkeypatch.delenv("MACRO_TOOLSYNC", raising=False)                          # 기본값: 도구 동기화는 돌지 않는다
    assert api._default_runner()["after"]["toolsync"] == {"enabled": False}
    assert order == ["collect", "meetings", "news", "policy", "forecast", "learning"]
    assert cited == [rec]                                                        # 진단은 pipeline.run 이 돌려준 (저장된) 기록을 받는다
    # '지금 새로 조회'용 실행기: 수집만 한다. 예측·진단·학습 주기를 부르지 않는다
    order.clear()
    monkeypatch.setattr(collect, "run", lambda store, **kw: order.append("collect") or [{"ok": True}, {"ok": False}, {"ok": True}])
    assert api._refresh_runner() == {"collected": {"ok": 2, "total": 3}}
    assert order == ["collect", "meetings", "news", "policy"] and cited == [rec]
    monkeypatch.setattr(collect, "run", lambda store, **kw: order.append("collect") or [])
    order.clear()
    order.clear()
    monkeypatch.setenv("MACRO_TOOLSYNC", "1")
    out = api._default_runner()
    assert order == ["collect", "meetings", "news", "policy", "forecast", "learning", "toolsync"]
    assert out["record"] == rec and out["stored"] is False                       # 뒤 작업이 실패해도 예측 결과는 그대로다
    assert out["after"] == {"diagnosis": False, "learning": {"error": "OperationalError"},
                            "toolsync": {"ok": [], "skipped": ["elastic"], "failed": ["grafana"]}}
    c = client(db, webhook_secret="k", runner=lambda: out)
    assert c.post("/v1/hooks/run", headers={"X-Macro-Secret": "k"}).json()["after"] == out["after"]      # 일일 로그에 요약이 남는다
    plain = client(db, webhook_secret="k", runner=lambda: {k: v for k, v in out.items() if k != "after"})
    assert "after" not in plain.post("/v1/hooks/run", headers={"X-Macro-Secret": "k"}).json()


# ── 화면 묶음의 정책 발표(real.policy)와 다음 금통위
def test_real_bundle_carries_policy_excerpts_and_next_meeting(tmp_path):
    from macro import policyfeed
    path = tmp_path / "p.sqlite3"
    seed(path)
    pipeline.run(path, now=NOW)
    c = client(path)
    real = c.get("/v1/dashboard/KR").json()["real"]
    assert real["policy"] is None                                               # 저장된 발표가 없으면 비운다
    kr = real["world"]["countries"][0]
    assert kr["code"] == "KR" and kr["nextMeeting"]["date"] == "2026-11-26" and kr["nextMeeting"]["daysLeft"] == 1     # 저장된 금통위 일정

    store = policyfeed.PolicyStore(path)
    rev = {"variable": "growth", "label": "성장률", "year": 2026, "yearLabel": "금년", "previous": 3.3, "current": 3.9, "changePp": 0.6,
           "direction": "up", "previousMonth": 8, "unit": "%", "evidence": "금년 성장률은 지난 8월 전망치 3.3%를 상회하는 3.9%로 전망된다."}
    items = [{"title": "통화정책방향(2026.10.22)", "url": "https://www.bok.or.kr/portal/bbs/P0000559/view.do?nttId=1", "source": policyfeed.BOK,
              "area": policyfeed.BOK_AREA, "published": "2026-10-22", "excerpt": "금융통화위원회는 기준금리를 유지하였다.", "revisions": [rev]},
             {"title": "아주 오래된 통화정책방향(2026.1.15)", "url": "https://www.bok.or.kr/portal/bbs/P0000559/view.do?nttId=0",
              "source": policyfeed.BOK, "area": policyfeed.BOK_AREA, "published": "2026-01-15", "excerpt": "창 밖", "revisions": []}]
    store.add(items, "t")
    assert store.add_details(items, "t") == 2
    pol = c.get("/v1/dashboard/KR").json()["real"]["policy"]                     # 캐시 밖이라 재시작 없이 바로 보인다
    assert pol["asOf"] == TODAY and [s["date"] for s in pol["statements"]] == ["2026-10-22"]
    assert pol["statements"][0]["excerpt"] == "금융통화위원회는 기준금리를 유지하였다." and pol["statements"][0]["url"].startswith("https://www.bok.or.kr/")
    assert pol["outlookRevisions"]["statementDate"] == "2026-10-22" and pol["outlookRevisions"]["items"][0]["current"] == 3.9

    from macro import export                                                    # 정적 스냅샷도 같은 함수로 같은 묶음을 싣는다
    snap = export.build(path, backtest_path=tmp_path / "none.json", today=TODAY)
    assert snap["real"]["policy"] == pol and snap["real"]["world"]["countries"][0]["nextMeeting"]["date"] == "2026-11-26"


def test_real_bundle_survives_broken_policy_store(tmp_path, monkeypatch):
    path = tmp_path / "q.sqlite3"
    seed(path)
    pipeline.run(path, now=NOW)

    import sqlite3

    def boom(*a, **k):
        raise sqlite3.OperationalError("no such table: C:/secret/path")
    monkeypatch.setattr(api.policyfeed.PolicyStore, "items", boom)
    res = client(path).get("/v1/dashboard/KR")
    real = res.json()["real"]
    assert real["policy"] is None and real["world"] is not None and real["scenarios"] is not None and "secret" not in res.text
    assert api.policy_view(path, TODAY) is None


def test_meeting_years_adds_next_year_only_near_year_end():
    from datetime import date
    assert api.meeting_years(date(2026, 3, 10)) == [2026]
    assert api.meeting_years(date(2026, 10, 31)) == [2026]
    assert api.meeting_years(date(2026, 11, 1)) == [2026, 2027]
    assert api.meeting_years(date(2026, 12, 31)) == [2026, 2027]


def test_collect_inputs_asks_for_next_year_schedule_in_december(tmp_path, monkeypatch):
    from datetime import date
    from macro import collect
    asked = []
    monkeypatch.setattr(collect, "run", lambda store, **kw: [])
    monkeypatch.setattr(api.meetings, "sync", lambda store, years, **k: asked.append(list(years)))
    monkeypatch.setattr(api.newsfeed, "sync", lambda *a, **k: None)
    monkeypatch.setattr(api.policyfeed, "sync", lambda *a, **k: None)
    assert api.collect_inputs(tmp_path / "c.sqlite3", date(2026, 12, 1)) == {"ok": 0, "total": 0}
    assert asked == [[2026, 2027]]


def test_write_diagnosis_leaves_out_statistics_releases(tmp_path, monkeypatch):
    """진단 입력 제목에는 한국은행 통계 보도자료(kind=stats)를 넣지 않는다."""
    seen = {}
    items = [{"area": "한국 통화정책", "kind": "decision", "title": "통화정책방향"},
             {"area": "한국은행 통계 발표", "kind": "stats", "title": "2026년 10월 국제수지(잠정)"},
             {"area": "", "kind": "release", "title": "분야 없음"},
             {"area": "부동산", "kind": "release", "title": "주택 공급 대책"}]

    class FakeStore:
        def __init__(self, path):
            pass

        def items(self, start=None, **kw):
            return items

    monkeypatch.setattr(api.policyfeed, "PolicyStore", FakeStore)
    monkeypatch.setattr(api, "build_real", lambda path, today: {})
    monkeypatch.setattr(api.diagnosis, "run", lambda path, real, record, llm, **kw: seen.update(kw))
    assert api.write_diagnosis(tmp_path / "d.sqlite3", {"probs": {}}, object(), "m", TODAY) is True
    assert [p["title"] for p in seen["policies"]] == ["통화정책방향", "주택 공급 대책"]


def test_backtest_view_carries_walk_forward_and_turning_points():
    """신뢰도 검증 화면용 확장 필드(backtest.view_extras)가 기존 키를 덮지 않고 함께 나간다."""
    from macro import backtest as bt
    from macro.tests.test_macro_backtest import informative
    rep = bt.evaluate(informative())
    v = views.backtest_view(rep)
    assert v["rps"] == rep["models"][0]["rps"] and v["bss"] == rep["bss_vs_b1"]["value"]      # 기존 키는 그대로
    assert v["brier"] == rep["models"][0]["brier"] and v["accuracy"] == rep["models"][0]["accuracy"]
    assert {"walkForward", "turningPoints", "calibrationDetail", "combined", "extended", "method", "skillVsPrior"} <= set(v)
    assert len(v["calibrationDetail"]) == len(v["calibration"])
    old = {k: rep[k] for k in ("period", "evaluations", "class_counts", "models", "bss_vs_b1", "ece", "rpss_vs_b1", "rpss_vs_b2",
                               "bss_vs_b2", "calibration", "history")}
    legacy = views.backtest_view(old)                       # 새 키가 없는 옛 보고서 파일도 예외 없이 읽는다
    assert legacy["walkForward"] is None and legacy["combined"] is None and legacy["extended"] is None


def test_dashboard_marks_assumed_horizons_and_pairs_the_baseline(db):
    rec = pipeline.latest_records(db, limit=1)[0]
    plain = views.dashboard(rec)["targets"][0]["horizonAssumption"]
    assert plain["kind"] == "assumption" and plain["validated"] is False
    assert plain["modelHorizons"] == ["1M"] and plain["assumedHorizons"] == ["3M", "6M", "12M"]
    assert plain["baseline"] is None and plain["gapPp"] is None
    base = {h: {"up": 10, "hold": 80, "down": 10} for h in ("1M", "3M", "6M", "12M")}
    real = {"targets": {"targets": [{"id": "FED", "horizons": {}}, {"id": "BOK", "horizons": base, "version": "baseline:BOK@all-dir",
                                                                  "period": "2026-11-25"}]}}
    t = views.dashboard(rec, real=real)["targets"][0]
    paired = t["horizonAssumption"]
    assert paired["baseline"]["horizons"] == base and paired["baseline"]["isBaseline"] is True
    assert paired["gapPp"]["12M"] == {k: t["horizons"]["12M"][k] - base["12M"][k] for k in ("up", "hold", "down")}
    assert t["horizonMethod"]                                # 기존 설명 키는 그대로 둔다
