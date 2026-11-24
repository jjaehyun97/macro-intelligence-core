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
    assert cpi["series"] and cpi["details"]
    assert d["backtest"] is None and len(d["disclaimers"]) == 5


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
