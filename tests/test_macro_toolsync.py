import csv
import io
import json
import shutil
import subprocess

import pytest

from macro import freeze, sink, toolsync as ts
from macro.store import ObservationStore

RECORD = {
    "forecast_id": "fc_BOK_20261126_asof_20261125", "run_id": "run_BOK_20261125", "created_at": "2026-11-24T22:00:00Z",
    "meeting_date": "2026-11-26", "inputs_vintage": "2026-11-25", "probs": {"cut": 0.02, "hold": 0.48, "hike": 0.5},
    "crisis_prob": 0.2, "pressure_index": 0.5, "signal_quality": 0.85, "signal_source": "mixed",
    "model_version": "ord_logit@loo-n40", "llm_model": "m", "inputs_hash": "sha256:bb", "warnings": [],
    "agent_signals": [{"agent": "inflation", "abstain": False, "direction": "HAWKISH", "strength": 0.6}],
    "inputs": {"raw": "대시보드에 싣지 않는 큰 입력"},
}
BACKTEST = {
    "period": "2021-01-15 ~ 2026-10-22", "evaluations": 2, "rps": 0.083, "bss": 0.35, "ece": 0.056,
    "skill": {"rpss_vs_b1": {"value": 0.41, "ci95": [0.1, 0.6], "significant": True},
              "rpss_vs_b2": {"value": -0.18, "ci95": [-0.5, 0.1], "significant": False}},
    "models": [{"name": "우리", "brier": 0.33, "rps": 0.083, "accuracy": 0.72, "kind": "ours"},
               {"name": "B1 경험 빈도", "brier": 0.51, "rps": 0.14, "accuracy": 0.66, "kind": "baseline"}],
    "history": [{"label": "2026-08-27", "actual": "up", "probs": {"down": 0, "hold": 66, "up": 34}},
                {"label": "2026-10-22", "actual": "hold", "probs": {"down": 0, "hold": 60, "up": 40}}],
    "caveats": ["표본이 수십 회라 신뢰구간이 넓다."], "generatedAt": "2026-11-24T23:14:12Z",
}
BUNDLE = {
    "as_of": "2026-11-29", "origin": "api",
    "forecasts": [
        {"forecast_id": "fc2", "meeting_date": None, "inputs_vintage": "2026-11-29", "created_at": "2026-11-28T15:14:04Z",
         "probs": {"cut": 0.0026, "hold": 0.6061, "hike": 0.3913}, "pressure_index": 0.386, "signal_source": "rules",
         "model_version": "ord_logit@loo-n47"},
        {"forecast_id": "fc1", "meeting_date": "2026-11-26", "inputs_vintage": "2026-11-25", "created_at": "2026-11-25T02:39:07Z",
         "probs": {"cut": 0.0023, "hold": 0.5803, "hike": 0.4174}, "pressure_index": 0.4, "signal_source": "mixed",
         "model_version": "ord_logit@loo-n47"}],
    "indicators": [
        {"id": "KR_BASE_RATE", "name": "한국은행 기준금리", "source": "ecos", "cycle": "D", "unit": "%", "period": "2026-11-26",
         "value": 3.25, "vintage": "2026-11-29"},
        {"id": "KR_CPI", "name": "소비자물가, 총지수", "source": "ecos", "cycle": "M", "unit": "지수", "period": "2026-10",
         "value": 120.7, "vintage": "2026-11-05"},
        {"id": "WLD_GDP", "name": "세계 성장률", "source": "worldbank", "cycle": "A", "unit": "%", "period": "2025",
         "value": 2.92, "vintage": "2026-11-20"},
        {"id": "KR_CARD_LOAN", "name": "카드론", "source": "ecos", "cycle": "M", "unit": "억원", "period": None,
         "value": None, "vintage": None}],
    "backtest": BACKTEST,
}


def make_db(tmp_path):
    db = tmp_path / "m.sqlite3"
    freeze.SnapshotStore(db).append(freeze.seal(RECORD))
    ObservationStore(db).add({"indicator": "KR_BASE_RATE", "period": "2026-11-26", "vintage": "2026-11-27", "value": 3.25,
                              "source": "ecos", "retrieved_at": "2026-11-27T00:00:00Z"})
    return db


def rows_of(panel):
    return list(csv.reader(io.StringIO(panel["targets"][0]["csvContent"])))


def panel(board, pid):
    return next(p for p in board["panels"] if p["id"] == pid)


# ---------------------------------------------------------------- 경과일

@pytest.mark.parametrize("period,as_of,expected", [
    ("2026-11-26", "2026-11-29", 3), ("2026-10", "2026-11-29", 29), ("2026Q3", "2026-11-29", 60), ("2025", "2026-11-29", 333),
    ("2026-11", "2026-11-29", 0),            # 시점의 마지막 날이 아직 오지 않았으면 0
    ("2024-02", "2024-03-01", 1),            # 윤년 2월 말일
    (None, "2026-11-29", None), ("", "2026-11-29", None), ("2026-13", "2026-11-29", None), ("2026Q5", "2026-11-29", None),
    ("2026-02-30", "2026-11-29", None), ("W47", "2026-11-29", None),
])
def test_age_days(period, as_of, expected):
    assert ts.age_days(period, as_of) == expected


# ---------------------------------------------------------------- 값 묶음

def test_snapshot_missing_db_makes_no_file(tmp_path):
    db = tmp_path / "none.sqlite3"
    out = ts.snapshot(db, today="2026-11-29")
    assert out == {"as_of": "2026-11-29", "origin": "none", "forecasts": [], "indicators": [], "backtest": None}
    assert not db.exists()


def test_snapshot_reads_db_in_public_shape(tmp_path):
    out = ts.snapshot(make_db(tmp_path), today="2026-11-29", backtest_path=tmp_path / "no.json")
    assert out["origin"] == "db" and out["backtest"] is None
    assert out["forecasts"][0]["forecast_id"] == RECORD["forecast_id"] and "inputs" not in out["forecasts"][0]
    rate = next(i for i in out["indicators"] if i["id"] == "KR_BASE_RATE")
    assert rate["period"] == "2026-11-26" and rate["value"] == 3.25 and "source_url" not in rate


class Resp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status

    def json(self):
        return self._d


def test_snapshot_from_api_verifies_tls_and_tolerates_missing_backtest():
    seen = []

    def http(url, **kw):
        seen.append((url, kw))
        if url.endswith("/v1/indicators"):
            return Resp({"asOf": "2026-11-29", "items": BUNDLE["indicators"]})
        if url.endswith("/v1/backtest/summary"):
            return Resp({}, 503)
        return Resp({"items": BUNDLE["forecasts"]})

    out = ts.snapshot_from_api("https://api.example/", http=http)
    assert out["as_of"] == "2026-11-29" and out["origin"] == "api" and out["backtest"] is None and len(out["forecasts"]) == 2
    assert all(kw["verify"] is True for _, kw in seen) and seen[0][0] == "https://api.example/v1/indicators"


def test_snapshot_from_api_rejects_http_and_propagates_failure():
    with pytest.raises(ValueError):
        ts.snapshot_from_api("http://api.example", http=lambda *a, **k: Resp({}))
    with pytest.raises(RuntimeError):
        ts.snapshot_from_api("https://api.example", http=lambda *a, **k: Resp({}, 500))


# ---------------------------------------------------------------- Elasticsearch

def test_es_batches_reuse_sink_format_and_skip_old_records(tmp_path):
    db = make_db(tmp_path)
    old = freeze.seal({"forecast_id": "fc_old", "created_at": "2026-11-20T00:00:00Z", "inputs_hash": "sha256:cc",
                       "inputs_vintage": "2026-11-20", "probs": {"cut": 0.1, "hold": 0.8, "hike": 0.1}})
    freeze.SnapshotStore(db).append(old)                      # 초기 형식: 필드가 모자란 기록
    out = ts.es_batches(db, "2026-11-29", tmp_path / "no.json")
    assert set(out) == {sink.IDX_FORECAST, sink.IDX_INDICATOR}
    assert [d["_id"] for d in out[sink.IDX_FORECAST]] == [RECORD["forecast_id"]]
    assert out[sink.IDX_FORECAST][0] == sink.forecast_doc(freeze.seal(RECORD))
    assert out[sink.IDX_INDICATOR][0]["_id"] == "KR_BASE_RATE-2026-11-26-2026-11-27"


# ---------------------------------------------------------------- Grafana 대시보드

def test_dashboard_carries_only_bundle_values():
    board = ts.grafana_dashboard(BUNDLE)
    assert board["uid"] == ts.DASHBOARD_UID and board["title"] == "Macro Intelligence"
    ids = [p["id"] for p in board["panels"]]
    assert len(ids) == len(set(ids))
    for p in board["panels"]:
        if p["type"] != "text":
            t = p["targets"][0]
            assert t["scenarioId"] == "csv_content" and t["datasource"]["uid"] == ts.DATASOURCE_UID
    assert rows_of(panel(board, 10)) == [["인하", "동결", "인상"], ["0.26", "60.61", "39.13"]]
    trend = rows_of(panel(board, 11))
    assert trend[1] == ["2026-11-25 11:39", "0.23", "58.03", "41.74"] and trend[2][0] == "2026-11-29 00:14"   # 오래된 것부터, KST
    assert rows_of(panel(board, 12))[1][:3] == ["2026-11-29", "2026-11-29 00:14", "일정 미확보"]
    assert "기준일 2026-11-29" in panel(board, 1)["options"]["content"] and "스냅샷" in panel(board, 1)["options"]["content"]


def test_dashboard_freshness_and_scores():
    board = ts.grafana_dashboard(BUNDLE)
    assert rows_of(panel(board, 20))[1] == ["4", "3", "1", "1"]            # 전체, 값 있음, 값 없음, 기준일에 새 값
    fresh = rows_of(panel(board, 21))
    assert fresh[0][:6] == ["지표", "출처 기관", "주기", "최신 시점", "수집일", "경과일"]
    assert [r[5] for r in fresh[1:]] == ["333", "29", "3"]                # 경과일이 긴 순
    assert fresh[1][:4] == ["세계 성장률", "World Bank", "연간", "2025"]
    assert fresh[2][0] == "소비자물가, 총지수"                             # 쉼표가 든 이름도 한 칸에 들어간다
    assert rows_of(panel(board, 22))[1] == ["한국은행 ECOS", "3", "2", "1", "2026-11-29"]
    assert ["월간", "1", "29", "29"] in rows_of(panel(board, 23))
    assert rows_of(panel(board, 30))[1] == ["2", "0.083", "0.33", "0.056", "0.72"]
    assert rows_of(panel(board, 31))[2][:2] == ["B1 경험 빈도", "기준선"]
    assert rows_of(panel(board, 32))[2] == ["RPSS · 기준선 B2 대비", "-0.18", "-0.5", "0.1", "아니오"]
    assert rows_of(panel(board, 34))[1:] == [["2026-08-27", "34"], ["2026-10-22", "60"]]      # 실현된 결과에 준 확률
    assert "신뢰구간" in panel(board, 33)["options"]["content"]


def test_dashboard_with_no_data_says_so():
    board = ts.grafana_dashboard({"as_of": "2026-11-29", "origin": "none", "forecasts": [], "indicators": [], "backtest": None})
    assert [p["type"] for p in board["panels"]] == ["text"] * 4
    assert "없습니다" in board["panels"][1]["options"]["content"]


# ---------------------------------------------------------------- n8n 감시 워크플로

def test_watch_workflow_has_no_secrets_and_reads_public_url_only():
    wf = ts.n8n_watch_workflow("https://api.example/")
    assert wf["name"].startswith("Macro Intelligence - ") and wf["settings"]["timezone"] == "Asia/Seoul"
    assert [n["type"].split(".")[-1] for n in wf["nodes"]] == ["scheduleTrigger", "httpRequest", "code"]
    assert all("credentials" not in n for n in wf["nodes"])
    http = wf["nodes"][1]["parameters"]
    assert http == {"method": "GET", "url": "https://api.example/v1/dashboard/KR", "options": {"timeout": 60000}}
    rule = wf["nodes"][0]["parameters"]["rule"]["interval"][0]
    assert (rule["field"], rule["triggerAtHour"], rule["triggerAtMinute"]) == ("days", 8, 0)
    assert list(wf["connections"]) == [wf["nodes"][0]["name"], wf["nodes"][1]["name"]]
    assert ts.n8n_watch_workflow()["nodes"][0]["id"] == ts.n8n_watch_workflow()["nodes"][0]["id"]    # 다시 만들어도 같다
    with pytest.raises(ValueError):
        ts.n8n_watch_workflow("http://api.example")


@pytest.mark.skipif(shutil.which("node") is None, reason="node 가 없으면 감시 스크립트를 실행해 볼 수 없다")
def test_watch_script_fails_on_stale_dashboard(tmp_path):
    def dash(vintage, diag):
        return {"asOf": {"vintage": vintage}, "real": {"diagnosis": {"asOf": diag}} if diag else {}, "dataSource": "live", "stale": False}

    cases = [dash("2026-11-30", "2026-11-30"), dash("2026-11-30", "2026-11-29"),      # 통과: 진단은 어제 것까지 허용
             dash("2026-11-29", "2026-11-30"), dash("2026-11-30", "2026-11-28"),      # 실패: 예측이 어제 / 진단이 그제
             dash("2026-11-30", None), {}, {"asOf": None, "real": None}]              # 실패: 진단 없음 / 빈 응답
    script = "\n".join([
        f"const code = {json.dumps(ts.WATCH_JS)};", f"const cases = {json.dumps(cases)};",
        "Date.now = () => Date.parse('2026-11-29T23:00:00Z');          // KST 로는 2026-11-30 08:00",
        "const fn = new Function('$input', code);",
        "console.log(JSON.stringify(cases.map((c) => { try { return { ok: true, json: fn({ first: () => ({ json: c }) })[0].json }; }"
        " catch (e) { return { ok: false, msg: e.message }; } })));"])
    path = tmp_path / "watch.js"
    path.write_text(script, encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True).stdout)
    assert [o["ok"] for o in out] == [True, True, False, False, False, False, False]
    assert out[0]["json"] == {"ok": True, "today": "2026-11-30", "vintage": "2026-11-30", "diagnosisAsOf": "2026-11-30",
                              "dataSource": "live", "stale": False}
    assert "asOf.vintage=2026-11-29 (expected 2026-11-30)" in out[2]["msg"]
    assert "real.diagnosis.asOf=2026-11-28 (expected >= 2026-11-29)" in out[3]["msg"]
    assert "asOf.vintage=null" in out[5]["msg"] and "real.diagnosis.asOf=null" in out[5]["msg"]


# ---------------------------------------------------------------- run(): 가짜 도구

class Grafana:
    def __init__(self, ds=True, dash=True, status=404, upsert_ok=True):
        self.ds, self.dash, self.status, self.upsert_ok, self.calls = ds, dash, status, upsert_ok, []

    def _get(self, have):
        return {"success": True, "data": {"secret": "TOKEN-SECRET"}} if have else {"success": False, "http_status": self.status}

    def get_datasource(self, uid):
        return self._get(self.ds)

    def get_dashboard(self, uid):
        return self._get(self.dash)

    def create_datasource(self, name, ds_type, uid, **kw):
        self.calls.append(("datasource", name, ds_type, uid, kw))
        return {"success": True}

    def upsert_dashboard(self, dashboard, message="", overwrite=True):
        self.calls.append(("dashboard", dashboard, message))
        return {"success": self.upsert_ok, "data": {"url": "https://g/d/x?auth=TOKEN-SECRET"}}


class N8n:
    def __init__(self, names=(ts.HEARTBEAT_NAME, ts.WATCH_NAME), last="success", list_ok=True):
        self.flows = {n: {"id": f"id-SECRET-{i}", "name": n, "active": True} for i, n in enumerate(names)}
        self.last, self.list_ok, self.calls = last, list_ok, []

    def find_workflow(self, name):
        return {"success": True, "workflow": self.flows.get(name)} if self.list_ok else {"success": False, "http_status": 401}

    def create_workflow(self, name, nodes, connections, settings=None):
        self.calls.append(("create", name))
        self.flows[name] = {"id": "id-SECRET-new", "name": name, "active": False}
        return {"success": True, "workflow": dict(self.flows[name])}

    def activate_workflow(self, workflow_id):
        self.calls.append(("activate", workflow_id))
        return {"success": True, "active": True}

    def list_executions(self, workflow_id=None, limit=20):
        return {"success": True, "executions": [{"status": self.last, "startedAt": "2026-11-29T09:07:31.015Z", "id": "SECRET"}]}


class Airbyte:
    def _list(self, n):
        return {"success": True, "status_code": 200, "data": {"data": [{"name": "x", "configuration": "TOKEN-SECRET"}] * n}}

    def list_workspaces(self):
        return self._list(1)

    def list_sources(self):
        return self._list(0)

    def list_destinations(self):
        return self._list(0)

    def list_connections(self):
        return {"success": False, "status_code": 500}

    def trigger_sync(self, connection_id):
        raise AssertionError("동기화는 크레딧을 쓴다. 불리면 안 된다")


class Superset:
    def list_databases(self):
        return {"success": True, "count": 0, "result": []}

    def list_dashboards(self):
        return {"success": True, "count": 0, "result": []}


class Sim:
    def list_workspaces(self):
        return {"success": True, "data": [{"id": "ws-SECRET", "name": "w"}]}

    def list_workflows(self, workspace_id=None):
        return {"success": True, "workflows": [{"name": "default-agent", "isDeployed": False}]}

    def execute_workflow(self, *a, **k):
        raise AssertionError("실행은 사용량이 든다. 불리면 안 된다")


class Appsmith:
    def check_health(self):
        return {"status": "healthy", "instance_url": "https://a"}

    def list_applications(self):
        return {"status": "partial", "message": "SSO"}


def loader_of(**over):
    tools = {"grafana": Grafana(), "n8n": N8n(), "airbyte": Airbyte(), "superset": Superset(), "sim": Sim(), "appsmith": Appsmith(), **over}
    return lambda name: tools[name]


def test_run_updates_dashboard_and_reports_each_tool():
    g = Grafana()
    out = ts.run(bundle=BUNDLE, loader=loader_of(grafana=g), sink_factory=lambda: None)
    assert set(out["tools"]) == set(ts.integrations.TOOLS) and out["as_of"] == "2026-11-29" and out["origin"] == "api"
    assert out["tools"]["grafana"] == {"ok": True, "status": "ok", "dashboard": "Macro Intelligence", "as_of": "2026-11-29",
                                       "panels": 13, "created": []}
    assert [c[0] for c in g.calls] == ["dashboard"] and g.calls[0][1]["uid"] == ts.DASHBOARD_UID
    assert out["tools"]["n8n"]["ok"] and out["tools"]["n8n"]["alerts"] == [] and out["tools"]["n8n"]["created"] == []
    assert out["tools"]["n8n"]["workflows"][ts.WATCH_NAME] == {"exists": True, "active": True, "last_status": "success",
                                                              "last_started": "2026-11-29T09:07:31.015Z"}
    assert out["tools"]["airbyte"] == {"ok": True, "status": "ok", "workspaces": 1, "sources": 0, "destinations": 0,
                                       "connections": None, "sync_triggered": False}
    assert out["tools"]["superset"] == {"ok": True, "status": "ok", "databases": 0, "dashboards": 0}
    assert out["tools"]["sim"] == {"ok": True, "status": "ok", "workspaces": 1, "workflows": 1, "deployed": 0, "executed": False}
    assert out["tools"]["appsmith"] == {"ok": True, "status": "ok", "api": "sso_required"}
    assert out["tools"]["elastic"] == {"ok": False, "status": "skipped", "reason": "MACRO_ES_URL 미설정"}
    assert out["skipped"] == ["elastic"] and out["failed"] == [] and len(out["ok"]) == 6
    assert "SECRET" not in json.dumps(out, ensure_ascii=False)


def test_run_never_raises_when_clients_are_missing(tmp_path):
    def loader(name):
        raise ModuleNotFoundError("No module named 'x' token=SECRET")

    out = ts.run(tmp_path / "none.sqlite3", loader=loader, sink_factory=lambda: None, today="2026-11-29")
    assert out["origin"] == "none" and out["ok"] == [] and out["skipped"] == ["elastic"]
    assert set(out["failed"]) == set(ts.integrations.TOOLS) - {"elastic"}
    assert out["tools"]["n8n"] == {"ok": False, "status": "failed", "error": "ModuleNotFoundError"}
    assert "SECRET" not in json.dumps(out, ensure_ascii=False)


def test_run_does_not_create_remote_resources_without_provision():
    g, n = Grafana(ds=False, dash=False), N8n(names=(ts.HEARTBEAT_NAME,))
    out = ts.run(bundle=BUNDLE, loader=loader_of(grafana=g, n8n=n), sink_factory=lambda: None)
    assert g.calls == [] and n.calls == []
    assert out["tools"]["grafana"]["status"] == "missing" and out["tools"]["grafana"]["dashboard"] is False
    assert out["tools"]["n8n"]["status"] == "missing" and out["tools"]["n8n"]["workflows"][ts.WATCH_NAME] == {"exists": False}
    assert {"grafana", "n8n"} <= set(out["failed"])


def test_provision_creates_missing_resources_once():
    g, n = Grafana(ds=False, dash=False), N8n(names=(ts.HEARTBEAT_NAME,))
    out = ts.run(bundle=BUNDLE, loader=loader_of(grafana=g, n8n=n), sink_factory=lambda: None, provision=True,
                 api_base="https://api.example")
    assert g.calls[0][:4] == ("datasource", ts.DATASOURCE_NAME, ts.DATASOURCE_TYPE, ts.DATASOURCE_UID) and g.calls[0][4] == {}
    assert out["tools"]["grafana"]["created"] == [ts.DATASOURCE_NAME, ts.DASHBOARD_TITLE]
    assert n.calls == [("create", ts.WATCH_NAME), ("activate", "id-SECRET-new")]
    assert out["tools"]["n8n"]["created"] == [ts.WATCH_NAME] and out["tools"]["n8n"]["workflows"][ts.WATCH_NAME]["active"] is True
    n.calls.clear()
    again = ts.run(bundle=BUNDLE, loader=loader_of(grafana=Grafana(), n8n=n), sink_factory=lambda: None, provision=True)
    assert n.calls == [] and again["tools"]["n8n"]["created"] == [] and again["tools"]["grafana"]["created"] == []


def test_grafana_is_not_overwritten_with_empty_values_or_on_unknown_state():
    empty = {"as_of": "2026-11-29", "origin": "none", "forecasts": [], "indicators": [], "backtest": None}
    g = Grafana()
    out = ts.run(bundle=empty, loader=loader_of(grafana=g), sink_factory=lambda: None)
    assert g.calls == [] and out["tools"]["grafana"]["status"] == "skipped"
    g = Grafana(ds=False, dash=False, status=500)                # 404 가 아닌 실패: 있는지 없는지 모른다
    out = ts.run(bundle=BUNDLE, loader=loader_of(grafana=g), sink_factory=lambda: None, provision=True)
    assert g.calls == [] and out["tools"]["grafana"] == {"ok": False, "status": "failed", "error": "RuntimeError"}
    out = ts.run(bundle=BUNDLE, loader=loader_of(grafana=Grafana(upsert_ok=False)), sink_factory=lambda: None)
    assert out["tools"]["grafana"]["status"] == "failed"


def test_n8n_reports_failed_watch_and_lookup_failure():
    out = ts.run(bundle=BUNDLE, loader=loader_of(n8n=N8n(last="error")), sink_factory=lambda: None)
    assert out["tools"]["n8n"]["ok"] is True and out["tools"]["n8n"]["alerts"] == [ts.HEARTBEAT_NAME, ts.WATCH_NAME]
    out = ts.run(bundle=BUNDLE, loader=loader_of(n8n=N8n(list_ok=False)), sink_factory=lambda: None, provision=True)
    assert out["tools"]["n8n"] == {"ok": False, "status": "failed", "error": "RuntimeError"}


def test_elastic_publishes_db_documents_when_sink_is_configured(tmp_path):
    db, sent = make_db(tmp_path), {}

    class Es:
        def __init__(self, ok=True):
            self.ok = ok

        def bulk(self, index, docs):
            sent[index] = [d["_id"] for d in docs]
            return {"success": self.ok, "indexed": len(docs)}

    out = ts.run(db, loader=loader_of(), sink_factory=lambda: Es(), today="2026-11-29", backtest_path=tmp_path / "no.json")
    assert out["origin"] == "db" and out["tools"]["elastic"] == {"ok": True, "status": "ok", "indexed": {"macro_forecasts": 1, "macro_indicators": 1}}
    assert sent == {"macro_forecasts": [RECORD["forecast_id"]], "macro_indicators": ["KR_BASE_RATE-2026-11-26-2026-11-27"]}
    out = ts.run(db, loader=loader_of(), sink_factory=lambda: Es(ok=False), today="2026-11-29", backtest_path=tmp_path / "no.json")
    assert out["tools"]["elastic"]["status"] == "failed" and "elastic" in out["failed"]
    out = ts.run(bundle=BUNDLE, loader=loader_of(), sink_factory=lambda: Es())       # 공개 API 값만 있을 때: DB 가 없어 색인하지 않는다
    assert out["tools"]["elastic"] == {"ok": False, "status": "skipped", "reason": "DB 없음"}


def test_broken_db_is_contained(tmp_path):
    bad = tmp_path / "bad.sqlite3"
    bad.write_bytes(b"not a database, just bytes " * 40)
    out = ts.run(bad, loader=loader_of(), sink_factory=lambda: None, today="2026-11-29")
    assert out["snapshot_error"] == "DatabaseError" and out["origin"] == "none"
    assert out["tools"]["grafana"]["status"] == "skipped" and out["tools"]["superset"]["ok"] is True


def test_main_prints_summary_and_survives_api_failure(monkeypatch, capsys):
    seen = {}

    def fake_run(db, **kw):
        seen.update(db=db, **kw)
        return {"as_of": kw["bundle"]["as_of"] if kw["bundle"] else None, "tools": {}}

    monkeypatch.setattr(ts, "run", fake_run)
    monkeypatch.setattr(ts, "snapshot_from_api", lambda base: {**BUNDLE, "seen_base": base})
    assert ts.main(["--from-api", "--provision"]) == 0
    assert seen["db"] is None and seen["provision"] is True and seen["bundle"]["seen_base"] == ts.PUBLIC_API
    assert json.loads(capsys.readouterr().out)["as_of"] == "2026-11-29"

    def boom(base):
        raise RuntimeError("/v1/indicators HTTP 500")

    monkeypatch.setattr(ts, "snapshot_from_api", boom)
    assert ts.main(["--from-api", "https://api.example"]) == 0
    assert seen["bundle"]["origin"] == "none" and "공개 API 조회 실패(RuntimeError)" in capsys.readouterr().out
    assert ts.main(["--db", "x.sqlite3"]) == 0 and seen["db"] == "x.sqlite3" and seen["bundle"] is None
