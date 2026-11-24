import json
import sqlite3

import pytest
import requests

from macro import sink
from macro.store import ObservationStore

RECORD = {
    "forecast_id": "fc_BOK_20261126_asof_20261125", "created_at": "2026-11-24T22:00:00Z", "meeting_date": "2026-11-26",
    "inputs_vintage": "2026-11-25", "probs": {"cut": 0.02, "hold": 0.48, "hike": 0.5}, "crisis_prob": 0.2,
    "pressure_index": 0.5, "signal_quality": 0.85, "signal_source": "mixed", "model_version": "ord_logit@loo-n40",
    "llm_model": "m", "payload_hash": "sha256:aa", "inputs_hash": "sha256:bb", "warnings": ["w1", "w2"],
    "agent_signals": [{"agent": "inflation", "abstain": False, "direction": "HAWKISH", "strength": 0.6},
                      {"agent": "labor", "abstain": True}, {"agent": "growth", "abstain": False, "direction": "DOVISH", "strength": 0.25}],
}


class Resp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status

    def json(self):
        return self._d


def test_audit_is_append_only_and_returns_doc(tmp_path):
    db = tmp_path / "a.sqlite3"
    doc = sink.audit(db, at="2026-11-25T00:00:00Z", event="forecast_run", ref="fc1", detail={"stored": True})
    assert doc["event"] == "forecast_run" and doc["stored"] is True and doc["_id"].startswith("audit-")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1
    for sql in ("UPDATE audit_log SET event = 'x'", "DELETE FROM audit_log"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql)
    conn.close()
    with pytest.raises(ValueError):
        sink.audit(db, at="", event="x", ref=None, detail={})


def test_forecast_doc_is_flat():
    d = sink.forecast_doc(RECORD)
    assert d["_id"] == RECORD["forecast_id"] and d["prob_hike"] == 0.5 and d["warning_count"] == 2
    assert d["agent_inflation_score"] == 0.6 and d["agent_growth_score"] == -0.25
    assert d["agent_labor_score"] is None and d["agent_labor_abstain"] is True
    assert all(not isinstance(v, (dict, list)) for v in d.values())


def test_indicator_docs_flags_revised_fallback(tmp_path):
    obs = ObservationStore(tmp_path / "o.sqlite3")
    obs.add({"indicator": "KR_CPI", "period": "2026-10", "vintage": "2026-11-05", "value": 120.7,
             "source": "ecos:revised_fallback", "retrieved_at": "2026-11-25T00:00:00Z"})
    docs = sink.indicator_docs(obs, "2026-11-25")
    assert len(docs) == 1 and docs[0]["revised_fallback"] is True and docs[0]["_id"] == "KR_CPI-2026-10-2026-11-05"
    assert sink.indicator_docs(obs, "2026-11-01") == []


def test_backtest_docs():
    from macro import backtest as bt
    from macro.tests.test_macro_backtest import informative
    rep = {**bt.evaluate(informative()), "generated_at": "2026-11-25T00:00:00Z"}
    docs = sink.backtest_docs(rep)
    assert len(docs) == 31 and docs[-1]["_id"] == "bt-summary" and docs[-1]["evaluations"] == 30


@pytest.mark.parametrize("url", ["http://elk.aitestbed.kr", "ftp://x", "not a url", ""])
def test_sink_rejects_insecure_or_bad_url(url):
    with pytest.raises(ValueError):
        sink.EsSink(url)


def test_bulk_ndjson_auth_and_tls_verify():
    seen = {}

    def http(url, **kw):
        seen.update(url=url, **kw)
        return Resp({"errors": False, "items": [{}, {}]})

    s = sink.EsSink("https://elk.example", api_key="KEYSECRET", http=http)
    out = s.bulk("macro_forecasts", [{"_id": "a", "x": 1}, {"_id": "b", "x": "한글"}])
    assert out == {"success": True, "indexed": 2}
    lines = seen["data"].decode("utf-8").strip().split("\n")
    assert json.loads(lines[0]) == {"index": {"_index": "macro_forecasts", "_id": "a"}} and json.loads(lines[1]) == {"x": 1}
    assert seen["verify"] is True and seen["headers"]["Authorization"] == "ApiKey KEYSECRET"
    assert s.bulk("i", []) == {"success": True, "indexed": 0}
    assert sink.EsSink("http://localhost:9200", http=http).local is True


def test_bulk_failure_statuses():
    assert sink.EsSink("https://e.example", http=lambda *a, **k: Resp({}, 401)).bulk("i", [{"_id": "a"}])["success"] is False
    assert sink.EsSink("https://e.example", http=lambda *a, **k: Resp({"errors": True, "items": [{}]})).bulk("i", [{"_id": "a"}])["success"] is False


def test_from_env():
    assert sink.EsSink.from_env({}) is None
    s = sink.EsSink.from_env({"MACRO_ES_URL": "https://elk.example/", "ELASTICSEARCH_USERNAME": "u", "ELASTICSEARCH_PASSWORD": "p"})
    assert s.url == "https://elk.example" and s._auth == ("u", "p")


def test_publish_is_non_blocking(tmp_path):
    assert sink.publish(None, {"i": [{"_id": "a"}]}) == {"enabled": False, "results": {}}

    def down(url, **kw):
        raise requests.ConnectionError("https://elk.example/?apikey=SECRET")

    out = sink.publish(sink.EsSink("https://elk.example", http=down), {"macro_forecasts": [{"_id": "a"}]})
    assert out["results"]["macro_forecasts"] == {"ok": False, "indexed": 0, "error": "ConnectionError"}
    assert "SECRET" not in json.dumps(out)


def test_publish_run_writes_sqlite_first_even_when_es_is_down(tmp_path):
    db = tmp_path / "r.sqlite3"
    ObservationStore(db)

    def down(url, **kw):
        raise requests.Timeout("x")

    out = sink.publish_run(db, {"record": RECORD, "stored": True, "alerts": []}, sink=sink.EsSink("https://e.example", http=down))
    assert not out["results"]["macro_audit_logs"]["ok"] and not out["results"]["macro_forecasts"]["ok"]
    assert out["results"]["macro_indicators"] == {"ok": True, "indexed": 0, "error": None}     # 보낼 문서가 없으면 호출하지 않는다
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT event, ref, detail FROM audit_log").fetchone()
    conn.close()
    assert row[0] == "forecast_run" and row[1] == RECORD["forecast_id"] and json.loads(row[2])["payload_hash"] == "sha256:aa"
    assert sink.publish_run(db, {"record": RECORD, "stored": False, "alerts": []})["enabled"] is False
