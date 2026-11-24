import json
from datetime import date, datetime, timezone

import pytest
import requests

from macro import freeze, ingest, live_snapshot as ls

TODAY = date(2026, 11, 25)
NOW = datetime(2026, 11, 25, 3, 0, tzinfo=timezone.utc)  # 12:00 KST
MEETING = date(2026, 11, 26)


def daily(latest, prev):
    return {"latest": [{"time": f"202611{20 + i}", "value": v, "item": "x"} for i, v in enumerate(latest)],
            "prev_1m": [{"time": "20261023", "value": prev, "item": "x"}]}


def monthly(item, p, now, prev, year_ago, year_ago_prev):
    return {"recent": [{"time": ls._ym_shift(p, 1), "value": prev, "item": item}, {"time": p, "value": now, "item": item}],
            "year_ago": [{"time": ls._ym_shift(p, 13), "value": year_ago_prev, "item": item},
                         {"time": ls._ym_shift(p, 12), "value": year_ago, "item": item}]}


def make_raw():
    fred = lambda vals: [{"time": f"2026-{m:02d}-{d:02d}", "value": v} for (m, d), v in vals]  # noqa: E731
    vix = [((1 + i // 25, 1 + i % 25), 18.0 + (i % 5)) for i in range(250)] + [((11, 20), 35.89), ((11, 23), 26.62)]
    return {
        "KR_BASE_RATE": daily([3.0, 3.0], 3.0),
        "KR_KTB3Y": daily([3.623, 3.64], 3.5),
        "KR_MSB1Y": daily([3.548, 3.562], 3.4),
        "KR_CD91": daily([3.39, 3.39], 3.3),
        "USDKRW": daily([1337.3, 1346.6], 1320.0),
        "KR_CPI": monthly("총지수", "202610", 120.73, 120.43, 117.5, 117.4),
        "KR_BASE_RATE_M": [{"time": "202602", "value": 2.5, "item": "x"}, {"time": "202608", "value": 3.0, "item": "x"}],
        "VIX": fred(vix),
        "FED_UPPER": fred([((11, 23), 4.5)]),
    }


def good_llm(system, user):
    feats = json.loads(user.split("<features>\n")[1].split("\n</features>")[0])
    return json.dumps({"direction": "HAWKISH", "strength": 0.5, "trend": "STABLE",
                       "key_drivers": [{"feature_id": feats[0]["id"], "value": feats[0]["value"]}],
                       "rationale": "지표가 긴축 압력을 가리킨다."}, ensure_ascii=False)


def test_ym_helpers_cross_year():
    assert ls._ym(date(2026, 1, 15), 1) == "202512"
    assert ls._ym_shift("202610", 12) == "202510"
    assert ls._ym_shift("202601", 13) == "202412"


def test_build_features_values_and_crisis_conditions():
    feats, crisis, warn = ls.build_features(make_raw(), TODAY)
    by_id = {x["id"]: x["value"] for a in feats.values() for x in a}
    assert by_id["KR_CPI.yoy"] == pytest.approx(round((120.73 / 117.5 - 1) * 100, 2))
    assert by_id["KR_CPI.target_gap"] == pytest.approx(by_id["KR_CPI.yoy"] - 2.0, abs=0.011)
    assert by_id["KR_KTB3Y.spread_vs_base"] == 0.64
    assert by_id["USDKRW.max_daily_move_5d"] == pytest.approx(0.70, abs=0.01)
    assert by_id["KR_US.policy_gap"] == -1.5
    assert by_id["KR_BASE_RATE.chg_9m"] == 0.5
    assert crisis == {"vix_ge_30_last_5d": True, "usdkrw_daily_move_ge_2pct_last_5d": False,
                      "short_spread_z_ge_2_5": None}
    assert feats["growth"] == [] and any("growth: 입력 지표 없음" in w for w in warn)


def test_build_features_is_deterministic_and_handles_empty():
    assert ls.build_features(make_raw(), TODAY) == ls.build_features(make_raw(), TODAY)
    feats, crisis, _ = ls.build_features({}, TODAY)
    assert all(v == [] for v in feats.values()) and set(crisis.values()) == {None}


def test_build_record_sealed_and_consistent():
    rec = ls.build_record(make_raw(), meeting_date=MEETING, now=NOW, llm=good_llm, llm_model="m")
    assert freeze.verify(rec)
    assert rec["forecast_id"] == "fc_BOK_NEXT_20261126" and rec["created_at"] == "2026-11-25T03:00:00Z"
    assert sum(rec["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(rec["scenarios"].values()) == pytest.approx(1.0, abs=1e-3)
    assert rec["pressure_index"] == 0.5 and rec["probs"]["hike"] > rec["probs"]["cut"]
    assert rec["crisis_prob"] == 0.20
    abstained = {s["agent"] for s in rec["agent_signals"] if s["abstain"]}
    assert abstained == {"growth", "labor"} and rec["signal_quality"] == 0.7
    assert rec["inputs_hash"] == freeze.sha256_of(rec["inputs"])


def test_build_record_without_llm_falls_back_to_prior():
    rec = ls.build_record(make_raw(), meeting_date=MEETING, now=NOW, llm=None, llm_model=None)
    assert rec["pressure_index"] == 0.0 and rec["signal_quality"] == 0.0 and rec["llm_model"] is None
    assert rec["probs"]["hold"] == pytest.approx(0.7616, abs=1e-3)


@pytest.mark.parametrize("now", [datetime(2026, 11, 25, 15, 0, tzinfo=timezone.utc),  # 11/26 00:00 KST
                                 datetime(2026, 11, 27, 0, 0, tzinfo=timezone.utc)])
def test_build_record_refuses_on_or_after_meeting_day(now):
    with pytest.raises(ValueError, match="사전 스냅샷"):
        ls.build_record(make_raw(), meeting_date=MEETING, now=now, llm=None, llm_model=None)


def test_build_record_requires_timezone():
    with pytest.raises(ValueError):
        ls.build_record(make_raw(), meeting_date=MEETING, now=datetime(2026, 11, 25), llm=None, llm_model=None)


def test_collect_tolerates_partial_failure():
    def ecos(stat, cycle, start, end, item):
        if stat == "731Y001":
            raise ingest.IngestError("boom")
        return [{"time": end, "value": 1.0, "item": "x"}]

    raw, warn = ls.collect(TODAY, ecos=ecos, fred=lambda sid, start: [])
    assert "USDKRW" not in raw and "KR_CPI" in raw and any("USDKRW 수집 실패" in w for w in warn)


class Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_ecos_rows_parses_and_uses_sample_key(monkeypatch):
    monkeypatch.delenv("ECOS_API_KEY", raising=False)
    urls = []
    payload = {"StatisticSearch": {"row": [
        {"TIME": "20261124", "DATA_VALUE": "3.64", "ITEM_NAME1": "국고채(3년)", "ITEM_NAME2": None, "UNIT_NAME": "연%"},
        {"TIME": "20261123", "DATA_VALUE": "3.623", "ITEM_NAME1": "국고채(3년)", "ITEM_NAME2": None, "UNIT_NAME": "연%"},
        {"TIME": "20261122", "DATA_VALUE": None, "ITEM_NAME1": "국고채(3년)", "ITEM_NAME2": None, "UNIT_NAME": "연%"}]}}
    rows = ingest.ecos_rows("817Y002", "D", "20261117", "20261125", "010200000",
                            http=lambda url, timeout: urls.append(url) or Resp(payload=payload))
    assert [r["time"] for r in rows] == ["20261123", "20261124"] and rows[1]["value"] == 3.64
    assert "/sample/json/kr/1/10/" in urls[0]


def test_ecos_rows_no_data_and_error():
    no_data = Resp(payload={"RESULT": {"CODE": "INFO-200", "MESSAGE": "해당하는 데이터가 없습니다."}})
    assert ingest.ecos_rows("s", "D", "a", "b", "i", http=lambda url, timeout: no_data) == []
    bad = Resp(payload={"RESULT": {"CODE": "INFO-100", "MESSAGE": "인증키가 유효하지 않습니다."}})
    with pytest.raises(ingest.IngestError, match="INFO-100"):
        ingest.ecos_rows("s", "D", "a", "b", "i", http=lambda url, timeout: bad)


def test_get_retries_then_fails_without_leaking_key(monkeypatch):
    monkeypatch.setenv("ECOS_API_KEY", "SECRETKEY123")
    calls, sleeps = [], []

    def http(url, timeout):
        calls.append(url)
        raise requests.ConnectionError(f"failed {url}")

    with pytest.raises(ingest.IngestError) as e:
        ingest.ecos_rows("s", "D", "a", "b", "i", http=http, sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [1, 2]
    assert "SECRETKEY123" not in str(e.value)
    assert "SECRETKEY123" not in ingest.ecos_url("s", "D", "a", "b", "i")


def test_get_recovers_after_http_error():
    replies = iter([Resp(status=503), Resp(text="observation_date,VIXCLS\n2026-11-20,35.89\n2026-11-21,.\n")])
    rows = ingest.fred_rows("VIXCLS", "2026-11-01", http=lambda url, timeout: next(replies), sleep=lambda s: None)
    assert rows == [{"time": "2026-11-20", "value": 35.89}]


def test_fred_rows_rejects_unexpected_format():
    with pytest.raises(ingest.IngestError):
        ingest.fred_rows("VIXCLS", "2026-11-01", http=lambda url, timeout: Resp(text="<html>error</html>"))
