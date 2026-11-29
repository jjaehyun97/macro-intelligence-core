from datetime import date

import pytest
import requests

from macro import catalog, collect
from macro import extsources as x
from macro.catalog import Indicator
from macro.ingest import IngestError
from macro.store import ObservationStore

S, E = date(2026, 6, 1), date(2026, 11, 25)


class Resp:
    def __init__(self, body=None, status=200, text=""):
        self._body, self.status_code, self.text = body, status, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def http(resp, calls=None):
    def get(url, **kw):
        if calls is not None:
            calls.append(url)
        return resp(url) if callable(resp) else resp
    return get


def ind(source, code, cycle="M"):
    return Indicator("X", "x", source, code, cycle, "%", "global")


def periods(rows):
    return [(r["period"], r["value"]) for r in rows]


def test_sdmx_parses_sorts_and_filters_range():
    text = "﻿FREQ,TIME_PERIOD,OBS_VALUE\nM,2026-10,2.5\nM,2026-07,2.75\nM,2026-05,3\nM,2026-08,\nM,2026-09,NaN\n"
    calls = []
    rows = x.fetch_sdmx(ind("bis", "WS_CBPOL/M.XM"), S, E, http=http(Resp(text=text), calls))
    assert periods(rows) == [("2026-07", 2.75), ("2026-10", 2.5)]
    assert "WS_CBPOL/1.0/M.XM?startPeriod=2026-06" in calls[0]


def test_sdmx_daily_uses_full_date_and_rejects_other_formats():
    calls = []
    text = "TIME_PERIOD,OBS_VALUE\n2026-11-24,2.5\n"
    rows = x.fetch_sdmx(ind("ecb", "FM/D.K", "D"), S, E, http=http(Resp(text=text), calls))
    assert periods(rows) == [("2026-11-24", 2.5)]
    assert "startPeriod=2026-06-01" in calls[0]
    with pytest.raises(IngestError):
        x.fetch_sdmx(ind("oecd", "F/K"), S, E, http=http(Resp(text="<html>error</html>")))


@pytest.mark.parametrize("status", [429, 500])
def test_http_errors_become_ingest_error(status):
    with pytest.raises(IngestError, match="HTTP"):
        x.fetch_treasury(ind("treasury", "v2/a:b", "D"), S, E, http=http(Resp(status=status)))


def test_network_failure_and_non_json():
    def boom(url, **kw):
        raise requests.ConnectionError("secret-url-should-not-leak")
    with pytest.raises(IngestError) as e:
        x.fetch_bcb(ind("bcb", "432", "D"), S, E, http=boom)
    assert "secret" not in str(e.value)
    with pytest.raises(IngestError):
        x.fetch_worldbank(ind("worldbank", "KR/G", "A"), S, E, http=http(Resp(None)))


def test_eurostat_jsonstat_and_bad_shape():
    body = {"dimension": {"time": {"category": {"index": {"2026-09": 0, "2026-10": 1, "2026-11": 2}}}},
            "value": {"0": 2.1, "1": 2.0}}
    rows = x.fetch_eurostat(ind("eurostat", "d?geo=EA"), S, E, http=http(Resp(body)))
    assert periods(rows) == [("2026-09", 2.1), ("2026-10", 2.0)]
    with pytest.raises(IngestError):
        x.fetch_eurostat(ind("eurostat", "d?geo=EA"), S, E, http=http(Resp({"error": 1})))


def test_worldbank_annual_skips_null_and_out_of_range():
    body = [{"page": 1}, [{"date": "2026", "value": None}, {"date": "2025", "value": 1.0}, {"date": "2019", "value": 2.2}]]
    rows = x.fetch_worldbank(ind("worldbank", "KR/NY.GDP", "A"), date(2021, 1, 1), E, http=http(Resp(body)))
    assert periods(rows) == [("2025", 1.0)]
    with pytest.raises(IngestError):
        x.fetch_worldbank(ind("worldbank", "KR/NY.GDP", "A"), S, E, http=http(Resp([{"message": "bad"}])))


def test_bls_posts_ten_year_window_and_drops_annual_average():
    sent = {}

    def post(url, json, **kw):
        sent.update(json)
        return Resp({"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"data": [
            {"year": "2026", "period": "M10", "value": "38.00"}, {"year": "2026", "period": "M13", "value": "37"},
            {"year": "2026", "period": "M09", "value": "-"}]}]}})
    rows = x.fetch_bls(ind("bls", "CES05"), date(2010, 1, 1), E, post=post)
    assert periods(rows) == [("2026-10", 38.0)]
    assert sent == {"seriesid": ["CES05"], "startyear": "2017", "endyear": "2026"}
    with pytest.raises(IngestError, match="BLS"):
        x.fetch_bls(ind("bls", "CES05"), S, E, post=lambda *a, **k: Resp({"status": "REQUEST_NOT_PROCESSED"}))


def test_treasury_reads_named_field():
    body = {"data": [{"record_date": "2026-11-23", "amt": "40.5"}, {"record_date": "2026-11-20", "amt": "null"}]}
    rows = x.fetch_treasury(ind("treasury", "v2/x:amt", "D"), S, E, http=http(Resp(body)))
    assert periods(rows) == [("2026-11-23", 40.5)]
    with pytest.raises(IngestError):
        x.fetch_treasury(ind("treasury", "v2/x:amt", "D"), S, E, http=http(Resp({"error": "x"})))


def test_binance_pages_until_short_batch():
    day = 86_400_000
    calls = []

    def resp(url):
        start = int(url.split("startTime=")[1].split("&")[0])
        n = 1000 if len(calls) == 1 else 3
        return Resp([[start + i * day, "0", "0", "0", str(100 + i)] for i in range(n)])
    rows = x.fetch_binance(ind("binance", "BTCUSDT", "D"), S, date(2030, 1, 1), http=http(resp, calls))
    assert len(calls) == 2 and len(rows) == 1003
    assert rows[0]["period"] == "2026-06-01" and rows[0]["value"] == 100.0
    first = int(calls[0].split("startTime=")[1].split("&")[0])
    assert f"startTime={first + 1000 * day}" in calls[1]


def test_coingecko_snapshot_is_dated_today():
    body = {"data": {"market_cap_percentage": {"btc": 57.7}, "total_market_cap": {"usd": 2e12}}}
    rows = x.fetch_coingecko(ind("coingecko", "btc_dominance", "D"), S, E, http=http(Resp(body)))
    assert periods(rows) == [("2026-11-25", 57.7)]
    with pytest.raises(IngestError):
        x.fetch_coingecko(ind("coingecko", "total_mcap_usd", "D"), S, E, http=http(Resp({"data": {}})))


def test_gdelt_throttles_and_encodes_query(monkeypatch):
    monkeypatch.setattr(x, "_last_gdelt", 0.0)
    body = {"timeline": [{"data": [{"date": "20261124T000000Z", "value": 0.9}, {"date": "bad", "value": 1}]}]}
    calls, slept, now = [], [], iter([100.0, 100.0, 101.0, 101.0])
    kw = dict(http=http(Resp(body), calls), sleep=slept.append, clock=lambda: next(now))
    assert periods(x.fetch_gdelt(ind("gdelt", "trade war", "D"), S, E, **kw)) == [("2026-11-24", 0.9)]
    x.fetch_gdelt(ind("gdelt", "trade war", "D"), S, E, **kw)
    assert slept == [5.0] and "query=trade%20war" in calls[0]
    monkeypatch.setattr(x, "_last_gdelt", 0.0)
    assert x.fetch_gdelt(ind("gdelt", "t", "D"), S, E, http=http(Resp({})), clock=lambda: 0.0) == []


def test_bcb_converts_brazilian_dates_and_drops_future():
    body = [{"data": "24/11/2026", "valor": "13.75"}, {"data": "07/12/2026", "valor": "13.75"}, {"data": "x", "valor": "1"}]
    calls = []
    assert periods(x.fetch_bcb(ind("bcb", "432", "D"), S, E, http=http(Resp(body), calls))) == [("2026-11-24", 13.75)]
    assert "dataInicial=01/06/2026" in calls[0]
    with pytest.raises(IngestError):
        x.fetch_bcb(ind("bcb", "432", "D"), S, E, http=http(Resp({"erro": 1})))


def test_ibge_monthly_and_bad_shape():
    body = [{"resultados": [{"series": [{"serie": {"202608": "5.3", "202609": "...", "202610": "5.1"}}]}]}]
    rows = x.fetch_ibge(ind("ibge", "6381/4099"), S, E, http=http(Resp(body)))
    assert periods(rows) == [("2026-08", 5.3), ("2026-10", 5.1)]
    with pytest.raises(IngestError):
        x.fetch_ibge(ind("ibge", "6381/4099"), S, E, http=http(Resp([])))


def test_every_catalog_source_has_a_fetcher_and_annual_period_end():
    assert set(catalog.SOURCES) == set(collect.FETCHERS)
    # 수집기만 준비된 소스(카탈로그 이름 등록을 기다린다)는 등록 표에 들어가지 않고, 그 밖의 이름이 새어 나가지도 않는다
    assert x.FETCHERS == {k: f for k, f in x.ALL_FETCHERS.items() if k in catalog.SOURCES}
    assert set(x.ALL_FETCHERS) - set(catalog.SOURCES) <= {"imf", "ofr", "estat"}
    assert collect.period_end("2025") == date(2025, 12, 31)
    wb = catalog.load()["KR_GDP_GROWTH_WB"]
    assert collect.vintage_for(wb, "2024", E, backfill=True) == ("2025-04-30", True)


def test_collect_one_stores_external_rows_and_skips_open_binance_candle(tmp_path):
    store = ObservationStore(tmp_path / "t.sqlite3")
    btc = Indicator("BTC_USDT", "b", "binance", "BTCUSDT", "D", "USDT", "market")
    rows = [{"period": "2026-11-24", "value": 1.0}, {"period": "2026-11-25", "value": 2.0}]
    res = collect.collect_one(store, btc, S, E, backfill=False, fetchers={"binance": lambda *a: rows})
    assert res["ok"] and res["added"] == 1


# ── 분기·연간 주기와 기간 표기 맞추기
@pytest.mark.parametrize("raw,cycle,expected", [
    ("2026-Q3", "Q", "2026Q3"), ("2026Q3", "Q", "2026Q3"), ("2026-Q5", "Q", None), ("2026-09", "Q", None),
    ("2026-M09", "M", "2026-09"), ("2026-09", "M", "2026-09"), ("2026-09-15", "M", "2026-09"), ("2026-Q1", "M", None),
    ("2026", "A", "2026"), ("2026-01", "A", None), ("2026-11-24", "D", "2026-11-24"), ("2026-11", "D", None),
    (None, "M", None), ("", "A", None), (" 2026 ", "A", "2026"),
])
def test_norm_period(raw, cycle, expected):
    assert x.norm_period(raw, cycle) == expected


def test_sdmx_quarterly_normalizes_period_and_start():
    text = "FREQ,TIME_PERIOD,OBS_VALUE\nQ,2026-Q3,11.5\nQ,2026-Q1,12\nQ,2025-Q4,9\nQ,2027-Q1,1\n"
    calls = []
    rows = x.fetch_sdmx(ind("bis", "WS_DSR/Q.KR.H", "Q"), date(2026, 2, 1), E, http=http(Resp(text=text), calls))
    assert periods(rows) == [("2026Q1", 12.0), ("2026Q3", 11.5)]            # 구간 밖(2025Q4, 2027Q1)은 버린다
    assert "WS_DSR/1.0/Q.KR.H?startPeriod=2026-Q1" in calls[0]
    assert collect.period_end(rows[-1]["period"]) == date(2026, 9, 30)      # 저장소·화면이 읽는 표기와 같다


def test_sdmx_monthly_cycle_drops_quarterly_rows_instead_of_truncating():
    text = "TIME_PERIOD,OBS_VALUE\n2026-Q1,1\n2026-Q3,2\n"
    assert x.fetch_sdmx(ind("oecd", "F/K"), S, E, http=http(Resp(text=text))) == []


def test_sdmx_annual_start_and_future_periods_follow_end():
    text = "TIME_PERIOD,OBS_VALUE\n2025,1.0\n2026,2.6\n2027,1.9\n2028,2.1\n"
    calls = []
    a = ind("oecd", "OECD.ECO.MAD,DSD_EO@DF_EO/KOR.GDPV_ANNPCT.A", "A")
    assert periods(x.fetch_sdmx(a, date(2026, 1, 1), E, http=http(Resp(text=text), calls))) == [("2026", 2.6)]
    assert calls[0].endswith("KOR.GDPV_ANNPCT.A?startPeriod=2026&format=csvfile")
    rows = x.fetch_sdmx(a, date(2026, 1, 1), date(2027, 12, 31), http=http(Resp(text=text)))
    assert periods(rows) == [("2026", 2.6), ("2027", 1.9)]                  # 끝을 미래로 주면 전망 기간도 온다


def test_sdmx_bis_flow_version_and_imf_template():
    calls, seen = [], {}

    def get(url, **kw):
        calls.append(url)
        seen.update(kw.get("headers") or {})
        return Resp(text="DATAFLOW,COUNTRY,TIME_PERIOD,OBS_VALUE\nIMF.STA:CPI(5.0.0),VNM,2026-M09,5.08\nIMF.STA:CPI(5.0.0),VNM,2026-M08,4.9\n")
    x.fetch_sdmx(ind("bis", "WS_TC/Q.KR.H.A.M.770.A", "Q"), S, E, http=get)
    x.fetch_sdmx(ind("bis", "WS_CREDIT_GAP/Q.KR.P.A.C", "Q"), S, E, http=get)
    assert "/BIS/WS_TC/2.0/Q.KR.H.A.M.770.A?" in calls[0] and "/BIS/WS_CREDIT_GAP/1.0/" in calls[1]
    rows = x.fetch_sdmx(ind("imf", "IMF.STA,CPI/VNM.CPI._T.YOY_PCH_PA_PT.M"), S, E, http=get)
    assert periods(rows) == [("2026-08", 4.9), ("2026-09", 5.08)]
    assert calls[2] == "https://api.imf.org/external/sdmx/2.1/data/IMF.STA,CPI/VNM.CPI._T.YOY_PCH_PA_PT.M?startPeriod=2026-06"
    assert seen["Accept"] == "application/vnd.sdmx.data+csv;version=1.0.0"


GROUPED = ("FREQ,REF_AREA,TITLE,TIME_PERIOD,OBS_VALUE,OBS_STATUS\n"
           'D,GB,"Bank rate, official",2026-11-23,4,A\nD,GB,"Bank rate, official",2026-11-24,4,B\n'
           "D,JP,Call rate,2026-11-24,1.25,A\n")


def test_sdmx_selector_picks_one_series_and_shares_one_request(monkeypatch):
    monkeypatch.setattr(x, "_sdmx_cache", {})
    calls, now = [], [100.0]
    kw = dict(http=http(Resp(text=GROUPED), calls), clock=lambda: now[0])
    gb = x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB#REF_AREA=GB", "D"), S, E, **kw)
    jp = x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB#REF_AREA=JP", "D"), S, E, **kw)
    assert periods(gb) == [("2026-11-23", 4.0), ("2026-11-24", 4.0)] and periods(jp) == [("2026-11-24", 1.25)]
    assert len(calls) == 1 and calls[0].endswith("WS_CBPOL/1.0/D.JP+GB?startPeriod=2026-06-01&format=csv")
    assert "#" not in gb[0]["source_url"]
    assert x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB#REF_AREA=TR", "D"), S, E, **kw) == [] and len(calls) == 1
    now[0] += x.SDMX_TTL + 1                                                # 기억해 둔 응답은 시간이 지나면 버린다
    x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB#REF_AREA=GB", "D"), S, E, **kw)
    assert len(calls) == 2
    with pytest.raises(IngestError, match="형식"):                           # 응답에 없는 열로 고를 수 없다
        x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB#COUNTRY=GB", "D"), S, E, **kw)


def test_sdmx_rejects_key_matching_several_series_and_plain_code_is_not_cached(monkeypatch):
    monkeypatch.setattr(x, "_sdmx_cache", {})
    calls = []
    with pytest.raises(IngestError, match="하나의 계열"):
        x.fetch_sdmx(ind("bis", "WS_CBPOL/D.JP+GB", "D"), S, E, http=http(Resp(text=GROUPED), calls))
    single = "FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE,OBS_STATUS\nD,GB,2026-11-23,4,A\nD,GB,2026-11-24,4,B\n"
    for _ in range(2):                                                      # 관측값 속성(OBS_STATUS)이 달라도 한 계열이다
        assert len(x.fetch_sdmx(ind("bis", "WS_CBPOL/D.GB", "D"), S, E, http=http(Resp(text=single), calls))) == 2
    assert len(calls) == 3 and x._sdmx_cache == {}


def test_worldbank_forecast_database_query_and_future_years():
    body = [{"page": 1}, [{"date": "2028", "value": 7.4}, {"date": "2027", "value": 7.1}, {"date": "2026", "value": 6.8}]]
    calls = []
    gep = ind("worldbank", "VNM/NYGDPMKTPKDZ?source=27", "A")
    rows = x.fetch_worldbank(gep, date(2026, 1, 1), date(2027, 12, 31), http=http(Resp(body), calls))
    assert periods(rows) == [("2026", 6.8), ("2027", 7.1)]
    assert calls[0].endswith("/country/VNM/indicator/NYGDPMKTPKDZ?source=27&format=json&per_page=200&date=2026:2027")
    x.fetch_worldbank(ind("worldbank", "KR/NY.GDP", "A"), S, E, http=http(Resp(body), calls))
    assert calls[1].endswith("/indicator/NY.GDP?format=json&per_page=200&date=2026:2026")


def test_ofr_reads_named_column_and_checks_shape():
    text = ("Date,OFR FSI,Credit\n2026-05-29,-1.5,-0.7\n2026-11-24,-1.141,-0.785\n2026-11-25,-0.796,\n"
            "2026-11-26,n/a,-0.7\n2026-12-01,9,9\n")
    calls = []
    rows = x.fetch_ofr(ind("ofr", "OFR FSI", "D"), S, E, http=http(Resp(text=text), calls))
    assert periods(rows) == [("2026-11-24", -1.141), ("2026-11-25", -0.796)] and calls == [x.OFR_CSV]
    assert periods(x.fetch_ofr(ind("ofr", "Credit", "D"), S, E, http=http(Resp(text=text)))) == [("2026-11-24", -0.785)]
    with pytest.raises(IngestError, match="OFR"):
        x.fetch_ofr(ind("ofr", "Funding", "D"), S, E, http=http(Resp(text=text)))
    with pytest.raises(IngestError, match="OFR"):
        x.fetch_ofr(ind("ofr", "OFR FSI", "D"), S, E, http=http(Resp(text="<html>blocked</html>")))


def _estat(values, status="0"):
    return {"GET_STATS": {"RESULT": {"status": status}, "STATISTICAL_DATA": {"DATA_INF": {"DATA_OBJ": values}}}}


def test_estat_monthly_quarterly_and_empty():
    v = lambda t, val, region="00000": {"VALUE": {"@time": t, "@regionCode": region, "$": val}}  # noqa: E731
    calls = []
    body = _estat([v("20260900", "2.2"), v("20261000", "2.4"), v("20261000", "9.9", "13000"), v("20263Q00", "2.1"),
                   v("2026CY00", "2.0"), v("20261100", "-"), "junk"])
    rows = x.fetch_estat(ind("estat", "0703010501010030000"), S, E, http=http(Resp(body), calls))
    assert periods(rows) == [("2026-09", 2.2), ("2026-10", 2.4)]              # 다른 지역·다른 주기·빈 값은 버린다
    assert "IndicatorCode=0703010501010030000&RegionCode=00000&TimeFrom=20260600" in calls[0]
    assert periods(x.fetch_estat(ind("estat", "c", "Q"), S, E, http=http(Resp(body)))) == [("2026Q3", 2.1)]
    assert periods(x.fetch_estat(ind("estat", "c"), S, E, http=http(Resp(_estat(v("20261000", "2.4")))))) == [("2026-10", 2.4)]
    empty = {"GET_STATS": {"RESULT": {"status": "1", "errorMsg": "It ended normally but data did not exist."}}}
    assert x.fetch_estat(ind("estat", "c"), S, E, http=http(Resp(empty))) == []


@pytest.mark.parametrize("body,match", [
    ({"error": 1}, "형식"), ({"GET_STATS": {"RESULT": {}}}, "형식"),
    ({"GET_STATS": {"RESULT": {"status": "100"}}}, "status 100"), ({"GET_STATS": {"RESULT": {"status": "0"}}}, "형식"),
])
def test_estat_bad_shapes(body, match):
    with pytest.raises(IngestError, match=match):
        x.fetch_estat(ind("estat", "c"), S, E, http=http(Resp(body)))


# ── 주요 중앙은행 회의 일정(정적 파일)
def test_central_bank_meetings_next_per_bank():
    out = {m["bank"]: m for m in x.central_bank_meetings(date(2026, 11, 29))}
    assert set(out) == {"FED", "ECB", "BOJ", "BOE"}
    assert (out["FED"]["start"], out["FED"]["decision"], out["FED"]["daysLeft"]) == ("2026-12-08", "2026-12-09", 10)
    assert out["ECB"]["decision"] == "2026-12-17" and out["BOJ"]["decision"] == "2026-12-18"
    assert out["BOE"]["start"] == out["BOE"]["decision"] == "2026-12-17"
    assert {m["country"] for m in out.values()} == {"US", "EU", "JP", "GB"}
    assert all(m["checked"] == "2026-11-29" and m["source"] and not m["stale"] and "page" not in m for m in out.values())
    same_day = {m["bank"]: m for m in x.central_bank_meetings(date(2026, 12, 9))}["FED"]
    assert same_day["decision"] == "2026-12-09" and same_day["daysLeft"] == 0      # 결정 당일까지는 그 회의다
    assert {m["bank"]: m for m in x.central_bank_meetings(date(2026, 12, 10))}["FED"]["decision"] == "2027-01-27"


def test_central_bank_meetings_file_dates_are_weekdays_and_stale_after_last():
    import yaml
    data = yaml.safe_load(x.MEETINGS_PATH.read_text(encoding="utf-8"))
    for bank in data["banks"]:
        days = [date.fromisoformat(d) for pair in bank["meetings"] for d in pair]
        assert days == sorted(days) and all(d.weekday() < 5 for d in days), bank["id"]
        assert all(0 <= (date.fromisoformat(z) - date.fromisoformat(a)).days <= 1 for a, z in bank["meetings"]), bank["id"]
    late = x.central_bank_meetings(date(2029, 1, 1))
    assert all(m["stale"] and m["decision"] is None and m["daysLeft"] is None for m in late)


@pytest.mark.parametrize("text", [
    "", "checked: 2026-11-29\n", "checked: '2026-11-29'\nbanks: [{id: X}]\n",
    "checked: '2026-11-29'\nbanks: [{id: X, name: n, country: US, source: s, meetings: [['2026/12/09', '2026-12-09']]}]\n",
    "checked: '2026-11-29'\nbanks: [{id: X, name: n, country: US, source: s, meetings: [['2026-12-10', '2026-12-09']]}]\n",
    "banks: [\n",
])
def test_central_bank_meetings_rejects_bad_file(tmp_path, text):
    path = tmp_path / "m.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(IngestError):
        x.central_bank_meetings(date(2026, 11, 29), path=path)
    with pytest.raises(IngestError):
        x.central_bank_meetings(date(2026, 11, 29), path=tmp_path / "missing.yaml")
