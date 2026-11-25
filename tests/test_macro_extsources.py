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
    assert collect.period_end("2025") == date(2025, 12, 31)
    wb = catalog.load()["KR_GDP_GROWTH_WB"]
    assert collect.vintage_for(wb, "2024", E, backfill=True) == ("2025-04-30", True)


def test_collect_one_stores_external_rows_and_skips_open_binance_candle(tmp_path):
    store = ObservationStore(tmp_path / "t.sqlite3")
    btc = Indicator("BTC_USDT", "b", "binance", "BTCUSDT", "D", "USDT", "market")
    rows = [{"period": "2026-11-24", "value": 1.0}, {"period": "2026-11-25", "value": 2.0}]
    res = collect.collect_one(store, btc, S, E, backfill=False, fetchers={"binance": lambda *a: rows})
    assert res["ok"] and res["added"] == 1
