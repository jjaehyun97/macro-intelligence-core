from datetime import date, datetime, timezone

import pytest

from macro import collect as c
from macro import ingest
from macro.catalog import Indicator
from macro.store import ObservationStore

TODAY = date(2026, 11, 25)
CPI = Indicator("KR_CPI", "CPI", "ecos", "901Y009/0", "M", "지수", "inflation", lag_days=5)
BASE = Indicator("KR_BASE_RATE", "기준금리", "ecos", "722Y001/0101000", "D", "%", "centralbank")
BTC = Indicator("BTC_KRW", "BTC", "upbit", "KRW-BTC", "D", "원", "market")


@pytest.fixture
def store(tmp_path):
    return ObservationStore(tmp_path / "t.sqlite3")


def test_period_end():
    assert c.period_end("2026-02") == date(2026, 2, 28)
    assert c.period_end("2024-02") == date(2024, 2, 29)
    assert c.period_end("2026Q3") == date(2026, 9, 30)
    assert c.period_end("2026-11-24") == date(2026, 11, 24)


def test_period_start():
    assert c.period_start("2027") == date(2027, 1, 1)
    assert c.period_start("2026Q3") == date(2026, 7, 1) and c.period_start("2026Q1") == date(2026, 1, 1)
    assert c.period_start("2026-02") == date(2026, 2, 1)
    assert c.period_start("2026-11-24") == date(2026, 11, 24)


@pytest.mark.parametrize("cycle,rows,expected_max", [("D", 10, 10), ("M", 10, 300), ("Q", 10, 910), ("A", 10, 3650)])
def test_windows_cover_range_without_gaps(cycle, rows, expected_max):
    start, end = date(2020, 1, 1), date(2026, 11, 25)
    w = list(c.windows(cycle, start, end, rows))
    assert w[0][0] == start and w[-1][1] == end
    assert all((b - a).days < expected_max for a, b in w)
    assert all((w[i + 1][0] - w[i][1]).days == 1 for i in range(len(w) - 1))


def test_windows_single_day():
    assert list(c.windows("D", TODAY, TODAY, 10)) == [(TODAY, TODAY)]


def test_fetch_ecos_chunks_with_sample_key_and_normalizes_period():
    calls = []

    def rows_fn(stat, cycle, start, end, item):
        calls.append((stat, cycle, start, end, item))
        return [{"time": start, "value": 1.0, "item": "총지수"}]

    out = c.fetch_ecos(CPI, date(2025, 1, 1), date(2026, 11, 25), rows_fn=rows_fn, key_fn=lambda: "sample")
    assert len(calls) == 3 and calls[0][:2] == ("901Y009", "M") and calls[0][4] == "0"
    assert out[0]["period"] == "2025-01" and "{KEY}" in out[0]["source_url"]


def test_fetch_ecos_single_call_with_real_key():
    calls = []
    c.fetch_ecos(CPI, date(2020, 1, 1), TODAY, rows_fn=lambda *a: calls.append(a) or [], key_fn=lambda: "REAL")
    assert len(calls) == 1


def test_fetch_ecos_rejects_ambiguous_item():
    rows = [{"time": "202609", "value": 1.0, "item": "경상"}, {"time": "202609", "value": 2.0, "item": "불변"}]
    with pytest.raises(ingest.IngestError):
        c.fetch_ecos(CPI, date(2026, 9, 1), TODAY, rows_fn=lambda *a: rows, key_fn=lambda: "REAL")


def test_fetch_ecos_period_formats():
    q = Indicator("G", "GDP", "ecos", "200Y102/10111", "Q", "%", "growth")
    out = c.fetch_ecos(q, date(2026, 1, 1), TODAY, key_fn=lambda: "REAL",
                       rows_fn=lambda s, cy, a, b, i: [{"time": "2026Q3", "value": 1.0, "item": "x"}] if a == "2026Q1" else [])
    assert out[0]["period"] == "2026Q3"
    out = c.fetch_ecos(BASE, date(2026, 11, 20), TODAY, key_fn=lambda: "REAL",
                       rows_fn=lambda *a: [{"time": "20261124", "value": 3.0, "item": "x"}])
    assert out[0]["period"] == "2026-11-24"


def test_fetch_fred_monthly_and_end_filter():
    ind = Indicator("US_CPI", "CPI", "fred", "CPIAUCSL", "M", "지수", "global")
    rows = [{"time": "2026-10-01", "value": 1.0}, {"time": "2026-12-01", "value": 2.0}]
    out = c.fetch_fred(ind, date(2026, 1, 1), TODAY, rows_fn=lambda sid, start: rows)
    assert [r["period"] for r in out] == ["2026-10"]


class Resp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status

    def json(self):
        return self._d


def test_fetch_upbit_and_coinbase():
    up = [{"candle_date_time_utc": "2026-11-24T00:00:00", "trade_price": 2}, {"candle_date_time_utc": "2026-11-23T00:00:00", "trade_price": 1}]
    out = c.fetch_upbit(BTC, date(2026, 11, 1), TODAY, http=lambda *a, **k: Resp(up))
    assert [(r["period"], r["value"]) for r in out] == [("2026-11-23", 1.0), ("2026-11-24", 2.0)]
    ts = int(datetime(2026, 11, 24, tzinfo=timezone.utc).timestamp())
    cb = Indicator("BTC_USD", "BTC", "coinbase", "BTC-USD", "D", "달러", "market")
    out = c.fetch_coinbase(cb, date(2026, 11, 1), TODAY, http=lambda *a, **k: Resp([[ts, 1, 2, 3, 59000.5, 9]]))
    assert out == [{"period": "2026-11-24", "value": 59000.5, "source_url": out[0]["source_url"]}]


def test_fetch_http_error_becomes_ingest_error():
    with pytest.raises(ingest.IngestError):
        c.fetch_upbit(BTC, TODAY, TODAY, http=lambda *a, **k: Resp(None, 429))


def test_vintage_rules():
    assert c.vintage_for(CPI, "2026-10", TODAY, backfill=False) == ("2026-11-25", False)
    assert c.vintage_for(CPI, "2025-01", TODAY, backfill=True) == ("2025-02-05", True)
    assert c.vintage_for(CPI, "2026-11", TODAY, backfill=True) == ("2026-11-25", True)  # 추정 발표일이 미래면 오늘


def test_collect_one_backfill_prevents_lookahead(store):
    fetch = {"ecos": lambda ind, s, e: [{"period": "2025-01", "value": 100.0}, {"period": "2025-02", "value": 101.0}]}
    res = c.collect_one(store, CPI, date(2025, 1, 1), TODAY, backfill=True, fetchers=fetch)
    assert res["ok"] and res["added"] == 2 and res["last"] == "2025-02"
    assert [r["period"] for r in store.get_as_of("KR_CPI", "2025-02-28")] == ["2025-01"]  # 2월치는 3/5 공개
    assert store.get_as_of("KR_CPI", "2025-03-05")[-1]["source"] == "ecos:revised_fallback"


def test_collect_one_is_idempotent_and_keeps_revision(store):
    fetch = {"ecos": lambda ind, s, e: [{"period": "2026-10", "value": 120.0}]}
    c.collect_one(store, CPI, TODAY, date(2026, 11, 24), backfill=False, fetchers=fetch)
    again = c.collect_one(store, CPI, TODAY, TODAY, backfill=False, fetchers=fetch)
    assert again["added"] == 0
    fetch = {"ecos": lambda ind, s, e: [{"period": "2026-10", "value": 120.5}]}
    assert c.collect_one(store, CPI, TODAY, TODAY, backfill=False, fetchers=fetch)["added"] == 1
    assert [v["value"] for v in store.vintages("KR_CPI", "2026-10")] == [120.0, 120.5]


def test_collect_one_failure_is_contained_and_hides_details(store):
    def boom(ind, s, e):
        raise RuntimeError("https://x/?key=SECRET")

    res = c.collect_one(store, CPI, TODAY, TODAY, backfill=False, fetchers={"ecos": boom})
    assert res == {"id": "KR_CPI", "ok": False, "added": 0, "rows": 0, "last": None, "error": "RuntimeError"}


def test_collect_one_skips_unfinished_crypto_candle(store):
    fetch = {"upbit": lambda ind, s, e: [{"period": "2026-11-24", "value": 1.0}, {"period": "2026-11-25", "value": 2.0}]}
    c.collect_one(store, BTC, TODAY, TODAY, backfill=False, fetchers=fetch)
    assert [r["period"] for r in store.get_as_of("BTC_KRW", "2026-11-25")] == ["2026-11-24"]


def test_run_continues_after_one_failure(store):
    def ecos(ind, s, e):
        if ind.id == "KR_CPI":
            raise ingest.IngestError("요청 실패(HTTP 500), 3회 시도")
        return [{"period": "2026-11-24" if ind.cycle == "D" else ("2026Q3" if ind.cycle == "Q" else "2026-10"), "value": 1.0}]

    fetch = {"ecos": ecos, "fred": lambda *a: [], "upbit": lambda *a: [], "coinbase": lambda *a: []}
    res = {r["id"]: r for r in c.run(store, start=None, today=TODAY, fetchers=fetch)}
    assert not res["KR_CPI"]["ok"] and "HTTP 500" in res["KR_CPI"]["error"]
    assert res["KR_BASE_RATE"]["ok"] and res["KR_BASE_RATE"]["added"] == 1
    assert res["VIX"]["error"] == "데이터 없음"
    assert not res["POLICY_RATE_JP"]["ok"] and res["POLICY_RATE_JP"]["error"] == "수집기 없음: bis"


def test_run_only_filter(store):
    fetch = {"ecos": lambda *a: [], "fred": lambda *a: [], "upbit": lambda *a: [], "coinbase": lambda *a: []}
    assert [r["id"] for r in c.run(store, start=None, today=TODAY, only={"VIX"}, fetchers=fetch)] == ["VIX"]


def test_check_marks_planned_without_calling():
    fetch = {k: (lambda ind, s, e: [{"period": "p", "value": 1.0}]) for k in c.FETCHERS}
    res = {r["id"]: r for r in c.check(TODAY, fetchers=fetch)}
    assert res["KR_CPI"]["ok"] and res["KR_CARD_LOAN"]["error"].startswith("planned")


def test_trigger_airbyte_is_non_blocking(monkeypatch):
    assert c.trigger_airbyte(None)["ok"] is False

    def loader(tool):
        raise ConnectionError("down")

    monkeypatch.setattr(c.integrations, "load_client", loader)
    out = c.trigger_airbyte("conn-1")
    assert out == {"tool": "airbyte", "ok": False, "error": "ConnectionError"}


# ── 가벼운 수집(주기 고르기)과 연간 ECOS 연결
def test_run_cycle_filter_and_recent_days(store):
    from datetime import timedelta
    from macro import catalog
    seen = {}
    fetch = {k: (lambda ind, s, e: seen.setdefault(ind.id, (ind.cycle, s)) and []) for k in c.FETCHERS}
    res = c.run(store, start=None, today=TODAY, fetchers=fetch, cycles={"D"}, recent_days=7)
    daily_ids = [i.id for i in catalog.active() if i.cycle == "D"]
    assert [r["id"] for r in res] == daily_ids and len(daily_ids) >= 30 and "FED_LOWER" in daily_ids
    assert {v for v in seen.values()} == {("D", TODAY - timedelta(days=7))}
    seen.clear()
    c.run(store, start=None, today=TODAY, fetchers=fetch, only={"KR_CPI", "KR_BASE_RATE"})
    assert seen == {"KR_CPI": ("M", TODAY - timedelta(days=c.RECENT["M"])), "KR_BASE_RATE": ("D", TODAY - timedelta(days=c.RECENT["D"]))}
    assert c.run(store, start=None, today=TODAY, fetchers=fetch, cycles={"D"}, only={"KR_CPI"}) == []


def test_ecos_fetcher_routes_annual_series(monkeypatch):
    annual = Indicator("KR_HFS_DEBT_ALL", "가구당 금융부채", "ecos", "903Y209/A/B", "A", "만원", "household", lag_days=350)
    monkeypatch.setattr(c.sectorsources, "fetch_ecos_annual", lambda ind, s, e: [{"period": "2025", "value": 1.0}])
    assert c.FETCHERS["ecos"](annual, TODAY, TODAY) == [{"period": "2025", "value": 1.0}]
    rows = c.FETCHERS["ecos"](CPI, date(2026, 1, 1), TODAY, key_fn=lambda: "k",
                              rows_fn=lambda stat, cycle, a, b, item: [{"time": "202610", "value": 2.0, "item": "x"}])
    assert [(r["period"], r["value"]) for r in rows] == [("2026-10", 2.0)]        # 월간은 원래 수집기로 넘어간다


def test_main_cycle_option_skips_airbyte_and_validates(monkeypatch, tmp_path, capsys):
    import dotenv
    calls, airbyte = [], []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(c, "run", lambda store, **kw: calls.append(kw) or [{"id": "X", "ok": True}])
    monkeypatch.setattr(c, "trigger_airbyte", lambda cid: airbyte.append(cid) or {"tool": "airbyte", "ok": False})
    assert c.main(["--cycle", "d", "--days", "7", "--db", str(tmp_path / "m.sqlite3")]) == 0
    assert calls[-1]["cycles"] == {"D"} and calls[-1]["recent_days"] == 7 and calls[-1]["start"] is None and airbyte == []
    assert c.main(["--db", str(tmp_path / "m.sqlite3")]) == 0
    assert calls[-1]["cycles"] is None and calls[-1]["recent_days"] is None and len(airbyte) == 1
    for bad in (["--cycle", "X"], ["--days", "0"]):
        with pytest.raises(SystemExit):
            c.main(bad + ["--db", str(tmp_path / "m.sqlite3")])
    assert len(calls) == 2
    capsys.readouterr()


def test_collect_one_survives_concurrent_writers():
    import sqlite3
    rows = [{"period": "2026-11-23", "value": 3.0}, {"period": "2026-11-24", "value": 3.0}]

    class Racing:                                  # 다른 수집이 같은 행을 먼저 넣었다: 그 행만 건너뛴다
        def __init__(self):
            self.n = 0

        def add(self, obs):
            self.n += 1
            if self.n == 1:
                raise sqlite3.IntegrityError("UNIQUE constraint failed")
            return True

    res = c.collect_one(Racing(), BASE, TODAY, TODAY, backfill=False, fetchers={"ecos": lambda *a: rows})
    assert res["ok"] and res["added"] == 1 and res["rows"] == 2

    class Locked:                                  # 저장소가 잠겼다: 이 지표만 실패로 남고 예외는 올라가지 않는다
        def add(self, obs):
            raise sqlite3.OperationalError("database is locked")

    res = c.collect_one(Locked(), BASE, TODAY, TODAY, backfill=False, fetchers={"ecos": lambda *a: rows})
    assert res == {"id": "KR_BASE_RATE", "ok": False, "added": 0, "rows": 2, "last": None, "error": "저장 실패(OperationalError)"}


def test_fetch_fred_drops_rows_before_start():
    """시작일이 마지막 관측일보다 뒤면 FRED 가 전체 이력을 돌려준다. 구간 밖의 행은 저장하러 넘기지 않는다."""
    fx = Indicator("USDJPY", "엔/달러", "fred", "DEXJPUS", "D", "엔", "global", lag_days=3)
    history = [{"time": "1971-01-04", "value": 357.7}, {"time": "2026-11-13", "value": 150.1}, {"time": "2026-11-20", "value": 151.2}]
    assert c.fetch_fred(fx, date(2026, 11, 22), TODAY, rows_fn=lambda sid, start: history) == []
    out = c.fetch_fred(fx, date(2026, 11, 18), TODAY, rows_fn=lambda sid, start: history)
    assert [(r["period"], r["value"]) for r in out] == [("2026-11-20", 151.2)]
    cpi = Indicator("US_CPI", "CPI", "fred", "CPIAUCSL", "M", "지수", "global")
    monthly = [{"time": "1947-01-01", "value": 21.5}, {"time": "2026-06-01", "value": 1.0}, {"time": "2026-07-01", "value": 2.0}]
    out = c.fetch_fred(cpi, date(2026, 6, 28), TODAY, rows_fn=lambda sid, start: monthly)
    assert [r["period"] for r in out] == ["2026-06", "2026-07"]                 # 월간은 시작일이 든 달부터 받는다


# ── ECOS·FRED 기본 조회는 연결 하나를 재사용한다
def test_ingest_default_http_reuses_one_session(monkeypatch):
    import inspect

    made, calls = [], []

    class FakeSession:
        def __init__(self):
            made.append(self)

        def get(self, url, **kw):
            calls.append((self, url, kw))
            return Resp({"RESULT": {"CODE": "INFO-200"}})

    monkeypatch.setattr(ingest, "_session", None)
    monkeypatch.setattr(ingest.requests, "Session", FakeSession)
    assert ingest.ecos_rows("817Y002", "D", "20261101", "20261110", "010400000") == []
    assert ingest.ecos_rows("817Y002", "D", "20261111", "20261120", "010400000") == []
    assert len(made) == 1 and len(calls) == 2 and calls[0][0] is calls[1][0]    # 세션은 한 번만 만든다
    assert calls[0][2] == {"timeout": 20} and "/817Y002/D/20261101/20261110/010400000" in calls[0][1]
    for fn in (ingest.ecos_rows, ingest.fred_rows):
        assert inspect.signature(fn).parameters["http"].default is ingest.session_get


def test_ingest_session_failure_is_retried_and_hidden(monkeypatch):
    import requests

    class Flaky:
        n = 0

        def get(self, url, **kw):
            Flaky.n += 1
            if Flaky.n == 1:
                raise requests.ConnectionError("https://x/?key=SECRET closed")     # 끊긴 연결: 다시 시도한다
            return Resp({"RESULT": {"CODE": "INFO-200"}})

    monkeypatch.setattr(ingest, "_session", Flaky())
    assert ingest.ecos_rows("s", "D", "a", "b", "i", sleep=lambda s: None) == [] and Flaky.n == 2

    class Down:
        def get(self, url, **kw):
            raise requests.ConnectionError("https://x/?key=SECRET")

    monkeypatch.setattr(ingest, "_session", Down())
    with pytest.raises(ingest.IngestError) as e:
        ingest.ecos_rows("s", "D", "a", "b", "i", sleep=lambda s: None)
    assert "SECRET" not in str(e.value) and "ConnectionError" in str(e.value)


# ── 전망 계열(code 가 forecast: 로 시작): 미래 기간은 다른 이름으로, 조회일을 vintage 로 저장한다
EO = Indicator("KR_GDP_FCST_OECD", "한국 성장률(OECD 경제전망)", "oecd", "forecast:OECD.ECO.MAD,DSD_EO@DF_EO/KOR.GDPV_ANNPCT.A",
               "A", "%", "growth", lag_days=120)


def _eo(values):
    def fetch(ind, s, e):
        fetch.seen = (ind.code, s, e)
        return [{"period": p, "value": v} for p, v in values.items() if str(s.year) <= p <= str(e.year)]
    return fetch


def test_forecast_mark_and_fetch_rows_extend_the_window():
    assert c.is_forecast(EO) and not c.is_forecast(CPI)
    assert c.forecast_key("KR_GDP_FCST_OECD") == "KR_GDP_FCST_OECD:forecast"
    fetch = _eo({"2026": 2.6, "2027": 1.9, "2028": 2.1, "2029": 2.0})
    rows = c.fetch_rows(EO, date(2026, 1, 1), TODAY, {"oecd": fetch})
    assert fetch.seen == ("OECD.ECO.MAD,DSD_EO@DF_EO/KOR.GDPV_ANNPCT.A", date(2026, 1, 1), date(2028, 12, 31))
    assert [r["period"] for r in rows] == ["2026", "2027", "2028"]              # 표시는 떼고, 올해+2년까지만 받는다
    plain = _eo({})
    c.fetch_rows(CPI, date(2026, 1, 1), TODAY, {"ecos": plain})
    assert plain.seen == ("901Y009/0", date(2026, 1, 1), TODAY)                 # 일반 지표는 오늘까지만


def test_collect_one_keeps_future_periods_out_of_the_plain_indicator(store):
    fetch = {"oecd": _eo({"2024": 2.0, "2025": 1.0, "2026": 2.6, "2027": 1.9, "2028": 2.1})}
    res = c.collect_one(store, EO, date(2024, 1, 1), TODAY, backfill=True, fetchers=fetch)
    assert res["ok"] and res["added"] == 5 and res["last"] == "2028"
    plain = store.get_as_of("KR_GDP_FCST_OECD", "2026-11-25")
    assert [r["period"] for r in plain] == ["2024", "2025", "2026"]             # 일반 조회에는 미래 연도가 없다
    assert plain[0]["vintage"] == "2025-04-30" and plain[0]["source"] == "oecd:revised_fallback"
    ahead = store.get_as_of(c.forecast_key("KR_GDP_FCST_OECD"), "2026-11-25")
    assert [(r["period"], r["value"], r["vintage"], r["source"]) for r in ahead] == [
        ("2027", 1.9, "2026-11-25", "oecd"), ("2028", 2.1, "2026-11-25", "oecd")]   # 백필이어도 판은 조회일이다
    assert store.get_as_of(c.forecast_key("KR_GDP_FCST_OECD"), "2026-11-24") == []  # 조회일 전에는 없던 정보다


def test_forecast_revisions_stack_as_vintages_and_roll_into_plain_when_the_year_starts(store):
    c.collect_one(store, EO, TODAY, TODAY, backfill=False, fetchers={"oecd": _eo({"2026": 2.6, "2027": 1.9})})
    later = date(2026, 12, 3)
    same = c.collect_one(store, EO, later, later, backfill=False, fetchers={"oecd": _eo({"2026": 2.6, "2027": 1.9})})
    assert same["added"] == 0                                                   # 전망이 그대로면 판을 늘리지 않는다
    c.collect_one(store, EO, later, later, backfill=False, fetchers={"oecd": _eo({"2026": 2.7, "2027": 2.2})})
    key = c.forecast_key(EO.id)
    assert [(v["vintage"], v["value"]) for v in store.vintages(key, "2027")] == [("2026-11-25", 1.9), ("2026-12-03", 2.2)]
    assert store.get_as_of(key, "2026-11-30")[-1]["value"] == 1.9               # 그 시점에 알려진 전망만 돌려준다
    new_year = date(2027, 1, 4)
    c.collect_one(store, EO, new_year, new_year, backfill=False, fetchers={"oecd": _eo({"2027": 2.2, "2028": 2.0})})
    assert [r["period"] for r in store.get_as_of(EO.id, "2027-01-04")] == ["2026", "2027"]      # 시작된 해는 일반 지표로
    assert [r["period"] for r in store.get_as_of(key, "2027-01-04")] == ["2027", "2028"]        # 예전 전망 기록은 그대로 남는다


def test_check_only_filter_and_forecast_lines(monkeypatch):
    seen = []
    fetch = {k: (lambda ind, s, e: seen.append((ind.id, ind.code, e)) or [{"period": "p", "value": 1.0}]) for k in c.FETCHERS}
    res = c.check(TODAY, fetchers=fetch, only={"KR_CPI", "KR_CARD_LOAN"})
    assert [r["id"] for r in res] == ["KR_CPI", "KR_CARD_LOAN"] and [s[0] for s in seen] == ["KR_CPI"]
    monkeypatch.setattr(c.catalog, "load", lambda: {EO.id: EO})
    assert c.check(TODAY, fetchers=fetch)[0]["ok"]
    assert seen[-1] == (EO.id, "OECD.ECO.MAD,DSD_EO@DF_EO/KOR.GDPV_ANNPCT.A", date(2028, 12, 31))


def test_run_skips_sources(store):
    from macro import catalog
    fetch = {k: (lambda ind, s, e: []) for k in c.FETCHERS}
    res = c.run(store, start=None, today=TODAY, fetchers=fetch, cycles={"D"}, skip_sources={"fred", "bis"})
    ids = [r["id"] for r in res]
    want = [i.id for i in catalog.active() if i.cycle == "D" and i.source not in ("fred", "bis")]
    assert ids == want and "KR_BASE_RATE" in ids and "VIX" not in ids


def test_main_passes_skip_source_and_check_only(monkeypatch, tmp_path, capsys):
    import dotenv
    runs, checks = [], []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setattr(c, "run", lambda store, **kw: runs.append(kw) or [])
    monkeypatch.setattr(c, "check", lambda today, **kw: checks.append(kw) or [])
    db = ["--db", str(tmp_path / "m.sqlite3")]
    assert c.main(["--cycle", "D", "--days", "7", "--skip-source", "BIS, ecb", *db]) == 0
    assert runs[-1]["skip_sources"] == {"bis", "ecb"} and runs[-1]["cycles"] == {"D"} and runs[-1]["only"] is None
    assert c.main(["--cycle", "D", *db]) == 0 and runs[-1]["skip_sources"] is None
    assert c.main(["--check", "--only", "KR_CPI,VIX", *db]) == 0
    assert checks[-1]["only"] == {"KR_CPI", "VIX"} and len(runs) == 2          # 조회만 할 때는 저장하지 않는다
    with pytest.raises(SystemExit):
        c.main(["--skip-source", "yahoo", *db])
    capsys.readouterr()
