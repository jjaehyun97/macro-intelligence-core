"""직업군·산업별 금리 노출 묶음(sectors)과 연간 ECOS 수집기(sectorsources)."""
import json
import sys
import types
from datetime import date

import pytest

from macro import catalog, collect
from macro import sectors as s
from macro import sectorsources as ss
from macro.catalog import Indicator
from macro.ingest import IngestError
from macro.store import ObservationStore

OCCUPATION_IDS = ["bank", "securities", "construction", "smallbiz", "exporter", "importer", "startup", "public",
                  "freelancer", "retiree"]           # 웹 src/data/policy.ts 의 occupations 와 같은 순서
HFS = Indicator("KR_HFS_DEBT_SELF", "금융부채", "ecos", "903Y209/T01/A0100/B2803/C0601", "A", "만원", "household", -24)
S, E = date(2012, 6, 1), date(2026, 11, 29)


class Obs:
    """get_as_of 만 흉내 낸 저장소. data: {지표: ([(period, 값)], 단위)}"""

    def __init__(self, data, source="ecos:revised_fallback"):
        self.data, self.source, self.calls = data, source, []

    def get_as_of(self, indicator, as_of, period=None):
        self.calls.append(indicator)
        pairs, unit = self.data.get(indicator, ([], ""))
        return [{"period": p, "value": v, "unit": unit, "source": self.source,
                 "source_url": "https://ecos.bok.or.kr/api/SECRETKEY/x"} for p, v in pairs]


def reader(data, **kw):
    return s._Reader(Obs(data, **kw), "2099-01-01")


def spec(kind="level", **kw):
    return s.Spec("X", "이름", "통계(기관)", kind, **kw)


# ── 연간 ECOS 수집기
def test_fetch_annual_chunks_ten_years_with_sample_key():
    calls = []

    def rows_fn(stat, cycle, a, b, item):
        calls.append((stat, cycle, a, b, item))
        return [{"time": str(y), "value": float(y), "item": "전가구 평균 / 전체"} for y in range(int(a), int(b) + 1)]

    out = ss.fetch_ecos_annual(HFS, S, E, rows_fn=rows_fn, key_fn=lambda: "sample")
    assert [c[2:4] for c in calls] == [("2012", "2021"), ("2022", "2026")]
    assert calls[0][:2] == ("903Y209", "A") and calls[0][4] == "T01/A0100/B2803/C0601"
    assert [r["period"] for r in out] == [str(y) for y in range(2012, 2027)] and out[-1]["value"] == 2026.0
    assert "{KEY}" in out[0]["source_url"] and "sample" not in out[0]["source_url"]


def test_fetch_annual_single_call_with_real_key_and_empty_result():
    calls = []
    assert ss.fetch_ecos_annual(HFS, S, E, rows_fn=lambda *a: calls.append(a) or [], key_fn=lambda: "REAL") == []
    assert len(calls) == 1 and calls[0][2:4] == ("2012", "2026")


def test_fetch_annual_skips_non_annual_rows_and_rejects_ambiguous_item():
    mixed = [{"time": "2025", "value": 1.0, "item": "a"}, {"time": "2025Q1", "value": 9.0, "item": "a"},
             {"time": None, "value": 9.0, "item": "a"}]
    out = ss.fetch_ecos_annual(HFS, date(2025, 1, 1), E, rows_fn=lambda *a: mixed, key_fn=lambda: "REAL")
    assert [(r["period"], r["value"]) for r in out] == [("2025", 1.0)]
    two = [{"time": "2025", "value": 1.0, "item": "a"}, {"time": "2024", "value": 2.0, "item": "b"}]
    with pytest.raises(IngestError):
        ss.fetch_ecos_annual(HFS, date(2024, 1, 1), E, rows_fn=lambda *a: two, key_fn=lambda: "REAL")


def test_with_annual_routes_by_cycle_and_passes_kwargs():
    seen = []
    fetch = ss.with_annual(lambda ind, a, b, **kw: seen.append(("dmq", ind.cycle, kw)) or [],
                           annual=lambda ind, a, b: seen.append(("annual", ind.cycle)) or [])
    fetch(HFS, S, E)
    fetch(Indicator("Q", "q", "ecos", "1/2", "Q", "%", "financial"), S, E, key_fn=str)
    assert seen == [("annual", "A"), ("dmq", "Q", {"key_fn": str})]


def test_annual_series_is_stored_through_collect_and_failure_is_contained(tmp_path):
    store = ObservationStore(tmp_path / "m.sqlite3")
    rows = [{"period": "2024", "value": 9642.7}, {"period": "2025", "value": 9835.1}]
    fetchers = {"ecos": ss.with_annual(collect.fetch_ecos, annual=lambda *a: rows)}
    res = collect.collect_one(store, HFS, S, E, backfill=True, fetchers=fetchers)
    assert res["ok"] and res["added"] == 2 and res["last"] == "2025"
    got = store.get_as_of("KR_HFS_DEBT_SELF", "2026-11-29")
    assert [(r["period"], r["vintage"], r["source"]) for r in got] == [
        ("2024", "2024-12-07", "ecos:revised_fallback"), ("2025", "2025-12-07", "ecos:revised_fallback")]
    assert store.get_as_of("KR_HFS_DEBT_SELF", "2025-12-06")[-1]["period"] == "2024"          # 발표 전에는 보이지 않는다

    def boom(*a):
        raise IngestError("요청 실패(Timeout), 3회 시도")
    bad = collect.collect_one(store, HFS, S, E, backfill=True, fetchers={"ecos": ss.with_annual(collect.fetch_ecos, annual=boom)})
    assert not bad["ok"] and "Timeout" in bad["error"]


def _offline(monkeypatch, annual, other):
    monkeypatch.setitem(sys.modules, "dotenv", types.SimpleNamespace(load_dotenv=lambda: None))
    monkeypatch.setattr(ss, "fetch_ecos_annual", annual)
    monkeypatch.setattr(collect, "fetch_ecos", other)


def test_main_check_reads_only_own_indicators_and_saves_nothing(monkeypatch, tmp_path, capsys):
    asked = []

    def other(ind, a, b, **kw):
        asked.append(ind.id)
        if ind.id == "KR_EMP_F":
            raise IngestError("ECOS 오류: ERROR-500")
        return [{"period": "2026Q2", "value": 1.0}]

    _offline(monkeypatch, lambda ind, a, b: asked.append(ind.id) or [], other)
    db = tmp_path / "none.sqlite3"
    assert ss.main(["--check", "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert sorted(asked) == sorted(s.indicator_ids(own_only=True)) and not set(asked) & s.SHARED
    assert "FAIL KR_EMP_F" in out and "ERROR-500" in out and "KR_HFS_DEBT_SELF" in out and not db.exists()


def test_main_backfill_stores_own_indicators(monkeypatch, tmp_path, capsys):
    _offline(monkeypatch, lambda ind, a, b: [{"period": "2025", "value": 10.0}],
             lambda ind, a, b, **kw: [{"period": "2026Q2" if ind.cycle == "Q" else "2026-10", "value": 5.0}])
    db = tmp_path / "m.sqlite3"
    assert ss.main(["--start", "2024-01-01", "--db", str(db)]) == 0
    own = s.indicator_ids(own_only=True)
    assert f"완료: {len(own)}/{len(own)} 성공" in capsys.readouterr().out
    store = ObservationStore(db)
    assert store.get_as_of("KR_HFS_INCOME_ALL", "2026-11-29")[-1]["period"] == "2025"
    assert store.get_as_of("KR_INDLOAN_F", "2026-11-29")[-1]["value"] == 5.0
    assert store.get_as_of("USDKRW", "2026-11-29") == []


# ── 카탈로그와 대응표
def test_every_indicator_is_in_catalog_and_own_ones_are_ecos():
    cat = catalog.load()
    ids = s.indicator_ids()
    assert len(ids) == len(set(ids)) and all(i in cat and cat[i].active for i in ids)
    own = s.indicator_ids(own_only=True)
    assert s.SHARED <= set(ids) and not set(own) & s.SHARED and len(own) == len(ids) - len(s.SHARED)
    assert all(cat[i].source == "ecos" for i in own)
    assert {cat[i].cycle for i in own if i.startswith("KR_HFS_")} == {"A"}
    assert all(cat[i].cycle == "Q" for i in own if i.startswith(("KR_FIN_", "KR_INDLOAN_", "KR_SOLELOAN_")))


def test_groups_match_web_occupations_and_are_well_formed():
    assert [g.id for g in s.GROUPS] == OCCUPATION_IDS and s.BASELINE.id == "all"
    for g in (*s.GROUPS, s.BASELINE):
        keys = [f.key for f in g.facts]
        calc_ids = [c.id for c in g.calcs]
        assert len(keys) == len(set(keys)) and len(calc_ids) == len(set(calc_ids)), g.id
        assert g.basis and g.classes and (not g.headline or g.headline in calc_ids), g.id
        assert all(c.formula and c.inputs and c.mode in ("delta", "level") for c in g.calcs), g.id
    # 공식 하나로 계산할 수 없는 직업군에는 시나리오 계산을 만들지 않는다
    assert {g.id for g in s.GROUPS if not g.calcs} == {"bank", "securities"}


# ── 1년 전 값
def test_year_ago_uses_exact_period_only():
    monthly = reader({"X": ([("2024-10", 1.0), ("2025-10", 2.0), ("2026-09", 3.0), ("2026-10", 4.0)], "천명")}).rows("X")
    assert s.year_ago(monthly)[1] == "2025-10"
    assert s.year_ago(monthly[:1] + monthly[2:]) is None                    # 1년 전이 없으면 2년 전과 비교하지 않는다
    quarterly = reader({"X": ([("2025Q2", 1.0), ("2026Q1", 2.0), ("2026Q2", 3.0)], "%")}).rows("X")
    assert s.year_ago(quarterly)[1] == "2025Q2"
    yearly = reader({"X": ([("2023", 1.0), ("2025", 3.0)], "만원")}).rows("X")
    assert s.year_ago(yearly) is None and s.year_ago([]) is None


def test_year_ago_daily_allows_ten_day_gap():
    near = reader({"X": ([("2025-11-20", 1.0), ("2025-11-25", 2.0), ("2025-11-28", 9.0), ("2026-11-27", 3.0)], "원")}).rows("X")
    assert s.year_ago(near)[1] == "2025-11-25"                              # 1년 전 날짜(11-27) 이전의 마지막 값
    far = reader({"X": ([("2025-11-01", 1.0), ("2026-11-27", 3.0)], "원")}).rows("X")
    assert s.year_ago(far) is None


# ── 사실 카드
def test_fact_level_gives_pct_change_and_converts_to_jo():
    r = reader({"X": ([("2025Q2", 103956.9), ("2026Q1", 100426.9), ("2026Q2", 100389.2)], "십억원")})
    f = s.fact(r, spec(jo=True))
    assert (f["value"], f["unit"], f["period"], f["source"]) == (100.4, "조원", "2026Q2", "한국은행 ECOS")
    assert f["change"] == {"kind": "pct", "value": round((100389.2 / 103956.9 - 1) * 100, 2), "from": "2025Q2"}
    assert f["stat"] == "통계(기관)" and f["formula"] is None and f["id"] == "X"
    raw = s.fact(r, spec())                                                 # jo 가 아니면 발표 단위 그대로
    assert (raw["value"], raw["unit"]) == (100389.2, "십억원")
    odd = s.fact(reader({"X": ([("2026Q2", 5.0)], "달러")}), spec(jo=True))    # 모르는 단위는 바꾸지 않는다
    assert (odd["value"], odd["unit"], odd["change"]) == (5.0, "달러", None)


def test_fact_ratio_gives_pp_change_and_zero_base_has_no_pct():
    r = reader({"X": ([("2025-10", 4.11), ("2026-10", 4.55)], "%")})
    assert s.fact(r, spec("ratio", digits=2))["change"] == {"kind": "pp", "value": 0.44, "from": "2025-10"}
    zero = s.fact(reader({"X": ([("2025", 0.0), ("2026", 5.0)], "만원")}), spec())
    assert zero["value"] == 5.0 and zero["change"] is None


def test_fact_missing_or_bad_values_are_null_not_invented():
    empty = s.fact(reader({}), spec())
    assert empty == {"id": "X", "label": "이름", "stat": "통계(기관)", "kind": "level", "value": None, "unit": None,
                     "period": None, "source": None, "change": None, "formula": None}
    bad = s.fact(reader({"X": ([("2026-08", "abc"), ("2026-09", None), ("2026-10", "3.5"), ("nope", 1.0)], "%")}), spec())
    assert (bad["value"], bad["period"]) == (3.5, "2026-10")
    unknown = s.fact(reader({"X": ([("2026-10", 1.0)], "%")}, source="somewhere"), spec())
    assert unknown["source"] == ""


def test_spread_uses_same_period_only():
    data = {"KR_LOAN_RATE_STOCK": ([("2025-10", 4.80), ("2026-09", 4.48), ("2026-10", 4.56)], "%"),
            "KR_DEPOSIT_RATE_STOCK": ([("2025-10", 2.50), ("2026-09", 2.27)], "%")}
    f = s.fact(reader(data), s.SPREAD)                                       # 2026-10 은 수신금리가 아직 없다
    assert (f["value"], f["unit"], f["period"]) == (2.21, "%p", "2026-09") and f["change"] is None
    assert f["id"] == "KR_LOAN_RATE_STOCK-KR_DEPOSIT_RATE_STOCK" and "총수신" in f["formula"]
    data["KR_DEPOSIT_RATE_STOCK"] = ([("2025-10", 2.50), ("2026-10", 2.36)], "%")
    g = s.fact(reader(data), s.SPREAD)
    assert g["value"] == 2.2 and g["change"] == {"kind": "pp", "value": -0.1, "from": "2025-10"}


# ── 공식을 밝힌 계산
def test_loan_interest_is_balance_times_rate_change():
    c = s.calc(reader({"KR_INDLOAN_F": ([("2026Q2", 100000.0)], "십억원")}), s.loan_interest(s.loan("F")))
    assert c["byScenario"] == {"cut25": -2500.0, "hold": 0.0, "hike25": 2500.0} and c["unit"] == "억원"
    assert str(c["byScenario"]["hold"]) == "0.0" and c["mode"] == "delta" and "금리 변화폭" in c["formula"]
    assert c["inputs"] == [{"id": "KR_INDLOAN_F", "label": "건설업 대출금 잔액", "value": 100.0, "unit": "조원",
                            "period": "2026Q2", "source": "한국은행 ECOS"}]


def test_loan_interest_needs_known_unit_and_data():
    wrong = s.calc(reader({"KR_INDLOAN_F": ([("2026Q2", 100000.0)], "백만원")}), s.loan_interest(s.loan("F")))
    assert wrong["byScenario"] is None and wrong["inputs"][0]["value"] is not None
    none = s.calc(reader({}), s.loan_interest(s.loan("F")))
    assert none["byScenario"] is None and none["inputs"][0]["value"] is None


FIN = {"KR_FIN_ICR_F": ([("2026Q2", 200.0)], "%"), "KR_FIN_INTSALES_F": ([("2026Q2", 2.0)], "%"),
       "KR_FIN_BORROWSALES_F": ([("2026Q2", 40.0)], "%")}


def test_interest_to_sales_and_coverage_formulas():
    r = reader(FIN)
    assert s.calc(r, s.interest_to_sales("F"))["byScenario"] == {"cut25": -0.1, "hold": 0.0, "hike25": 0.1}
    cov = s.calc(r, s.coverage("F"))
    assert cov["byScenario"] == {"cut25": round(200 * 2 / 1.9, 1), "hold": 200.0, "hike25": round(200 * 2 / 2.1, 1)}
    assert cov["mode"] == "level" and [i["id"] for i in cov["inputs"]] == list(FIN)


def test_coverage_handles_loss_mismatch_and_bad_denominator():
    # 영업손실 업종: 공식대로 하면 금리를 올릴수록 비율이 0 에 가까워져 개선처럼 보인다. 계산하지 않고 사유를 싣는다
    assert s._coverage([-16.1, 2.0, 40.0], 0.25) is None and s._coverage([0.0, 2.0, 40.0], 0.0) is None
    for icr in (-16.1, 0.0):
        loss = s.calc(reader({**FIN, "KR_FIN_ICR_F": ([("2026Q2", icr)], "%")}), s.coverage("F"))
        assert loss["byScenario"] is None and "영업손실" in loss["skipped"] and loss["inputs"][0]["value"] == icr
    ok = s.calc(reader(FIN), s.coverage("F"))
    assert ok["skipped"] is None and ok["byScenario"]["hold"] == 200.0
    stale = s.calc(reader({**FIN, "KR_FIN_BORROWSALES_F": ([("2026Q1", 40.0)], "%")}), s.coverage("F"))
    assert stale["byScenario"] is None and stale["skipped"] is None         # 기준 시점이 다른 값끼리 섞지 않는다(손실 사유가 아니다)
    assert s.calc(reader({**FIN, "KR_FIN_INTSALES_F": ([("2026Q2", 0.0)], "%")}), s.coverage("F"))["byScenario"] is None
    thin = s.calc(reader({**FIN, "KR_FIN_INTSALES_F": ([("2026Q2", 0.05)], "%")}), s.coverage("F"))["byScenario"]
    assert thin["cut25"] is None and thin["hold"] == 200.0 and thin["hike25"] == round(200 * 0.05 / 0.15, 1)
    missing = s.calc(reader({k: v for k, v in FIN.items() if "ICR" not in k}), s.coverage("F"))
    assert missing["byScenario"] is None and missing["inputs"][0]["value"] is None


def test_household_calcs():
    data = {"KR_HFS_DEBT_SELF": ([("2025", 9835.1)], "만원"), "KR_HFS_INCOME_SELF": ([("2025", 7999.6)], "만원"),
            "KR_HFS_DEPOSIT_NOJOB": ([("2025", 5155.4)], "만원")}
    r = reader(data)
    assert s.calc(r, s.hh_interest("SELF"))["byScenario"] == {"cut25": -24.6, "hold": 0.0, "hike25": 24.6}
    share = s.calc(r, s.hh_income_share("SELF"))
    assert share["byScenario"]["hike25"] == round(9835.1 * 0.25 / 7999.6, 2) == 0.31 and share["unit"] == "%p"
    assert s.calc(r, s.deposit_interest("NOJOB"))["byScenario"] == {"cut25": -12.9, "hold": 0.0, "hike25": 12.9}
    no_income = reader({**data, "KR_HFS_INCOME_SELF": ([("2025", 0.0)], "만원")})
    assert s.calc(no_income, s.hh_income_share("SELF"))["byScenario"] is None
    other_year = reader({**data, "KR_HFS_INCOME_SELF": ([("2024", 7000.0)], "만원")})
    assert s.calc(other_year, s.hh_income_share("SELF"))["byScenario"] is None


# ── 묶음
def test_build_returns_none_without_any_data():
    assert s.build(Obs({}), "2026-11-29") is None
    assert s.build(Obs({"KR_BASE_RATE": ([("2026-11-26", 3.25)], "%")}), "2026-11-29") is None    # 기준금리만으로는 만들지 않는다


def test_build_shape_with_partial_data_and_no_secret_or_score():
    data = {"KR_BASE_RATE": ([("2026-11-26", 3.25)], "%"),
            "KR_INDLOAN_F": ([("2025Q2", 103956.9), ("2026Q2", 100389.2)], "십억원"),
            "KR_EMP_F": ([("2025-10", 2018.0), ("2026-10", 1895.0)], "천명"),
            "KR_FIN_ICR_F": ([("2026Q2", 394.75)], "%"), "KR_FIN_INTSALES_F": ([("2026Q2", 1.58)], "%"),
            "KR_FIN_BORROWSALES_F": ([("2026Q2", 34.74)], "%")}
    obs = Obs(data)
    out = s.build(obs, "2026-11-29")
    assert out["asOf"] == "2026-11-29" and [g["id"] for g in out["groups"]] == OCCUPATION_IDS and out["baseline"]["id"] == "all"
    assert out["baseRate"] == {"value": 3.25, "unit": "%", "period": "2026-11-26", "source": "한국은행 ECOS"}
    assert out["scenarios"] == [{"id": "cut25", "label": "기준금리 0.25%p 인하", "deltaPp": -0.25},
                                {"id": "hold", "label": "동결", "deltaPp": 0.0},
                                {"id": "hike25", "label": "기준금리 0.25%p 인상", "deltaPp": 0.25}]
    con = next(g for g in out["groups"] if g["id"] == "construction")
    facts = {f["id"]: f for f in con["facts"]}
    assert facts["KR_INDLOAN_F"]["value"] == 100.4 and facts["KR_EMP_F"]["change"]["value"] == round((1895 / 2018 - 1) * 100, 2)
    assert facts["KR_INDLOAN_L"]["value"] is None and facts["KR_INDLOAN_L"]["label"] == "부동산업 대출금 잔액"
    calcs = {c["id"]: c for c in con["calcs"]}
    assert calcs["loanInterest.KR_INDLOAN_F"]["byScenario"]["hike25"] == round(100389.2 * 10 * 0.0025)
    assert calcs["interestToSales.F"]["byScenario"]["hike25"] == round(34.74 * 0.25 / 100, 3)
    assert calcs["coverage.F"]["byScenario"]["hike25"] == round(394.75 * 1.58 / (1.58 + 34.74 * 0.0025), 1)
    assert calcs["loanInterest.KR_INDLOAN_L"]["byScenario"] is None and con["headline"] == "interestToSales.F"
    bank = next(g for g in out["groups"] if g["id"] == "bank")
    assert bank["calcs"] == [] and bank["headline"] is None and all(f["value"] is None for f in bank["facts"])
    assert next(g for g in out["groups"] if g["id"] == "exporter")["headline"] is None       # 계산이 안 되면 대표 계산도 없다
    text = json.dumps(out, ensure_ascii=False, allow_nan=False)
    assert "SECRETKEY" not in text and "source_url" not in text and '"score"' not in text
    assert len(obs.calls) == len(set(obs.calls))                                             # 같은 지표를 두 번 읽지 않는다


def test_build_respects_as_of_with_real_store(tmp_path):
    store = ObservationStore(tmp_path / "m.sqlite3")

    def add(ind, period, vintage, value, unit="십억원"):
        store.add({"indicator": ind, "period": period, "vintage": vintage, "value": value, "unit": unit,
                   "release_date": vintage, "retrieved_at": "2026-11-29T00:00:00Z", "source": "ecos",
                   "source_url": "https://ecos.bok.or.kr/api/SECRETKEY/x"})

    add("KR_INDLOAN_C", "2025Q2", "2025-09-06", 500000.0)
    add("KR_INDLOAN_C", "2026Q2", "2026-09-06", 521539.1)
    early = s.build(store, "2026-09-01")                                     # 2026Q2 발표 전
    late = s.build(store, "2026-11-29")
    pick = lambda out: next(f for g in out["groups"] if g["id"] == "exporter" for f in g["facts"] if f["id"] == "KR_INDLOAN_C")  # noqa: E731
    assert (pick(early)["period"], pick(early)["change"]) == ("2025Q2", None)
    assert pick(late)["period"] == "2026Q2" and pick(late)["change"]["from"] == "2025Q2"
    assert s.build(store, "2025-01-01") is None
    with pytest.raises(ValueError):
        s.build(store, "20261129")
