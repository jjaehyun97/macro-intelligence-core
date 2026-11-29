"""실데이터 묶음(realviews): 기간 비교, 표준점수, 세계·자산시장·가계·스트레스 묶음."""
from datetime import date, timedelta

import pytest

from macro import realviews as rv


class Obs:
    """get_as_of 만 흉내 낸 저장소. data: {지표: [(period, 값)]}. units·sources 로 지표별 단위·출처를 바꾼다."""

    def __init__(self, data, unit="지수", source="ecos:revised_fallback", units=None, sources=None, vintage="2026-11-20"):
        self.data, self.unit, self.source, self.units, self.sources, self.vintage = data, unit, source, units or {}, sources or {}, vintage
        self.calls = []

    def get_as_of(self, indicator, as_of, period=None):
        self.calls.append(indicator)
        return [{"period": p, "value": v, "unit": self.units.get(indicator, self.unit), "vintage": self.vintage,
                 "source": self.sources.get(indicator, self.source),
                 "source_url": "https://ecos.bok.or.kr/api/SECRETKEY/x"} for p, v in self.data.get(indicator, [])]


def monthly(start_year, values):
    return [(f"{start_year + i // 12}-{i % 12 + 1:02d}", v) for i, v in enumerate(values)]


def daily(start, values, skip_weekends=True):
    out, d = [], date.fromisoformat(start)
    for v in values:
        while skip_weekends and d.weekday() >= 5:
            d += timedelta(days=1)
        out.append((d.isoformat(), v))
        d += timedelta(days=1)
    return out


def rows(pairs, obs=None):
    return rv._rows(obs or Obs({"X": pairs}), "X", "2099-01-01")


# ── 기간 비교
def test_pct_change_and_diff_compare_only_nearby_periods():
    m = rows(monthly(2024, [100 + i for i in range(24)]))            # 2024-01 .. 2025-12
    assert rv.pct_change(m, 365) == round((123 / 111 - 1) * 100, 2) and rv.diff(m, 365) == 12
    gap = rows([("2024-01", 100.0), ("2025-12", 150.0)])              # 1년 전 값이 없다: 2년 전 값과 비교하지 않는다
    assert rv.pct_change(gap, 365) is None and rv.diff(gap, 365) is None
    assert rv.pct_change([], 365) is None and rv.pct_change(rows([("2025-01", 0.0), ("2026-01", 5.0)]), 365) is None


def test_rows_skip_bad_values_and_hide_source_url():
    r = rv._rows(Obs({"X": [("2026-01", "abc"), ("2026-02", None), ("2026-03", "3.5")]}), "X", "2099-01-01")
    assert [(x[1], x[2], x[4]) for x in r] == [("2026-03", 3.5, "한국은행 ECOS")]
    assert "SECRETKEY" not in str(rv.build(Obs({"KR_BASE_RATE": daily("2026-01-01", [3.0] * 30)}), "2026-03-01"))


def test_yoy_series_and_zscore_need_enough_history():
    y = rv.yoy_series(rows(monthly(2023, [100.0] * 12 + [110.0] * 12)))
    assert [r[2] for r in y] == [10.0] * 12 and y[0][1] == "2024-01"
    assert rv.zscore([1.0] * 11 + [5.0]) is None                         # 표본 부족
    assert rv.zscore([1.0] * 20 + [5.0]) is None                         # 변동이 없으면 계산하지 않는다
    assert rv.zscore([0.0, 2.0] * 10 + [3.0]) == 2.0


# ── 세계 현황
def test_policy_rate_stance_follows_twelve_month_change():
    up = rv.policy_rate(rows(monthly(2025, [3.0] * 6 + [3.25] * 6 + [3.5] * 6)))
    assert up == {"value": 3.5, "unit": "지수", "period": "2026-06", "source": "한국은행 ECOS", "change12mBp": 50,
                  "stance": "tightening", "lastChange": {"period": "2026-01", "bp": 25}}
    flat = rv.policy_rate(rows(monthly(2025, [3.0] * 18)))
    assert flat["stance"] == "neutral" and flat["lastChange"] is None and flat["change12mBp"] == 0
    assert rv.policy_rate(rows(monthly(2025, [5.0] * 6 + [4.0] * 12)))["stance"] == "easing"
    assert rv.policy_rate(rows([("2026-01", 3.0)]))["stance"] is None and rv.policy_rate([]) is None


def test_world_lists_countries_with_data_only():
    obs = Obs({"KR_BASE_RATE": daily("2025-01-01", [3.0] * 200 + [3.25] * 130), "KR_CPI": monthly(2024, [100.0] * 12 + [103.0] * 12),
               "VN_GDP_GROWTH_WB": [("2024", 7.1), ("2025", 8.02)]})
    w = rv.world(obs, "2026-11-29")
    assert [c["code"] for c in w["countries"]] == ["KR", "VN"]
    kr = w["countries"][0]
    assert kr["policyRate"]["stance"] == "tightening" and kr["inflation"]["value"] == 3.0 and kr["growth"] is None
    vn = w["countries"][1]["growth"]
    assert {k: vn[k] for k in ("value", "unit", "period", "source")} == {"value": 8.02, "unit": "지수", "period": "2025", "source": "한국은행 ECOS"}
    # 연간 통계로 채운 칸은 무엇을 썼는지 밝힌다
    assert (vn["indicator"], vn["frequency"], vn["fallback"], vn["basis"]) == ("VN_GDP_GROWTH_WB", "A", True, "연간 성장률")
    assert kr["inflation"]["fallback"] is False and kr["inflation"]["basis"] == "전년동월비" and kr["policyRate"]["indicator"] == "KR_BASE_RATE"
    assert kr["forecasts"] == [] and w["worldForecasts"] == [] and set(w["staleAfterDays"]) == {"D", "W", "M", "Q", "A"}
    assert w["stanceCount"] == {"tightening": 1, "neutral": 0, "easing": 0}
    assert rv.world(Obs({}), "2026-11-29") is None


# ── 자산시장
def test_asset_cards_use_percent_for_prices_and_bp_for_rates():
    obs = Obs({"KR_KOSPI": daily("2025-01-01", [100.0] * 250 + [110.0] * 30), "KR_KTB3Y": daily("2025-01-01", [3.0] * 250 + [3.5] * 30),
               "COPPER": monthly(2024, [100.0] * 20 + [100.0, 110.0, 121.0]), "SP500": [("2026-01-02", 1.0)]})
    cards = {c["id"]: c for c in rv.asset_cards(obs, "2026-11-29")}
    assert set(cards) == {"KR_KOSPI", "KR_KTB3Y", "COPPER"}                # 값이 하나뿐인 자산은 뺀다
    assert cards["KR_KOSPI"]["change"]["y1"] == 10.0 and cards["KR_KOSPI"]["change"]["w1"] == 0.0
    assert cards["KR_KTB3Y"]["change"]["y1"] == 50.0 and cards["KR_KTB3Y"]["mode"] == "bp"
    assert cards["COPPER"]["change"] == {"w1": None, "m1": 10.0, "m3": 21.0, "y1": 21.0}     # 월간: 주간 변화 없음
    assert len(cards["KR_KOSPI"]["series"]) <= 70


def test_decisions_separate_changes_from_holds():
    rate = rows(daily("2026-01-01", [3.0] * 10 + [3.25] * 20 + [3.0] * 10, skip_weekends=False))
    ev = rv.decisions(rate, ["2026-01-11", "2026-01-20", "2026-02-05", "2030-01-01"])
    # 01-11 회의에서 인상(당일 반영), 01-20 동결, 01-31 인하(회의 목록에 없어도 금리 변화로 잡는다), 범위 밖 회의는 뺀다
    assert ev == [(date(2026, 1, 11), "hike"), (date(2026, 1, 20), "hold"), (date(2026, 1, 31), "cut"), (date(2026, 2, 5), "hold")]
    assert rv.decisions([], ["2026-01-11"]) == []


def test_after_decisions_reports_median_only_with_enough_cases():
    n = 400
    rate_vals = [3.0] * n
    for i in (50, 100, 150):                 # 인상 3번 뒤 되돌림
        for j in range(i, i + 25):
            rate_vals[j] = 3.25
    price = [100.0] * n
    for i in (50, 100, 150):                 # 인상 다음 날부터 20거래일 뒤 2% 하락
        for j in range(i + 10, n):
            price[j] = price[j] * 0.98
    obs = Obs({"KR_BASE_RATE": daily("2024-01-01", rate_vals, skip_weekends=False), "KR_KOSPI": daily("2024-01-01", price, skip_weekends=False)})
    out = rv.after_decisions(obs, "2026-01-01", [])
    kospi = out["assets"][0]["byDecision"]
    assert out["days"] == 20 and kospi["hike"]["n"] == 3 and kospi["hike"]["median"] == -2.0 and kospi["hike"]["upShare"] == 0
    assert kospi["cut"]["n"] == 3 and kospi["hold"] is None            # 동결 사례 없음 -> 통계 없음
    assert rv.after_decisions(Obs({}), "2026-01-01", []) is None


# ── 가계
def test_level_and_patterns_follow_stated_rules():
    assert [rv.level_of(z, b) for z, b in ((1.6, "high"), (0.8, "high"), (0.7, "high"), (-1.6, "low"), (1.6, "low"), (2.0, None), (None, "high"))] \
        == ["warning", "watch", "stable", "warning", "stable", "stable", "stable"]
    ind = [{"key": "housePriceCsi", "value": 118, "unit": "지수", "period": "2026-11", "change12m": -1, "avg": 106.8, "avgFrom": "2018-06"},
           {"key": "aptSeoulYoy", "value": 14.1, "unit": "%", "period": "2026-10", "change12m": 5},
           {"key": "housingLoanYoy", "value": 2.7, "unit": "%", "period": "2026-09", "change12m": None},
           {"key": "mortgageRate", "value": 4.98, "unit": "%", "period": "2026-10", "change12m": 0.3},
           {"key": "hhDelinq", "value": 0.5, "unit": "%", "period": "2026-08", "change12m": 0.0, "avg": 0.33, "avgFrom": "2018-06"},
           {"key": "cardDelinq", "value": 1.6, "unit": "%", "period": "2026-08", "change12m": 0.1, "avg": 1.66, "avgFrom": "2018-06"}]
    p = {x["id"]: x for x in rv.patterns(ind)}
    assert p["housing-rush"]["level"] == "warning" and (p["housing-rush"]["met"], p["housing-rush"]["total"]) == (2, 3)
    assert "leveraged-investing" not in p                                 # 지표가 하나도 없으면 판정하지 않는다
    burden = p["repayment-burden"]
    # 0.3 은 기준 포함. 연체율은 1년 전과의 차(0.0, +0.1)가 아니라 수집 기간 평균과 견준다: 0.5 > 0.33 충족, 1.6 < 1.66 미충족
    assert burden["level"] == "warning" and [c["met"] for c in burden["checks"]] == [True, True, False]
    assert burden["checks"][0]["unit"] == "%p" and burden["checks"][1]["unit"] == "%" and burden["checks"][1]["threshold"] == 0.33
    assert burden["checks"][1]["text"] == "은행 가계대출 연체율이 2018-06 이후 평균(0.33%)보다 높음"
    assert all(len(c["text"]) <= 120 and c["basis"] for x in p.values() for c in x["checks"])        # 웹 파서의 글자 수 한도
    # 기준마다 공식 기준인지 밝힌다: CSI 100 은 한국은행 기준, 나머지는 개발자 기준
    assert [c["official"] for c in p["housing-rush"]["checks"]] == [True, False, False] and not any(c["official"] for c in burden["checks"])
    assert p["housing-rush"]["checks"][0]["threshold"] == 106.8


def test_patterns_skip_conditions_without_average_and_need_both_for_csi():
    csi = lambda value, avg: rv.patterns([{"key": "housePriceCsi", "value": value, "unit": "지수", "period": "2026-11", "avg": avg,
                                           "avgFrom": "2018-06"}])
    assert csi(104, 106.8)[0]["checks"][0]["met"] is False            # 100 은 넘었지만 평균 아래
    assert csi(99, 95.0)[0]["checks"][0]["met"] is False              # 평균은 넘었지만 100 아래
    assert csi(101, 95.0)[0]["checks"][0]["met"] is True and csi(100, 95.0)[0]["checks"][0]["met"] is False   # 딱 100 은 '초과' 아님
    assert csi(118, None) == []                                       # 평균을 못 내면(표본 부족) 판정하지 않는다
    assert rv.patterns([{"key": "hhDelinq", "value": 0.5, "unit": "%", "period": "2026-08", "change12m": 0.2, "avg": None}]) == []


def test_household_and_stress_from_store():
    base = [100.0 + i * 0.2 for i in range(48)]
    obs = Obs({"KR_HOUSE_PRICE_CSI": monthly(2023, [100.0, 102.0] * 20 + [130.0]), "KR_HOUSING_LOAN": monthly(2023, base),
               "KR_RETAIL": monthly(2022, [100.0 + (i % 5) for i in range(48)] + [90.0]), "WTI": daily("2025-01-01", [70.0, 72.0] * 100 + [95.0])})
    h = rv.household(obs, "2026-11-29")
    csi = next(i for i in h["indicators"] if i["key"] == "housePriceCsi")
    assert csi["value"] == 130 and csi["level"] == "warning" and csi["z"] > 1.5 and "source_url" not in csi
    assert next(i for i in h["indicators"] if i["key"] == "housingLoanYoy")["unit"] == "%"
    s = rv.stress(obs, "2026-11-29")
    assert [r["id"] for r in s["domestic"]] == ["KR_RETAIL"] and s["domestic"][0]["weight"] == 1.0    # 남은 지표로 가중치 재배분
    assert s["domestic"][0]["badWhen"] == "low" and s["domestic"][0]["z"] < 0 and s["global"][0]["id"] == "WTI"
    assert rv.household(Obs({}), "2026-11-29") is None and rv.stress(Obs({}), "2026-11-29") is None
    assert rv.build(Obs({}), "2026-11-29") == {"world": None, "markets": None, "household": None, "stress": None,
                                               "sectors": None, "targets": None, "transmission": None, "scenarios": None}


def test_get_as_of_date_is_passed_through():
    seen = []

    class Spy(Obs):
        def get_as_of(self, indicator, as_of, period=None):
            seen.append(as_of)
            return []

    rv.build(Spy({}), "2026-11-29")
    assert set(seen) == {"2026-11-29"}
    with pytest.raises(ValueError):
        rv.decisions(rows(daily("2026-01-01", [3.0] * 5)), ["not-a-date"])


# ── 묶음 합치기(sectors·baselines 연결)
def _wide_obs():
    rate = daily("2024-01-01", [3.5] * 300 + [3.25] * 300)                  # 2025-02 무렵 한 번 인하
    usd = daily("2024-01-01", [1300.0 + (i % 40) * 3 for i in range(600)])
    return Obs({"KR_BASE_RATE": rate, "USDKRW": usd, "KR_KTB3Y": daily("2024-01-01", [3.0 + (i % 30) * 0.01 for i in range(600)]),
                "KR_INDLOAN_F": [("2025Q2", 100000.0), ("2026Q2", 100400.0)]}, unit="십억원")


def test_build_merges_sectors_and_baselines_into_one_bundle():
    import json
    out = rv.build(_wide_obs(), "2026-11-29", ["2025-02-25"])
    assert list(out) == ["world", "markets", "household", "stress", "sectors", "targets", "transmission", "scenarios"]
    assert [g["id"] for g in out["sectors"]["groups"]][:3] == ["bank", "securities", "construction"] and len(out["sectors"]["groups"]) == 10
    loan = next(f for f in out["sectors"]["groups"][2]["facts"] if f["id"] == "KR_INDLOAN_F")
    assert (loan["value"], loan["unit"], loan["period"]) == (100.4, "조원", "2026Q2")
    usd = next(t for t in out["targets"]["targets"] if t["id"] == "USDKRW")
    assert usd["isBaseline"] is True and usd["confidence"] is None and sum(usd["horizons"]["1M"].values()) == 100
    assert out["transmission"]["lastChange"]["label"] == "cut" and out["transmission"]["lastChange"]["bp"] == -25
    assert out["scenarios"]["currentRate"]["value"] == 3.25 and len(out["scenarios"]["scenarios"][0]["ratePath"]) == 13
    assert "SECRETKEY" not in json.dumps(out, ensure_ascii=False, allow_nan=False)      # source_url 은 내보내지 않는다


def test_build_passes_baseline_configs_through(monkeypatch):
    from macro import baselines
    seen = []
    monkeypatch.setattr(baselines, "build_targets",
                        lambda obs, as_of, configs=None, selections=None: seen.append((configs, selections)) or {"ok": True})
    cfg = {"USDKRW": {"window": 730, "cond": "none"}}
    sel = {"USDKRW": {"selectedOn": "2026-11-01", "status": "promoted"}}
    assert rv.build(Obs({}), "2026-11-29", configs=cfg)["targets"] == {"ok": True} and seen == [(cfg, None)]
    rv.build(Obs({}), "2026-11-29", configs=cfg, selections=sel)             # 점수로 고른 설정의 선택 정보도 그대로 넘긴다
    assert seen[-1] == (cfg, sel)
    assert rv.build(Obs({}), "2026-11-29")["targets"] == {"ok": True} and seen[-1] == (None, None)


@pytest.mark.parametrize("key", ["sectors", "targets", "transmission", "scenarios"])
def test_build_keeps_other_parts_when_one_new_part_fails(monkeypatch, caplog, key):
    from macro import baselines, sectors

    def boom(*a, **k):
        raise RuntimeError("token=abc C:/secret/path")

    module, name = {"sectors": (sectors, "build"), "targets": (baselines, "build_targets"),
                    "transmission": (baselines, "build_transmission"), "scenarios": (baselines, "build_scenarios")}[key]
    monkeypatch.setattr(module, name, boom)
    with caplog.at_level("WARNING"):
        out = rv.build(_wide_obs(), "2026-11-29", ["2025-02-25"])
    assert out[key] is None and all(out[k] is not None for k in ("markets", "sectors", "targets", "transmission", "scenarios") if k != key)
    assert f"{key} 실패(RuntimeError)" in caplog.text and "secret" not in caplog.text and "token" not in caplog.text


# ── 주기·오래됨 표시
def test_frequency_and_freshness_follow_period_form_and_stated_limits():
    assert rv.frequency(rows([("2024", 1.0), ("2025", 2.0)])) == "A" and rv.frequency(rows([("2026Q2", 1.0), ("2026Q3", 2.0)])) == "Q"
    assert rv.frequency(rows(monthly(2026, [1.0] * 6))) == "M" and rv.frequency(rows(daily("2026-11-02", [1.0] * 10))) == "D"
    assert rv.frequency(rows([("2026-10-30", 1.0), ("2026-11-06", 1.0), ("2026-11-13", 1.0), ("2026-11-20", 1.0)])) == "W"     # 주간 발표
    assert rv.frequency(rows([("2026-01", 1.0), ("2026-04", 1.0), ("2026-07", 1.0)])) == "Q"      # 분기 값을 첫 달로 적는 계열
    assert rv.frequency(rows([("2026-11-20", 1.0)])) == "D"                                        # 값이 하나뿐이면 표기대로
    d = rows(daily("2026-11-02", [1.0] * 15))                                                      # 마지막 날 2026-11-20(금)
    assert rv.freshness(d, "2026-11-27") == {"frequency": "D", "ageDays": 7, "stale": False}        # 딱 7일은 아직 아님
    assert rv.freshness(d, "2026-11-28") == {"frequency": "D", "ageDays": 8, "stale": True}
    m = rows(monthly(2026, [1.0] * 8))                                                             # 2026-08 (기간 끝 08-31)
    assert rv.freshness(m, "2026-12-01")["stale"] is False and rv.freshness(m, "2026-12-02") == {"frequency": "M", "ageDays": 93, "stale": True}
    assert rv.freshness(rows(monthly(2026, [1.0] * 11)), "2026-11-25")["ageDays"] == 0            # 달이 끝나기 전에 나온 값
    assert rv.STALE_AFTER == {"D": 7, "W": 21, "M": 92, "Q": 190, "A": 730}


# ── 두 지표로 계산하는 값
def test_derived_rows_use_only_matching_dates_and_state_formula():
    obs = Obs({"KR_KTB10Y": [("2026-11-25", 3.9), ("2026-11-26", 3.8), ("2026-11-27", 3.832)],
               "KR_KTB3Y": [("2026-11-25", 3.7), ("2026-11-27", 3.685)]}, unit="%")
    out = rv.derived_rows(obs, "KR_TERM_10Y3Y", "2026-11-30")
    assert [(r[1], r[2], r[3]) for r in out] == [("2026-11-25", 0.2, "%p"), ("2026-11-27", 0.147, "%p")]     # 11-26 은 한쪽만 있어 뺀다
    item = rv.spread_item(obs, "2026-11-30", "KR_TERM_10Y3Y", "장단기", "term")
    assert item["value"] == 0.147 and item["derived"] is True and item["formula"] == "국고채 10년 금리 − 국고채 3년 금리"
    assert [(c["id"], c["value"], c["period"]) for c in item["components"]] == [("KR_KTB10Y", 3.832, "2026-11-27"), ("KR_KTB3Y", 3.685, "2026-11-27")]
    assert item["unit"] == "%p" and item["changeUnit"] == "bp" and item["stale"] is False
    assert rv.spread_item(Obs({}), "2026-11-30", "KR_TERM_10Y3Y", "장단기", "term") is None
    pub = rv.spread_item(Obs({"US_10Y3M": daily("2026-11-02", [0.5] * 19 + [0.59])}), "2026-11-30", "US_10Y3M", "미 장단기", "us")
    assert pub["derived"] is False and pub["components"] == [] and pub["formula"] == "출처 기관이 발표한 값" and pub["value"] == 0.59


def test_ratio_aligns_quarter_with_month_end_and_checks_units():
    data = {"KR_ST_EXT_DEBT": [("2026Q2", 198532.1), ("2026Q3", 189038.1)],
            "KR_FX_RESERVES": [("2026-06", 441000000.0), ("2026-09", 440556657.0), ("2026-10", 443158544.0)]}
    units = {"KR_ST_EXT_DEBT": "백만달러", "KR_FX_RESERVES": "천달러"}
    out = rv.derived_rows(Obs(data, units=units), "KR_ST_DEBT_TO_RESERVES", "2026-11-30")
    assert out[-1][1] == "2026Q3" and out[-1][2] == round(189038.1e6 / 440556657e3 * 100, 4) and out[-1][3] == "%"     # 9월 말 값과 나눈다(10월 아님)
    assert round(out[-1][2], 1) == 42.9
    assert rv.derived_rows(Obs(data, units={"KR_ST_EXT_DEBT": "백만달러", "KR_FX_RESERVES": "모름"}), "KR_ST_DEBT_TO_RESERVES", "2026-11-30") == []
    zero = {"KR_ST_EXT_DEBT": [("2026Q3", 1.0)], "KR_FX_RESERVES": [("2026-09", 0.0)]}
    assert rv.derived_rows(Obs(zero, units=units), "KR_ST_DEBT_TO_RESERVES", "2026-11-30") == []        # 0 으로 나누지 않는다


# ── 세계 현황: 최신 계열 고르기, 전망, 다음 회의
def test_world_prefers_newer_series_and_marks_annual_fallback():
    obs = Obs({"POLICY_RATE_GB": monthly(2025, [3.5] * 12 + [3.75] * 10),                          # 월간: 2026-10 까지
               "POLICY_RATE_GB_D": daily("2025-10-01", [3.75] * 285 + [4.0] * 15),               # 일간: 11월 인상이 들어 있다
               "GB_CPI_YOY": monthly(2025, [3.0] * 21 + [3.65]),
               "JP_CPI_YOY": monthly(2025, [2.0] * 9), "JP_CPI_YOY_WB": [("2024", 2.7), ("2025", 3.17)],     # 월간이 연간보다 낡았다
               "CN_CPI_YOY": monthly(2025, [0.5] * 21 + [0.7]), "CN_CPI_YOY_WB": [("2024", 0.2), ("2025", 0.06)],
               "ID_UNEMP_WB": [("2024", 3.3), ("2025", 3.24)], "POLICY_RATE_ID": monthly(2025, [5.75] * 22)})
    c = {x["code"]: x for x in rv.world(obs, "2026-11-30")["countries"]}
    gb = c["GB"]["policyRate"]
    assert (gb["value"], gb["indicator"], gb["frequency"], gb["fallback"]) == (4.0, "POLICY_RATE_GB_D", "D", False)
    assert gb["lastChange"]["bp"] == 25 and len(gb["lastChange"]["period"]) == 10 and gb["period"] > "2026-11"     # 바뀐 날짜가 일 단위다
    assert c["GB"]["inflation"]["value"] == 3.65 and c["GB"]["inflation"]["fallback"] is False
    assert (c["JP"]["inflation"]["indicator"], c["JP"]["inflation"]["fallback"], c["JP"]["inflation"]["basis"]) == ("JP_CPI_YOY_WB", True, "연간 상승률")
    assert (c["CN"]["inflation"]["indicator"], c["CN"]["inflation"]["period"]) == ("CN_CPI_YOY", "2026-10")      # 더 새 월간 값이 있으면 연간을 쓰지 않는다
    idn = c["ID"]
    assert idn["policyRate"]["indicator"] == "POLICY_RATE_ID" and idn["policyRate"]["fallback"] is True          # 일간이 없으면 월간으로 대신하고 표시
    assert idn["unemployment"]["fallback"] is True and idn["unemployment"]["frequency"] == "A" and "basis" not in idn["unemployment"]


def test_forecasts_carry_institution_target_year_and_retrieval_date():
    obs = Obs({"KR_GDP_FCST_OECD": [("2025", 0.96), ("2026", 2.63), ("2027", 9.9)],                # 일반 계열의 미래 연도는 쓰지 않는다
               "KR_GDP_FCST_OECD:forecast": [("2026", 7.7), ("2027", 1.94)],                       # 전망 계열은 올해보다 뒤 연도만 쓴다
               "KR_CPI_FCST_OECD:forecast": [("2027", 2.24)],
               "VN_GDP_FCST_WB": [("2026", 6.8)], "VN_GDP_FCST_WB:forecast": [("2027", 7.1), ("2028", 7.4)],
               "WORLD_GDP_FCST_OECD": [("2026", 2.93)], "WORLD_GDP_FCST_OECD:forecast": [("2027", 3.09)],
               "KR_BASE_RATE": daily("2026-01-01", [3.0] * 300), "VN_GDP_GROWTH_WB": [("2025", 8.02)]},
              unit="%", sources={"KR_GDP_FCST_OECD": "oecd:revised_fallback", "KR_GDP_FCST_OECD:forecast": "oecd",
                                 "KR_CPI_FCST_OECD:forecast": "oecd", "VN_GDP_FCST_WB": "worldbank", "VN_GDP_FCST_WB:forecast": "worldbank",
                                 "WORLD_GDP_FCST_OECD": "oecd", "WORLD_GDP_FCST_OECD:forecast": "oecd"}, vintage="2026-11-29")
    w = rv.world(obs, "2026-11-30")
    kr = {f["variable"]: f for f in w["countries"][0]["forecasts"]}
    assert kr["growth"]["values"] == [{"year": 2026, "value": 2.63}, {"year": 2027, "value": 1.94}]
    assert (kr["growth"]["source"], kr["growth"]["retrieved"], kr["growth"]["unit"]) == ("OECD", "2026-11-29", "%")
    assert kr["growth"]["publication"].startswith("OECD 경제전망") and kr["inflation"]["values"] == [{"year": 2027, "value": 2.24}]
    vn = next(x for x in w["countries"] if x["code"] == "VN")["forecasts"][0]
    assert vn["source"] == "World Bank" and [v["year"] for v in vn["values"]] == [2026, 2027, 2028] and "Global Economic Prospects" in vn["publication"]
    assert w["worldForecasts"][0]["values"][-1] == {"year": 2027, "value": 3.09} and "예측이 아닙니다" in w["forecastNote"]
    assert rv.forecast_of(Obs({}), "KR_GDP_FCST_OECD", "2026-11-30") is None
    assert rv.forecast_of(Obs({"X_FCST": [("2026", "abc")]}), "X_FCST", "2026-11-30") is None        # 숫자가 아닌 값은 버린다


def test_next_meetings_come_from_stored_schedule_and_survive_a_broken_file(monkeypatch):
    from macro import extsources
    obs = Obs({"KR_BASE_RATE": daily("2026-01-01", [3.0] * 300), "FED_UPPER": daily("2026-01-01", [4.0] * 300)})
    w = rv.world(obs, "2026-11-30", upcoming=["2026-11-30", "2027-01-14", "2027-02-25"])
    kr, us = w["countries"][0]["nextMeeting"], w["countries"][1]["nextMeeting"]
    assert (kr["date"], kr["daysLeft"], kr["bank"]) == ("2027-01-14", 45, "한국은행 금융통화위원회")     # 오늘 회의는 '다음'이 아니다
    assert (us["date"], us["start"], us["daysLeft"], us["checked"]) == ("2026-12-09", "2026-12-08", 9, "2026-11-29")
    assert "http" not in str(w["countries"]) and "page" not in us                                    # 일정 페이지 주소는 싣지 않는다
    assert rv.world(obs, "2026-11-30")["countries"][0]["nextMeeting"] is None                        # 저장된 금통위 일정이 없으면 비운다

    def boom(today, **kw):
        raise extsources.IngestError("C:/secret/path")
    monkeypatch.setattr(extsources, "central_bank_meetings", boom)
    w = rv.world(obs, "2026-11-30", upcoming=["2027-01-14"])                                         # 일정 파일이 깨져도 나머지는 나간다
    assert w["countries"][0]["policyRate"]["value"] == 3.0 and w["countries"][0]["nextMeeting"]["date"] == "2027-01-14"
    assert w["countries"][1]["nextMeeting"] is None and "secret" not in str(w)


# ── 자산시장: 대체 출처, 오래됨, 곡선, 보조 지표
def test_asset_cards_switch_to_fresher_source_and_flag_stale_series():
    obs = Obs({"USDJPY": daily("2026-09-01", [150.0] * 59),                                         # 2026-11-20 에 멈춘 계열
               "USDJPY_BIS": daily("2026-09-01", [150.0] * 60 + [159.07]),                          # 2026-11-24 까지
               "DXY_BROAD": daily("2026-09-01", [120.0] * 58 + [123.6]),
               "COPPER": monthly(2025, [100.0] * 21), "COPPER_ECOS": monthly(2025, [100.0] * 21 + [110.0]),
               "USDKRW": daily("2026-09-01", [1340.0] * 64)})
    cards = {c["id"]: c for c in rv.asset_cards(obs, "2026-11-30")}
    jpy = cards["USDJPY"]                                                                            # 화면 id 는 그대로, 쓴 계열만 바뀐다
    assert (jpy["indicator"], jpy["substituted"], jpy["value"], jpy["period"], jpy["stale"]) == ("USDJPY_BIS", True, 159.07, "2026-11-24", False)
    dxy = cards["DXY_BROAD"]
    assert (dxy["period"], dxy["value"], dxy["stale"], dxy["substituted"]) == ("2026-11-20", 123.6, True, False) and dxy["ageDays"] == 10
    assert (cards["COPPER"]["indicator"], cards["COPPER"]["period"], cards["COPPER"]["change"]["m1"]) == ("COPPER_ECOS", "2026-10", 10.0)
    assert "전 영업일" in cards["USDKRW"]["note"] and "note" not in jpy
    only_old = {c["id"]: c for c in rv.asset_cards(Obs({"USDJPY": daily("2026-09-01", [150.0] * 59)}), "2026-11-30")}["USDJPY"]
    assert only_old["substituted"] is False and only_old["stale"] is True                            # 대체 출처가 없으면 낡은 값을 표시와 함께 싣는다


def _event_obs(close_from=0, with_close=True):
    """영업일 130일. 30·60·90번째 날에 기준금리 인상, 그날 종가가 1% 뛴다. 매매기준율은 전 영업일 종가를 다음 날 날짜로 싣는다."""
    n, rate, close = 130, [], []
    for i in range(n):
        k = sum(i >= e for e in (30, 60, 90))
        rate.append(3.0 + 0.25 * k)
        close.append(round(1000.0 * 1.01 ** k, 6))
    days = [d for d, _ in daily("2025-01-01", [0.0] * n)]
    mar = [close[max(i - 1, 0)] for i in range(n)]
    data = {"KR_BASE_RATE": list(zip(days, rate)), "USDKRW": list(zip(days, mar))}
    if with_close:
        data["USDKRW_CLOSE"] = list(zip(days, close))[close_from:]
    return Obs(data)


def test_event_study_uses_close_and_three_horizons():
    out = rv.after_decisions(_event_obs(), "2026-01-01", [])
    usd = out["assets"][0]
    assert out["horizons"] == [1, 5, 20] and out["days"] == 20 and set(usd["byHorizon"]) == {"1", "5", "20"}
    assert (usd["id"], usd["name"], usd["series"], usd["priceBasis"], usd["fallback"]) == ("USDKRW", "원/달러 환율", "USDKRW_CLOSE", "close", None)
    # 결정 전날 종가 -> 결정 당일 종가: +1%. 매매기준율을 그대로 썼다면 하루 늦어 0% 가 나온다
    assert all(usd["byHorizon"][h]["hike"]["median"] == 1.0 and usd["byHorizon"][h]["hike"]["n"] == 3 for h in ("1", "5", "20"))
    assert usd["byDecision"] == usd["byHorizon"]["20"] and "종가" in out["baseRule"]


def test_event_study_falls_back_to_shifted_reference_rate_when_close_is_missing():
    none = rv.after_decisions(_event_obs(with_close=False), "2026-01-01", [])["assets"][0]          # 종가 계열이 아직 없다(백필 전)
    assert (none["series"], none["priceBasis"], none["fallback"]["n"], none["fallback"]["series"]) == ("USDKRW", "prev_day_average", 3, "USDKRW")
    assert none["byHorizon"]["1"]["hike"]["median"] == 1.0                                           # 하루 당겨 쓰므로 결정 당일 움직임이 잡힌다
    part = rv.after_decisions(_event_obs(close_from=80), "2026-01-01", [])["assets"][0]              # 종가 계열이 마지막 사례만 덮는다
    assert (part["series"], part["priceBasis"], part["fallback"]["n"]) == ("USDKRW_CLOSE", "close", 2)
    assert part["byHorizon"]["20"]["hike"] == {"n": 3, "median": 1.0, "upShare": 100, "min": 1.0, "max": 1.0}
    shifted = rv.shift_back(rows([("2026-11-25", 1.0), ("2026-11-26", 2.0), ("2026-11-27", 3.0)]))
    assert [(r[1], r[2]) for r in shifted] == [("2026-11-25", 2.0), ("2026-11-26", 3.0)] and rv.shift_back([]) == []


def test_curves_spreads_and_market_facts():
    flat = lambda v: daily("2025-10-01", [v] * 300)
    obs = Obs({"KR_KTB1Y": flat(3.6), "KR_KTB3Y": flat(3.7), "KR_KTB10Y": daily("2025-10-01", [3.5] * 280 + [3.9] * 20), "UST10Y": flat(4.8),
               "KR_BASE_RATE": flat(3.25), "KR_MSB91": flat(3.32), "KR_FOREIGN_NET": daily("2026-10-01", [100.0] * 20 + [-50.0] * 5),
               "KR_JEONSE_APT": monthly(2025, [100.0] * 12 + [105.0] * 10), "KR_KOSPI": flat(2500.0)}, unit="%")
    m = rv.markets(obs, "2026-11-30")
    kr = m["curves"][0]
    assert kr["key"] == "KR" and [(p["tenor"], p["value"]) for p in kr["points"]] == [("1년", 3.6), ("3년", 3.7), ("10년", 3.9)]
    assert kr["points"][2]["change1yBp"] == 40.0 and kr["points"][2]["change1mBp"] == 40.0 and len(m["curves"]) == 1      # 점이 하나뿐인 미국 곡선은 내지 않는다
    sp = {s["id"]: s for s in m["spreads"]}
    assert set(sp) == {"KR_TERM_10Y3Y", "KR_KTB3Y_BASE", "KR_MSB91_BASE", "KR_US_10Y"}
    assert sp["KR_TERM_10Y3Y"]["value"] == 0.2 and sp["KR_TERM_10Y3Y"]["change"]["y1"] == 40.0 and sp["KR_MSB91_BASE"]["value"] == 0.07
    assert sp["KR_US_10Y"]["value"] == -0.9 and all(len(s["series"]) <= rv.SHORT_SERIES + 5 for s in sp.values())
    assert m["spreadGroups"]["term"] == "장단기 금리차" and all(s["group"] in m["spreadGroups"] for s in sp.values())
    more = {g["key"]: g for g in m["more"]}
    flow = more["flows"]["items"][0]
    assert flow["sums"] == {"d5": -250.0, "d20": 1250.0} and flow["value"] == -50.0 and "yoy" not in flow and "더한 값" in flow["formula"]
    jeonse = more["housing"]["items"][0]
    assert (jeonse["id"], jeonse["yoy"], jeonse["change12m"], jeonse["frequency"]) == ("KR_JEONSE_APT", 5.0, 5.0, "M")
    assert "valuation" not in more                                                                  # 값이 없는 묶음은 뺀다


def test_markets_keeps_cards_when_a_new_part_fails(monkeypatch, caplog):
    obs = Obs({"KR_KOSPI": daily("2025-10-01", [2500.0] * 300)})
    monkeypatch.setattr(rv, "spreads", lambda *a: (_ for _ in ()).throw(RuntimeError("token=abc")))
    with caplog.at_level("WARNING"):
        m = rv.markets(obs, "2026-11-30")
    assert m["assets"][0]["id"] == "KR_KOSPI" and m["spreads"] == [] and m["curves"] == [] and "token" not in caplog.text


# ── 가계: 평균 대비, 계산 지표
def test_household_reports_average_for_one_decimal_delinquency_and_derived_spread():
    delinq = monthly(2019, [0.3] * 80 + [0.4] * 11 + [0.5])                                        # 소수 첫째 자리. 1년 전 0.4 -> 지금 0.5
    obs = Obs({"KR_HH_DELINQ": monthly(2019, [0.3] * 68 + [0.5] * 24),                              # 1년 전에도 0.5: 1년 전 대비 0.0
               "KR_CARD_DELINQ": delinq, "KR_LOAN_RATE_MORTGAGE": monthly(2019, [3.0] * 80 + [4.0] * 12),
               "KR_LOAN_RATE_STOCK": monthly(2024, [4.5] * 23 + [4.56]), "KR_DEPOSIT_RATE_STOCK": monthly(2024, [2.3] * 23 + [2.36]),
               "KR_HH_DEBT_GDP": [("2026Q1", 85.3), ("2026Q2", 81.1)]}, unit="%")
    h = rv.household(obs, "2026-11-30")
    by = {i["key"]: i for i in h["indicators"]}
    hh = by["hhDelinq"]
    assert hh["change12m"] == 0.0 and hh["avg"] == 0.35 and hh["vsAvg"] == 0.15 and (hh["avgFrom"], hh["avgN"]) == ("2019-01", 92)
    burden = next(p for p in h["patterns"] if p["id"] == "repayment-burden")
    check = {c["key"]: c for c in burden["checks"]}
    assert check["hhDelinq"]["met"] is True and check["hhDelinq"]["value"] == 0.5                    # '1년 전보다 상승'이었다면 0.0 이라 미충족이었다
    assert check["cardDelinq"]["met"] is True and check["mortgageRate"]["met"] is True and burden["level"] == "warning"
    spread = by["loanDepositSpread"]
    assert (spread["value"], spread["unit"], spread["derived"], spread["badWhen"], spread["level"]) == (2.2, "%p", True, None, "stable")
    assert spread["formula"] == "총대출 금리(잔액 기준) − 총수신 금리(잔액 기준)" and spread["group"] == "rate"
    gdp = by["hhDebtGdp"]
    assert (gdp["value"], gdp["period"], gdp["frequency"], gdp["avg"], gdp["vsAvg"]) == (81.1, "2026Q2", "Q", None, None)     # 표본 12개 미만: 평균 없음
    assert h["rule"]["official"] is False and "개발자" in h["rule"]["pattern"] and h["groups"]["delinquency"] == "연체·급전"
    assert len(rv.HOUSEHOLD) == 30 and len({s[0] for s in rv.HOUSEHOLD}) == 30                       # 웹 파서 한도(30개) 안, 키 중복 없음
    assert all(s[6] in rv.HOUSEHOLD_GROUPS for s in rv.HOUSEHOLD)


# ── 스트레스: 공식 기준과 개발자 기준 구분
def test_stress_gauges_state_threshold_source_and_whether_official():
    wk = lambda vals: [((date(2026, 11, 20) - timedelta(days=7 * (len(vals) - 1 - i))).isoformat(), v) for i, v in enumerate(vals)]
    data = {"US_NFCI": wk([-0.5] * 20 + [0.12]), "US_STLFSI": wk([-0.8] * 20 + [-0.07]),
            "KR_CREDIT_GAP": [(f"{2020 + i // 4}Q{i % 4 + 1}", 2.0) for i in range(24)] + [("2026Q1", 9.5)],
            "KR_ST_EXT_DEBT": [("2026Q3", 189038.1)], "KR_FX_RESERVES": [("2026-09", 440556657.0)],
            "KR_CORP_AA3Y": daily("2026-06-01", [4.2, 4.3] * 60 + [4.9]), "KR_KTB3Y": daily("2026-06-01", [3.6] * 121),
            "KR_DSR_HH": [("2025Q4", 11.8), ("2026Q1", 11.5)]}
    units = {"KR_ST_EXT_DEBT": "백만달러", "KR_FX_RESERVES": "천달러", "KR_CREDIT_GAP": "%p", "KR_CORP_AA3Y": "%", "KR_KTB3Y": "%", "KR_DSR_HH": "%"}
    s = rv.stress(Obs(data, units=units), "2026-11-30")
    g = {x["id"]: x for x in s["gauges"]}
    nfci = g["US_NFCI"]
    assert (nfci["value"], nfci["level"], nfci["rule"], nfci["official"], nfci["frequency"]) == (0.12, "watch", "threshold", True, "W")
    assert nfci["threshold"]["watch"] == 0.0 and nfci["threshold"]["warning"] is None and "시카고 연준" in nfci["basisSource"]
    assert g["US_STLFSI"]["level"] == "stable" and g["US_STLFSI"]["official"] is False and "확인하지 못했습니다" in g["US_STLFSI"]["basis"]
    gap = g["KR_CREDIT_GAP"]
    assert (gap["value"], gap["level"], gap["official"], gap["threshold"]["warning"]) == (9.5, "warning", True, 9.0) and "BIS" in gap["basisSource"]
    ratio = g["KR_ST_DEBT_TO_RESERVES"]
    assert (ratio["value"], ratio["unit"], ratio["level"], ratio["official"], ratio["derived"]) == (42.9, "%", "stable", False, True)
    assert "단기외채 ÷ 외환보유액" in ratio["formula"] and [c["id"] for c in ratio["components"]] == ["KR_ST_EXT_DEBT", "KR_FX_RESERVES"]
    credit = g["KR_CREDIT_SPREAD_AA"]                                                               # 공식 기준이 없어 표준점수(개발자 기준)
    assert (credit["value"], credit["rule"], credit["official"], credit["level"]) == (1.3, "zscore", False, "warning") and credit["z"] > 1.5
    assert credit["threshold"] == {"watch": None, "warning": None, "watchZ": 0.75, "warningZ": 1.5}
    assert g["KR_DSR_HH"]["level"] is None and g["KR_DSR_HH"]["stale"] is True                       # 표본이 적어 표준점수가 없으면 단계를 내지 않는다
    assert "US_OFR_FSI" not in g                                                                    # 수집하지 않는 지표는 뺀다
    refs = {r["id"]: r for r in s["references"]}
    assert refs["BOK_FSI"]["thresholds"] == [{"label": "주의", "value": 12}, {"label": "위기", "value": 24}] and refs["BOK_FSI"]["available"] is False
    assert s["domestic"] == [] and s["global"] == [] and s["rule"]["official"] is False
    assert rv.gauge(Obs({"US_NFCI": wk([0.0] * 3)}), "2026-11-30", rv.GAUGES[0])["level"] == "stable"     # 딱 0 은 '초과' 아님
    base = rv.stress(Obs({"WTI": daily("2025-01-01", [70.0, 72.0] * 100 + [95.0])}), "2026-11-29")["global"][0]
    assert base["official"] is False and base["rule"] == "zscore" and base["stale"] is True          # 기존 항목에도 기준 종류와 오래됨 표시


# ── 정책 발표(본문 발췌·전망 수정폭)
def _policy_items():
    rev = {"variable": "growth", "label": "성장률", "year": 2026, "yearLabel": "금년", "previous": 3.3, "current": 3.9, "changePp": 0.6,
           "direction": "up", "previousMonth": 8, "unit": "%", "evidence": "금년 성장률은 지난 8월 전망치 3.3%를 상회하는 3.9%로 전망된다."}
    from macro import policyfeed
    bok, fed = policyfeed.BOK, policyfeed.FED
    return [
        {"url": "https://www.bok.or.kr/a", "title": "통화정책방향(2026.11.26)", "source": bok, "area": policyfeed.BOK_AREA,
         "published": "2026-11-26", "kind": "decision", "excerpt": "금융통화위원회는 기준금리를 인상하였다.", "revisions": [rev]},
        {"url": "https://www.bok.or.kr/b", "title": "통화정책방향(2026.10.15)", "source": bok, "area": policyfeed.BOK_AREA,
         "published": "2026-10-15", "kind": "decision", "excerpt": "금융통화위원회는 기준금리를 유지하였다.", "revisions": []},
        {"url": "https://www.bok.or.kr/c", "title": "통화정책방향(2026.8.27)", "source": bok, "area": policyfeed.BOK_AREA,
         "published": "2026-08-27", "kind": "decision", "excerpt": "세 번째 결정문", "revisions": []},
        {"url": "https://www.bok.or.kr/s", "title": "2026년 10월 국제수지(잠정)", "source": bok, "area": policyfeed.BOK_STAT_AREA,
         "published": "2026-11-10", "kind": "stats", "excerpt": "통계 요약", "revisions": []},
        {"url": "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261028a.htm", "title": "Federal Reserve issues FOMC statement",
         "source": fed, "area": policyfeed.FED_AREA, "published": "2026-10-28", "kind": "decision", "excerpt": "The Committee decided to ...", "revisions": []},
        {"url": "https://www.moef.go.kr/x", "title": "긴급 시장상황점검회의 개최", "source": "기획재정부", "area": "금융시장·외환",
         "published": "2026-11-22", "kind": "release", "excerpt": "", "revisions": []},
        {"url": "https://www.bok.or.kr/old", "title": "통화정책방향(2026.5.28)", "source": bok, "area": policyfeed.BOK_AREA,
         "published": "2026-05-28", "kind": "decision", "excerpt": "창 밖의 결정문", "revisions": [rev]},
    ]


def test_policy_bundle_carries_excerpts_and_outlook_revisions():
    from macro import policyfeed
    p = rv.policy(_policy_items(), "2026-11-30")
    assert p["asOf"] == "2026-11-30" and p["windowDays"] == rv.POLICY_WINDOW_DAYS and p["excerptMax"] == policyfeed.EXCERPT_MAX
    assert [(s["source"], s["date"]) for s in p["statements"]] == [(policyfeed.BOK, "2026-11-26"), (policyfeed.BOK, "2026-10-15"),
                                                                 (policyfeed.FED, "2026-10-28")]      # 기관별 최근 2건, 결정문만
    assert p["statements"][0]["excerpt"] == "금융통화위원회는 기준금리를 인상하였다." and set(p["statements"][0]) == {"date", "title", "source", "url", "kind", "excerpt"}
    out = p["outlookRevisions"]
    assert out["statementDate"] == "2026-11-26" and out["items"][0]["previous"] == 3.3 and out["items"][0]["current"] == 3.9
    assert out["items"][0]["evidence"].startswith("금년 성장률은")                                   # 근거 문장을 함께 싣는다
    late = rv.policy(_policy_items(), "2027-02-20")                                                   # 60일이 지나도 직전 전망 회의가 남는다
    assert late["outlookRevisions"]["statementDate"] == "2026-11-26" and len(late["statements"]) == 3
    assert rv.policy(_policy_items()[5:6], "2026-11-30") is None and rv.policy([], "2026-11-30") is None
    assert rv.policy(_policy_items(), "2027-06-01") is None                                           # 창 밖의 발표만 남으면 싣지 않는다


# ── 묶음 전체
def test_build_reads_each_indicator_once_and_keeps_bundle_keys():
    import json
    obs = _wide_obs()
    out = rv.build(obs, "2026-11-29", ["2025-02-25"], upcoming=["2027-01-14"])
    assert list(out) == ["world", "markets", "household", "stress", "sectors", "targets", "transmission", "scenarios"]
    assert obs.calls.count("KR_BASE_RATE") == 1 and obs.calls.count("KR_KTB3Y") == 1                 # 같은 지표를 묶음마다 다시 읽지 않는다
    assert out["world"]["countries"][0]["nextMeeting"]["date"] == "2027-01-14"
    text = json.dumps(out, ensure_ascii=False, allow_nan=False)
    assert "SECRETKEY" not in text and "source_url" not in text


@pytest.mark.parametrize("key", ["world", "markets", "household", "stress"])
def test_build_keeps_other_parts_when_a_base_part_fails(monkeypatch, caplog, key):
    def boom(*a, **k):
        raise RuntimeError("token=abc C:/secret/path")

    monkeypatch.setattr(rv, key, boom)
    with caplog.at_level("WARNING"):
        out = rv.build(_wide_obs(), "2026-11-29", ["2025-02-25"])
    assert out[key] is None and out["targets"] is not None and out["scenarios"] is not None
    assert all(out[k] is not None for k in ("world", "markets") if k != key)
    assert f"{key} 실패(RuntimeError)" in caplog.text and "secret" not in caplog.text and "token" not in caplog.text


def test_new_fields_stay_within_deployed_web_parser_limits():
    """이미 배포된 웹 파서(liveReal.ts)의 한도: 자산 40개, 가계 지표 30개, 분류 6종, 기간 표기."""
    import re
    assert len(rv.ASSETS) <= 40 and {a[2] for a in rv.ASSETS} <= {"equity", "crypto", "commodity", "fx", "rate", "vol"}
    assert [a[0] for a in rv.ASSETS[:18]][-1] == "VIX" and rv.EVENT_ASSETS == ("KR_KOSPI", "KR_KOSDAQ", "USDKRW", "KR_KTB3Y")     # 기존 순서·id 유지
    assert all(len(name) <= 40 for _, name, _, _ in rv.ASSETS) and all(len(s[2]) <= 60 for s in rv.HOUSEHOLD)
    period = re.compile(r"^\d{4}(?:-\d{2}(?:-\d{2})?|Q[1-4])?$")
    out = rv.build(_wide_obs(), "2026-11-29", ["2025-02-25"])
    assert all(period.match(a["period"]) for a in out["markets"]["assets"])
    assert all(len(c.code) == 2 for c in rv.COUNTRIES) and len(rv.COUNTRIES) == 10
