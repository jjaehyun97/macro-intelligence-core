"""실데이터 묶음(realviews): 기간 비교, 표준점수, 세계·자산시장·가계·스트레스 묶음."""
from datetime import date, timedelta

import pytest

from macro import realviews as rv


class Obs:
    """get_as_of 만 흉내 낸 저장소. data: {지표: [(period, 값)]}"""

    def __init__(self, data, unit="지수", source="ecos:revised_fallback"):
        self.data, self.unit, self.source = data, unit, source

    def get_as_of(self, indicator, as_of, period=None):
        return [{"period": p, "value": v, "unit": self.unit, "source": self.source,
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
    assert w["countries"][1]["growth"] == {"value": 8.02, "unit": "지수", "period": "2025", "source": "한국은행 ECOS"}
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
    ind = [{"key": "housePriceCsi", "value": 118, "unit": "지수", "period": "2026-11", "change12m": -1},
           {"key": "aptSeoulYoy", "value": 14.1, "unit": "%", "period": "2026-10", "change12m": 5},
           {"key": "housingLoanYoy", "value": 2.7, "unit": "%", "period": "2026-09", "change12m": None},
           {"key": "mortgageRate", "value": 4.98, "unit": "%", "period": "2026-10", "change12m": 0.3},
           {"key": "hhDelinq", "value": 0.5, "unit": "%", "period": "2026-08", "change12m": 0.0}]
    p = {x["id"]: x for x in rv.patterns(ind)}
    assert p["housing-rush"]["level"] == "warning" and (p["housing-rush"]["met"], p["housing-rush"]["total"]) == (2, 3)
    assert "leveraged-investing" not in p                                 # 지표가 하나도 없으면 판정하지 않는다
    burden = p["repayment-burden"]
    assert burden["level"] == "watch" and [c["met"] for c in burden["checks"]] == [True, False]   # 0.3 은 기준 포함, 0 은 '상승' 아님
    assert burden["checks"][0]["unit"] == "%p"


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
