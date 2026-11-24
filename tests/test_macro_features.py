from datetime import date, timedelta

import pytest

from macro import features as ft
from macro import rules
from macro.store import ObservationStore


@pytest.fixture
def store(tmp_path):
    return ObservationStore(tmp_path / "f.sqlite3")


def put(store, ind, period, value, vintage, source="ecos"):
    store.add({"indicator": ind, "period": period, "vintage": vintage, "value": value, "source": source,
               "retrieved_at": "2026-11-25T00:00:00Z"})


def monthly(store, ind, start_value, step, months=16, end=(2026, 10), lag=5):
    y, m = end
    for i in range(months):
        idx = y * 12 + m - 1 - i
        p = f"{idx // 12}-{idx % 12 + 1:02d}"
        nxt = date(idx // 12 + (idx % 12 == 11), (idx % 12 + 1) % 12 + 1, 1) + timedelta(days=lag)
        put(store, ind, p, start_value - step * i, nxt.isoformat())


def daily(store, ind, fn, days=400, end=date(2026, 11, 24)):
    for i in range(days):
        d = end - timedelta(days=i)
        put(store, ind, d.isoformat(), fn(i), d.isoformat())


def feats(out, agent):
    return {f["id"]: f["value"] for f in out["features"][agent]}


def test_empty_store_yields_no_features_and_warnings(store):
    out = ft.build(store, "2026-11-25")
    assert all(v == [] for v in out["features"].values())
    assert len([w for w in out["warnings"] if "입력 지표 없음" in w]) == 6
    assert out["crisis_conditions"] == {"vix_ge_30_last_5d": None, "usdkrw_daily_move_ge_2pct_last_5d": None,
                                        "short_spread_z_ge_2_5": None}


def test_rejects_bad_as_of(store):
    with pytest.raises(ValueError):
        ft.build(store, "20261125")


def test_inflation_features(store):
    monthly(store, "KR_CPI", 120.0, 0.25)                    # 12개월 전 = 117.0
    f = feats(ft.build(store, "2026-11-25"), "inflation")
    assert f["KR_CPI.yoy"] == pytest.approx(round((120 / 117 - 1) * 100, 2))
    assert f["KR_CPI.target_gap"] == pytest.approx(f["KR_CPI.yoy"] - 2.0, abs=0.011)
    assert {"KR_CPI.mom", "KR_CPI.yoy_prev", "KR_CPI.yoy_chg_3m"} <= set(f)


def test_as_of_blocks_unreleased_periods(store):
    monthly(store, "KR_CPI", 120.0, 0.25)                    # 2026-10 은 2026-11-06 공개
    early = ft.build(store, "2026-11-05")
    late = ft.build(store, "2026-11-06")
    assert early["inputs"]["KR_CPI"]["period"] == "2026-09"
    assert late["inputs"]["KR_CPI"]["period"] == "2026-10"
    assert early["features"]["inflation"][0]["as_of"] == "2026-09"


def test_missing_history_skips_feature_instead_of_inventing(store):
    monthly(store, "KR_CPI", 120.0, 0.25, months=6)          # 1년 전 값 없음
    f = feats(ft.build(store, "2026-11-25"), "inflation")
    assert "KR_CPI.yoy" not in f and "KR_CPI.target_gap" not in f and "KR_CPI.mom" in f


def test_centralbank_spreads_and_rate_change(store):
    daily(store, "KR_BASE_RATE", lambda i: 3.0 if i < 80 else 2.5)
    daily(store, "KR_MSB1Y", lambda i: 3.5 if i < 10 else 3.2)
    daily(store, "KR_CD91", lambda i: 3.3)
    f = feats(ft.build(store, "2026-11-25"), "centralbank")
    assert f["KR_BASE_RATE.level"] == 3.0 and f["KR_BASE_RATE.chg_3m"] == 0.5 and f["KR_BASE_RATE.chg_12m"] == 0.5
    assert f["KR_MSB1Y.spread_vs_base"] == 0.5 and f["KR_MSB1Y.spread_chg_1m"] == pytest.approx(0.3)
    assert f["KR_CD91.spread_vs_base"] == pytest.approx(0.3)


def test_crisis_conditions(store):
    daily(store, "VIX", lambda i: 36.0 if i == 2 else 18.0, days=120)
    daily(store, "USDKRW", lambda i: 1400.0 if i == 0 else 1350.0, days=120)
    daily(store, "KR_BASE_RATE", lambda i: 3.0, days=120)
    daily(store, "KR_CD91", lambda i: 3.3 + 0.001 * (i % 3), days=120)
    out = ft.build(store, "2026-11-25")
    assert out["crisis_conditions"] == {"vix_ge_30_last_5d": True, "usdkrw_daily_move_ge_2pct_last_5d": True,
                                        "short_spread_z_ge_2_5": False}
    g = feats(out, "global")
    assert g["VIX.max_5d"] == 36.0 and g["VIX.level"] == 18.0 and "VIX.z_1y" in g
    assert feats(out, "financial")["USDKRW.max_daily_move_5d"] == pytest.approx(3.7, abs=0.01)


def test_reproducible_and_feature_ids_unique(store):
    monthly(store, "KR_CPI", 120.0, 0.25)
    monthly(store, "KR_CORE_CPI", 117.0, 0.2)
    daily(store, "KR_BASE_RATE", lambda i: 3.0, days=120)
    daily(store, "FED_UPPER", lambda i: 4.0, days=120)
    a, b = ft.build(store, "2026-11-25"), ft.build(store, "2026-11-25")
    assert a == b
    for items in a["features"].values():
        ids = [f["id"] for f in items]
        assert len(ids) == len(set(ids))
    assert feats(a, "global")["KR_US.policy_gap"] == -1.0


# ── 규칙 기반 신호
def F(**kv):
    return [{"id": k.replace("__", "."), "value": v} for k, v in kv.items()]


def test_rule_score_hawkish_and_dovish():
    s, used = rules.score("inflation", F(KR_CPI__yoy=3.5, KR_CORE_CPI__yoy=3.5))
    assert s == pytest.approx(1.0) and len(used) == 2
    sig = rules.signal("inflation", F(KR_CPI__yoy=0.5, KR_CORE_CPI__yoy=0.5))
    assert sig["direction"] == "DOVISH" and sig["strength"] == 1.0 and not sig["abstain"]


def test_rule_neutral_band_and_sign():
    assert rules.signal("inflation", F(KR_CPI__yoy=2.1))["direction"] == "NEUTRAL"
    assert rules.signal("labor", F(KR_UNEMP_SA__level=3.8))["direction"] == "DOVISH"      # 실업률 높음 -> 완화
    assert rules.signal("global", F(KR_US__policy_gap=-2.0))["direction"] == "HAWKISH"    # 역전 폭 큼 -> 긴축


def test_rule_abstains_without_inputs_and_ignores_unknown_features():
    sig = rules.signal("growth", F(SOMETHING__else=1.0))
    assert sig["abstain"] is True and "direction" not in sig
    with pytest.raises(ValueError):
        rules.score("crypto", [])


def test_rule_signals_feed_pressure_index():
    from macro import forecast
    sigs = rules.signals({"inflation": F(KR_CPI__yoy=3.5), "centralbank": F(KR_MSB1Y__spread_vs_base=0.5)})
    assert [s["agent"] for s in sigs] == list(forecast.DEFAULT_WEIGHTS)
    p, quality = forecast.pressure_index(sigs)
    assert p == pytest.approx(1.0) and quality == pytest.approx(0.40)
    assert all(0 <= s["strength"] <= 1 for s in sigs if not s["abstain"])
