import functools
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from macro import backtest as bt
from macro import meetings
from macro.store import ObservationStore


def row(i, p, label, quality=1.0, market=None):
    d = (date(2021, 1, 14) + timedelta(days=45 * i)).isoformat()
    return {"meeting_date": d, "as_of": d, "label": label, "y": bt.Y[label], "change_bp": {"cut": -25, "hold": 0, "hike": 25}[label],
            "rate_before": 3.0, "pressure": p, "quality": quality, "market_pressure": p if market is None else market,
            "scores": {}, "crisis_prob": 0.05}


def informative(n=30):
    out = []
    for i in range(n):
        p = round(-0.8 + 1.6 * i / (n - 1), 4)
        out.append(row(i, p, "cut" if p < -0.4 else "hike" if p > 0.4 else "hold"))
    return out


def test_evaluate_informative_signal_beats_climatology():
    rep = bt.evaluate(informative())
    ours, b1 = rep["models"][0], rep["models"][1]
    assert rep["evaluations"] == 30 and rep["llm_used"] is False
    assert ours["rps"] < b1["rps"] and rep["rpss_vs_b1"]["value"] > 0 and rep["rpss_vs_b1"]["significant"]
    assert sum(rep["class_counts"].values()) == 30
    assert all(abs(sum(h["probs"].values()) - 1) < 1e-3 for h in rep["history"])
    assert rep["params"]["theta_cut"] < rep["params"]["theta_hold"] and rep["params"]["temperature"] > 0
    assert "_scores" not in ours


def test_evaluate_uninformative_signal_is_not_significant():
    rows = [row(i, 0.0, ["hold", "hold", "cut", "hold", "hike"][i % 5]) for i in range(30)]
    rep = bt.evaluate(rows)
    assert rep["rpss_vs_b1"]["significant"] is False
    assert rep["rpss_vs_b1"]["value"] < 0.05


def test_evaluate_excludes_low_quality_and_requires_min_n():
    rows = informative(12) + [row(40, 0.9, "cut", quality=0.2)]
    rep = bt.evaluate(rows)
    assert rep["evaluations"] == 12 and rep["excluded"] == 1
    with pytest.raises(ValueError):
        bt.evaluate(informative(5))


def test_market_baseline_handles_missing_market_score():
    rows = informative(12)
    for r in rows:
        r["market_pressure"] = None
    rep = bt.evaluate(rows)
    assert rep["models"][2]["name"].startswith("B2") and rep["models"][2]["rps"] > 0


def test_render_markdown_contains_key_sections():
    rep = bt.evaluate(informative())
    md = bt.render_markdown(rep, "2026-11-25T00:00:00Z")
    for text in ("# 백테스트 리포트", "B1 경험 빈도", "RPS Skill", "보정 곡선", "회차별 out-of-fold", "주의할 점", "LLM 사용: 없음"):
        assert text in md
    assert md.count("| 2021-") + md.count("| 2022-") + md.count("| 2023-") + md.count("| 2024-") >= 25


def test_build_rows_uses_t_minus_1_and_skips_undecided(tmp_path):
    db = tmp_path / "b.sqlite3"
    obs, docs = ObservationStore(db), meetings.DocStore(db)

    def put(ind, period, value, vintage):
        obs.add({"indicator": ind, "period": period, "vintage": vintage, "value": value, "source": "t",
                 "retrieved_at": "2026-11-25T00:00:00Z"})

    start = date(2026, 5, 1)
    for i in range(120):
        d = (start + timedelta(days=i)).isoformat()
        put("KR_BASE_RATE", d, 2.5 if d < "2026-07-16" else 2.75, d)
        # 회의 당일부터 스프레드가 급등한다. T-1 까지만 보면 이 값은 보이지 않아야 한다
        put("KR_MSB1Y", d, 2.6 if d < "2026-07-16" else 4.5, d)
    docs.add_meeting("2026-07-16", None, "t")
    docs.add_meeting("2026-12-30", None, "t")               # 결과 미확정 -> 제외
    rows = bt.build_rows(obs, docs, "2026-01-01", "2026-12-31")
    assert len(rows) == 1
    r = rows[0]
    assert r["label"] == "hike" and r["change_bp"] == 25 and r["as_of"] == "2026-07-15"
    assert r["market_pressure"] is not None and r["market_pressure"] < 0     # 회의 당일 이후 값(4.5)을 보지 않았다
    assert r["scores"]["inflation"] is None and 0 < r["quality"] < 1


# ── 워크포워드·전환점·사전 등록 평가
def noise(n, seed=1):
    """파이썬 버전과 무관하게 같은 값을 내는 의사 난수(-1~1)."""
    x, out = seed, []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2 ** 31
        out.append(x / 2 ** 30 - 1)
    return out


def market_rows(n=40, *, informative_market=True, seed=3):
    """결과는 시장 스프레드를 따라가고 압력 지수는 잡음인 표본(informative_market=False 면 반대)."""
    sig, junk = [0.9 * e for e in noise(n, seed)], [0.9 * e for e in noise(n, seed + 7)]
    out = []
    for i in range(n):
        label = "cut" if sig[i] < -0.35 else "hike" if sig[i] > 0.35 else "hold"
        market, pressure = (sig[i], junk[i]) if informative_market else (junk[i], sig[i])
        out.append({**row(i, round(pressure, 4), label, market=0.0), "msb91_spread": round(market * 0.25, 4),
                    "msb91_period": "x", "market_signal": round(market, 4)})
    return out


def test_walk_forward_block_needs_more_than_min_train_and_never_looks_ahead():
    assert bt.evaluate(informative(24))["walk_forward"] is None
    rows = informative(30)
    wf = bt.evaluate(rows)["walk_forward"]
    assert (wf["evaluations"], wf["min_train"], len(wf["history"])) == (6, 24, 6) and wf["period"].startswith(rows[24]["meeting_date"])
    assert [m["key"] for m in wf["models"]] == ["ours", "b1", "b2", "prior"] and sum(wf["class_counts"].values()) == 6
    flipped = [dict(r) for r in rows]
    flipped[-1].update(label="cut", y=0)                                     # 마지막 회의의 결과만 바꾼다
    again = bt.evaluate(flipped)["walk_forward"]
    assert [h["probs"] for h in again["history"]] == [h["probs"] for h in wf["history"]]      # 예측 확률은 그대로다
    assert again["history"][-1]["rps"] != wf["history"][-1]["rps"]
    assert (bt.WF_MIN_TRAIN, bt.WF_TEMP_MIN, bt.MARGIN) == (24, 8, 0.05)


def test_walk_forward_settings_match_the_learning_loop():
    from macro import learning
    assert (bt.WF_MIN_TRAIN, bt.WF_TEMP_MIN, bt.MARGIN) == (learning.BOK_MIN_TRAIN, learning.BOK_TEMP_MIN, learning.BOK_MARGIN)


def test_turning_points_split_changes_first_moves_and_holds():
    labels = ["hold", "hold", "hike", "hike", "hold", "cut", "cut", "hold", "hike", "hold"]
    rows = [row(i, {"cut": -0.6, "hold": 0.0, "hike": 0.6}[lab], lab) for i, lab in enumerate(labels)]
    tp = bt.evaluate(rows)["turning_points"]
    assert (tp["changes"]["n"], tp["first_moves"]["n"], tp["holds"]["n"]) == (5, 3, 5)
    assert tp["first_moves"]["meetings"] == [rows[i]["meeting_date"] for i in (2, 5, 8)] and "meetings" not in tp["holds"]
    ours = tp["changes"]["models"][0]
    assert ours["key"] == "ours" and 0 <= ours["rps"] <= 1 and 0 <= ours["prob_actual"] <= 1
    none = bt.evaluate([row(i, 0.0, "hold") for i in range(10)])["turning_points"]
    assert none["changes"] == {"n": 0, "models": [], "meetings": []} and none["holds"]["n"] == 10


def test_report_adds_prior_skill_and_calibration_intervals():
    rep = bt.evaluate(informative())
    assert set(rep["rpss_vs_prior"]) == {"value", "ci95", "significant"} and rep["always_hold_accuracy"] == round(rep["class_counts"]["hold"] / 30, 4)
    assert all("ci95" in c and "within_ci" in c for c in rep["calibration"])
    assert all({"key", "prob_actual"} <= set(m) and "_scores" not in m and "_preds" not in m for m in rep["models"])


def test_combined_model_is_insufficient_without_market_data():
    rep = bt.evaluate(informative(30))                       # 통안증권 91일 값이 없는 표본
    comb = rep["combined"]
    assert (comb["status"], comb["passed"], comb["missing_market"]) == ("insufficient", False, 30) and "평가하지 못했다" in comb["note"]
    assert rep["extended"] is None
    md = bt.render_markdown(rep, "2026-11-30T00:00:00Z")
    assert "사전 등록 A 결과" in md and "평가하지 못했다" in md


def test_combined_model_passes_only_when_the_preregistered_criteria_hold():
    good = full_report()["combined"]
    assert good["status"] == "evaluated" and good["passed"] is True and [c["passed"] for c in good["criteria"]] == [True, True, True]
    assert (good["evaluations"], good["missing_market"], good["spec"]["id"]) == (16, 0, "combined_msb91@v1")
    by = {m["key"]: m for m in good["models"]}
    assert set(by) == {"combined", "ours", "b2", "b1", "spread"} and by["combined"]["rps"] < by["ours"]["rps"]
    assert good["criteria"][1]["reference"] == round(by["ours"]["rps"] * 0.95, 4) or abs(good["criteria"][1]["reference"] - by["ours"]["rps"] * 0.95) < 1e-4
    assert [s["weight"] for s in good["sensitivity"]] == [0.25, 0.75] and len(good["loo"]) == 4 and len(good["history"]) == 16
    assert good["params"]["index"] == {"id": "combined_msb91@v1", "weight": 0.5, "center": 0.0, "width": 0.25, "indicator": "KR_MSB91"}
    assert good["params"]["theta_cut"] < good["params"]["theta_hold"] and "도전자로 등록한다" in good["verdict"]

    bad = bt.evaluate(market_rows(informative_market=False))["combined"]      # 시장 신호가 잡음이면 통과하지 못한다
    assert bad["status"] == "evaluated" and bad["passed"] is False and not bad["criteria"][1]["passed"]
    assert "등록하지 않는다" in bad["verdict"] and "조건" in bad["verdict"]


def test_combined_model_leaves_out_meetings_without_market_data():
    rows = market_rows(44)
    for r in rows[:4]:
        r.update(market_signal=None, msb91_spread=None)
    comb = bt.evaluate(rows)["combined"]
    assert (comb["total"], comb["missing_market"], comb["evaluations"]) == (44, 4, 16)
    assert comb["period"].startswith(rows[28]["meeting_date"])


def ext_dataset(n=60, seed=5):
    sig = [0.9 * e for e in noise(n, seed)]
    rows = []
    for i, s in enumerate(sig):
        label = "cut" if s < -0.4 else "hike" if s > 0.4 else "hold"
        rows.append({"meeting_date": (date(2008, 3, 7) + timedelta(days=30 * i)).isoformat(), "label": label,
                     "change_bp": {"cut": -25, "hold": 0, "hike": 25}[label], "rate_before": 3.0, "rate_after": 3.0,
                     "msb91": round(3.0 + 0.25 * s, 4), "msb91_period": "x", "base_at_msb91": 3.0})
    return {"schema": 1, "retrieved_at": "2026-11-30T00:00:00Z", "sources": {"rate": "한국은행 ECOS"}, "rows": rows,
            "skipped": [], "off_meeting_changes": []}


def ext_with_gap():
    data = ext_dataset()
    data["rows"].append({"meeting_date": "2020-12-01", "label": "hold", "msb91": None, "base_at_msb91": None})   # 스프레드 없는 회의
    return data


@functools.lru_cache(maxsize=None)
def full_report():
    """시장 신호가 있는 주 표본 40회 + 확장 표본 60회의 보고서. 여러 테스트가 읽기만 한다(적합을 되풀이하지 않게 한 번만 만든다)."""
    return bt.evaluate(market_rows(), extended=ext_with_gap())


def test_extended_sample_scores_spread_only_model_and_transfers_fixed_params():
    data = ext_with_gap()
    rep = full_report()
    ext = rep["extended"]
    assert (ext["status"], ext["meetings"], ext["evaluations"], ext["total"], ext["missing_market"]) == ("evaluated", 60, 36, 61, 1)
    assert [m["key"] for m in ext["models"]] == ["spread", "b1"] and ext["models"][0]["rps"] < ext["models"][1]["rps"]
    assert ext["valid_before_2021"] is True and ext["rpss_vs_b1"]["ci95"][0] > 0 and "유효했다" in ext["verdict"]
    tr = ext["transfer"]
    assert tr["evaluations"] == 40 and [m["key"] for m in tr["models"]] == ["spread_fixed", "b1"] and tr["params"]["n"] == 60
    assert tr["models"][0]["rps"] < tr["models"][1]["rps"] and len(ext["plan"]) >= 4
    md = bt.render_markdown(rep, "2026-11-30T00:00:00Z")
    assert "사전 등록 B 결과" in md and "전이 검증" in md and "확장 백테스트 계획" in md

    weak = ext_dataset()
    for i, r in enumerate(weak["rows"]):                      # 스프레드와 결과가 무관하면 '유효'라고 적지 않는다
        r["msb91"] = round(3.0 + 0.2 * noise(60, 11)[i], 4)
    out = bt.evaluate(market_rows(), extended=weak)["extended"]
    assert out["valid_before_2021"] is False and "한정된 결과일 수 있다" in out["verdict"]
    short = bt.evaluate(market_rows(), extended={**data, "rows": data["rows"][:20]})["extended"]
    assert short["status"] == "insufficient"


def test_load_extended_handles_missing_and_broken_files(tmp_path):
    assert bt.load_extended(tmp_path / "none.json") is None
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    assert bt.load_extended(tmp_path / "bad.json") is None and bt.load_extended(tmp_path / "list.json") is None
    real = bt.load_extended()                                # 저장소에 든 확장 표본 자료
    assert real is not None and len(real["rows"]) == 140 and real["skipped"] == []
    assert real["rows"][0]["meeting_date"] == "2008-03-07" and real["rows"][-1]["meeting_date"] <= bt.EXT_END
    assert all(r["label"] in bt.Y and r["msb91_period"] < r["meeting_date"] for r in real["rows"])
    assert "source_url" not in json.dumps(real) and "KEY" not in json.dumps(real).upper().replace("MONKEY", "")


def test_fetch_extended_applies_the_timing_rule_without_touching_the_store():
    calls = []

    def series(ind, a, b):
        calls.append((ind, a.isoformat(), b.isoformat()))
        if ind == "KR_BASE_RATE":
            if a.year == 2009 and a.month == 6:
                return []                                                    # 기준금리 값을 받지 못한 회의
            return [{"period": (a + timedelta(days=i)).isoformat(),
                     "value": 5.0 if (a + timedelta(days=i)).isoformat() < "2008-08-07" else 5.25} for i in range((b - a).days + 1)]
        # 통안증권 91일: 회의 전날 값(9.99)은 쓰면 안 된다. 창의 마지막 날이 회의 이틀 전이다
        return [{"period": (b - timedelta(days=1)).isoformat(), "value": 5.10}, {"period": b.isoformat(), "value": 5.30},
                {"period": (b + timedelta(days=1)).isoformat(), "value": 9.99}]

    listing = {2008: [{"meeting_date": "2008-02-13"}, {"meeting_date": "2008-07-10"}, {"meeting_date": "2008-08-07"},
                      {"meeting_date": "2008-09-11"}],
               2009: [{"meeting_date": "2009-06-11"}], 2021: [{"meeting_date": "2021-01-15"}]}
    data = bt.fetch_extended(years=[2008, 2009, 2021], list_fn=lambda y: listing[y], series_fn=series, sleep=lambda s: None,
                             now=datetime(2026, 11, 30, tzinfo=timezone.utc))
    assert [r["meeting_date"] for r in data["rows"]] == ["2008-07-10", "2008-08-07", "2008-09-11"]      # 2008-03 이전·2021 은 범위 밖
    hike = data["rows"][1]
    assert (hike["label"], hike["change_bp"], hike["rate_before"], hike["rate_after"]) == ("hike", 25, 5.0, 5.25)
    assert (hike["msb91"], hike["msb91_period"], hike["base_at_msb91"]) == (5.30, "2008-08-05", 5.0)       # 회의 이틀 전 종가와 그날의 기준금리
    assert data["skipped"] == [{"meeting_date": "2009-06-11", "reason": "기준금리 값 없음"}] and data["off_meeting_changes"] == []
    assert ("KR_MSB91", "2008-07-27", "2008-08-05") in calls and ("KR_BASE_RATE", "2008-07-31", "2008-08-09") in calls
    assert data["retrieved_at"] == "2026-11-30T00:00:00Z" and "source_url" not in json.dumps(data, ensure_ascii=False)


def test_fetch_extended_reports_rate_changes_between_listed_meetings():
    def series(ind, a, b):
        days = [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
        if ind == "KR_BASE_RATE":
            return [{"period": d, "value": 5.0 if d < "2008-10-27" else 4.25} for d in days]      # 목록에 없는 10-27 에 인하
        return [{"period": days[-1], "value": 5.0}]

    data = bt.fetch_extended(years=[2008], list_fn=lambda y: [{"meeting_date": "2008-10-09"}, {"meeting_date": "2008-11-07"}],
                             series_fn=series, sleep=lambda s: None)
    assert [r["label"] for r in data["rows"]] == ["hold", "hold"]
    assert data["off_meeting_changes"] == [{"after": "2008-10-09", "before": "2008-11-07", "change_bp": -75}]


def test_view_extras_carries_report_values_and_tolerates_old_reports():
    rep = full_report()
    view = bt.view_extras(rep)
    json.dumps(view, ensure_ascii=False, allow_nan=False)
    assert view["brier"] == rep["models"][0]["brier"] and view["alwaysHoldAccuracy"] == rep["always_hold_accuracy"]
    assert view["skillVsPrior"]["rps"] == rep["rpss_vs_prior"] and len(view["calibrationDetail"]) == len(rep["calibration"])
    assert all("ci95" in c and "withinCi" in c for c in view["calibrationDetail"])
    wf = view["walkForward"]
    assert wf["rps"] == rep["walk_forward"]["models"][0]["rps"] and wf["skill"]["rpss_vs_b2"] == rep["walk_forward"]["rpss_vs_b2"]
    assert all(sum(h["probs"].values()) == 100 and set(h["probs"]) == {"down", "hold", "up"} for h in wf["history"])
    assert view["turningPoints"]["changes"]["n"] == rep["turning_points"]["changes"]["n"] and "firstMoves" in view["turningPoints"]
    comb = view["combined"]
    assert comb["passed"] is rep["combined"]["passed"] and comb["specId"] == "combined_msb91@v1" and comb["preregistered"] is True
    assert [c["id"] for c in comb["criteria"]] == [1, 2, 3] and comb["models"][0]["key"] == "combined"
    assert view["extended"]["validBefore2021"] is rep["extended"]["valid_before_2021"] and view["extended"]["transfer"]["evaluations"] == 40
    assert "source_url" not in json.dumps(view)

    old = {"period": "x", "evaluations": 1, "models": [{"name": "m", "kind": "ours", "rps": 0.1, "brier": 0.2, "accuracy": 0.5}],
           "calibration": [{"bin": 0.1, "predicted": 0.1, "observed": 0.1, "count": 3}]}      # 새 키가 없는 옛 보고서
    legacy = bt.view_extras(old)
    assert legacy["walkForward"] is None and legacy["combined"] is None and legacy["extended"] is None
    assert legacy["turningPoints"] is None and legacy["calibrationDetail"][0]["ci95"] is None and legacy["brier"] == 0.2
    assert bt.view_extras({})["brier"] is None


def test_render_markdown_keeps_the_preregistration_verbatim():
    md = bt.render_markdown(full_report(), "2026-11-30T00:00:00Z")
    assert bt.PREREG in md and bt.PREREG.startswith("## 사전 등록 (2026-11-30 00:21 KST 작성, 결과를 보기 전)")
    for text in ("## 워크포워드 성적", "## 금리가 바뀐 회의만의 성적", "실제 빈도의 95% 구간", "v0 사전 계수 대비", "## 회차별 워크포워드 예측",
                 "항상 동결이라고 답하면"):
        assert text in md


def _bt_db(tmp_path):
    """2024-01-01 부터 700일의 기준금리·통안 1년·통안 91일과 회의 12회(관측값은 한 번에 넣는다)."""
    import sqlite3
    db = tmp_path / "b.sqlite3"
    ObservationStore(db)
    docs = meetings.DocStore(db)
    start = date(2024, 1, 1)
    rows = []
    for i in range(700):
        d = (start + timedelta(days=i)).isoformat()
        level = 3.0 + 0.25 * (i // 200)
        rows += [(ind, d, d, value, "%", "2026-11-25T00:00:00Z") for ind, value in
                 (("KR_BASE_RATE", level), ("KR_MSB1Y", level + 0.3), ("KR_MSB91", level + 0.1))]
    conn = sqlite3.connect(db)
    with conn:
        conn.executemany("INSERT INTO observations (indicator, period, vintage, value, unit, retrieved_at, source) "
                         "VALUES (?, ?, ?, ?, ?, ?, 't')", rows)
    conn.close()
    for i in range(12):
        docs.add_meeting((start + timedelta(days=45 + 50 * i)).isoformat(), None, "t")
    return db


def test_build_rows_carry_the_market_signal_inputs(tmp_path):
    db = _bt_db(tmp_path)
    rows = bt.build_rows(ObservationStore(db), meetings.DocStore(db), "2024-01-01", "2025-12-31")
    assert len(rows) == 12 and all(r["msb91_spread"] == 0.1 and r["market_signal"] == 0.4 for r in rows)
    assert all(r["msb91_period"] == r["as_of"] < r["meeting_date"] for r in rows)       # 이 표본은 vintage = period 라 전날 값이 보인다
    now = bt.input_row(ObservationStore(db), "2025-06-01")
    assert now["as_of"] == "2025-06-01" and now["market_signal"] == 0.4 and "label" not in now
    assert bt.input_row(ObservationStore(tmp_path / "empty.sqlite3"), "2025-06-01")["market_signal"] is None


def test_cli_never_touches_operating_params_unless_asked(tmp_path, monkeypatch, capsys):
    db = _bt_db(tmp_path)
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"theta_cut": -2.0, "theta_hold": 2.0, "beta": 4.0, "temperature": 1.0, "model_version": "kept@v1"}),
                      encoding="utf-8")
    before = params.read_bytes()
    monkeypatch.setattr(bt, "PARAMS_PATH", params)
    monkeypatch.setattr(bt, "REPORT_JSON", tmp_path / "out" / "bt.json")
    monkeypatch.setattr(bt, "REPORT_MD", tmp_path / "report.md")
    monkeypatch.setattr(bt, "MIN_QUALITY", 0.1)               # 이 표본은 중앙은행 에이전트 입력만 있다(신호 품질 0.15)
    args = ["--db", str(db), "--start", "2024-01-01", "--end", "2025-12-31", "--extended", str(tmp_path / "none.json")]
    assert bt.main(args + ["--no-write"]) == 0 and not (tmp_path / "report.md").exists() and params.read_bytes() == before
    assert bt.main(args) == 0
    out = capsys.readouterr().out
    assert "운영 계수 파일은 그대로 뒀다" in out and params.read_bytes() == before        # 기본 실행은 운영 계수 파일을 바꾸지 않는다
    rep = json.loads((tmp_path / "out" / "bt.json").read_text(encoding="utf-8"))
    assert rep["operating_params"]["model_version"] == "kept@v1" and rep["evaluations"] == 12 and rep["extended"] is None
    assert "kept@v1" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert bt.main(args + ["--write-params"]) == 0
    assert json.loads(params.read_text(encoding="utf-8"))["model_version"] == "ord_logit@loo-n12"       # 명시했을 때만 쓴다
    assert bt.main(["--db", str(db), "--start", "2025-06-01", "--end", "2025-12-31", "--no-write"]) == 2   # 회의가 부족하면 중단


def test_cli_fetch_extended_writes_only_the_dataset_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(bt, "fetch_extended", lambda **kw: {"rows": [{"meeting_date": "2008-03-07"}], "skipped": [], "off_meeting_changes": []})
    target = tmp_path / "ext.json"
    assert bt.main(["--fetch-extended", "--extended", str(target), "--db", str(tmp_path / "unused.sqlite3")]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["rows"][0]["meeting_date"] == "2008-03-07"
    assert not (tmp_path / "unused.sqlite3").exists() and "회의 1회" in capsys.readouterr().out
