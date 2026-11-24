from datetime import date, timedelta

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
