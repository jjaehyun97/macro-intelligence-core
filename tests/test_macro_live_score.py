import json

import pytest

from macro import freeze, live_score as ls


def rates(*pairs):
    return [{"period": p, "value": v} for p, v in pairs]


def snap(probs, meeting="2026-11-26", **extra):
    return freeze.seal({"forecast_id": "f1", "meeting_date": meeting, "created_at": "2026-11-24T22:00:00Z",
                        "model_version": "m@v1", "probs": probs, **extra})


HIKE_SAME_DAY = rates(("2026-11-24", 3.0), ("2026-11-25", 3.0), ("2026-11-26", 3.25))
HIKE_NEXT_DAY = HIKE_SAME_DAY + rates(("2026-11-27", 3.25))


def test_resolve_outcome_confirmed_when_next_day_exists():
    out = ls.resolve_outcome(HIKE_NEXT_DAY, "2026-11-26")
    assert out["status"] == "confirmed" and out["label"] == "hike" and out["change_bp"] == 25


def test_resolve_outcome_provisional_when_meeting_day_value_changed():
    out = ls.resolve_outcome(HIKE_SAME_DAY, "2026-11-26")
    assert out["status"] == "provisional" and out["label"] == "hike" and out["rate_after"] == 3.25
    cut = ls.resolve_outcome(rates(("2026-11-25", 3.0), ("2026-11-26", 2.75)), "2026-11-26")
    assert cut["label"] == "cut" and cut["change_bp"] == -25


def test_resolve_outcome_pending_when_same_day_unchanged_or_missing():
    # 당일 값이 같으면 동결인지 익일 적용인지 알 수 없다
    assert ls.resolve_outcome(rates(("2026-11-25", 3.0), ("2026-11-26", 3.0)), "2026-11-26") is None
    assert ls.resolve_outcome(rates(("2026-11-25", 3.0)), "2026-11-26") is None
    assert ls.resolve_outcome([], "2026-11-26") is None


def test_score_record_metrics_and_hit():
    out = ls.resolve_outcome(HIKE_NEXT_DAY, "2026-11-26")
    s = ls.score_record(snap({"cut": 0.0, "hold": 0.5, "hike": 0.5}), out, [0.2, 0.6, 0.2])
    assert s["status"] == "confirmed" and s["seal_ok"] and s["prob_of_outcome"] == 0.5
    assert s["rps"] == pytest.approx(0.125) and s["brier"] == pytest.approx(0.5)
    assert s["b1"]["rps"] == pytest.approx((0.2 ** 2 + 0.8 ** 2) / 2, abs=1e-4)
    miss = ls.score_record(snap({"cut": 0.0, "hold": 0.6, "hike": 0.4}), out)
    assert miss["hit"] is False and miss["top"] == "hold" and "b1" not in miss
    perfect = ls.score_record(snap({"cut": 0.0, "hold": 0.0, "hike": 1.0}), out)
    assert perfect["rps"] == 0 and perfect["hit"] is True


def test_score_record_pending_without_outcome():
    s = ls.score_record(snap({"cut": 0.1, "hold": 0.8, "hike": 0.1}), None)
    assert s["status"] == "pending" and s["outcome"] is None and "rps" not in s


def test_score_record_tampered_snapshot_is_not_scored():
    rec = snap({"cut": 0.0, "hold": 0.5, "hike": 0.5})
    rec["probs"] = {"cut": 0.0, "hold": 0.0, "hike": 1.0}    # 결과를 보고 고친 경우
    s = ls.score_record(rec, ls.resolve_outcome(HIKE_NEXT_DAY, "2026-11-26"))
    assert s["seal_ok"] is False and s["status"] == "pending" and "rps" not in s


@pytest.mark.parametrize("probs", [{"cut": 0.5, "hold": 0.5, "hike": 0.5}, {"cut": -0.1, "hold": 0.6, "hike": 0.5}])
def test_score_record_rejects_invalid_probs(probs):
    with pytest.raises(ValueError):
        ls.score_record(snap(probs), None)


def test_score_record_missing_probs_key_raises():
    with pytest.raises(KeyError):
        ls.score_record(snap({"cut": 0.5, "hold": 0.5}), None)


def test_build_scores_folder_with_b1_from_past_meetings_only(tmp_path):
    (tmp_path / "snap_a.json").write_text(json.dumps(snap({"cut": 0.0, "hold": 0.4, "hike": 0.6})), encoding="utf-8")
    (tmp_path / "snap_b.json").write_text(json.dumps(snap({"cut": 0.1, "hold": 0.8, "hike": 0.1}, meeting="2027-01-14")), encoding="utf-8")
    (tmp_path / "scores.json").write_text("{}", encoding="utf-8")     # snap_ 로 시작하지 않으면 무시
    rs = rates(("2026-10-21", 3.0), ("2026-10-22", 3.0), ("2026-10-23", 3.0)) + HIKE_NEXT_DAY
    rep = ls.build(tmp_path, rs, ["2026-10-22", "2026-11-26"])
    a, b = rep["items"]
    assert rep["scored"] == 1 and rep["pending"] == 1 and rep["mean_rps"] == a["rps"]
    # B1 은 11-26 이전 회의(10-22 동결 1건)만으로 만든다: (1, 2, 1) / 4
    assert a["b1"]["probs"] == {"cut": 0.25, "hold": 0.5, "hike": 0.25}
    assert b["status"] == "pending"
    md = ls.render_markdown(rep, "2026-11-27T00:00:00Z")
    assert "인상(+25bp)" in md and "대기" in md and "| O |" in md


def test_build_empty_folder(tmp_path):
    rep = ls.build(tmp_path, HIKE_NEXT_DAY, [])
    assert rep == {"items": [], "scored": 0, "pending": 0, "mean_rps": None}


def test_main_writes_outputs_and_keeps_snapshots(tmp_path, monkeypatch):
    rec = snap({"cut": 0.0, "hold": 0.5, "hike": 0.5})
    path = tmp_path / "snap_a.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    before = path.read_bytes()

    class Obs:
        def __init__(self, db): pass
        def get_as_of(self, sid, as_of): return HIKE_NEXT_DAY

    class Docs:
        def __init__(self, db): pass
        def meetings(self, start=None, end=None): return [{"meeting_date": "2026-11-26"}]

    monkeypatch.setattr(ls, "ObservationStore", Obs)
    monkeypatch.setattr(ls.meetings, "DocStore", Docs)
    assert ls.main(["--db", "x", "--dir", str(tmp_path), "--no-write"]) == 0
    assert not (tmp_path / "scores.json").exists()
    assert ls.main(["--db", "x", "--dir", str(tmp_path)]) == 0
    data = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert data["scored"] == 1 and data["items"][0]["outcome"]["label"] == "hike"
    assert (tmp_path / "SCORES.md").exists() and path.read_bytes() == before
