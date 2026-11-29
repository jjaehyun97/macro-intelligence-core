import sqlite3

import pytest

from macro.store import ObservationStore


def obs(value, vintage, period="2026-09", **over):
    base = {"indicator": "KR_CPI", "period": period, "vintage": vintage, "value": value, "unit": "pct_yoy",
            "release_date": vintage, "retrieved_at": vintage + "T06:00:00Z", "previous": None,
            "consensus": None, "source": "ECOS", "source_url": "https://ecos.bok.or.kr/api/{KEY}"}
    base.update(over)
    return base


@pytest.fixture
def store(tmp_path):
    return ObservationStore(tmp_path / "obs.sqlite3")


def test_revision_adds_new_vintage_without_overwrite(store):
    assert store.add(obs(2.1, "2026-10-02")) is True
    assert store.add(obs(2.2, "2026-11-03")) is True
    assert [v["value"] for v in store.vintages("KR_CPI", "2026-09")] == [2.1, 2.2]


def test_same_value_is_skipped(store):
    store.add(obs(2.1, "2026-10-02"))
    assert store.add(obs(2.1, "2026-10-09")) is False
    assert len(store.vintages("KR_CPI", "2026-09")) == 1


def test_as_of_returns_latest_vintage_not_after_t(store):
    store.add(obs(2.1, "2026-10-02"))
    store.add(obs(2.2, "2026-11-03"))
    assert store.get_as_of("KR_CPI", "2026-10-01") == []
    assert store.get_as_of("KR_CPI", "2026-10-02")[0]["value"] == 2.1  # 경계: 당일 포함
    assert store.get_as_of("KR_CPI", "2026-11-02")[0]["value"] == 2.1
    assert store.get_as_of("KR_CPI", "2026-11-03")[0]["value"] == 2.2


def test_as_of_multiple_periods_and_missing(store):
    store.add(obs(2.1, "2026-10-02", period="2026-09"))
    store.add(obs(2.4, "2026-11-03", period="2026-10"))
    rows = store.get_as_of("KR_CPI", "2026-11-30")
    assert [(r["period"], r["value"]) for r in rows] == [("2026-09", 2.1), ("2026-10", 2.4)]
    assert [r["period"] for r in store.get_as_of("KR_CPI", "2026-10-15")] == ["2026-09"]
    assert store.get_as_of("KR_CPI", "2026-11-30", period="2026-08") == []
    assert store.get_as_of("UNKNOWN", "2026-11-30") == []


def test_backdated_revision_rejected(store):
    store.add(obs(2.1, "2026-10-02"))
    with pytest.raises(ValueError, match="이전·동일 시점"):
        store.add(obs(2.3, "2026-10-02"))
    with pytest.raises(ValueError):
        store.add(obs(2.3, "2026-09-30"))


@pytest.mark.parametrize("over", [
    {"vintage": "2026-10-02T06:00:00Z"}, {"vintage": "20261002"}, {"vintage": None},
    {"value": float("nan")}, {"value": "2.1"}, {"value": True}, {"indicator": ""}, {"source": None},
])
def test_invalid_observation_rejected(store, over):
    with pytest.raises(ValueError):
        store.add({**obs(2.1, "2026-10-02"), **over})


def test_as_of_rejects_bad_date_and_injection(store):
    store.add(obs(2.1, "2026-10-02"))
    with pytest.raises(ValueError):
        store.get_as_of("KR_CPI", "2026-10-02' OR '1'='1")
    assert store.get_as_of("KR_CPI' OR '1'='1", "2026-11-30") == []


@pytest.mark.parametrize("sql", ["UPDATE observations SET value = 9", "DELETE FROM observations"])
def test_append_only_triggers(tmp_path, sql):
    db = tmp_path / "obs.sqlite3"
    ObservationStore(db).add(obs(2.1, "2026-10-02"))
    conn = sqlite3.connect(db)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute(sql)
    conn.close()


def test_connections_close_when_the_with_block_ends(tmp_path):
    """저장소가 여는 연결은 with 블록을 나가면 닫힌다(GC 를 기다리지 않는다). 닫힌 뒤에도 읽어 둔 값은 그대로 쓴다."""
    import sqlite3
    from macro import diagnosis, freeze, learning, meetings, newsfeed, policyfeed
    from macro.store import ClosingConnection
    db = tmp_path / "c.sqlite3"
    stores = [ObservationStore(db), meetings.DocStore(db), newsfeed.NewsStore(db), policyfeed.PolicyStore(db),
              freeze.SnapshotStore(db), diagnosis.DiagnosisStore(db), learning.LearningStore(db)]
    for s in stores:
        conn = s._connect()
        assert isinstance(conn, ClosingConnection)
        with conn:
            one = conn.execute("SELECT 1").fetchone()[0]
        assert one == 1
        with pytest.raises(sqlite3.ProgrammingError):          # 닫힌 연결
            conn.execute("SELECT 1")


def test_closing_connection_commits_and_rolls_back(tmp_path):
    import sqlite3
    from macro.store import ClosingConnection
    db = tmp_path / "t.sqlite3"
    with sqlite3.connect(db, factory=ClosingConnection) as conn:
        conn.execute("CREATE TABLE t (x)")
        conn.execute("INSERT INTO t VALUES (1)")
    with pytest.raises(RuntimeError):
        with sqlite3.connect(db, factory=ClosingConnection) as conn:
            conn.execute("INSERT INTO t VALUES (2)")
            raise RuntimeError("중간 실패")
    with sqlite3.connect(db, factory=ClosingConnection) as conn:
        assert [r[0] for r in conn.execute("SELECT x FROM t")] == [1]      # 커밋된 것만 남고, 실패한 블록은 되돌려졌다
