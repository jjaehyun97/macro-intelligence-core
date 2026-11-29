"""예측의 자기개선 루프: 예측 기록 → 실현 채점 → 후보 만들기 → 챔피언/도전자 → 기록 (하루 한 번 cycle).

    python -m macro.learning                 # 오늘 주기를 한 번 돌린다(같은 날 다시 돌리면 건너뛴다)
    python -m macro.learning --rollback BOK_ORD_LOGIT

- 예측 기록: 기준선 대상(baselines.TARGETS)의 기간별 확률을 predictions 에 남긴다. 한 번 적은 예측은 고치지 않는다
  (UPDATE·DELETE 는 트리거가 막고, 내용 해시를 함께 적는다). 채점 결과는 별도 표(prediction_scores)에 덧붙인다.
- 실현 채점: 기한이 지난 예측을 실제 값으로 채점한다. 한국은행 결정 예측은 봉인된 스냅샷(forecast_snapshots)을
  읽기만 해서 live_score 로 채점한다.
- 후보: 한국은행 순서형 로짓은 오늘까지의 회의로 다시 적합하고, 기준선은 창 길이·조건 후보를 만든다.
- 챔피언/도전자: 시간 순서 워크포워드의 표본 외 점수에서 도전자가 정해 둔 폭 이상 좋고 가드레일(표본 수, 확률 변화폭,
  앞·뒤 절반 모두 개선)을 통과할 때만 승격한다. 운영 버전은 model_versions 에 덧붙여 쌓고(이전 버전 보관), 되돌릴 수 있다.
- 기록: 주기마다 learning_log 에 채점 수, 점수, 승격·유지 사유를 남긴다. build_learning 이 화면용 요약을 만든다.

LLM 을 쓰지 않는다. 숫자는 모두 저장된 관측값과 예측 기록에서 계산한다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import backtest, baselines, forecast, freeze, live_score, meetings, model
from . import realviews as rv
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
KST = timezone(timedelta(hours=9))
BOK_KEY = "BOK_ORD_LOGIT"
BOK_TARGET = "BOK_RATE"   # 한국은행 모형 예측의 채점 대상 이름(스냅샷의 target). 기준선 대상 "BOK" 와 섞이지 않게 따로 둔다
BOK_MIN_TRAIN = 24       # 이보다 적은 회의로는 다시 적합하지 않는다(약 3년치)
BOK_MIN_OOS = 4          # 현 모형이 보지 못한 회의가 이만큼 쌓여야 승격·롤백을 판단한다(연 8회 → 약 6개월)
BOK_MARGIN = 0.05        # 표본 외 RPS 가 이 비율 이상 좋아야 한다
BOK_TEMP_MIN = 8         # 워크포워드에서 Temperature 를 맞추기 시작하는 예측 수
BASE_MARGIN = 0.02       # 기준선 설정 후보의 승격 기준(표본 외 RPS 개선 비율)
BASE_MIN_ORIGINS = 52    # 기간마다 워크포워드 채점 시점이 이보다 적으면 견주지 않는다(주 1회 → 1년)
BASE_MIN_BLOCKS = 4      # 연도 블록이 이보다 적으면 승격하지 않는다
BLOCK_MIN_ORIGINS = 13   # 한 해의 채점 시점이 이보다 적은 기간은 그 해 블록에서 뺀다(약 석 달)
TIE_EPS = 1e-12          # 연도 블록의 두 설정 점수 차이가 이보다 작으면 같은 점수로 본다(견줄 정보가 없는 해)
BASE_ROLLBACK_HOLD_DAYS = BASE_MIN_ORIGINS * baselines.STEP_DAYS   # 되돌린 뒤 기준선 자동 승격을 멈추는 기간(새 채점 시점 52개 = 364일)
MIN_T = 2.0              # 짝지은 차이의 t 값이 이 이상이어야 한다(개선이 한결같은지: 우연한 승격을 줄이는 가드)
T_CAP = 99.0
MAX_PROB_SHIFT = 0.25    # 같은 입력에서 확률이 이보다 크게 바뀌는 후보는 자동 승격하지 않는다(사람이 확인)
STALE_DAYS = 10          # 마지막 관측이 이보다 오래됐으면 그날 예측을 남기지 않는다
TREND_CYCLES = 60        # 화면 요약에 싣는 최근 주기 수
_BODY = ("pred_id", "target", "horizon", "made_on", "due_on", "base_period", "base_value", "probs", "model_version")
_PARAM_KEYS = ("theta_cut", "theta_hold", "beta", "temperature")
LIMITS = [
    f"금통위는 연 8회라 한국은행 모형은 1년에 8건만 새로 채점됩니다. 승격을 판단할 새 회의 {BOK_MIN_OOS}건이 쌓이는 데 약 6개월이 걸립니다.",
    "다시 적합한 계수는 옛 회의가 대부분이라, 경제 여건이 바뀌어도 천천히 따라갑니다. 회의 몇 번으로는 더 나은 계수를 가려내기 어렵습니다.",
    "기준선 예측은 날마다 기록하지만 기간이 서로 겹쳐 독립 표본이 아닙니다. 건수보다 기간 길이로 나눈 수가 실제 표본에 가깝습니다.",
    "기준선의 승격은 창 길이·조건 같은 설정을 바꾸는 것입니다. 새 변수를 찾아내는 학습이 아닙니다.",
    "첫 예측의 기한(1개월)이 오기 전에는 실시간 채점이 0건입니다. 그동안의 점수는 과거 구간 워크포워드 값입니다.",
    f"되돌린(롤백한) 모형은 새 표본이 쌓일 때까지 자동 승격하지 않습니다. 한국은행 모형은 되돌린 뒤 결과가 확정된 회의 {BOK_MIN_OOS}건, "
    f"기준선은 되돌린 뒤 {BASE_ROLLBACK_HOLD_DAYS}일이 기준입니다. 그 뒤에는 같은 후보가 다시 승격될 수 있습니다.",
]

_APPEND_ONLY = "".join(
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_update BEFORE UPDATE ON {t} BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    f"CREATE TRIGGER IF NOT EXISTS {t}_no_delete BEFORE DELETE ON {t} BEGIN SELECT RAISE(ABORT, '{t} is append-only'); END;\n"
    for t in ("predictions", "prediction_scores", "model_versions", "learning_log"))
_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    pred_id TEXT PRIMARY KEY, target TEXT NOT NULL, horizon TEXT NOT NULL, made_on TEXT NOT NULL, due_on TEXT NOT NULL,
    base_period TEXT NOT NULL, base_value REAL NOT NULL, probs TEXT NOT NULL, model_version TEXT NOT NULL,
    payload_hash TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prediction_scores (
    pred_id TEXT PRIMARY KEY, target TEXT NOT NULL, horizon TEXT NOT NULL, made_on TEXT NOT NULL, due_on TEXT NOT NULL,
    scored_on TEXT NOT NULL, outcome TEXT NOT NULL, actual_period TEXT, actual_value REAL, change REAL,
    rps REAL NOT NULL, brier REAL NOT NULL, rps_nochange REAL NOT NULL, rps_uniform REAL NOT NULL,
    model_version TEXT NOT NULL, detail TEXT
);
CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, model TEXT NOT NULL, version TEXT NOT NULL, status TEXT NOT NULL,
    params TEXT NOT NULL, promoted_on TEXT NOT NULL, reason TEXT NOT NULL, metrics TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS learning_log (
    cycle_date TEXT PRIMARY KEY, created_at TEXT NOT NULL, recorded INTEGER NOT NULL, scored INTEGER NOT NULL,
    total_scored INTEGER NOT NULL, detail TEXT NOT NULL
);
""" + _APPEND_ONLY


def base_key(target: baselines.Target) -> str:
    return f"BASELINE:{target.id}"


def _stamp(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _r4(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 4)


def _version_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {**dict(row), "params": json.loads(row["params"]), "metrics": json.loads(row["metrics"]) if row["metrics"] else None}


def _log_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {**dict(row), "detail": json.loads(row["detail"])}


class LearningStore:
    """예측 기록·채점·모형 버전·주기 기록 저장소. 네 표 모두 추가 전용이다(UPDATE·DELETE 는 트리거가 막는다)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql, params)]
        finally:
            conn.close()

    def _insert(self, table: str, row: Mapping[str, Any]) -> bool:
        cols = list(row)
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                   tuple(row[c] for c in cols))
            return cur.rowcount == 1
        finally:
            conn.close()

    # ── 예측과 채점
    def record(self, pred: Mapping[str, Any], created_at: str) -> bool:
        """예측 1건 기록. 같은 pred_id 가 이미 있으면 그대로 두고 False(덮어쓰지 않는다)."""
        body = {k: pred[k] for k in _BODY}
        if abs(sum(body["probs"].values()) - 1.0) > 1e-4 or any(p < 0 for p in body["probs"].values()):
            raise ValueError(f"확률이 올바르지 않다: {body['pred_id']}")
        return self._insert("predictions", {**body, "probs": freeze.canonical_json(body["probs"]),
                                            "payload_hash": freeze.sha256_of(body), "created_at": created_at})

    def predictions(self, where: str = "", params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        return [{**r, "probs": json.loads(r["probs"])} for r in self._all(f"SELECT * FROM predictions {where}", params)]

    def due(self, today: str) -> list[dict[str, Any]]:
        """기한이 지났고 아직 채점하지 않은 예측."""
        return [{**r, "probs": json.loads(r["probs"])} for r in self._all(
            "SELECT p.* FROM predictions p LEFT JOIN prediction_scores s ON s.pred_id = p.pred_id "
            "WHERE s.pred_id IS NULL AND p.due_on <= ? ORDER BY p.due_on, p.pred_id", (today,))]

    @staticmethod
    def verify(pred: Mapping[str, Any]) -> bool:
        """기록한 뒤 내용이 바뀌지 않았는지(해시 대조)."""
        return pred.get("payload_hash") == freeze.sha256_of({k: pred[k] for k in _BODY})

    def add_score(self, row: Mapping[str, Any]) -> bool:
        return self._insert("prediction_scores", {**row, "detail": json.dumps(row.get("detail") or {}, ensure_ascii=False)})

    def has_score(self, pred_id: str) -> bool:
        return bool(self._all("SELECT 1 FROM prediction_scores WHERE pred_id = ?", (pred_id,)))

    # ── 모형 버전
    def versions(self, model_key: str) -> list[dict[str, Any]]:
        return [_version_row(r) for r in self._all("SELECT * FROM model_versions WHERE model = ? ORDER BY id", (model_key,))]

    def active(self, model_key: str) -> Optional[dict[str, Any]]:
        rows = self.versions(model_key)
        return rows[-1] if rows else None

    def add_version(self, model_key: str, version: str, status: str, params: Mapping[str, Any], promoted_on: str,
                    reason: str, metrics: Optional[Mapping[str, Any]] = None, created_at: Optional[str] = None) -> dict[str, Any]:
        """새 운영 버전을 덧붙인다. status: seed(처음 등록) | promoted(승격) | rollback(되돌림). 이전 행은 지우지 않는다."""
        if status not in ("seed", "promoted", "rollback"):
            raise ValueError(f"알 수 없는 status: {status!r}")
        date.fromisoformat(promoted_on)
        self._insert("model_versions", {"model": model_key, "version": version, "status": status,
                                        "params": json.dumps(dict(params), ensure_ascii=False, sort_keys=True),
                                        "promoted_on": promoted_on, "reason": reason,
                                        "metrics": json.dumps(dict(metrics), ensure_ascii=False) if metrics else None,
                                        "created_at": created_at or _stamp()})
        return self.active(model_key)  # type: ignore[return-value]

    # ── 주기 기록
    def log(self, cycle_date: str) -> Optional[dict[str, Any]]:
        rows = self._all("SELECT * FROM learning_log WHERE cycle_date = ?", (cycle_date,))
        return _log_row(rows[0]) if rows else None

    def add_log(self, cycle_date: str, created_at: str, recorded: int, scored: int, total_scored: int,
                detail: Mapping[str, Any]) -> bool:
        return self._insert("learning_log", {"cycle_date": cycle_date, "created_at": created_at, "recorded": recorded,
                                             "scored": scored, "total_scored": total_scored,
                                             "detail": json.dumps(dict(detail), ensure_ascii=False)})


def previous_version(store: LearningStore, model_key: str) -> Optional[dict[str, Any]]:
    """지금 운영 버전 바로 전에 쓰던(계수·설정이 다른) 버전. 없으면 None."""
    rows = store.versions(model_key)
    return next((r for r in reversed(rows[:-1]) if r["params"] != rows[-1]["params"]), None) if rows else None


def seed(store: LearningStore, today: str, created_at: Optional[str] = None, params_path: Optional[Path] = None) -> None:
    """처음 한 번: 지금 운영 중인 계수와 기준선 기본 설정을 첫 버전으로 적는다(이후 승격·롤백의 기준점)."""
    if store.active(BOK_KEY) is None:
        path = Path(params_path or forecast.PARAMS_PATH)
        prm = forecast.current_params(path)                 # 경로를 명시해 파일(없으면 사전값)만 읽는다
        through = n = None
        if prm["model_version"] != forecast.MODEL_VERSION:
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                through, n = (str(meta.get("period", "")).split("~")[-1].strip() or None), meta.get("n")
            except (OSError, ValueError):
                pass
        store.add_version(BOK_KEY, prm["model_version"], "seed",
                          {**{k: prm[k] for k in _PARAM_KEYS}, "trained_through": through, "n": n},
                          today, "처음 등록: 운영 중이던 계수", None, created_at)
    for t in baselines.TARGETS:
        if store.active(base_key(t)) is None:
            cfg = baselines.default_config(t)
            store.add_version(base_key(t), baselines.version_of(t, cfg), "seed", cfg, today, "처음 등록: 기본 설정", None, created_at)


# ── (a) 예측 기록과 실현 채점 ──────────────────────────────────────────────
def record_predictions(store: LearningStore, obs: Any, today: str, configs: Mapping[str, Mapping[str, Any]],
                       created_at: Optional[str] = None) -> dict[str, Any]:
    """기준선 대상의 기간별 예측을 남긴다. 예측의 기준은 마지막 관측값이고, 같은 관측값으로는 한 번만 남긴다."""
    stamp, recorded, stale = created_at or _stamp(), 0, []
    for t in baselines.TARGETS:
        rows = rv._rows(obs, t.indicator, today)
        if not rows:
            continue
        base = rows[-1]
        if (date.fromisoformat(today) - base[0]).days > STALE_DAYS:       # 수집이 끊긴 값으로 예측을 남기지 않는다
            stale.append(t.id)
            continue
        cfg = configs.get(t.id) or baselines.default_config(t)
        for hz, probs in baselines.forecast(rows, t, cfg).items():
            if probs is None:
                continue
            recorded += store.record({
                "pred_id": f"{t.id}|{hz}|{base[1]}", "target": t.id, "horizon": hz, "made_on": today,
                "due_on": (base[0] + timedelta(days=baselines.H_DAYS[hz])).isoformat(),
                "base_period": base[1], "base_value": base[2],
                "probs": {k: round(p, 6) for k, p in zip(baselines.LABELS, probs)},
                "model_version": baselines.version_of(t, cfg)}, stamp)
    return {"recorded": recorded, "stale": stale}


def score_due(store: LearningStore, obs: Any, today: str) -> dict[str, int]:
    """기한이 지난 기준선 예측을 실제 값으로 채점한다. 기한 날의 값이 아직 없으면 기다린다(waiting)."""
    out = {"scored": 0, "waiting": 0, "broken": 0}
    cache: dict[str, list] = {}
    for p in store.due(today):
        t = baselines.TARGET_BY_ID.get(p["target"])
        if t is None:
            continue
        if not store.verify(p):                         # 기록이 바뀐 흔적이 있으면 채점하지 않는다
            out["broken"] += 1
            continue
        if t.id not in cache:
            cache[t.id] = rv._rows(obs, t.indicator, today)
        actual = baselines.value_on(cache[t.id], date.fromisoformat(p["due_on"]))
        change = None if actual is None else baselines.change_of(t, p["base_value"], actual[2])
        if actual is None or change is None:
            out["waiting"] += 1
            continue
        y = baselines.classify(t, change)
        probs = [float(p["probs"][k]) for k in baselines.LABELS]
        out["scored"] += store.add_score({
            "pred_id": p["pred_id"], "target": t.id, "horizon": p["horizon"], "made_on": p["made_on"], "due_on": p["due_on"],
            "scored_on": today, "outcome": baselines.LABELS[y], "actual_period": actual[1], "actual_value": actual[2],
            "change": change, "rps": model.rps(probs, y), "brier": model.brier(probs, y),
            "rps_nochange": model.rps(baselines.NO_CHANGE, y), "rps_uniform": model.rps(baselines.UNIFORM, y),
            "model_version": p["model_version"], "detail": {"prob_of_outcome": round(probs[y], 4)}})
    return out


def _snapshots(db: str | Path) -> list[dict[str, Any]]:
    """봉인된 한국은행 예측 스냅샷. 읽기만 한다."""
    conn = sqlite3.connect(db)
    try:
        return [json.loads(r[0]) for r in conn.execute("SELECT payload FROM forecast_snapshots")]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def score_bok(store: LearningStore, db: str | Path, obs: Any, docs: Any, today: str) -> dict[str, int]:
    """한국은행 결정 예측의 실현 채점(live_score 재사용). 회의마다 회의 전 마지막 스냅샷 1건만, 결과가 확정된 뒤에 채점한다."""
    rates = obs.get_as_of("KR_BASE_RATE", today)
    past = {m["meeting_date"]: meetings.outcome(rates, m["meeting_date"]) for m in docs.meetings(live_score.HISTORY_START, today)}
    last: dict[str, dict[str, Any]] = {}
    for rec in _snapshots(db):
        md, vintage = rec.get("meeting_date"), rec.get("inputs_vintage", "")
        if not md or md > today or not vintage or vintage >= md:
            continue
        key = (vintage, rec.get("created_at", ""))
        if md not in last or key > (last[md]["inputs_vintage"], last[md].get("created_at", "")):
            last[md] = rec
    out = {"scored": 0, "pending": 0, "broken": 0}
    for md, rec in sorted(last.items()):
        if store.has_score(rec["forecast_id"]):
            continue
        res = live_score.resolve_outcome(rates, md)
        if res is None or res["status"] != "confirmed":          # 잠정 결과로는 채점을 남기지 않는다(채점 기록도 고치지 않으므로)
            out["pending"] += 1
            continue
        ys = [live_score.Y[o["label"]] for d, o in past.items() if o is not None and d < md]
        try:
            item = live_score.score_record(rec, res, model.climatology(ys) if ys else None)
        except (ValueError, KeyError, TypeError):
            out["broken"] += 1
            continue
        if not item["seal_ok"]:
            out["broken"] += 1
            continue
        y = live_score.Y[res["label"]]
        out["scored"] += store.add_score({
            "pred_id": rec["forecast_id"], "target": BOK_TARGET, "horizon": "NEXT_MEETING", "made_on": rec["inputs_vintage"],
            "due_on": md, "scored_on": today, "outcome": baselines.LABELS[y], "actual_period": md,
            "actual_value": res["rate_after"], "change": float(res["change_bp"]), "rps": item["rps"], "brier": item["brier"],
            "rps_nochange": model.rps(baselines.NO_CHANGE, y), "rps_uniform": model.rps(baselines.UNIFORM, y),
            "model_version": str(rec.get("model_version")),
            "detail": {"hit": item["hit"], "b1_rps": (item.get("b1") or {}).get("rps"), "payload_hash": rec.get("payload_hash")}})
    return out


# ── (b)(c) 후보와 챔피언/도전자: 기준선 ────────────────────────────────────
def _wf_scores(rows: Sequence[Any], target: baselines.Target, cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """기간별 워크포워드 결과 {기간: {by_date: {예측 시점: RPS}, rpsNoChange, rpsUniform}}."""
    out = {}
    for hz in baselines.H_DAYS:
        wf = baselines.walk_forward(rows, target, cfg, hz)
        if wf is not None:
            out[hz] = {"by_date": {i[0]: i[1] for i in wf["items"]}, "rpsNoChange": wf["rpsNoChange"], "rpsUniform": wf["rpsUniform"]}
    return out


def t_stat(diffs: Sequence[float]) -> float:
    """짝지은 차이(양수 = 도전자가 나음)의 t 값. 차이가 한결같은지를 본다. 표본이 2개 미만이면 0, 99 를 넘지 않게 자른다."""
    if len(diffs) < 2:
        return 0.0
    mean, sd = statistics.fmean(diffs), statistics.stdev(diffs)
    if sd == 0:
        return T_CAP if mean > 0 else 0.0
    return max(-T_CAP, min(T_CAP, mean / (sd / math.sqrt(len(diffs)))))


def _compare(champ: Mapping[str, Mapping[str, Any]], chal: Mapping[str, Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """같은 예측 시점끼리 견준다. 기간마다 같은 무게로 평균하고, 연도 블록별 차이가 한결같은지(t 값)를 함께 낸다.

    주 1회 시점은 기간이 겹쳐 독립이 아니므로, 시점 하나하나가 아니라 연도 블록을 표본으로 본다.
    두 설정의 점수가 같은 해(창 길이가 아직 같은 자료를 보는 구간)는 어느 쪽이 나은지 알려 주지 않는다.
    그런 해는 blocks·wins·tStat 에서 빼고 tiedBlocks 로 센다(blockDiffs 에는 그대로 싣는다)."""
    totals: list[tuple[float, float]] = []
    blocks: dict[str, list[tuple[float, float]]] = {}
    n_min = None
    for hz, c in champ.items():
        other = chal.get(hz, {}).get("by_date", {})
        dates = sorted(set(c["by_date"]) & set(other))
        if len(dates) < BASE_MIN_ORIGINS:
            return None
        n_min = len(dates) if n_min is None else min(n_min, len(dates))
        totals.append((sum(c["by_date"][d] for d in dates) / len(dates), sum(other[d] for d in dates) / len(dates)))
        by_year: dict[str, list[str]] = {}
        for d in dates:
            by_year.setdefault(d[:4], []).append(d)
        for year, ds in by_year.items():
            if len(ds) >= BLOCK_MIN_ORIGINS:
                blocks.setdefault(year, []).append((sum(c["by_date"][d] for d in ds) / len(ds), sum(other[d] for d in ds) / len(ds)))
    if not totals:
        return None
    a, b = _mean([t[0] for t in totals]), _mean([t[1] for t in totals])
    diffs = {y: _mean([p[0] for p in v]) - _mean([p[1] for p in v]) for y, v in sorted(blocks.items())}  # type: ignore[operator]
    apart = [d for d in diffs.values() if abs(d) > TIE_EPS]
    return {"n": n_min, "championRps": _r4(a), "challengerRps": _r4(b), "improvement": _r4(0.0 if not a else 1 - b / a),
            "blocks": len(apart), "tiedBlocks": len(diffs) - len(apart), "wins": sum(d > 0 for d in apart),
            "tStat": round(t_stat(apart), 2), "blockDiffs": {y: round(d, 4) for y, d in diffs.items()}}


def decide_baseline(target: baselines.Target, rows: Sequence[Any], champion_cfg: Mapping[str, Any], *,
                    rolled_back_on: Optional[str] = None, today: Optional[str] = None) -> dict[str, Any]:
    """기준선 설정의 챔피언/도전자 판정. 반환: {model, action(promote|hold), reason, champion, candidate, metrics}.

    rolled_back_on 은 운영 버전이 롤백으로 들어온 날이다(롤백본이 아니면 None). 그날부터 BASE_ROLLBACK_HOLD_DAYS 일
    동안은 승격 조건을 통과해도 유지한다. 되돌린 직후에는 같은 이력으로 같은 후보가 다시 뽑히기 때문이다."""
    champ = baselines.normalize(champion_cfg)
    out: dict[str, Any] = {"model": base_key(target), "action": "hold", "champion": baselines.version_of(target, champ),
                           "candidate": None, "metrics": {}}
    base = _wf_scores(rows, target, champ)
    if not base:
        return {**out, "reason": "워크포워드로 채점할 과거 구간이 없다"}
    out["metrics"]["walkForward"] = {
        "rps": _r4(_mean([_mean(list(v["by_date"].values())) for v in base.values()])),
        "rpsNoChange": _r4(_mean([v["rpsNoChange"] for v in base.values()])),
        "rpsUniform": _r4(_mean([v["rpsUniform"] for v in base.values()])),
        "n": min(len(v["by_date"]) for v in base.values()), "horizons": list(base)}
    best: Optional[tuple[dict[str, Any], dict[str, Any]]] = None
    for cfg in baselines.candidates(target):
        if cfg == champ:
            continue
        cmp_ = _compare(base, _wf_scores(rows, target, cfg))
        if cmp_ is not None and (best is None or cmp_["improvement"] > best[1]["improvement"]):
            best = (cfg, cmp_)
    if best is None:
        return {**out, "reason": f"견줄 표본이 부족하다(기간마다 채점 시점 {BASE_MIN_ORIGINS}개 이상 필요)"}
    cfg, cmp_ = best
    name = baselines.version_of(target, cfg)
    now_a, now_b = baselines.forecast(rows, target, champ), baselines.forecast(rows, target, cfg)
    shift = max((abs(a - b) for hz in now_a if now_a[hz] and now_b[hz] for a, b in zip(now_a[hz], now_b[hz])), default=0.0)
    out["candidate"] = {"version": name, "params": cfg}
    out["metrics"].update(cmp_, probShift=_r4(shift))
    tied = f", 점수가 같은 {cmp_['tiedBlocks']}개 연도는 뺌" if cmp_.get("tiedBlocks") else ""
    spread = f"점수가 갈린 연도 블록 {cmp_['blocks']}개 중 {cmp_['wins']}개에서 나음, t={cmp_['tStat']:.1f}{tied}"
    if cmp_["improvement"] < BASE_MARGIN:
        return {**out, "reason": f"가장 나은 도전자 {name} 의 표본 외 RPS 개선 {cmp_['improvement']:+.1%} 이 기준 {BASE_MARGIN:.0%} 에 못 미친다"}
    if cmp_["blocks"] < BASE_MIN_BLOCKS or cmp_["tStat"] < MIN_T:
        return {**out, "reason": f"{name}: 전체로는 {cmp_['improvement']:+.1%} 낫지만 해마다 고르지 않다({spread}; "
                                 f"기준은 블록 {BASE_MIN_BLOCKS}개 이상·t {MIN_T:g} 이상). 과적합 가드로 유지"}
    if shift > MAX_PROB_SHIFT:
        return {**out, "reason": f"{name}: 지금 확률이 {shift * 100:.0f}%p 바뀐다(한도 {MAX_PROB_SHIFT * 100:.0f}%p). 자동 승격하지 않는다"}
    if rolled_back_on and today:
        since = (date.fromisoformat(today) - date.fromisoformat(rolled_back_on)).days
        if since < BASE_ROLLBACK_HOLD_DAYS:
            out["metrics"]["rollbackHoldLeftDays"] = BASE_ROLLBACK_HOLD_DAYS - since
            return {**out, "reason": f"{name}: 승격 조건은 통과했지만 {rolled_back_on} 에 되돌린 지 {since}일째다. "
                                     f"되돌린 뒤 {BASE_ROLLBACK_HOLD_DAYS}일 동안은 자동 승격하지 않는다"}
    return {**out, "action": "promote", "reason": f"표본 외 RPS {cmp_['improvement']:+.1%} 개선({spread}), 가드레일 통과"}


# ── (b)(c) 후보와 챔피언/도전자: 한국은행 순서형 로짓 ───────────────────────
def refit(data: Sequence[tuple[float, int]], trained_through: str, today: str, *, l2: float = 0.5) -> dict[str, Any]:
    """오늘까지의 회의로 다시 적합한 계수(backtest.evaluate 와 같은 절차: 정규화 최대우도 + LOO 예측으로 맞춘 T)."""
    oof = model.loo(data, l2=l2)
    params = model.fit(data, l2=l2)
    temperature = model.fit_temperature([(p, o["params"], y) for (p, y), o in zip(data, oof)])
    return {**params, "temperature": temperature, "trained_through": trained_through, "n": len(data), "l2": l2,
            "model_version": f"ord_logit@learn-n{len(data)}-{today.replace('-', '')}"}


def bok_walk_forward(data: Sequence[tuple[float, int]], *, l2: float = 0.5) -> dict[int, list[float]]:
    """시간 순서 워크포워드: i 번째 회의를 그 전 회의만으로 적합한 계수로 예측한다({i: [인하, 동결, 인상]}).
    T 도 그때까지의 워크포워드 예측으로만 맞춘다."""
    out: dict[int, list[float]] = {}
    seen: list[tuple[float, dict[str, float], int]] = []
    for i in range(BOK_MIN_TRAIN, len(data)):
        params = model.fit(data[:i], l2=l2)
        t = model.fit_temperature(seen) if len(seen) >= BOK_TEMP_MIN else 1.0
        out[i] = model.probs_vec(data[i][0], params, t)
        seen.append((data[i][0], params, data[i][1]))
    return out


def valid_params(p: Mapping[str, Any]) -> bool:
    try:
        v = [float(p[k]) for k in _PARAM_KEYS]
    except (KeyError, TypeError, ValueError):
        return False
    return all(math.isfinite(x) for x in v) and v[0] < v[1] and v[2] > 0 and v[3] > 0


def prob_shift(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """두 계수가 같은 압력 지수(-1~1)에서 내는 확률의 최대 차이."""
    grid = [i / 20 for i in range(-20, 21)]
    return max(abs(x - y) for p in grid
               for x, y in zip(model.probs_vec(p, a, a["temperature"]), model.probs_vec(p, b, b["temperature"])))


def _each_rps(params: Mapping[str, Any], data: Sequence[tuple[float, int]], idx: Sequence[int]) -> list[float]:
    """고정 계수로 본 회의별 RPS."""
    return [model.rps(model.probs_vec(data[i][0], params, params["temperature"]), data[i][1]) for i in idx]


def decide_bok(champion: Mapping[str, Any], previous: Optional[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
               today: str) -> dict[str, Any]:
    """한국은행 모형의 챔피언/도전자 판정. rows 는 backtest.build_rows 결과.

    표본 외 구간은 현 모형이 적합에 쓰지 않은 회의(trained_through 뒤)다. 그 회의들에서 '그때까지의 자료로 다시 적합한 계수'
    (워크포워드)와 현 모형의 고정 계수를 견준다. 현 모형이 롤백으로 들어온 버전이면 롤백일 뒤 회의만 표본 외 구간으로 본다
    (되돌린 직후 같은 회의들로 다시 승격되지 않게). 반환: {model, action(promote|hold|rollback), reason, champion, candidate, metrics}."""
    used = sorted((r for r in rows if r.get("quality", 1.0) >= backtest.MIN_QUALITY), key=lambda r: r["meeting_date"])
    data = [(float(r["pressure"]), int(r["y"])) for r in used]
    cp = champion["params"]
    out: dict[str, Any] = {"model": BOK_KEY, "action": "hold", "champion": champion["version"], "candidate": None,
                           "metrics": {"nTrain": len(data)}}
    if len(data) < BOK_MIN_TRAIN:
        return {**out, "reason": f"적합에 쓸 회의가 {len(data)}회로 {BOK_MIN_TRAIN}회보다 적다"}
    cand = refit(data, used[-1]["meeting_date"], today)
    wf = bok_walk_forward(data)
    through = cp.get("trained_through")
    rolled = champion.get("promoted_on") if champion.get("status") == "rollback" else None
    floor = max((d for d in (through, rolled) if d), default=None)
    oos = [i for i in wf if floor is None or used[i]["meeting_date"] > floor]
    scope = f"{rolled} 에 되돌린 뒤 결과가 확정된 회의" if rolled else "현 모형이 보지 못한 회의"
    champ_each, chal_each = _each_rps(cp, data, oos), [model.rps(wf[i], data[i][1]) for i in oos]
    champ_rps, chal_rps = _mean(champ_each), _mean(chal_each)
    shift = prob_shift(cp, cand)
    gain = 0.0 if not champ_rps else 1 - chal_rps / champ_rps
    t = t_stat([a - b for a, b in zip(champ_each, chal_each)])
    out["candidate"] = {"version": cand["model_version"], "params": cand}
    out["metrics"].update(nOos=len(oos), championRps=_r4(champ_rps), challengerRps=_r4(chal_rps), improvement=_r4(gain),
                          tStat=round(t, 2), probShift=_r4(shift), walkForwardN=len(wf),
                          walkForwardRps=_r4(_mean([model.rps(p, data[i][1]) for i, p in wf.items()])))
    if len(oos) < BOK_MIN_OOS:
        wait = ". 그때까지 자동 승격하지 않는다" if rolled else ""
        return {**out, "reason": f"{scope}가 {len(oos)}회로 {BOK_MIN_OOS}회보다 적다(금통위는 연 8회){wait}"}
    better = gain >= BOK_MARGIN and t >= MIN_T
    if better and shift <= MAX_PROB_SHIFT:
        return {**out, "action": "promote",
                "reason": f"{scope} {len(oos)}회에서 표본 외 RPS {gain:+.1%} 개선(t={t:.1f}), 가드레일 통과"}
    if previous is not None and champion.get("status") == "promoted" and valid_params(previous["params"]):
        after = [i for i, r in enumerate(used) if r["meeting_date"] > champion["promoted_on"]]      # 승격 뒤 회의: 두 버전 모두 표본 외
        now_each, prev_each = _each_rps(cp, data, after), _each_rps(previous["params"], data, after)
        now_rps, prev_rps = _mean(now_each), _mean(prev_each)
        back_t = t_stat([a - b for a, b in zip(now_each, prev_each)])
        if len(after) >= BOK_MIN_OOS and now_rps and prev_rps <= now_rps * (1 - BOK_MARGIN) and back_t >= MIN_T:
            return {**out, "action": "rollback", "candidate": {"version": previous["version"], "params": previous["params"]},
                    "metrics": {**out["metrics"], "afterPromotionN": len(after), "previousRps": _r4(prev_rps),
                                "currentRps": _r4(now_rps), "rollbackT": round(back_t, 2)},
                    "reason": f"승격 뒤 회의 {len(after)}회에서 이전 버전의 RPS 가 {1 - prev_rps / now_rps:+.1%} 낫다(t={back_t:.1f}). "
                              "이전 버전으로 되돌린다"}
    if better:
        return {**out, "reason": f"표본 외 RPS 는 {gain:+.1%} 낫지만 같은 입력의 확률이 최대 {shift * 100:.0f}%p 바뀐다"
                                 f"(한도 {MAX_PROB_SHIFT * 100:.0f}%p). 자동 승격하지 않는다"}
    if gain >= BOK_MARGIN:
        return {**out, "reason": f"표본 외 RPS 는 {gain:+.1%} 낫지만 회의마다 고르지 않다(t={t:.1f}, 기준 {MIN_T:g} 이상). 과적합 가드로 유지"}
    return {**out, "reason": f"표본 외 RPS 개선 {gain:+.1%} 이 기준 {BOK_MARGIN:.0%} 에 못 미친다"}


def _apply(store: LearningStore, decision: dict[str, Any], today: str, created_at: str) -> dict[str, Any]:
    if decision["action"] in ("promote", "rollback"):
        c, cur = decision["candidate"], store.active(decision["model"])
        if cur is not None and cur["version"] == c["version"] and cur["params"] == c["params"]:
            return decision                      # 같은 날 주기가 겹쳐 이미 반영된 경우 한 번 더 적지 않는다
        store.add_version(decision["model"], c["version"], "promoted" if decision["action"] == "promote" else "rollback",
                          c["params"], today, decision["reason"], decision["metrics"], created_at)
    return decision


def rollback(db: str | Path, model_key: str, today: str, reason: str = "수동 롤백") -> Optional[dict[str, Any]]:
    """직전 버전으로 되돌린다. 이력은 지우지 않고 'rollback' 행을 덧붙인다. 되돌릴 버전이 없으면 None.

    되돌린 뒤에는 새 표본이 쌓일 때까지 주기가 다시 승격하지 않는다(decide_bok·decide_baseline 의 롤백 조건)."""
    store = LearningStore(db)
    prev = previous_version(store, model_key)
    if prev is None:
        return None
    return store.add_version(model_key, prev["version"], "rollback", prev["params"], today, reason)


# ── 주기 ──────────────────────────────────────────────────────────────────
def _live(store: LearningStore, as_of: str) -> dict[str, Any]:
    """그날까지의 누적 실시간 채점 요약."""
    rows = store._all("SELECT target, COUNT(*) AS n, AVG(rps) AS rps, AVG(rps_nochange) AS nc, AVG(rps_uniform) AS un "
                      "FROM prediction_scores WHERE scored_on <= ? GROUP BY target ORDER BY target", (as_of,))
    by = {r["target"]: {"n": r["n"], "rps": _r4(r["rps"]), "rpsNoChange": _r4(r["nc"]), "rpsUniform": _r4(r["un"])} for r in rows}
    base = [r for r in rows if r["target"] != BOK_TARGET]
    n = sum(r["n"] for r in base)

    def avg(key: str) -> Optional[float]:
        return _r4(sum(r[key] * r["n"] for r in base) / n) if n else None

    return {"n": n + sum(r["n"] for r in rows if r["target"] == BOK_TARGET), "byTarget": by,
            "baseline": {"n": n, "rps": avg("rps"), "rpsNoChange": avg("nc"), "rpsUniform": avg("un")},
            "bok": by.get(BOK_TARGET, {"n": 0, "rps": None, "rpsNoChange": None, "rpsUniform": None})}


def cycle(db: str | Path, today: str, *, bok_rows: Optional[Sequence[Mapping[str, Any]]] = None,
          now: Optional[datetime] = None) -> dict[str, Any]:
    """하루 한 번 도는 주기: 채점 → 오늘 예측 기록 → 후보·챔피언/도전자 → 기록.

    같은 날 다시 부르면 아무것도 바꾸지 않고 적어 둔 결과를 돌려준다(skipped=True). 오늘 예측은 주기를 시작할 때의
    운영 버전으로 남기고, 승격은 다음 주기부터 쓰인다. 한 단계가 실패해도 나머지는 계속하고 실패는 errors 에 적는다.
    bok_rows 를 주면 backtest.build_rows 를 다시 돌리지 않는다(테스트용)."""
    date.fromisoformat(today)
    store = LearningStore(db)
    done = store.log(today)
    if done is not None:
        return {**done, "skipped": True}
    stamp = _stamp(now)
    obs, docs = ObservationStore(db), meetings.DocStore(db)
    seed(store, today, stamp)
    configs = {t.id: _config(t, store.active(base_key(t))["params"]) for t in baselines.TARGETS}  # type: ignore[index]
    errors: list[str] = []
    steps: dict[str, dict[str, Any]] = {"score": {"scored": 0, "waiting": 0, "broken": 0}, "bok": {"scored": 0, "pending": 0, "broken": 0},
                                        "record": {"recorded": 0, "stale": []}}
    for name, work in (("score", lambda: score_due(store, obs, today)), ("bok", lambda: score_bok(store, db, obs, docs, today)),
                       ("record", lambda: record_predictions(store, obs, today, configs, stamp))):
        try:
            steps[name] = work()
        except Exception as e:      # 한 단계의 실패가 주기 전체를 멈추지 않게 한다. 내용이 아니라 종류만 적는다
            errors.append(f"{name}: {type(e).__name__}")
    decisions = []
    for t in baselines.TARGETS:
        try:
            cur = store.active(base_key(t))
            rolled = cur["promoted_on"] if cur and cur["status"] == "rollback" else None
            decisions.append(_apply(store, decide_baseline(t, rv._rows(obs, t.indicator, today), configs[t.id],
                                                           rolled_back_on=rolled, today=today), today, stamp))
        except Exception as e:
            errors.append(f"{base_key(t)}: {type(e).__name__}")
    try:
        rows = bok_rows if bok_rows is not None else backtest.build_rows(obs, docs, live_score.HISTORY_START, today)
        decisions.append(_apply(store, decide_bok(store.active(BOK_KEY), previous_version(store, BOK_KEY), rows, today),  # type: ignore[arg-type]
                                today, stamp))
    except Exception as e:
        errors.append(f"{BOK_KEY}: {type(e).__name__}")
    live = _live(store, today)
    scored = steps["score"]["scored"] + steps["bok"]["scored"]
    store.add_log(today, stamp, steps["record"]["recorded"], scored, live["n"], {
        "recorded": steps["record"]["recorded"], "stale": steps["record"]["stale"], "scored": scored,
        "waiting": steps["score"]["waiting"], "broken": steps["score"]["broken"] + steps["bok"]["broken"],
        "bokPending": steps["bok"]["pending"], "live": live, "decisions": decisions, "errors": errors})
    return {**store.log(today), "skipped": False}  # type: ignore[dict-item]


# ── 읽기 전용 조회(운영 계수, 화면 요약) ───────────────────────────────────
def _read(db: str | Path, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """표를 만들지 않고 읽기만 한다. 파일이나 표가 없으면 빈 목록."""
    if not Path(db).exists():
        return []
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def default_db() -> Path:
    return Path(os.getenv("MACRO_DB_PATH") or DB_PATH)


def active_params(db: Optional[str | Path] = None) -> Optional[dict[str, Any]]:
    """운영 중인 한국은행 모형 계수(최신 승격본). forecast.current_params 와 같은 모양이며, 없거나 값이 깨졌으면 None."""
    rows = _read(db or default_db(), "SELECT version, params FROM model_versions WHERE model = ? ORDER BY id DESC LIMIT 1", (BOK_KEY,))
    try:
        params = json.loads(rows[0]["params"]) if rows else None
    except ValueError:
        return None
    if not isinstance(params, dict) or not valid_params(params):
        return None
    return {**{k: float(params[k]) for k in _PARAM_KEYS}, "model_version": str(rows[0]["version"])}


def active_configs(db: Optional[str | Path] = None) -> dict[str, dict[str, Any]]:
    """운영 중인 기준선 설정 {대상 id: 설정}. baselines.build_targets 의 configs 로 넘긴다. 없으면 빈 dict(기본 설정)."""
    latest = {r["model"].split(":", 1)[1]: r["params"]
              for r in _read(db or default_db(), "SELECT model, params FROM model_versions WHERE model LIKE 'BASELINE:%' ORDER BY id")}
    out: dict[str, dict[str, Any]] = {}
    for target_id, raw in latest.items():
        try:
            out[target_id] = baselines.normalize(json.loads(raw))
        except (ValueError, AttributeError):          # 최신 버전의 설정이 깨졌으면 뺀다(기본 설정으로 돌아간다)
            continue
    return out


def active_selections(db: Optional[str | Path] = None) -> dict[str, dict[str, Any]]:
    """운영 중인 기준선 설정이 점수로 고른(승격된 적이 있는) 설정이면 그 선택 정보 {대상 id: {selectedOn, status}}.

    selectedOn 은 지금 설정이 처음 승격된 날이다. 한 번도 승격되지 않은 기본 설정으로 도는 대상은 싣지 않는다.
    baselines.build_targets 의 selections 로 넘긴다(그 설정의 전체 이력 점수에는 선택이 들어가 있다고 화면에 밝히는 데 쓴다)."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in _read(db or default_db(),
                   "SELECT model, status, params, promoted_on FROM model_versions WHERE model LIKE 'BASELINE:%' ORDER BY id"):
        by.setdefault(r["model"].split(":", 1)[1], []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for target_id, rows in by.items():
        try:
            cur = json.loads(rows[-1]["params"])
            first = next((r for r in rows if r["status"] == "promoted" and json.loads(r["params"]) == cur), None)
        except ValueError:
            continue
        if first is not None:
            out[target_id] = {"selectedOn": first["promoted_on"], "status": rows[-1]["status"]}
    return out


def _config(target: baselines.Target, params: Any) -> dict[str, Any]:
    try:
        return baselines.normalize(params)
    except (ValueError, AttributeError):
        return baselines.default_config(target)


def build_learning(db: str | Path, as_of: str) -> Optional[dict[str, Any]]:
    """화면용 요약: 현재 모형 버전, 최근 주기, 누적 채점 수, 점수 추이, 마지막 승격, 다음 채점 예정, 한계. 주기 기록이 없으면 None."""
    logs = [_log_row(r) for r in _read(db, "SELECT * FROM learning_log WHERE cycle_date <= ? ORDER BY cycle_date DESC LIMIT ?",
                                       (as_of, TREND_CYCLES))]
    if not logs:
        return None
    last = logs[0]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in _read(db, "SELECT * FROM model_versions WHERE promoted_on <= ? ORDER BY id", (as_of,)):
        by_model.setdefault(r["model"], []).append(_version_row(r))
    names = {BOK_KEY: "한국은행 기준금리 순서형 로짓", **{base_key(t): f"{t.name} 기준선" for t in baselines.TARGETS}}
    decided = {d["model"]: d for d in last["detail"]["decisions"]}
    models, promotions = [], []
    for key, name in names.items():
        rows = by_model.get(key)
        if not rows:
            continue
        ups = [r for r in rows if r["status"] == "promoted"]
        promotions += [{"model": key, "name": name, "date": r["promoted_on"], "version": r["version"], "reason": r["reason"]} for r in ups]
        d = decided.get(key)
        models.append({"key": key, "name": name, "version": rows[-1]["version"], "status": rows[-1]["status"],
                       "since": rows[-1]["promoted_on"], "versions": len(rows), "promotions": len(ups),
                       "rollbacks": sum(r["status"] == "rollback" for r in rows),
                       "lastDecision": d and {"date": last["cycle_date"], "action": d["action"], "reason": d["reason"],
                                              "candidate": d["candidate"] and d["candidate"]["version"], "metrics": d["metrics"]}})
    trend = []
    for lg in reversed(logs):
        wf = {d["model"]: d["metrics"] for d in lg["detail"]["decisions"]}
        base_wf = [m["walkForward"]["rps"] for k, m in wf.items() if k != BOK_KEY and m.get("walkForward")]
        trend.append({"date": lg["cycle_date"], "recorded": lg["recorded"], "scored": lg["scored"], "totalScored": lg["total_scored"],
                      "liveRps": lg["detail"]["live"]["baseline"]["rps"], "liveRpsNoChange": lg["detail"]["live"]["baseline"]["rpsNoChange"],
                      "bokLiveRps": lg["detail"]["live"]["bok"]["rps"], "bokWalkForwardRps": wf.get(BOK_KEY, {}).get("walkForwardRps"),
                      "baselineWalkForwardRps": _r4(_mean(base_wf))})
    waiting = _read(db, "SELECT MIN(p.due_on) AS due, COUNT(*) AS n FROM predictions p LEFT JOIN prediction_scores s "
                        "ON s.pred_id = p.pred_id WHERE s.pred_id IS NULL AND p.made_on <= ?", (as_of,))
    meeting = _read(db, "SELECT MIN(meeting_date) AS d FROM meetings WHERE meeting_date > ?", (as_of,))
    cycles = _read(db, "SELECT COUNT(*) AS n, MIN(cycle_date) AS first FROM learning_log WHERE cycle_date <= ?", (as_of,))[0]
    return {
        "asOf": as_of, "models": models, "cycles": cycles["n"], "firstCycle": cycles["first"],
        "lastCycle": {"date": last["cycle_date"], "recorded": last["recorded"], "scored": last["scored"],
                      "waiting": last["detail"]["waiting"], "bokPending": last["detail"]["bokPending"],
                      "promoted": [d["model"] for d in last["detail"]["decisions"] if d["action"] == "promote"],
                      "rolledBack": [d["model"] for d in last["detail"]["decisions"] if d["action"] == "rollback"],
                      "errors": last["detail"]["errors"]},
        "scored": last["detail"]["live"], "trend": trend,
        "lastPromotion": max(promotions, key=lambda p: p["date"]) if promotions else None,
        "nextScoring": {"baselineDue": waiting[0]["due"] if waiting else None, "open": waiting[0]["n"] if waiting else 0,
                        "bokMeeting": meeting[0]["d"] if meeting else None,
                        "note": "기준선 예측은 기한 날의 값이 수집되면 채점합니다. 한국은행 예측은 회의 다음 날 기준금리 값이 들어와 "
                                "결과가 확정되면 채점합니다. 다음 회의 일정이 아직 공개되지 않았으면 bokMeeting 은 비어 있습니다."},
        "rule": {"bokMinTrain": BOK_MIN_TRAIN, "bokMinOos": BOK_MIN_OOS, "bokMargin": BOK_MARGIN, "baselineMargin": BASE_MARGIN,
                 "baselineMinOrigins": BASE_MIN_ORIGINS, "baselineMinBlocks": BASE_MIN_BLOCKS, "minT": MIN_T,
                 "maxProbShift": MAX_PROB_SHIFT, "rollbackHoldDays": BASE_ROLLBACK_HOLD_DAYS},
        "limits": LIMITS,
        "note": "점수는 RPS(0이 완벽, 낮을수록 좋음)입니다. live 로 시작하는 값은 기록해 둔 예측을 실제 결과로 채점한 것이고, "
                "walkForward 값은 과거 구간에서 그때까지의 자료만으로 다시 계산한 것입니다.",
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="예측 자기개선 주기")
    ap.add_argument("--db", default=None)
    ap.add_argument("--date", default=None, help="주기 날짜(YYYY-MM-DD). 기본은 오늘(한국 날짜)")
    ap.add_argument("--rollback", default=None, metavar="MODEL", help=f"직전 버전으로 되돌릴 모형 키(예: {BOK_KEY}, BASELINE:USDKRW)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    db, today = Path(args.db) if args.db else default_db(), args.date or datetime.now(KST).date().isoformat()
    if args.rollback:
        row = rollback(db, args.rollback, today)
        print(f"되돌릴 이전 버전이 없다: {args.rollback}" if row is None else f"{args.rollback} -> {row['version']} (rollback)")
        return 0 if row else 2
    out = cycle(db, today)
    print(f"{today} 주기 {'건너뜀(이미 기록됨)' if out['skipped'] else '완료'}: 기록 {out['recorded']}건, 채점 {out['scored']}건, 누적 채점 {out['total_scored']}건")
    for d in out["detail"]["decisions"]:
        print(f"  - {d['model']:<18} {d['action']:<8} {d['reason']}")
    for e in out["detail"]["errors"]:
        print(f"  ! 실패: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
