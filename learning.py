"""예측의 자기개선 루프: 예측 기록 → 실현 채점 → 후보 만들기 → 챔피언/도전자 → 기록 (하루 한 번 cycle).

    python -m macro.learning                 # 오늘 주기를 한 번 돌린다(같은 날 다시 돌리면 건너뛴다)
    python -m macro.learning --rollback BOK_ORD_LOGIT
    python -m macro.learning --register combined_msb91@v1   # 사전 등록 평가를 통과한 후보를 도전자로 등록한다

- 예측 기록: 기준선 대상(baselines.TARGETS)의 기간별 확률을 predictions 에 남긴다. 한 번 적은 예측은 고치지 않는다
  (UPDATE·DELETE 는 트리거가 막고, 내용 해시를 함께 적는다). 채점 결과는 별도 표(prediction_scores)에 덧붙인다.
- 실현 채점: 기한이 지난 예측을 실제 값으로 채점한다. 한국은행 결정 예측은 봉인된 스냅샷(forecast_snapshots)을
  읽기만 해서 live_score 로 채점한다.
- 후보: 한국은행 순서형 로짓은 오늘까지의 회의로 다시 적합하고, 기준선은 창 길이·조건 후보를 만든다.
- 챔피언/도전자: 시간 순서 워크포워드의 표본 외 점수에서 도전자가 정해 둔 폭 이상 좋고 가드레일(표본 수, 확률 변화폭,
  앞·뒤 절반 모두 개선)을 통과할 때만 승격한다. 운영 버전은 model_versions 에 덧붙여 쌓고(이전 버전 보관), 되돌릴 수 있다.
- 기록: 주기마다 learning_log 에 채점 수, 점수, 승격·유지 사유를 남긴다. build_learning 이 화면용 요약을 만든다.
- 도전자 등록부: 입력 구성이 다른 후보(결합 모형)는 사전 등록한 백테스트를 통과한 것만 macro/params/bok_challengers.json 에
  등록한다(--register). 등록된 후보도 같은 가드레일로 판정한다. 운영 계수 파일은 건드리지 않는다.
- 신호 출처별 병행 기록: 그날 저장된 공식 예측의 입력으로 규칙 신호 예측과 LLM 신호 예측을 따로 남기고(대상 이름
  BOK_RATE:rules, BOK_RATE:llm) 회의 뒤 나란히 채점한다. LLM 을 더 부르지 않는다(그날 실행에서 이미 나온 신호를 쓴다).

LLM 을 쓰지 않는다. 숫자는 모두 저장된 관측값과 예측 기록에서 계산한다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import backtest, baselines, catalog, forecast, freeze, live_score, meetings, model, rules
from . import realviews as rv
from .store import ClosingConnection, ObservationStore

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
CHALLENGERS_PATH = Path(__file__).resolve().parent / "params" / "bok_challengers.json"   # 도전자 등록부(사전 등록 평가를 통과한 후보)
TRACK_PREFIX = BOK_TARGET + ":"      # 신호 출처별 병행 기록의 대상 이름 앞머리
TRACKS = {"rules": TRACK_PREFIX + "rules", "llm": TRACK_PREFIX + "llm"}
TRACK_NOTE = ("같은 날, 같은 입력, 같은 계수에서 신호만 규칙과 LLM 으로 달리한 예측입니다. 회의마다 출처별 마지막 기록과, "
              "두 출처가 모두 기록을 남긴 마지막 날의 한 쌍만 채점합니다. "
              "LLM 신호는 그날 공식 실행에서 나온 것만 쓰고 따로 부르지 않습니다. 공식 실행이 규칙 신호였던 날에는 LLM 쪽 기록이 없고, "
              "일부 에이전트만 LLM 이었던 날(mixed)은 그 예측을 LLM 쪽으로 남깁니다. 다음 회의 일정이 공개되기 전에는 기한을 정할 수 없어 기록하지 않습니다.")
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
    "입력 구성이 다른 도전자(결합 모형)는 사전 등록한 백테스트를 통과한 것만 등록합니다. 그 변수는 과거 표본을 본 뒤에 골랐으므로, "
    f"등록 뒤 새 회의 {BOK_MIN_OOS}건의 성적이 나오기 전에는 운영에 반영하지 않습니다.",
    "규칙 신호와 LLM 신호의 병행 채점은 회의당 한 쌍이라 연 8쌍입니다. 어느 쪽이 낫다고 말하려면 여러 해가 걸립니다.",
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
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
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


# ── (a') 신호 출처별 병행 기록: 규칙 신호 예측과 LLM 신호 예측 ───────────────
def rule_probs(rec: Mapping[str, Any]) -> Optional[dict[str, float]]:
    """봉인된 예측 기록의 입력(피처)에 규칙 신호만 적용했을 때의 확률. LLM 을 부르지 않는다.
    계수·가중치는 그 기록이 쓴 것(model_params)을 그대로 쓴다. 결합 계수인데 시장 입력이 기록에 없으면 None."""
    prm = rec["model_params"]
    pressure, _ = forecast.pressure_index(rules.signals(rec["inputs"]["features"]), prm.get("weights") or forecast.DEFAULT_WEIGHTS)
    idx = prm.get("index")
    if idx:
        market = rec.get("market_input")
        if not market or not forecast.valid_index(idx):
            return None
        pressure = forecast.combined_index(pressure, float(market["m"]), float(idx["weight"]))
    return forecast.ordinal_probs(pressure, prm["theta_cut"], prm["theta_hold"], prm["beta"], prm["temperature"])


def _track_pred(rec: Mapping[str, Any], name: str, probs: Mapping[str, float], base: float) -> dict[str, Any]:
    made, meeting = rec["inputs_vintage"], rec["meeting_date"]
    source = "rules" if name == "rules" else str(rec.get("signal_source"))
    return {"pred_id": f"{TRACKS[name]}|{meeting}|{made}", "target": TRACKS[name], "horizon": "NEXT_MEETING", "made_on": made,
            "due_on": meeting, "base_period": made, "base_value": base,
            "probs": {k: round(float(probs[m]), 6) for k, m in zip(baselines.LABELS, model.LABELS)},
            "model_version": f"{rec.get('model_version')}+{source}"}


def record_signal_tracks(store: LearningStore, db: str | Path, today: str, created_at: Optional[str] = None) -> dict[str, Any]:
    """아직 열리지 않은 회의를 겨냥한 공식 예측 기록마다 신호 출처별 예측 두 벌을 남긴다(이미 남긴 것은 건너뛴다).

    - 규칙 쪽: 기록에 봉인된 피처에 규칙 신호만 적용해 다시 계산한 확률(rule_probs).
    - LLM 쪽: 그 기록의 신호 출처가 llm·mixed 일 때 그 기록의 확률 그대로. rules 였던 날에는 남기지 않는다.
    봉인이 깨진 기록, 회의 일정이 없는 기록, 이미 지난 회의의 기록은 건너뛴다(지난 회의를 뒤늦게 채워 넣지 않는다)."""
    stamp, out = created_at or _stamp(), {"recorded": 0, "rules": 0, "llm": 0, "skipped": 0}
    for rec in _snapshots(db):
        md, made = rec.get("meeting_date"), rec.get("inputs_vintage", "")
        if not md or not made or made > today or made >= md or md <= today or "signal_source" not in rec:
            continue
        feats = {f["id"]: f for f in (rec.get("inputs") or {}).get("features", {}).get("centralbank", [])}
        base = feats.get("KR_BASE_RATE.level", {}).get("value")
        try:
            if base is None or not freeze.verify(rec):
                raise ValueError("봉인 불일치 또는 기준금리 없음")
            probs = {"rules": rule_probs(rec), "llm": rec["probs"] if rec["signal_source"] in ("llm", "mixed") else None}
            for name, pr in probs.items():
                if pr is not None and store.record(_track_pred(rec, name, pr, float(base)), stamp):
                    out[name] += 1
                    out["recorded"] += 1
        except (ValueError, KeyError, TypeError):
            out["skipped"] += 1
    return out


def score_signal_tracks(store: LearningStore, obs: Any, today: str) -> dict[str, int]:
    """신호 출처별 예측의 실현 채점. 결과가 확정된 회의마다 아래 기록만 채점한다(나머지 날짜의 기록은 채점하지 않는다).

    - last: 출처마다 회의 전 마지막 기록 1건(그 출처의 성적).
    - paired: 두 출처가 모두 기록을 남긴 마지막 날의 한 쌍(나란히 견줄 때 쓰는 표본. 같은 날·같은 입력이라 신호만 다르다).
    공식 실행이 규칙 신호였던 날에는 LLM 쪽 기록이 없으므로 두 날짜가 다를 수 있다. 채점 행의 detail 에 last·paired 를 적는다."""
    rates = obs.get_as_of("KR_BASE_RATE", today)
    names = {target: name for name, target in TRACKS.items()}
    by: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for p in store.predictions("WHERE target LIKE ? AND due_on <= ? ORDER BY made_on", (TRACK_PREFIX + "%", today)):
        if p["target"] in names and p["made_on"] < p["due_on"]:
            by.setdefault(p["due_on"], {}).setdefault(names[p["target"]], {})[p["made_on"]] = p
    out = {"scored": 0, "pending": 0, "broken": 0}
    for md, tracks in sorted(by.items()):
        common = set(tracks.get("rules", {})) & set(tracks.get("llm", {}))
        pair_day = max(common) if common else None
        picks = {(name, max(days)) for name, days in tracks.items()} | ({(name, pair_day) for name in tracks} if pair_day else set())
        todo = [(name, made) for name, made in sorted(picks) if not store.has_score(tracks[name][made]["pred_id"])]
        if not todo:
            continue
        res = live_score.resolve_outcome(rates, md)
        if res is None or res["status"] != "confirmed":
            out["pending"] += len(todo)
            continue
        y = live_score.Y[res["label"]]
        for name, made in todo:
            p = tracks[name][made]
            if not store.verify(p):
                out["broken"] += 1
                continue
            probs = [float(p["probs"][k]) for k in baselines.LABELS]
            out["scored"] += store.add_score({
                "pred_id": p["pred_id"], "target": p["target"], "horizon": "NEXT_MEETING", "made_on": made, "due_on": md,
                "scored_on": today, "outcome": baselines.LABELS[y], "actual_period": md, "actual_value": res["rate_after"],
                "change": float(res["change_bp"]), "rps": model.rps(probs, y), "brier": model.brier(probs, y),
                "rps_nochange": model.rps(baselines.NO_CHANGE, y), "rps_uniform": model.rps(baselines.UNIFORM, y),
                "model_version": p["model_version"],
                "detail": {"hit": max(range(3), key=lambda k: probs[k]) == y, "prob_of_outcome": round(probs[y], 4),
                           "last": made == max(tracks[name]), "paired": made == pair_day}})
    return out


def _track_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """채점 행(prediction_scores)을 출처별로 나누고 detail 의 hit·last·paired 를 펼친다."""
    names = {target: name for name, target in TRACKS.items()}
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in TRACKS}
    for r in rows:
        if r["target"] in names:
            d = json.loads(r["detail"] or "{}")
            out[names[r["target"]]].append({**r, "hit": bool(d.get("hit")), "last": bool(d.get("last")), "paired": bool(d.get("paired"))})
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
def refit(data: Sequence[tuple[float, int]], trained_through: str, today: str, *, l2: float = 0.5,
          index: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """오늘까지의 회의로 다시 적합한 계수(backtest.evaluate 와 같은 절차: 정규화 최대우도 + LOO 예측으로 맞춘 T).
    index 는 입력 지수의 구성이다(없으면 압력 지수). 주면 계수에 함께 적고 버전 이름에도 드러낸다."""
    oof = model.loo(data, l2=l2)
    params = model.fit(data, l2=l2)
    temperature = model.fit_temperature([(p, o["params"], y) for (p, y), o in zip(data, oof)])
    name = "ord_logit" if not index else str(index["id"]).replace("@", "-")
    out = {**params, "temperature": temperature, "trained_through": trained_through, "n": len(data), "l2": l2,
           "model_version": f"{name}@learn-n{len(data)}-{today.replace('-', '')}"}
    return {**out, "index": {k: index[k] for k in forecast.INDEX_KEYS}} if index else out


def bok_walk_forward(data: Sequence[tuple[float, int]], *, l2: float = 0.5) -> dict[int, list[float]]:
    """시간 순서 워크포워드: i 번째 회의를 그 전 회의만으로 적합한 계수로 예측한다({i: [인하, 동결, 인상]}).
    T 도 그때까지의 워크포워드 예측으로만 맞춘다(model.walk_forward. 백테스트 보고서의 워크포워드와 같은 절차)."""
    return {i: o["probs"] for i, o in model.walk_forward(data, min_train=BOK_MIN_TRAIN, temp_min=BOK_TEMP_MIN, l2=l2).items()}


def index_of(params: Any) -> Optional[dict[str, Any]]:
    """계수에 딸린 입력 지수 구성. 압력 지수만 쓰는 계수면 None."""
    idx = params.get("index") if isinstance(params, Mapping) else None
    return dict(idx) if isinstance(idx, Mapping) else None


def _x(row: Mapping[str, Any], idx: Optional[Mapping[str, Any]]) -> Optional[float]:
    """그 회의(또는 오늘)의 모형 입력. idx 가 없으면 압력 지수, 있으면 결합 지수다. 시장 스프레드가 없으면 None."""
    pressure = float(row["pressure"])
    if not idx:
        return pressure
    spread = row.get("msb91_spread")
    if spread is None or idx.get("indicator") != forecast.MARKET_SPEC["indicator"]:
        return None
    return forecast.combined_index(pressure, forecast.market_signal(float(spread), float(idx["center"]), float(idx["width"])),
                                   float(idx["weight"]))


def registered_challengers(path: Optional[Path] = None) -> list[dict[str, Any]]:
    """도전자 등록부에 올라 있는 지수 구성. 등록부가 없거나 깨졌으면 빈 목록, 이 코드가 모르는 id 는 뺀다."""
    try:
        data = json.loads(Path(path or CHALLENGERS_PATH).read_text(encoding="utf-8"))
        ids = [str(c["id"]) for c in data["challengers"]]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [dict(forecast.INDEX_SPECS[i]) for i in dict.fromkeys(ids) if i in forecast.INDEX_SPECS]


def register_challenger(spec_id: str, today: str, *, report_path: Optional[Path] = None, path: Optional[Path] = None) -> dict[str, Any]:
    """사전 등록한 평가를 통과한 지수 구성을 도전자 등록부에 올린다. 운영 계수·운영 버전은 바꾸지 않는다.
    백테스트 보고서(data/backtest/backtest_BOK.json)에 그 구성이 '통과'로 적혀 있지 않으면 ValueError. 이미 있으면 그대로 둔다."""
    date.fromisoformat(today)
    if spec_id not in forecast.INDEX_SPECS:
        raise ValueError(f"알 수 없는 지수 구성: {spec_id}")
    try:
        comb = json.loads(Path(report_path or backtest.REPORT_JSON).read_text(encoding="utf-8")).get("combined") or {}
    except (OSError, ValueError) as e:
        raise ValueError("백테스트 보고서를 읽지 못했다") from e
    if (comb.get("spec") or {}).get("id") != spec_id or comb.get("status") != "evaluated" or comb.get("passed") is not True:
        raise ValueError(f"{spec_id}: 사전 등록한 평가를 통과했다는 기록이 보고서에 없다")
    target = Path(path or CHALLENGERS_PATH)
    try:
        book = json.loads(target.read_text(encoding="utf-8"))
        entries = list(book["challengers"])
    except (OSError, ValueError, KeyError, TypeError):
        entries = []
    found = next((c for c in entries if c.get("id") == spec_id), None)
    if found is not None:
        return found
    entry = {"id": spec_id, "registered_on": today, "formula": comb.get("formula"),
             "prereg": "docs/macro/backtest-report.md 사전 등록 A",
             "evidence": {"period": comb.get("period"), "evaluations": comb.get("evaluations"),
                          "criteria": [{"id": c["id"], "passed": c["passed"], "combined": c["combined"], "reference": c["reference"]}
                                       for c in comb.get("criteria", [])],
                          "rpss_vs_b2": comb.get("rpss_vs_b2"), "rpss_vs_ours": comb.get("rpss_vs_ours")},
             "note": "운영 계수는 그대로다. 승격은 자기개선 루프의 가드레일이 등록 뒤 새 회의의 성적으로 판단한다."}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"schema": 1, "challengers": entries + [entry]}, ensure_ascii=False, indent=1) + "\n",
                      encoding="utf-8", newline="\n")
    return entry


def valid_params(p: Mapping[str, Any]) -> bool:
    try:
        v = [float(p[k]) for k in _PARAM_KEYS]
    except (KeyError, TypeError, ValueError):
        return False
    idx = p.get("index") if isinstance(p, Mapping) else None
    return all(math.isfinite(x) for x in v) and v[0] < v[1] and v[2] > 0 and v[3] > 0 and (idx is None or forecast.valid_index(idx))


def prob_shift(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """두 계수가 같은 압력 지수(-1~1)에서 내는 확률의 최대 차이."""
    grid = [i / 20 for i in range(-20, 21)]
    return max(abs(x - y) for p in grid
               for x, y in zip(model.probs_vec(p, a, a["temperature"]), model.probs_vec(p, b, b["temperature"])))


def _each_rps(params: Mapping[str, Any], data: Sequence[tuple[float, int]], idx: Sequence[int]) -> list[float]:
    """고정 계수로 본 회의별 RPS."""
    return [model.rps(model.probs_vec(data[i][0], params, params["temperature"]), data[i][1]) for i in idx]


def _shift_at(a: Mapping[str, Any], b: Mapping[str, Any], row: Mapping[str, Any]) -> float:
    """입력 구성이 다른 두 계수가 같은 날의 입력(row)에서 내는 확률의 최대 차이. 한쪽 입력을 만들 수 없으면 1(자동 승격하지 않게)."""
    xa, xb = _x(row, index_of(a)), _x(row, index_of(b))
    if xa is None or xb is None:
        return 1.0
    return max(abs(x - y) for x, y in zip(model.probs_vec(xa, a, a["temperature"]), model.probs_vec(xb, b, b["temperature"])))


def _rows_rps(params: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """고정 계수로 본 회의별 RPS. 입력은 그 계수의 지수 구성으로 만든다(모든 회의에서 만들 수 있어야 한다)."""
    idx = index_of(params)
    return [model.rps(model.probs_vec(_x(r, idx), params, params["temperature"]), int(r["y"])) for r in rows]  # type: ignore[arg-type]


def decide_bok(champion: Mapping[str, Any], previous: Optional[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
               today: str, *, challengers: Sequence[Mapping[str, Any]] = (),
               current: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """한국은행 모형의 챔피언/도전자 판정. rows 는 backtest.build_rows 결과.

    표본 외 구간은 현 모형이 적합에 쓰지 않은 회의(trained_through 뒤)다. 그 회의들에서 '그때까지의 자료로 다시 적합한 계수'
    (워크포워드)와 현 모형의 고정 계수를 견준다. 현 모형이 롤백으로 들어온 버전이면 롤백일 뒤 회의만 표본 외 구간으로 본다
    (되돌린 직후 같은 회의들로 다시 승격되지 않게).

    후보는 현 모형과 입력 구성이 같은 재적합 계수 하나와, challengers(도전자 등록부의 지수 구성)마다 하나씩이다. 모두 같은
    가드레일로 본다. 개선 폭과 t 값을 통과한 후보가 여럿이면 개선 폭이 가장 큰 것을 고른다. 입력 구성이 다른 후보의 확률 변화는
    같은 입력 격자로 잴 수 없어 지금 입력(current = backtest.input_row, 없으면 가장 최근 회의)에서 잰다.
    반환: {model, action(promote|hold|rollback), reason, champion, candidate, metrics}. metrics.challengers 에 등록 후보별 성적이 실린다."""
    used = sorted((r for r in rows if r.get("quality", 1.0) >= backtest.MIN_QUALITY), key=lambda r: r["meeting_date"])
    cp = champion["params"]
    c_idx = index_of(cp)
    out: dict[str, Any] = {"model": BOK_KEY, "action": "hold", "champion": champion["version"], "candidate": None,
                           "metrics": {"nTrain": len(used)}}
    if len(used) < BOK_MIN_TRAIN:
        return {**out, "reason": f"적합에 쓸 회의가 {len(used)}회로 {BOK_MIN_TRAIN}회보다 적다"}
    through = cp.get("trained_through")
    rolled = champion.get("promoted_on") if champion.get("status") == "rollback" else None
    floor = max((d for d in (through, rolled) if d), default=None)
    scope = f"{rolled} 에 되돌린 뒤 결과가 확정된 회의" if rolled else "현 모형이 보지 못한 회의"

    def judge(idx: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
        """후보 하나(입력 구성 idx)의 재적합 계수와 표본 외 성적. 두 모형의 입력을 모두 만들 수 있는 회의만 쓴다."""
        rws = [r for r in used if _x(r, c_idx) is not None and _x(r, idx) is not None]
        if len(rws) < BOK_MIN_TRAIN:
            return None
        data = [(_x(r, idx), int(r["y"])) for r in rws]
        cand = refit(data, rws[-1]["meeting_date"], today, index=idx)     # type: ignore[arg-type]
        wf = bok_walk_forward(data)                                        # type: ignore[arg-type]
        oos = [i for i in wf if floor is None or rws[i]["meeting_date"] > floor]
        champ_each, chal_each = _rows_rps(cp, [rws[i] for i in oos]), [model.rps(wf[i], data[i][1]) for i in oos]
        champ_rps, chal_rps = _mean(champ_each), _mean(chal_each)
        same = (idx or None) == (c_idx or None)
        return {"cand": cand, "same": same, "n": len(oos), "gain": 0.0 if not champ_rps else 1 - chal_rps / champ_rps,
                "t": t_stat([a - b for a, b in zip(champ_each, chal_each)]),
                "shift": prob_shift(cp, cand) if same else _shift_at(cp, cand, current if current is not None else rws[-1]),
                "champ_rps": champ_rps, "chal_rps": chal_rps, "wf_n": len(wf),
                "wf_rps": _mean([model.rps(q, data[i][1]) for i, q in wf.items()])}

    def numbers(j: Mapping[str, Any]) -> dict[str, Any]:
        return {"nOos": j["n"], "championRps": _r4(j["champ_rps"]), "challengerRps": _r4(j["chal_rps"]), "improvement": _r4(j["gain"]),
                "tStat": round(j["t"], 2), "probShift": _r4(j["shift"])}

    own = judge(c_idx)
    if own is None:
        return {**out, "reason": f"현 모형의 입력을 만들 수 있는 회의가 {BOK_MIN_TRAIN}회보다 적다(시장금리 값 없음)"}
    rivals = [j for j in (judge(dict(c)) for c in challengers if dict(c).get("id") != (c_idx or {}).get("id")) if j is not None]
    out["candidate"] = {"version": own["cand"]["model_version"], "params": own["cand"]}
    out["metrics"].update(numbers(own), walkForwardN=own["wf_n"], walkForwardRps=_r4(own["wf_rps"]))
    if rivals:
        out["metrics"]["challengers"] = [{"version": j["cand"]["model_version"], "index": j["cand"]["index"]["id"], **numbers(j),
                                          "walkForwardRps": _r4(j["wf_rps"])} for j in rivals]
    if own["n"] < BOK_MIN_OOS:
        wait = ". 그때까지 자동 승격하지 않는다" if rolled else ""
        return {**out, "reason": f"{scope}가 {own['n']}회로 {BOK_MIN_OOS}회보다 적다(금통위는 연 8회){wait}"}

    def good(j: Mapping[str, Any]) -> bool:
        return j["n"] >= BOK_MIN_OOS and j["gain"] >= BOK_MARGIN and j["t"] >= MIN_T

    passing = [j for j in [own] + rivals if good(j)]
    pick = max(passing, key=lambda j: j["gain"]) if passing else own
    if pick is not own:                 # 등록 후보가 골라졌다: 판정에 쓴 숫자를 그 후보의 것으로 바꾼다(walkForward* 는 현 구성 그대로 둔다)
        out["candidate"] = {"version": pick["cand"]["model_version"], "params": pick["cand"]}
        out["metrics"].update(numbers(pick), picked=pick["cand"]["index"]["id"])
    gain, t, shift = pick["gain"], pick["t"], pick["shift"]
    label = "" if pick["same"] else f" 등록 후보 {pick['cand']['index']['id']}:"
    where = "같은 입력의" if pick["same"] else "지금 입력에서"
    better = good(pick)
    if better and shift <= MAX_PROB_SHIFT:
        return {**out, "action": "promote",
                "reason": f"{scope} {pick['n']}회에서{label} 표본 외 RPS {gain:+.1%} 개선(t={t:.1f}), 가드레일 통과"}
    if previous is not None and champion.get("status") == "promoted" and valid_params(previous["params"]):
        p_idx = index_of(previous["params"])
        after = [r for r in used if r["meeting_date"] > champion["promoted_on"]                # 승격 뒤 회의: 두 버전 모두 표본 외
                 and _x(r, c_idx) is not None and _x(r, p_idx) is not None]
        now_each, prev_each = _rows_rps(cp, after), _rows_rps(previous["params"], after)
        now_rps, prev_rps = _mean(now_each), _mean(prev_each)
        back_t = t_stat([a - b for a, b in zip(now_each, prev_each)])
        if len(after) >= BOK_MIN_OOS and now_rps and prev_rps <= now_rps * (1 - BOK_MARGIN) and back_t >= MIN_T:
            return {**out, "action": "rollback", "candidate": {"version": previous["version"], "params": previous["params"]},
                    "metrics": {**out["metrics"], "afterPromotionN": len(after), "previousRps": _r4(prev_rps),
                                "currentRps": _r4(now_rps), "rollbackT": round(back_t, 2)},
                    "reason": f"승격 뒤 회의 {len(after)}회에서 이전 버전의 RPS 가 {1 - prev_rps / now_rps:+.1%} 낫다(t={back_t:.1f}). "
                              "이전 버전으로 되돌린다"}
    if better:
        return {**out, "reason": f"{label.strip()} 표본 외 RPS 는 {gain:+.1%} 낫지만 {where} 확률이 최대 {shift * 100:.0f}%p 바뀐다"
                                 f"(한도 {MAX_PROB_SHIFT * 100:.0f}%p). 자동 승격하지 않는다".strip()}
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
    every = store._all("SELECT target, COUNT(*) AS n, AVG(rps) AS rps, AVG(rps_nochange) AS nc, AVG(rps_uniform) AS un "
                       "FROM prediction_scores WHERE scored_on <= ? GROUP BY target ORDER BY target", (as_of,))
    rows = [r for r in every if not r["target"].startswith(TRACK_PREFIX)]     # 신호 출처별 병행 기록은 같은 회의의 중복 채점이라 따로 둔다
    by = {r["target"]: {"n": r["n"], "rps": _r4(r["rps"]), "rpsNoChange": _r4(r["nc"]), "rpsUniform": _r4(r["un"])} for r in rows}
    tracks = _track_rows(store._all("SELECT target, rps, detail FROM prediction_scores WHERE target LIKE ? AND scored_on <= ?",
                                    (TRACK_PREFIX + "%", as_of)))
    base = [r for r in rows if r["target"] != BOK_TARGET]
    n = sum(r["n"] for r in base)

    def avg(key: str) -> Optional[float]:
        return _r4(sum(r[key] * r["n"] for r in base) / n) if n else None

    return {"n": n + sum(r["n"] for r in rows if r["target"] == BOK_TARGET), "byTarget": by,
            "baseline": {"n": n, "rps": avg("rps"), "rpsNoChange": avg("nc"), "rpsUniform": avg("un")},
            "bok": by.get(BOK_TARGET, {"n": 0, "rps": None, "rpsNoChange": None, "rpsUniform": None}),
            "signalTracks": {name: {"n": sum(r["last"] for r in rows_), "rps": _r4(_mean([r["rps"] for r in rows_ if r["last"]]))}
                             for name, rows_ in tracks.items()}}


def cycle(db: str | Path, today: str, *, bok_rows: Optional[Sequence[Mapping[str, Any]]] = None,
          now: Optional[datetime] = None, challengers_path: Optional[Path] = None) -> dict[str, Any]:
    """하루 한 번 도는 주기: 채점 → 오늘 예측 기록 → 후보·챔피언/도전자 → 기록.

    같은 날 다시 부르면 아무것도 바꾸지 않고 적어 둔 결과를 돌려준다(skipped=True). 오늘 예측은 주기를 시작할 때의
    운영 버전으로 남기고, 승격은 다음 주기부터 쓰인다. 한 단계가 실패해도 나머지는 계속하고 실패는 errors 에 적는다.
    bok_rows 를 주면 backtest.build_rows 를 다시 돌리지 않는다(테스트용). challengers_path 는 도전자 등록부 파일이다(기본은
    macro/params/bok_challengers.json). 신호 출처별 병행 기록은 그날의 공식 예측이 저장된 뒤에 주기가 돌아야 남는다
    (일일 실행은 예측 → 주기 순서다)."""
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
                                        "trackScore": {"scored": 0, "pending": 0, "broken": 0},
                                        "record": {"recorded": 0, "stale": []},
                                        "tracks": {"recorded": 0, "rules": 0, "llm": 0, "skipped": 0}}
    for name, work in (("score", lambda: score_due(store, obs, today)), ("bok", lambda: score_bok(store, db, obs, docs, today)),
                       ("trackScore", lambda: score_signal_tracks(store, obs, today)),
                       ("record", lambda: record_predictions(store, obs, today, configs, stamp)),
                       ("tracks", lambda: record_signal_tracks(store, db, today, stamp))):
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
        rivals = registered_challengers(challengers_path)
        current = backtest.input_row(obs, today) if rivals else None       # 입력 구성이 다른 후보의 확률 변화는 오늘 입력에서 잰다
        decisions.append(_apply(store, decide_bok(store.active(BOK_KEY), previous_version(store, BOK_KEY), rows, today,  # type: ignore[arg-type]
                                                  challengers=rivals, current=current), today, stamp))
    except Exception as e:
        errors.append(f"{BOK_KEY}: {type(e).__name__}")
    live = _live(store, today)
    scored = steps["score"]["scored"] + steps["bok"]["scored"]
    store.add_log(today, stamp, steps["record"]["recorded"], scored, live["n"], {
        "recorded": steps["record"]["recorded"], "stale": steps["record"]["stale"], "scored": scored,
        "waiting": steps["score"]["waiting"], "broken": steps["score"]["broken"] + steps["bok"]["broken"],
        "bokPending": steps["bok"]["pending"], "live": live, "decisions": decisions, "errors": errors,
        "signalTracks": {"recorded": steps["tracks"]["recorded"], "rules": steps["tracks"]["rules"], "llm": steps["tracks"]["llm"],
                         "skipped": steps["tracks"]["skipped"], "scored": steps["trackScore"]["scored"],
                         "pending": steps["trackScore"]["pending"], "broken": steps["trackScore"]["broken"]}})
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
    out = {**{k: float(params[k]) for k in _PARAM_KEYS}, "model_version": str(rows[0]["version"])}
    idx = index_of(params)          # 결합 모형이 승격돼 있으면 입력 지수 구성도 함께 준다(forecast.model_input 이 쓴다)
    return {**out, "index": idx} if idx else out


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


def signal_tracks_view(db: str | Path, as_of: str) -> dict[str, Any]:
    """신호 출처별(규칙·LLM) 병행 기록의 누적 성적. 기록·채점이 없으면 건수 0 으로 돌려준다.
    scored 는 출처마다 회의 전 마지막 기록의 성적, paired 는 같은 날 두 출처가 모두 남긴 한 쌍끼리의 비교다."""
    like = TRACK_PREFIX + "%"
    name_of = {target: name for name, target in TRACKS.items()}
    made = {name_of[r["target"]]: r for r in _read(
        db, "SELECT target, COUNT(*) AS n, MIN(made_on) AS first, MAX(made_on) AS last FROM predictions "
            "WHERE target LIKE ? AND made_on <= ? GROUP BY target", (like, as_of)) if r["target"] in name_of}
    scores = _track_rows(_read(db, "SELECT target, due_on, made_on, outcome, rps, brier, detail FROM prediction_scores "
                                   "WHERE target LIKE ? AND scored_on <= ? ORDER BY due_on, made_on", (like, as_of)))

    def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"n": len(rows), "rps": _r4(_mean([r["rps"] for r in rows])), "brier": _r4(_mean([r["brier"] for r in rows])),
                "hits": sum(r["hit"] for r in rows)}

    llm = {(r["due_on"], r["made_on"]): r for r in scores["llm"] if r["paired"]}
    pairs = [(r, llm[(r["due_on"], r["made_on"])]) for r in scores["rules"] if r["paired"] and (r["due_on"], r["made_on"]) in llm]
    a, b = _mean([x["rps"] for x, _ in pairs]), _mean([y["rps"] for _, y in pairs])
    return {
        "targets": dict(TRACKS),
        "recorded": {name: {"n": made[name]["n"], "first": made[name]["first"], "last": made[name]["last"]} if name in made
                     else {"n": 0, "first": None, "last": None} for name in TRACKS},
        "scored": {name: summary([r for r in rows if r["last"]]) for name, rows in scores.items()},
        # paired: 같은 회의, 같은 기준일의 두 기록이 모두 채점된 쌍. rpsDiff = LLM − 규칙(음수면 LLM 신호가 나았다)
        "paired": {"n": len(pairs), "rulesRps": _r4(a), "llmRps": _r4(b), "rpsDiff": _r4(None if a is None or b is None else b - a),
                   "meetings": [{"meeting": x["due_on"], "madeOn": x["made_on"], "outcome": x["outcome"],
                                 "rulesRps": _r4(x["rps"]), "llmRps": _r4(y["rps"])} for x, y in pairs]},
        "note": TRACK_NOTE,
    }


def challengers_view(last_decision: Optional[Mapping[str, Any]], path: Optional[Path] = None) -> list[dict[str, Any]]:
    """도전자 등록부의 후보와 최근 주기의 판정 숫자(등록부가 없으면 빈 목록)."""
    try:
        entries = json.loads(Path(path or CHALLENGERS_PATH).read_text(encoding="utf-8"))["challengers"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    judged = {c["index"]: c for c in ((last_decision or {}).get("metrics") or {}).get("challengers", [])}
    return [{"id": e.get("id"), "registeredOn": e.get("registered_on"), "formula": e.get("formula"), "prereg": e.get("prereg"),
             "evidence": e.get("evidence"), "known": e.get("id") in forecast.INDEX_SPECS, "lastJudged": judged.get(e.get("id")),
             "note": e.get("note")} for e in entries if isinstance(e, Mapping)]


_VERSION_NAME = re.compile(r"baseline:[A-Za-z0-9_]+@(all|w\d+)(?:-(dir_recent|dir))?")
_COND_KO = {"": "조건 없음", "dir": "직전 변경 방향 조건", "dir_recent": f"직전 변경 방향·경과 기간({baselines.RECENT_DAYS}일) 조건"}


def readable(text: Any) -> Any:
    """판정 사유 문장 속 내부 이름을 읽는 말로 바꾼다(화면용. learning_log·model_versions 에 저장된 문장은 그대로 둔다).

    기준선 설정 이름(baseline:BOK@all-dir_recent)은 '전체 기간·직전 변경 방향·경과 기간 조건' 꼴로,
    등록 후보 이름(combined_msb91@v1)은 그 후보가 쓰는 시장금리 지표 이름으로 푼다. 문자열이 아니면 그대로 돌려준다."""
    if not isinstance(text, str):
        return text

    def swap(m: re.Match[str]) -> str:
        window = "전체 기간" if m.group(1) == "all" else f"최근 {int(m.group(1)[1:])}일"
        return f"'{window}·{_COND_KO[m.group(2) or '']}' 설정"

    out = _VERSION_NAME.sub(swap, text).replace("' 설정 의 ", "' 설정의 ")
    for spec_id, spec in forecast.INDEX_SPECS.items():
        if spec_id in out:
            ind = catalog.load().get(str(spec.get("indicator")))
            out = out.replace(spec_id, f"'규칙 신호 + {ind.name if ind else '시장금리'} 스프레드' 결합 모형")
    return out


def build_learning(db: str | Path, as_of: str, *, challengers_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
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
        promotions += [{"model": key, "name": name, "date": r["promoted_on"], "version": r["version"], "reason": readable(r["reason"])} for r in ups]
        d = decided.get(key)
        models.append({"key": key, "name": name, "version": rows[-1]["version"], "status": rows[-1]["status"],
                       "since": rows[-1]["promoted_on"], "versions": len(rows), "promotions": len(ups),
                       "rollbacks": sum(r["status"] == "rollback" for r in rows),
                       "lastDecision": d and {"date": last["cycle_date"], "action": d["action"], "reason": readable(d["reason"]),
                                              "candidate": d["candidate"] and d["candidate"]["version"], "metrics": d["metrics"]}})
    trend = []
    for lg in reversed(logs):
        wf = {d["model"]: d["metrics"] for d in lg["detail"]["decisions"]}
        base_wf = [m["walkForward"]["rps"] for k, m in wf.items() if k != BOK_KEY and m.get("walkForward")]
        trend.append({"date": lg["cycle_date"], "recorded": lg["recorded"], "scored": lg["scored"], "totalScored": lg["total_scored"],
                      "liveRps": lg["detail"]["live"]["baseline"]["rps"], "liveRpsNoChange": lg["detail"]["live"]["baseline"]["rpsNoChange"],
                      "bokLiveRps": lg["detail"]["live"]["bok"]["rps"], "bokWalkForwardRps": wf.get(BOK_KEY, {}).get("walkForwardRps"),
                      "baselineWalkForwardRps": _r4(_mean(base_wf))})
    # 신호 출처별 병행 기록은 회의 전 마지막 것만 채점하므로 '채점을 기다리는 예측' 수에 넣지 않는다
    waiting = _read(db, "SELECT MIN(p.due_on) AS due, COUNT(*) AS n FROM predictions p LEFT JOIN prediction_scores s "
                        "ON s.pred_id = p.pred_id WHERE s.pred_id IS NULL AND p.made_on <= ? AND p.target NOT LIKE ?",
                    (as_of, TRACK_PREFIX + "%"))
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
        "signalTracks": signal_tracks_view(db, as_of),
        "challengers": challengers_view(decided.get(BOK_KEY), challengers_path),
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
    ap.add_argument("--register", default=None, metavar="SPEC",
                    help="사전 등록한 평가를 통과한 지수 구성을 도전자 등록부에 올린다(예: combined_msb91@v1). 운영 계수는 바꾸지 않는다")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    db, today = Path(args.db) if args.db else default_db(), args.date or datetime.now(KST).date().isoformat()
    if args.register:
        try:
            entry = register_challenger(args.register, today)
        except ValueError as e:
            print(f"등록하지 않았다: {e}")
            return 2
        print(f"도전자 등록부에 있다: {entry['id']} (등록일 {entry['registered_on']}). 운영 계수는 그대로다")
        return 0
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
