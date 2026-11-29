"""웹용 정적 스냅샷 내보내기 (tasks 9.1).

    python -m macro.export --out macro-intelligence-demo/public/data/dashboard-KR.json

`/v1/dashboard/KR` 과 같은 내용을 JSON 파일로 쓴다. API 서버가 아직 배포되지 않았거나 죽어 있어도
웹이 이 파일로 실데이터를 보여 줄 수 있다. 예측이 없으면 파일을 쓰지 않는다(빈 화면 방지).
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from . import meetings, newsfeed, pipeline, policyfeed, views
from .store import ObservationStore

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
BACKTEST_PATH = ROOT / "data" / "backtest" / "backtest_BOK.json"
KST = timezone(timedelta(hours=9))
STALE_DAYS = 3


def _real(db_path: str | Path, today: str) -> Optional[dict[str, Any]]:
    """실데이터 묶음 + 저장된 진단 + 자기개선 요약(API 의 real 과 같은 키). 만들 수 없으면 None."""
    from . import diagnosis, learning, realviews
    try:
        dates = [m["meeting_date"] for m in meetings.DocStore(db_path).meetings(end=today)]
        real = realviews.build(ObservationStore(db_path), today, dates, configs=learning.active_configs(db_path))
        try:
            learn = learning.build_learning(db_path, today)
        except Exception:               # 요약을 못 만들어도 나머지 묶음은 그대로 쓴다
            learn = None
        return {**real, "diagnosis": diagnosis.DiagnosisStore(db_path).latest(today), "learning": learn}
    except (sqlite3.Error, ValueError, KeyError):
        return None


def build(db_path: str | Path, *, backtest_path: str | Path = BACKTEST_PATH, today: Optional[str] = None) -> Optional[dict[str, Any]]:
    """최신 예측으로 대시보드 묶음을 만든다. 예측이 없으면 None."""
    recs = pipeline.latest_records(db_path, limit=1)
    if not recs:
        return None
    rec = recs[0]
    today = today or datetime.now(KST).date().isoformat()
    cut = (datetime.fromisoformat(rec["inputs_vintage"]) - timedelta(days=6)).date().isoformat()
    older = pipeline.latest_records(db_path, limit=1, before=cut)
    prev = pipeline.latest_records(db_path, limit=1, before=rec["inputs_vintage"])
    start = (datetime.fromisoformat(today) - timedelta(days=45)).date().isoformat()
    out = views.dashboard(rec, obs=ObservationStore(db_path), week_ago=older[0] if older else None,
                          alerts=pipeline.alerts(rec, prev[0] if prev else None),
                          backtest=views.load_backtest(Path(backtest_path)),
                          docs=meetings.DocStore(db_path), news=newsfeed.NewsStore(db_path).items(start=start), today=today,
                          policies=policyfeed.PolicyStore(db_path).items(
                              start=(datetime.fromisoformat(today) - timedelta(days=60)).date().isoformat()),
                          real=_real(db_path, today))
    limit = (datetime.fromisoformat(today) - timedelta(days=STALE_DAYS)).date().isoformat()
    return {**out, "stale": rec["inputs_vintage"] < limit}


def write(payload: dict[str, Any], out_path: str | Path) -> Path:
    """임시 파일에 쓴 뒤 바꿔치기해, 읽는 쪽이 반쯤 쓰인 파일을 보지 않게 한다."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)
    return path


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="웹용 정적 스냅샷 내보내기")
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    payload = build(args.db)
    if payload is None:
        print("중단: 저장된 예측이 없다(먼저 python -m macro.pipeline 실행)")
        return 2
    path = write(payload, args.out)
    print(f"저장: {path} (vintage {payload['asOf']['vintage']}, stale={payload['stale']}, "
          f"백테스트 {'포함' if payload['backtest'] else '없음'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
