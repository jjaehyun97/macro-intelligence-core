"""산업·직업군 지표 수집 보조: 연간 ECOS 통계 수집기와 묶음 수집 명령.

`collect.fetch_ecos` 는 일·월·분기만 다룬다. 가계금융복지조사처럼 연 1회 나오는 ECOS 통계를 받으려고
연간 수집기(`fetch_ecos_annual`)와, 기존 ECOS 수집기에 연간 처리를 덧붙이는 `with_annual` 을 둔다.
카탈로그의 code 만 주소에 들어가고 사용자 입력은 쓰지 않는다. 기록에 남는 주소에는 인증키 대신 {KEY} 가 들어간다.

    python -m macro.sectorsources --check                # 산업·직업군 지표를 한 번씩 조회만 한다(저장 안 함)
    python -m macro.sectorsources --start 2015-01-01     # 과거 백필
    python -m macro.sectorsources                        # 최근 구간만 갱신
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional

from . import ingest
from .catalog import Indicator

KEYED_CHUNK = 900          # 인증키 사용 시 요청당 행 수 여유(collect.KEYED_CHUNK 와 같은 값)
Fetch = Callable[..., list[dict[str, Any]]]


def fetch_ecos_annual(ind: Indicator, start: date, end: date, *, rows_fn: Callable[..., list] = ingest.ecos_rows,
                      key_fn: Callable[[], str] = ingest.ecos_key) -> list[dict[str, Any]]:
    """연간 ECOS 계열. period 는 'YYYY'. 샘플 키면 10년씩 잘라 요청한다."""
    stat, item = ind.code.split("/", 1)
    chunk = ingest.SAMPLE_MAX_ROWS if key_fn() == ingest.SAMPLE_KEY else KEYED_CHUNK
    seen: dict[str, float] = {}
    items: set[str] = set()
    year = start.year
    while year <= end.year:
        stop = min(end.year, year + chunk - 1)
        for r in rows_fn(stat, "A", str(year), str(stop), item):
            period = str(r.get("time") or "")
            if len(period) != 4 or not period.isdigit():
                continue                                   # 연간이 아닌 행이 섞이면 버린다
            items.add(r.get("item") or "")
            seen[period] = r["value"]
        year = stop + 1
    if len(items) > 1:
        raise ingest.IngestError(f"{ind.id}: 항목 코드가 하나의 계열을 가리키지 않는다({len(items)}개)")
    url = ingest.ecos_url(stat, "A", "{START}", "{END}", item)
    return [{"period": p, "value": v, "source_url": url} for p, v in sorted(seen.items())]


def with_annual(fetch_ecos: Fetch, annual: Optional[Fetch] = None) -> Fetch:
    """기존 ECOS 수집기에 연간(cycle=A) 처리를 덧붙인다. 일·월·분기는 원래 수집기로 넘긴다."""
    def fetch(ind: Indicator, start: date, end: date, **kw: Any) -> list[dict[str, Any]]:
        if ind.cycle == "A":
            return (annual or fetch_ecos_annual)(ind, start, end)
        return fetch_ecos(ind, start, end, **kw)
    return fetch


def main(argv: Optional[list[str]] = None) -> int:
    from . import catalog, collect, sectors          # collect 가 이 모듈을 가져와도 순환하지 않게 여기서 가져온다
    from .store import ObservationStore

    ap = argparse.ArgumentParser(description="산업·직업군 지표 수집(sectors 묶음 때문에 추가한 지표만)")
    ap.add_argument("--start", type=date.fromisoformat, default=None, help="백필 시작일(없으면 최근 구간만)")
    ap.add_argument("--check", action="store_true", help="조회만 하고 저장하지 않는다")
    ap.add_argument("--db", default=str(collect.DB_PATH))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    today = datetime.now(timezone(timedelta(hours=9))).date()
    fetchers = {**collect.FETCHERS, "ecos": with_annual(collect.fetch_ecos)}
    cat = catalog.load()
    ids = [i for i in sectors.indicator_ids(own_only=True) if i in cat and cat[i].active]
    emit = lambda s: print(s, flush=True)  # noqa: E731
    if args.check:
        res = []
        for i in ids:
            ind = cat[i]
            span = {"D": 9, "M": 240, "Q": 500, "A": 1500}[ind.cycle]
            try:
                rows = fetchers[ind.source](ind, today - timedelta(days=span), today)
                one = {"id": i, "ok": bool(rows), "error": None if rows else "데이터 없음"}
                emit(f"{'ok  ' if rows else 'FAIL'} {i:22} last={rows[-1]['period'] if rows else None} "
                     f"value={rows[-1]['value'] if rows else None} {ind.unit}")
            except Exception as e:  # 한 지표의 실패가 점검을 멈추지 않게 한다
                one = {"id": i, "ok": False, "error": str(e) if isinstance(e, ingest.IngestError) else type(e).__name__}
                emit(f"FAIL {i:22} {one['error']}")
            res.append(one)
    else:
        res = collect.run(ObservationStore(args.db), start=args.start, today=today, only=set(ids), fetchers=fetchers,
                          log=emit)
    bad = [r["id"] for r in res if not r["ok"]]
    emit(f"완료: {len(res) - len(bad)}/{len(res)} 성공" + (f", 실패 {bad}" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
