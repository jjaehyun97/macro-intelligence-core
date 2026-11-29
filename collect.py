"""카탈로그 지표 수집 -> ObservationStore 저장 (tasks 2.2~2.5c).

    python -m macro.collect --start 2021-01-01          # 과거 백필
    python -m macro.collect                              # 최근 구간만 갱신(일일 실행)
    python -m macro.collect --check                      # 지표별로 한 번씩 조회만 해 본다(저장 안 함)
    python -m macro.collect --check --only KR_MSB91,VIX  # 고른 지표만 조회해 본다
    python -m macro.collect --cycle D --days 7           # 일(D) 주기 지표만, 최근 7일 구간으로(매시 수집용)
    python -m macro.collect --cycle D --days 7 --skip-source bis,ecb   # 하루 한 번만 바뀌는 소스는 빼고

vintage 규칙
- 일일 실행: 처음 본 값의 vintage 는 오늘이다.
- 백필: 과거 값은 "period 종료일 + lag_days"(추정 발표일)를 vintage 로 쓰고 source 에
  `:revised_fallback` 을 붙인다. ECOS·FRED 공개 경로는 최초 발표치가 아니라 현재 수정치를
  돌려주기 때문이다(요구사항 1.3, tasks 2.4a).
- 전망 계열(카탈로그 code 가 `forecast:` 로 시작): 아직 시작하지 않은 기간의 값은 `<지표 ID>:forecast`
  이름으로 따로 저장하고 vintage 는 언제나 조회일이다. 전망이 바뀌면 판(版)이 쌓인다.
지표 하나가 실패해도 나머지는 계속 수집한다.
"""
from __future__ import annotations

import argparse
import calendar
import dataclasses
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import requests

from . import catalog, extsources, ingest, integrations, sectorsources
from .catalog import Indicator
from .store import ObservationStore

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "macro.sqlite3"
KEYED_CHUNK = 900          # 인증키 사용 시 요청당 행 수 여유
RECENT = {"D": 14, "M": 150, "Q": 400, "A": 1100}   # 일일 실행 때 다시 보는 구간(일)
FORECAST_MARK = "forecast:"   # 카탈로그 code 앞에 붙이면 전망 계열이다(IMF·OECD·World Bank 전망처럼 미래 기간이 있는 계열)
FORECAST_SUFFIX = ":forecast"  # 미래 기간의 값은 observations 에 이 꼬리를 붙인 이름으로 저장한다
FORECAST_YEARS = 2             # 올해 뒤로 몇 해까지의 전망을 받는가
Fetch = Callable[[Indicator, date, date], list[dict[str, Any]]]


# ── period 표기: D=YYYY-MM-DD, M=YYYY-MM, Q=YYYYQn, A=YYYY
def period_end(period: str) -> date:
    if len(period) == 4:
        return date(int(period), 12, 31)
    if "Q" in period:
        y, q = int(period[:4]), int(period[5])
        return date(y, q * 3, calendar.monthrange(y, q * 3)[1])
    if len(period) == 7:
        y, m = int(period[:4]), int(period[5:])
        return date(y, m, calendar.monthrange(y, m)[1])
    return date.fromisoformat(period)


def period_start(period: str) -> date:
    if len(period) == 4:
        return date(int(period), 1, 1)
    if "Q" in period:
        return date(int(period[:4]), int(period[5]) * 3 - 2, 1)
    if len(period) == 7:
        return date(int(period[:4]), int(period[5:]), 1)
    return date.fromisoformat(period)


# ── 전망 계열: 일반 지표와 같은 이름으로 미래 기간을 저장하면 "최신 값"을 읽는 화면에 미래 연도가 섞여 나온다.
#    그래서 아직 시작하지 않은 기간은 다른 이름(forecast_key)으로 저장한다. 올해까지의 값은 일반 지표처럼 저장한다.
def is_forecast(ind: Indicator) -> bool:
    return ind.code.startswith(FORECAST_MARK)


def forecast_key(indicator_id: str) -> str:
    """전망값을 읽을 때 쓰는 이름. `store.get_as_of(forecast_key("KR_GDP_FCST_OECD"), as_of)` -> 대상 연도별 최신 판."""
    return indicator_id + FORECAST_SUFFIX


def fetch_rows(ind: Indicator, start: date, today: date, fetchers: dict[str, Fetch]) -> list[dict[str, Any]]:
    """소스에 맞는 수집기를 부른다. 전망 계열은 표시를 뗀 code 로, FORECAST_YEARS 년 뒤 연말까지 받는다."""
    if not is_forecast(ind):
        return fetchers[ind.source](ind, start, today)
    plain = dataclasses.replace(ind, code=ind.code[len(FORECAST_MARK):])
    return fetchers[ind.source](plain, start, date(today.year + FORECAST_YEARS, 12, 31))


def _ecos_time(cycle: str, d: date) -> str:
    if cycle == "D":
        return d.strftime("%Y%m%d")
    if cycle == "M":
        return d.strftime("%Y%m")
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def _ecos_period(cycle: str, t: str) -> str:
    if cycle == "D":
        return f"{t[:4]}-{t[4:6]}-{t[6:]}"
    if cycle == "M":
        return f"{t[:4]}-{t[4:]}"
    return t


def windows(cycle: str, start: date, end: date, rows: int) -> Iterator[tuple[date, date]]:
    """요청당 최대 rows 개가 되도록 [start, end] 를 자른다."""
    span = {"D": rows, "M": rows * 30, "Q": rows * 91, "A": rows * 365}[cycle] - 1
    cur = start
    while cur <= end:
        stop = min(end, cur + timedelta(days=span))
        yield cur, stop
        cur = stop + timedelta(days=1)


def fetch_ecos(ind: Indicator, start: date, end: date, *, rows_fn: Callable[..., list] = ingest.ecos_rows,
               key_fn: Callable[[], str] = ingest.ecos_key) -> list[dict[str, Any]]:
    stat, item = ind.code.split("/", 1)
    chunk = ingest.SAMPLE_MAX_ROWS if key_fn() == ingest.SAMPLE_KEY else KEYED_CHUNK
    seen: dict[str, float] = {}
    items: set[str] = set()
    for a, b in windows(ind.cycle, start, end, chunk):
        for r in rows_fn(stat, ind.cycle, _ecos_time(ind.cycle, a), _ecos_time(ind.cycle, b), item):
            items.add(r.get("item") or "")
            seen[_ecos_period(ind.cycle, r["time"])] = r["value"]
    if len(items) > 1:
        raise ingest.IngestError(f"{ind.id}: 항목 코드가 하나의 계열을 가리키지 않는다({len(items)}개)")
    url = ingest.ecos_url(stat, ind.cycle, "{START}", "{END}", item)
    return [{"period": p, "value": v, "source_url": url} for p, v in sorted(seen.items())]


def fetch_fred(ind: Indicator, start: date, end: date, *, rows_fn: Callable[..., list] = ingest.fred_rows) -> list[dict]:
    # FRED 는 시작일이 그 계열의 마지막 관측일보다 뒤면 구간을 무시하고 전체 이력을 돌려준다(주간 발표 계열에서 실제로 일어난다).
    # 요청한 구간 밖의 행은 버린다. 그러지 않으면 과거 값 전체가 오늘 날짜 vintage 로 쌓인다.
    width = 10 if ind.cycle == "D" else 7
    lo, hi = start.isoformat()[:width], end.isoformat()
    out = []
    for r in rows_fn(ind.code, start.isoformat()):
        if r["time"] > hi or r["time"][:width] < lo:
            continue
        out.append({"period": r["time"] if ind.cycle == "D" else r["time"][:7], "value": r["value"],
                    "source_url": f"{ingest.FRED_CSV}?id={ind.code}"})
    return out


def _json(url: str, http: Callable[..., Any]) -> Any:
    try:
        resp = http(url, timeout=20, headers={"User-Agent": "macro-intelligence/0.1"})
    except requests.RequestException as e:
        raise ingest.IngestError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise ingest.IngestError(f"요청 실패(HTTP {resp.status_code})")
    return resp.json()


def fetch_upbit(ind: Indicator, start: date, end: date, *, http: Callable[..., Any] = requests.get) -> list[dict]:
    """일봉 종가(UTC 기준). 한 번에 최근 200일까지."""
    url = f"https://api.upbit.com/v1/candles/days?market={ind.code}&count=200"
    rows = [{"period": c["candle_date_time_utc"][:10], "value": float(c["trade_price"]), "source_url": url}
            for c in _json(url, http)]
    return sorted((r for r in rows if start.isoformat() <= r["period"] <= end.isoformat()), key=lambda r: r["period"])


def fetch_coinbase(ind: Indicator, start: date, end: date, *, http: Callable[..., Any] = requests.get) -> list[dict]:
    """일봉 종가(UTC 기준). 한 번에 최근 300일까지."""
    url = f"https://api.exchange.coinbase.com/products/{ind.code}/candles?granularity=86400"
    rows = [{"period": datetime.fromtimestamp(c[0], timezone.utc).date().isoformat(), "value": float(c[4]),
             "source_url": url} for c in _json(url, http)]
    return sorted((r for r in rows if start.isoformat() <= r["period"] <= end.isoformat()), key=lambda r: r["period"])


# ECOS 는 일·월·분기를 fetch_ecos 가, 연간(가계금융복지조사 등)을 sectorsources.fetch_ecos_annual 이 받는다.
FETCHERS: dict[str, Fetch] = {"ecos": sectorsources.with_annual(fetch_ecos), "fred": fetch_fred, "upbit": fetch_upbit,
                              "coinbase": fetch_coinbase, **extsources.FETCHERS}


def vintage_for(ind: Indicator, period: str, today: date, *, backfill: bool) -> tuple[str, bool]:
    """(vintage, revised_fallback). 오늘 장중 값처럼 아직 확정되지 않은 period 는 호출 쪽에서 걸러낸다."""
    if not backfill:
        return today.isoformat(), False
    est = period_end(period) + timedelta(days=ind.lag_days)
    return min(est, today).isoformat(), True


def collect_one(store: ObservationStore, ind: Indicator, start: date, today: date, *, backfill: bool,
                fetchers: Optional[dict[str, Fetch]] = None, now: Optional[datetime] = None) -> dict[str, Any]:
    """지표 하나 수집. 예외를 올리지 않고 요약을 돌려준다."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    forecast = is_forecast(ind)
    try:
        rows = fetch_rows(ind, start, today, fetchers or FETCHERS)
    except KeyError:
        return {"id": ind.id, "ok": False, "added": 0, "rows": 0, "last": None, "error": f"수집기 없음: {ind.source}"}
    except Exception as e:  # 한 지표의 실패가 전체를 멈추지 않게 한다
        return {"id": ind.id, "ok": False, "added": 0, "rows": 0, "last": None,
                "error": str(e) if isinstance(e, ingest.IngestError) else type(e).__name__}
    added = 0
    for r in rows:
        if ind.cycle == "D" and ind.source in ("upbit", "coinbase", "binance", "gdelt") and r["period"] >= today.isoformat():
            continue  # 진행 중인 일봉·당일 기사 집계는 값이 계속 바뀐다
        ahead = forecast and period_start(r["period"]) > today      # 아직 시작하지 않은 기간의 전망: 판은 조회일로 쌓는다
        vintage, fallback = (today.isoformat(), False) if ahead else vintage_for(ind, r["period"], today, backfill=backfill)
        try:
            added += store.add({"indicator": forecast_key(ind.id) if ahead else ind.id, "period": r["period"],
                                "vintage": vintage, "value": r["value"],
                                "unit": ind.unit, "release_date": vintage, "retrieved_at": stamp,
                                "source": ind.source + (":revised_fallback" if fallback else ""),
                                "source_url": r.get("source_url")})
        except (ValueError, sqlite3.IntegrityError):
            continue  # 이미 더 새로운 vintage 가 있는 period 를 백필이 다시 만났거나, 동시에 도는 다른 수집이 같은 값을 방금 넣었다
        except sqlite3.OperationalError as e:      # 저장소가 잠겼다(동시 쓰기). 이 지표만 실패로 남기고 다음 실행에서 다시 받는다
            return {"id": ind.id, "ok": False, "added": added, "rows": len(rows), "last": None,
                    "error": f"저장 실패({type(e).__name__})"}
    return {"id": ind.id, "ok": True, "added": added, "rows": len(rows),
            "last": rows[-1]["period"] if rows else None, "error": None if rows else "데이터 없음"}


def trigger_airbyte(connection_id: Optional[str]) -> dict[str, Any]:
    """Airbyte 동기화를 비차단으로 깨운다. 실패해도 직접 수집은 그대로 진행한다(요구사항 36.1, 36.8)."""
    if not connection_id:
        return {"tool": "airbyte", "ok": False, "error": "AIRBYTE_CONNECTION_ID 미설정 -> 직접 수집"}
    res = integrations.call("airbyte", lambda: integrations.load_client("airbyte").trigger_sync(connection_id))
    return {"tool": "airbyte", "ok": res.ok, "error": res.error}


def run(store: ObservationStore, *, start: Optional[date], today: date, only: Optional[set[str]] = None,
        fetchers: Optional[dict[str, Fetch]] = None, log: Callable[[str], None] = lambda s: None,
        cycles: Optional[set[str]] = None, recent_days: Optional[int] = None,
        skip_sources: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """cycles 를 주면 그 주기(D·M·Q·A)의 지표만 수집한다. recent_days 는 start 가 없을 때 다시 보는 구간(일)을
    주기별 기본값(RECENT) 대신 쓴다. skip_sources 에 든 소스의 지표는 건너뛴다. 셋 다 자주 도는 수집이 요청 수를 줄이려고 쓴다."""
    out = []
    for ind in catalog.active():
        if (only and ind.id not in only) or (cycles and ind.cycle not in cycles) or (skip_sources and ind.source in skip_sources):
            continue
        begin = start or today - timedelta(days=recent_days or RECENT[ind.cycle])
        res = collect_one(store, ind, begin, today, backfill=start is not None, fetchers=fetchers)
        log(f"{'ok  ' if res['ok'] else 'FAIL'} {ind.id:22} rows={res['rows']:<5} added={res['added']:<5} "
            f"last={res['last']} {res['error'] or ''}")
        out.append(res)
    return out


def check(today: date, *, fetchers: Optional[dict[str, Fetch]] = None,
          log: Callable[[str], None] = lambda s: None, only: Optional[set[str]] = None) -> list[dict[str, Any]]:
    """지표별로 최근 구간을 한 번 조회해 확보 가능 여부만 본다(저장하지 않는다). only 를 주면 그 지표만 본다."""
    out = []
    for ind in catalog.load().values():
        if only and ind.id not in only:
            continue
        if not ind.active:
            res = {"id": ind.id, "ok": False, "rows": 0, "last": None, "value": None, "error": "planned(소스 미확보)"}
        else:
            span = {"D": 9, "M": 240, "Q": 500, "A": 1500}[ind.cycle]
            try:
                rows = fetch_rows(ind, today - timedelta(days=span), today, fetchers or FETCHERS)
                res = {"id": ind.id, "ok": bool(rows), "rows": len(rows), "last": rows[-1]["period"] if rows else None,
                       "value": rows[-1]["value"] if rows else None, "error": None if rows else "데이터 없음"}
            except Exception as e:
                res = {"id": ind.id, "ok": False, "rows": 0, "last": None, "value": None,
                       "error": str(e) if isinstance(e, ingest.IngestError) else type(e).__name__}
        log(f"{'ok  ' if res['ok'] else 'FAIL'} {ind.id:22} {ind.source:8} last={res['last']} value={res['value']} "
            f"{res['error'] or ''}")
        out.append(res)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    import os
    ap = argparse.ArgumentParser(description="카탈로그 지표 수집")
    ap.add_argument("--start", type=date.fromisoformat, default=None, help="백필 시작일(없으면 최근 구간만)")
    ap.add_argument("--only", default=None, help="쉼표로 구분한 지표 ID")
    ap.add_argument("--check", action="store_true", help="조회만 하고 저장하지 않는다")
    ap.add_argument("--cycle", default=None, help="쉼표로 구분한 주기(D,M,Q,A). 주면 그 주기의 지표만 수집한다")
    ap.add_argument("--days", type=int, default=None, help="--start 없이 돌 때 다시 보는 구간(일). 없으면 주기별 기본값")
    ap.add_argument("--skip-source", default=None, help="쉼표로 구분한 소스 이름. 그 소스의 지표는 건너뛴다")
    ap.add_argument("--db", default=str(DB_PATH))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cycles = {c.strip().upper() for c in args.cycle.split(",")} if args.cycle else None
    if cycles and not cycles <= set(RECENT):
        ap.error(f"--cycle 은 {','.join(RECENT)} 중에서 고른다")
    if args.days is not None and args.days < 1:
        ap.error("--days 는 1 이상이다")
    skip = {s.strip().lower() for s in args.skip_source.split(",")} if args.skip_source else None
    if skip and not skip <= set(catalog.SOURCES):
        ap.error(f"--skip-source 는 {','.join(catalog.SOURCES)} 중에서 고른다")
    only = set(args.only.split(",")) if args.only else None
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    today = datetime.now(timezone(timedelta(hours=9))).date()
    emit = lambda s: print(s, flush=True)  # noqa: E731
    if args.check:
        res = check(today, log=emit, only=only)
    else:
        if not cycles:          # 주기를 고른 가벼운 수집은 Airbyte 동기화(크레딧 사용)를 깨우지 않는다
            emit(f"airbyte: {trigger_airbyte(os.getenv('AIRBYTE_CONNECTION_ID'))}")
        res = run(ObservationStore(args.db), start=args.start, today=today, only=only, log=emit, cycles=cycles,
                  recent_days=args.days, skip_sources=skip)
    bad = [r["id"] for r in res if not r["ok"]]
    emit(f"완료: {len(res) - len(bad)}/{len(res)} 성공" + (f", 실패 {bad}" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
