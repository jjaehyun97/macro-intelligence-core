"""실제 정책 발표 수집: 정부·중앙은행의 공식 보도자료 RSS -> 제목·링크·발표일 저장 -> 분야별 목록.

    python -m macro.policyfeed            # 수집해서 저장
    python -m macro.policyfeed --check    # 저장하지 않고 분류 결과만 출력

- 출처는 공식 RSS 만 쓴다(기획재정부 보도자료, 미국 연준 통화정책 보도자료). 키가 필요 없다.
- 제목·링크·발표일·기관만 저장한다. 본문은 저장하지 않고, 평가·해석 문장을 만들지 않는다.
- 분야는 제목의 낱말로만 정한다(_AREAS). 어느 분야에도 맞지 않는 보도자료는 화면에 싣지 않는다.
- 모형 확률의 입력이 아니다. 화면의 "실제 정책 발표" 목록에만 쓴다.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from xml.etree import ElementTree

import requests

from .newsfeed import clean_title

KST = timezone(timedelta(hours=9))
UA = {"User-Agent": "Mozilla/5.0 (compatible; macro-policyfeed/1.0)"}
MAX_BYTES = 2_000_000
FED_AREA = "미국 통화정책"

# (기관, RSS 주소, 고정 분야 또는 None(제목으로 분류))
SOURCES: list[tuple[str, str, Optional[str]]] = [
    ("기획재정부", "https://www.moef.go.kr/com/detailRssTagService.do?bbsId=MOSFBBS_000000000028", None),
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml", FED_AREA),
]

# 위에서부터 처음 맞는 분야로 정한다. 낱말은 제목에 그대로 나오는 표현만 쓴다.
_AREAS: list[tuple[str, tuple[str, ...]]] = [
    ("부동산·가계부채", ("부동산", "주택", "가계부채", "가계대출", "대출", "전세", "DSR", "종합부동산세")),
    ("금융시장·외환", ("시장상황점검", "외환", "환율", "국고채", "국채", "외평채", "대외채권", "금융시장", "자본시장")),
    ("재정·세제", ("예산", "추경", "세제", "세법", "재정", "국세", "조세", "세수")),
    ("물가·민생", ("물가", "민생", "월급", "양극화", "가계동향", "유류세", "공공요금")),
    ("고용", ("고용", "일자리", "취업", "임금", "쉬었음")),
    ("성장·산업·수출", ("수출", "경제동향", "경제정책방향", "비상경제", "경제현안", "성장", "전략산업", "투자", "통상", "관세")),
]
AREA_ORDER = [a for a, _ in _AREAS] + [FED_AREA]

_HTTPS = re.compile(r"^https://[^\s<>\"']+$")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS policy_items (
    url TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, area TEXT NOT NULL,
    published TEXT NOT NULL, fetched_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS policy_items_no_update BEFORE UPDATE ON policy_items
BEGIN SELECT RAISE(ABORT, 'policy_items is append-only'); END;
CREATE TRIGGER IF NOT EXISTS policy_items_no_delete BEFORE DELETE ON policy_items
BEGIN SELECT RAISE(ABORT, 'policy_items is append-only'); END;
"""


class PolicyError(RuntimeError):
    pass


def classify(title: str) -> str:
    """제목 -> 분야. 맞는 낱말이 없으면 빈 문자열."""
    for area, words in _AREAS:
        if any(w in title for w in words):
            return area
    return ""


def _published(text: str) -> Optional[str]:
    """'2026-11-27 14:20:26.0'(기재부) 또는 RFC 822(연준) -> KST 날짜. 못 읽으면 None."""
    text = (text or "").strip()
    m = re.match(r"(\d{4}-\d{2}-\d{2})", text)
    try:
        if m:
            return date.fromisoformat(m.group(1)).isoformat()
        return parsedate_to_datetime(text).astimezone(KST).date().isoformat()
    except (TypeError, ValueError):
        return None


def _https(url: str) -> str:
    """기재부 RSS 는 옛 주소(http://mofe.go.kr)를 준다. 같은 경로의 공식 https 주소로 바꾼다."""
    url = (url or "").strip()
    return re.sub(r"^http://(www\.)?(mofe|moef)\.go\.kr/", "https://www.moef.go.kr/", url)


def parse_rss(xml: bytes | str, source: str, fixed_area: Optional[str] = None) -> list[dict[str, str]]:
    """RSS -> [{title, url, source, area, published}]. 형식이 틀린 항목은 버린다."""
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as e:
        raise PolicyError("RSS 형식이 아니다") from e
    out = []
    for item in root.iter("item"):
        title = clean_title(item.findtext("title") or "")
        url = _https(item.findtext("link") or "")
        day = _published(item.findtext("pubDate") or "")
        if not title or not day or not _HTTPS.match(url) or len(url) > 500:
            continue
        out.append({"title": title, "url": url, "source": source, "published": day,
                    "area": fixed_area if fixed_area is not None else classify(title)})
    return out


def fetch(source: str, url: str, fixed_area: Optional[str], *, http: Callable[..., Any] = requests.get) -> list[dict[str, str]]:
    try:
        resp = http(url, headers=UA, timeout=30)
    except requests.RequestException as e:
        raise PolicyError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise PolicyError(f"요청 실패(HTTP {resp.status_code})")
    if len(resp.content) > MAX_BYTES:
        raise PolicyError("응답이 너무 크다")
    return parse_rss(resp.content, source, fixed_area)


class PolicyStore:
    """정책 발표 목록 저장소(추가 전용). 같은 링크는 한 번만 들어간다."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, items: Sequence[dict[str, str]], fetched_at: str) -> int:
        added = 0
        with self._connect() as conn:
            for it in items:
                date.fromisoformat(it["published"])
                if not _HTTPS.match(it["url"]) or not it["title"]:
                    continue
                added += conn.execute("INSERT OR IGNORE INTO policy_items VALUES (?, ?, ?, ?, ?, ?)",
                                      (it["url"], clean_title(it["title"]), it["source"][:60], it.get("area", "")[:40],
                                       it["published"], fetched_at)).rowcount
        return added

    def items(self, start: str = "0000-00-00", end: str = "9999-12-31", limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT url, title, source, area, published FROM policy_items WHERE published BETWEEN ? AND ?"
                " ORDER BY published DESC, url LIMIT ?", (start, end, max(1, min(limit, 1000))))]


def by_area(items: Sequence[dict[str, Any]], per_area: int = 6) -> list[dict[str, Any]]:
    """분야별 최신 순 목록. 분야가 빈 항목은 뺀다. 분야 순서는 AREA_ORDER."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in sorted(items, key=lambda x: (x["published"], x["url"]), reverse=True):
        if it.get("area"):
            groups.setdefault(it["area"], []).append(
                {"date": it["published"], "title": it["title"], "source": it["source"], "url": it["url"]})
    order = {a: i for i, a in enumerate(AREA_ORDER)}
    return [{"area": a, "total": len(v), "items": v[:per_area]}
            for a, v in sorted(groups.items(), key=lambda kv: order.get(kv[0], len(order)))]


def view(items: Sequence[dict[str, Any]], today: str, window_days: int = 60) -> Optional[dict[str, Any]]:
    """화면용 묶음. 실을 항목이 없으면 None."""
    areas = by_area(items)
    if not areas:
        return None
    return {"asOf": today, "windowDays": window_days, "count": sum(a["total"] for a in areas), "areas": areas,
            "sources": sorted({i["source"] for a in areas for i in a["items"]}),
            "note": "정부·중앙은행의 공식 보도자료 제목과 링크입니다. 분야는 제목의 낱말로 나눈 것이며, 평가나 해석은 덧붙이지 않았습니다."}


def sync(store: PolicyStore, *, http: Callable[..., Any] = requests.get, now: Optional[datetime] = None) -> dict[str, Any]:
    """출처별로 받아 저장한다. 한 출처가 실패해도 나머지는 계속한다."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched, added, failed = 0, 0, []
    for source, url, fixed in SOURCES:
        try:
            items = fetch(source, url, fixed, http=http)
        except PolicyError as e:
            failed.append(f"{source}: {e}")
            continue
        fetched += len(items)
        added += store.add(items, stamp)
    return {"fetched": fetched, "added": added, "failed": failed}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="정책 발표 수집")
    p.add_argument("--db", default=str(Path(__file__).resolve().parent.parent / "data" / "macro.sqlite3"))
    p.add_argument("--check", action="store_true", help="저장하지 않고 분류 결과만 출력")
    args = p.parse_args(argv)
    if args.check:
        items = []
        for source, url, fixed in SOURCES:
            try:
                items += fetch(source, url, fixed)
            except PolicyError as e:
                print(f"{source}: {e}", file=sys.stderr)
        for a in by_area(items, per_area=50):
            print(f"[{a['area']}] {a['total']}건")
            for i in a["items"]:
                print(f"  {i['date']} {i['source']} | {i['title']}")
        print(f"분류되지 않아 싣지 않는 항목: {sum(1 for i in items if not i['area'])}건")
        return 0
    res = sync(PolicyStore(args.db))
    print(f"받음 {res['fetched']}건, 새로 저장 {res['added']}건" + (f", 실패: {res['failed']}" if res["failed"] else ""))
    return 0 if not res["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
