"""뉴스 근거 적재와 전문가 전망 추출.

    python -m macro.newsfeed            # 수집해 저장하고 요약을 출력한다
    python -m macro.newsfeed --check    # 저장하지 않고 조회만

Google 뉴스 RSS(키 불필요)에서 금통위·기준금리 기사 목록을 받아 날짜별로 쌓는다.
- 저장하는 것은 제목·링크·매체·게시일뿐이다. 본문은 받지도 저장하지도 않는다(저작권, 인젝션 면적 축소).
- 제목은 외부 텍스트다. 데이터로만 다루고, 태그·제어문자를 지우고 길이를 자른다. 링크는 https 만 받는다.
- 전문가 전망은 제목의 정형 표현만 정규식으로 읽는다("채권전문가 54% … 인상", "19명 전문가 중 18명 … 인상",
  "전문가 10명 전원 … 인상"). LLM 을 쓰지 않으므로 같은 제목이면 결과가 같다.
- 전문가 전망은 모형 확률의 입력이 아니다. 검증 이력이 없어서, 모형과 나란히 보여 주는 참고 정보로만 쓴다.
- 출처를 늘릴 때는 이용조건을 먼저 확인한다. 2026-11-29 에 확인한 결과 연합뉴스·연합인포맥스 RSS 는 공개 서비스에서
  제목·링크를 싣는 것이 허용되는지 분명하지 않아 넣지 않았다. Google 뉴스 RSS 도 피드 안에 "개인용·비상업적 피드 리더"
  용도라고 적혀 있어 계속 쓸지는 사용자 결정이 필요하다(근거 문구는 docs/macro/newsfeed.md 의 "이용조건").
"""
from __future__ import annotations

import argparse
import html
import re
import sqlite3
import sys
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import quote

import requests

from .store import ClosingConnection

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "macro.sqlite3"
KST = timezone(timedelta(hours=9))
UA = {"User-Agent": "macro-intelligence/0.1"}
RSS_URL = "https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
QUERIES = (
    "금통위 기준금리 채권전문가 설문",
    "금통위 기준금리 전망 전문가",
    "한국은행 금통위 기준금리 결정",
)
MAX_BYTES, MAX_ITEMS, MAX_TITLE = 2_000_000, 60, 160
_HTTPS = re.compile(r"^https://[^\s\"'<>]{1,1000}$")
_LABELS = {"인상": "hike", "인하": "cut", "동결": "hold"}
_LABEL_RE = re.compile("|".join(_LABELS))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS news_items (
    url TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    published TEXT NOT NULL,      -- YYYY-MM-DD (KST)
    query TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_news_published ON news_items (published);
CREATE TRIGGER IF NOT EXISTS news_items_no_update BEFORE UPDATE ON news_items
BEGIN SELECT RAISE(ABORT, 'news_items is append-only'); END;
CREATE TRIGGER IF NOT EXISTS news_items_no_delete BEFORE DELETE ON news_items
BEGIN SELECT RAISE(ABORT, 'news_items is append-only'); END;
"""


class NewsError(RuntimeError):
    pass


def clean_title(value: Any) -> str:
    text = html.unescape(re.sub(r"<[^>]*>", "", str(value or "")))
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", text)).strip()[:MAX_TITLE]


def parse_rss(xml: str | bytes, query: str = "") -> list[dict[str, str]]:
    """RSS -> [{title, url, source, published}]. 형식이 틀린 항목은 버린다. XML 자체가 깨졌으면 NewsError."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise NewsError("RSS 해석 실패") from e
    out = []
    for item in root.iter("item"):
        url = (item.findtext("link") or "").strip()
        title = clean_title(item.findtext("title"))
        source = clean_title(item.findtext("source"))[:60]
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").astimezone(KST).date().isoformat()
        except (TypeError, ValueError):
            continue
        if not title or not _HTTPS.match(url):
            continue
        if source and title.endswith(" - " + source):       # 제목 끝에 붙는 매체명을 뗀다
            title = title[: -len(source) - 3].strip()
        out.append({"title": title, "url": url, "source": source or "출처 미상", "published": published, "query": query})
        if len(out) >= MAX_ITEMS:
            break
    return out


def fetch(query: str, *, days: int = 14, http: Callable[..., Any] = requests.get) -> list[dict[str, str]]:
    url = RSS_URL.format(q=quote(f"{query} when:{int(days)}d"))
    try:
        resp = http(url, headers=UA, timeout=30)
    except requests.RequestException as e:
        raise NewsError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise NewsError(f"요청 실패(HTTP {resp.status_code})")
    if len(resp.content) > MAX_BYTES:
        raise NewsError("응답이 너무 크다")
    return parse_rss(resp.content, query)


def extract_view(title: str) -> Optional[dict[str, Any]]:
    """제목의 정형 설문 표현 -> {label, share(0~1), n, k}. 없으면 None.

    숫자 표현 뒤에 처음 나오는 인상·인하·동결을 그 설문의 답으로 본다.
    """
    if "전문가" not in title and "POLL" not in title.upper() and "폴]" not in title:
        return None
    share: Optional[float] = None
    n = k = None
    pos = 0
    m = re.search(r"(\d{1,4})\s*명\s*(?:의\s*)?(?:전문가\s*)?(?:중|가운데)\s*(\d{1,4})\s*명", title)
    if m and 0 < int(m.group(2)) <= int(m.group(1)):
        n, k = int(m.group(1)), int(m.group(2))
        share, pos = k / n, m.end()
    if share is None:
        m = re.search(r"전문가\s*(?:(\d{1,4})\s*명\s*)?(?:전원|모두|만장일치)", title)
        if m:
            n = int(m.group(1)) if m.group(1) else None
            k, share, pos = n, 1.0, m.end()
    if share is None:
        m = re.search(r"전문가[^%\d]{0,12}(\d{1,3}(?:\.\d)?)\s*%", title)
        if m and 0 < float(m.group(1)) <= 100:
            share, pos = float(m.group(1)) / 100, m.end()
    if share is None:
        return None
    lab = _LABEL_RE.search(title, pos) or _LABEL_RE.search(title)
    if not lab:
        return None
    return {"label": _LABELS[lab.group(0)], "share": round(share, 4), "n": n, "k": k}


class NewsStore:
    """기사 목록 저장소(추가 전용). 같은 링크는 한 번만 들어간다."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, items: Sequence[dict[str, str]], fetched_at: str) -> int:
        added = 0
        with self._connect() as conn:
            for it in items:
                date.fromisoformat(it["published"])
                if not _HTTPS.match(it["url"]) or not it["title"]:
                    continue
                added += conn.execute("INSERT OR IGNORE INTO news_items VALUES (?, ?, ?, ?, ?, ?)",
                                      (it["url"], clean_title(it["title"]), clean_title(it["source"])[:60], it["published"],
                                       it.get("query", "")[:80], fetched_at)).rowcount
        return added

    def items(self, start: str = "0000-00-00", end: str = "9999-12-31", limit: int = 300) -> list[dict[str, Any]]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT url, title, source, published, fetched_at FROM news_items WHERE published BETWEEN ? AND ?"
                " ORDER BY published DESC, fetched_at DESC, url LIMIT ?", (start, end, max(1, min(limit, 1000))))]


def by_date(items: Sequence[dict[str, Any]], per_day: int = 12) -> list[dict[str, Any]]:
    """[{date, items[{title, url, source}]}] 최신 날짜부터. 같은 제목은 하루에 한 번만 보여 준다."""
    days: dict[str, list[dict[str, str]]] = {}
    seen: set[tuple[str, str]] = set()
    for it in items:
        key = (it["published"], it["title"])
        if key in seen:
            continue
        seen.add(key)
        bucket = days.setdefault(it["published"], [])
        if len(bucket) < per_day:
            bucket.append({"title": it["title"], "url": it["url"], "source": it["source"]})
    return [{"date": d, "items": days[d]} for d in sorted(days, reverse=True)]


def consensus(items: Sequence[dict[str, Any]], meeting_date: str, window_days: int = 14) -> dict[str, Any]:
    """회의 전 window_days 동안(회의 당일 제외) 나온 설문 제목을 모은다.

    같은 설문을 여러 매체가 보도하므로 (답, 비율, 표본 수)가 같으면 하나로 묶고 보도 건수를 센다.
    """
    d = date.fromisoformat(meeting_date)
    lo = (d - timedelta(days=window_days)).isoformat()
    groups: dict[tuple, dict[str, Any]] = {}
    for it in sorted(items, key=lambda x: (x["published"], x["url"])):
        if not lo <= it["published"] < meeting_date:
            continue
        v = extract_view(it["title"])
        if v is None:
            continue
        key = (v["label"], v["share"], v["n"])
        g = groups.setdefault(key, {**v, "title": it["title"], "url": it["url"], "source": it["source"],
                                    "published": it["published"], "reports": 0})
        g["reports"] += 1
    surveys = sorted(groups.values(), key=lambda g: (-g["reports"], g["published"]))
    labels = [s["label"] for s in surveys]
    top = max(set(labels), key=labels.count) if labels else None
    return {"meeting_date": meeting_date, "window_days": window_days, "surveys": surveys, "top": top,
            "agree": bool(labels) and len(set(labels)) == 1}


def sync(store: NewsStore, *, queries: Sequence[str] = QUERIES, days: int = 14, http: Callable[..., Any] = requests.get,
         now: Optional[datetime] = None) -> dict[str, Any]:
    """질의별로 받아 저장한다. 한 질의가 실패해도 나머지는 계속한다."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched = added = 0
    failed = []
    for q in queries:
        try:
            items = fetch(q, days=days, http=http)
        except NewsError as e:
            failed.append({"query": q, "error": str(e)})
            continue
        fetched += len(items)
        added += store.add(items, stamp)
    return {"fetched": fetched, "added": added, "failed": failed, "at": stamp}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="뉴스 근거 적재와 전문가 전망 추출")
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--meeting-date", default=None, help="이 회의 전의 전문가 설문을 요약한다")
    ap.add_argument("--check", action="store_true", help="저장하지 않고 조회만")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.check:
        items = []
        for q in QUERIES:
            try:
                items += fetch(q, days=args.days)
            except NewsError as e:
                print(f"FAIL {q}: {e}")
    else:
        store = NewsStore(args.db)
        res = sync(store, days=args.days)
        print(f"수집 {res['fetched']}건, 신규 {res['added']}건, 실패 {len(res['failed'])}건")
        items = store.items()
    if args.meeting_date:
        con = consensus(items, args.meeting_date)
        for s in con["surveys"]:
            size = f"{s['k']}/{s['n']}명" if s["n"] else "표본 수 미상"
            print(f"  {s['published']} {s['label']:<4} {s['share'] * 100:5.1f}% ({size}, 보도 {s['reports']}건) {s['title'][:60]}")
        print(f"전문가 다수 의견: {con['top']} (설문 {len(con['surveys'])}건, 일치 {con['agree']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
