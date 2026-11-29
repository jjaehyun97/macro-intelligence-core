"""실제 정책 발표 수집: 정부·중앙은행의 공식 보도자료 RSS -> 제목·링크·발표일·본문 발췌 저장 -> 분야별 목록.

    python -m macro.policyfeed            # 수집해서 저장
    python -m macro.policyfeed --check    # 저장하지 않고 분류·발췌·전망 수정폭만 출력

- 출처는 공식 RSS 만 쓴다(기획재정부, 미국 연준, 한국은행 통화정책·의사록·통계 보도자료). 키가 필요 없다.
- 저장하는 것: 제목·링크·발표일·기관, 그리고 본문 앞부분 발췌(EXCERPT_MAX 자 이내). 전문은 저장하지 않는다.
  발췌는 한국은행 RSS 의 description 과 연준 FOMC 성명 페이지에서만 만든다(기획재정부 RSS 에는 본문이 없다).
- 한국은행 통화정책방향 결정문에서는 성장률·물가 전망의 "직전 -> 이번" 값을 정규식으로 읽는다(outlook_revisions).
  검증을 통과한 것만 근거 문장과 함께 남기고, 읽지 못하면 비운다. 값을 추정하거나 채우지 않는다.
- 분야는 출처로 정하거나(한국은행·연준) 제목의 낱말로 정한다(_AREAS). 분류(kind)는 제목 형식으로만 정한다.
- 평가·해석 문장을 만들지 않는다. 모형 확률의 입력이 아니다.
- 제목·본문은 외부 글이다. 데이터로만 다루고, 태그·제어문자를 지우고 길이를 자른다. 본문 페이지는 허용한 주소 형식만 받는다.
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence
from xml.etree import ElementTree

import requests

from .newsfeed import clean_title
from .store import ClosingConnection

KST = timezone(timedelta(hours=9))
UA = {"User-Agent": "Mozilla/5.0 (compatible; macro-policyfeed/1.0)"}
MAX_BYTES = 2_000_000
TEXT_MAX = 200_000       # 글로 푸는 HTML 조각의 길이 상한(자). 실제 결정문 description 은 약 22,000자다
BOK, FED = "한국은행", "Federal Reserve"
FED_AREA, BOK_AREA, BOK_STAT_AREA = "미국 통화정책", "한국 통화정책", "한국은행 통계 발표"
EXCERPT_MAX = 300        # 발췌 길이 상한(자). 개발자가 정한 값이다. 0 이면 발췌를 만들지 않는다
EVIDENCE_MAX = 400       # 전망 수정폭의 근거 문장 길이 상한(자). 이보다 긴 문장에서는 읽지 않는다
DETAIL_VERSION = 1       # 발췌·추출 규칙이나 EXCERPT_MAX 를 바꾸면 올린다. 같은 주소도 새 판으로 한 줄 더 쌓인다
FED_PAGE_LIMIT = 3       # 한 번 수집에서 받는 연준 성명 페이지 수 상한


class Feed(NamedTuple):
    label: str                     # 실패 보고에 쓰는 이름
    source: str                    # 기관
    url: str
    area: Optional[str]            # 고정 분야. None 이면 제목의 낱말로 분류한다
    body: bool = False             # description 에 본문이 있어 발췌를 만든다
    skip: Optional[str] = None     # 이 정규식에 맞는 제목은 받지 않는다(다른 피드와 겹치는 항목)


SOURCES: list[Feed] = [
    Feed("기획재정부 보도자료", "기획재정부", "https://www.moef.go.kr/com/detailRssTagService.do?bbsId=MOSFBBS_000000000028", None),
    Feed("Federal Reserve 통화정책 보도자료", FED, "https://www.federalreserve.gov/feeds/press_monetary.xml", FED_AREA),
    # 통화정책방향 결정문(description 에 전문), 금융안정 상황 등. 의사록은 아래 전용 피드와 겹쳐서 여기서는 받지 않는다
    Feed("한국은행 통화정책 보도자료", BOK, "https://www.bok.or.kr/portal/bbs/P0000559/news.rss?menuNo=200690", BOK_AREA,
         body=True, skip=r"^금융통화위원회 의사록"),
    Feed("한국은행 금통위 의사록", BOK, "https://www.bok.or.kr/portal/bbs/B0000245/news.rss?menuNo=200761", BOK_AREA, body=True),
    Feed("한국은행 통계 보도자료", BOK, "https://www.bok.or.kr/portal/bbs/B0000501/news.rss?menuNo=200690", BOK_STAT_AREA, body=True),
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
AREA_ORDER = [a for a, _ in _AREAS] + [BOK_AREA, FED_AREA, BOK_STAT_AREA]
KIND_KO = {"decision": "결정문", "minutes": "의사록", "report": "보고서", "projection": "경제전망", "stats": "통계",
           "release": "보도자료"}

_HTTPS = re.compile(r"^https://[^\s<>\"']+$")
_FED_PAGE = re.compile(r"^https://www\.federalreserve\.gov/newsevents/pressreleases/monetary\d{8}[a-z]\d?\.htm$")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS policy_items (
    url TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL, area TEXT NOT NULL,
    published TEXT NOT NULL, fetched_at TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS policy_items_no_update BEFORE UPDATE ON policy_items
BEGIN SELECT RAISE(ABORT, 'policy_items is append-only'); END;
CREATE TRIGGER IF NOT EXISTS policy_items_no_delete BEFORE DELETE ON policy_items
BEGIN SELECT RAISE(ABORT, 'policy_items is append-only'); END;
CREATE TABLE IF NOT EXISTS policy_details (
    url TEXT NOT NULL, version INTEGER NOT NULL, excerpt TEXT NOT NULL,
    revisions TEXT NOT NULL,      -- 전망 수정폭 JSON 목록(없으면 [])
    extracted_at TEXT NOT NULL, PRIMARY KEY (url, version)
);
CREATE TRIGGER IF NOT EXISTS policy_details_no_update BEFORE UPDATE ON policy_details
BEGIN SELECT RAISE(ABORT, 'policy_details is append-only'); END;
CREATE TRIGGER IF NOT EXISTS policy_details_no_delete BEFORE DELETE ON policy_details
BEGIN SELECT RAISE(ABORT, 'policy_details is append-only'); END;
"""


class PolicyError(RuntimeError):
    pass


def classify(title: str) -> str:
    """제목 -> 분야. 맞는 낱말이 없으면 빈 문자열."""
    for area, words in _AREAS:
        if any(w in title for w in words):
            return area
    return ""


def kind_of(source: str, title: str, area: str = "") -> str:
    """기관과 제목 형식 -> 분류(KIND_KO 의 키). 맞는 형식이 없으면 release(보도자료)."""
    if source == BOK:
        if area == BOK_STAT_AREA:
            return "stats" if re.search(r"\d{4}년", title) else "release"
        if re.match(r"통화정책방향\s*\(\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.?\)", title):
            return "decision"
        if "의사록" in title:
            return "minutes"
        if re.search(r"금융안정 상황|금융안정보고서|통화신용정책보고서", title):
            return "report"
    elif source == FED:
        if "FOMC statement" in title:
            return "decision"
        if title.startswith("Minutes"):
            return "minutes"
        if "economic projections" in title:
            return "projection"
    return "release"


# ---------------------------------------------------------------- 본문 글과 발췌

def plain_text(value: Any) -> str:
    """HTML 조각 -> 줄 단위 글. 태그·제어문자를 지운다. RSS 는 태그까지 이스케이프해서 주므로 두 번 푼다.

    정규식은 닫히지 않은 태그가 많아도 입력 길이에 비례하는 시간만 쓰도록 골랐다(닫히지 않은 script 는 끝까지 지운다).
    """
    s = html.unescape(str(value or "")[:TEXT_MAX])
    s = re.sub(r"(?is)<(script|style)\b.*?(?:</\1\s*>|\Z)", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|tr|h\d)\s*>", "\n", s)
    s = html.unescape(re.sub(r"<[^<>]*>", "", s))
    s = re.sub(r"<[^<>]*>", "", s).replace("\xa0", " ")
    s = re.sub(r"[\x00-\x09\x0b-\x1f\x7f]", " ", s)
    lines = (re.sub(r"[ \t　]+", " ", ln).strip() for ln in s.split("\n"))
    return "\n".join(ln for ln in lines if ln)


def body_text(description: Any) -> str:
    """RSS description -> 본문 줄. 제목 줄, '자세한 내용은 첨부파일…' 안내와 그 뒤, '붙임' 줄을 뺀다."""
    out = []
    for ln in plain_text(description).split("\n"):
        if re.match(r"[□○ㅇ※*\-\s]*자세한 내용은", ln):
            break
        if ln != "통화정책방향" and not re.match(r"붙\s*임\s*[:：]", ln):
            out.append(ln)
    return "\n".join(out)


_UNIT = re.compile(r"(?<=다\.)\s*|(?<=[a-z0-9)%]\.)\s+(?=[A-Z])|(?<=:)\s+(?=[A-Z])")


def excerpt(text: str, limit: Optional[int] = None) -> str:
    """본문 앞부분 발췌(limit 자 이내). 문장 경계에서 끊고, 뒤에 글이 더 있으면 끝에 '…'를 붙인다."""
    limit = EXCERPT_MAX if limit is None else limit
    units = [u.strip() for ln in text.split("\n") for u in _UNIT.split(ln) if u.strip()]
    if limit <= 0 or not units:
        return ""
    whole = " ".join(units)
    if len(whole) <= limit:
        return whole
    out = ""
    for u in units:
        cand = f"{out} {u}".strip()
        if len(cand) > limit - 1:
            break
        out = cand
    return (out or units[0][: limit - 1].rstrip()) + "…"


def fed_statement_text(page: bytes | str) -> str:
    """연준 보도자료 페이지 -> 본문 문단(줄). 본문 영역을 찾지 못하면 빈 문자열.

    본문은 id="article" 안의 속성 없는 <p> 문단이다(날짜·배포 시각 문단에는 class 가 붙어 있다).
    """
    s = page.decode("utf-8", "replace") if isinstance(page, bytes) else page
    i = s.find('id="article"')
    if i < 0:
        return ""
    j = s.find('id="lastUpdate"', i)
    paras = (plain_text(p).replace("\n", " ") for p in re.findall(r"(?is)<p>(.*?)</p>", s[i: j if j > i else len(s)]))
    return "\n".join(p for p in paras if p and not p.startswith(("For media inquiries", "Implementation Note", "For release")))


# ---------------------------------------------------------------- 결정문의 전망 수정폭

VAR_KO = {"growth": "성장률", "cpi": "소비자물가 상승률", "core": "근원물가 상승률"}
_VAR_WORDS = (("growth", "성장률"), ("cpi", "소비자물가"), ("core", "근원물가"))
_YEAR_WORDS = (("this", "금년"), ("this", "올해"), ("next", "내년"))
_FOREIGN = re.compile(r"세계|글로벌|주요국|미국|중국|일본|유로|교역")                # 한국 전망이 아닌 주어
_RANGE = {"growth": (-5.0, 10.0), "cpi": (-2.0, 10.0), "core": (-2.0, 10.0)}   # 연간 전망치로 받아들이는 범위(%). 개발자가 정한 값
MAX_REVISION_PP = 3.0                                                            # 한 번의 수정폭 상한(%p). 개발자가 정한 값
_DIR = {"상회": "up", "높": "up", "하회": "down", "낮": "down", "부합": "same", "같": "same"}
_P = r"(?<![\d.])[-−]?\d{1,2}\.\d\s*%(?![pP대])(?!\s*포인트)"                  # 소수 첫째 자리까지 적힌 % 값. %p, 2%대는 아니다
_VL = rf"{_P}(?:\s*(?:,|및)\s*{_P})?"                                           # 값 하나 또는 둘
_LEAD = r"(?:(?:지난해|지난|기존|당초)\s*)*(?:(?P<month>\d{1,2})월\s*)?전망치?"
# "지난 8월 전망치(각각 3.3%, 2.9%)를 큰 폭 상회하는 3.9%, 4.1%" / "…전망치(2.6%)를 상회할" / "2.3%, 1.9%로 지난 전망치(2.5%, 2.1%)를 하회할"
_REF = re.compile(
    rf"(?:(?P<pre>{_VL})(?:으로|로)\s+)?{_LEAD}\s*\(\s*(?P<each>각각\s*)?(?P<prev>{_VL})\s*\)\s*(?:을|를|에|보다|과|와)?\s*"
    r"(?:(?:큰 폭|상당폭|소폭|대체로|다소|크게|약간)\s*)?(?P<dir>상회|하회|부합|높|낮|같)"
    rf"(?:(?:하는|은)\s*(?:각각\s*)?(?P<new>{_VL})|(?P<fut>할|하겠|아질|아지겠|을\s*것))")
# "지난 전망과 같은 2.7%" / "지난 2월 전망에 부합하는 1.9%" / "지난 전망치 2.1%를 유지"
_SAME = re.compile(rf"{_LEAD}(?:(?:(?:과|와)\s*같은|에\s*(?:대체로\s*)?부합하는)\s*(?:각각\s*)?(?P<new>{_VL})"
                   rf"|\s*(?P<kept>{_P})\s*(?:를|을)\s*유지)")


def _nums(text: Optional[str]) -> list[float]:
    return [float(x.replace("−", "-")) for x in re.findall(r"[-−]?\d{1,2}\.\d", text or "")]


def _tokens(text: str, words: Sequence[tuple[str, str]]) -> list[str]:
    """글에 나온 순서대로, 겹치지 않게."""
    out: list[str] = []
    for _, key in sorted((text.find(w), key) for key, w in words if w in text):
        if key not in out:
            out.append(key)
    return out


def _clauses(text: str) -> list[str]:
    """괄호 밖 쉼표로 나눈 구절."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    return out + [text[start:]]


def _spread(values: list[float], k: int, allowed: bool) -> Optional[list[float]]:
    """값 개수를 대상 개수에 맞춘다. 값 하나를 둘에 같이 쓰는 것은 원문에 '각각'·'모두'가 있을 때만."""
    if len(values) == k:
        return values
    return values * k if len(values) == 1 and allowed else None


def valid_revision(r: Mapping[str, Any]) -> bool:
    """전망 수정폭 한 건의 검증: 변수·연도·범위·방향과 숫자의 일치, 근거 문장에 '전망'과 변수 낱말."""
    try:
        lo, hi = _RANGE[r["variable"]]
        prev, cur, word = float(r["previous"]), r["current"], dict(_VAR_WORDS)[r["variable"]]
        ok = (isinstance(r["year"], int) and 2000 <= r["year"] <= 2100 and lo <= prev <= hi and r["direction"] in ("up", "down", "same")
              and isinstance(r["evidence"], str) and "전망" in r["evidence"] and word in r["evidence"])
        if ok and cur is not None:
            cur = float(cur)
            ok = (lo <= cur <= hi and abs(cur - prev) <= MAX_REVISION_PP
                  and {"up": cur > prev, "down": cur < prev, "same": cur == prev}[r["direction"]])
        return bool(ok)
    except (KeyError, TypeError, ValueError):
        return False


def _merge(a: dict[str, Any], b: dict[str, Any]) -> Optional[dict[str, Any]]:
    """같은 대상을 두 번 읽었을 때: 직전 값·방향이 같으면 숫자가 있는 쪽, 서로 다르면 None."""
    if a["previous"] != b["previous"] or a["direction"] != b["direction"]:
        return None
    if a["current"] is None:
        return b
    return a if b["current"] in (None, a["current"]) else None


def outlook_revisions(text: str, base_year: int) -> list[dict[str, Any]]:
    """통화정책방향 결정문 -> 성장률·물가 전망의 직전 값과 이번 값. 읽지 못하면 빈 목록.

    [{variable, label, year, yearLabel, previous, current, changePp, direction, previousMonth, unit, evidence}]
    - 문장에서 "전망치(직전 값)를 상회하는 이번 값" 꼴만 읽는다. 이번 값이 없는 문장("…를 상회할 것으로 예상")은
      current·changePp 를 None 으로 두고 방향(direction)만 남긴다.
    - 대상(성장률·소비자물가·근원물가 × 금년·내년)은 그 표현 앞 구절의 낱말로 정한다. 값과 대상의 짝이 분명하지 않으면 버린다.
    - valid_revision 을 통과한 것만 남기고, 한 결정문 안에서 같은 대상이 서로 다른 값으로 읽히면 그 대상은 버린다.
    """
    seen: dict[tuple[str, int], Optional[dict[str, Any]]] = {}
    for line in text.split("\n"):
        for sent in re.split(r"(?<=다\.)\s*", re.sub(r"^[□○ㅇ·*\-\s]+", "", line)):
            sent = sent.strip()
            if "전망" not in sent or not any(w in sent for _, w in _VAR_WORDS) or len(sent) > EVIDENCE_MAX:
                continue                     # 근거로 통째 실을 수 없을 만큼 긴 문장에서는 읽지 않는다
            subjects: list[str] = []
            years: list[str] = []
            carried, pos = False, 0          # carried: 연도 낱말 없이 앞 구절의 연도를 물려받은 상태
            for m in sorted([*_REF.finditer(sent), *_SAME.finditer(sent)], key=lambda x: x.start()):
                if m.start() < pos:
                    continue
                clauses = _clauses(sent[pos:m.start()])
                for c in clauses:
                    v, y = _tokens(c, _VAR_WORDS), _tokens(c, _YEAR_WORDS)
                    if v:                    # 다른 나라·세계 전망을 말하는 구절이면 대상을 모르는 것으로 둔다
                        subjects, carried = ([] if _FOREIGN.search(c) else v), True
                    if y:
                        years, carried = y, False
                pos = m.end()
                # 변수가 바뀌었는데 연도 낱말이 없으면 '금년'을 물려받을 때만 받는다
                if not subjects or not years or (carried and years != ["this"]):
                    continue
                if len(subjects) == 1:
                    targets = [(subjects[0], y) for y in years]
                elif len(years) == 1:
                    targets = [(s, years[0]) for s in subjects]
                else:
                    continue                 # 변수 둘 × 연도 둘은 값의 짝을 알 수 없다
                g, both = m.groupdict(), "모두" in clauses[-1]
                if m.re is _SAME:
                    new: Optional[list[float]] = _spread(_nums(g["new"] or g["kept"]), len(targets), both)
                    prev, direction = new, "same"
                    if new is None:
                        continue
                else:
                    if g["pre"] and g["new"]:
                        continue
                    prev, direction = _spread(_nums(g["prev"]), len(targets), both or bool(g["each"])), _DIR[g["dir"]]
                    given = _nums(g["new"] or g["pre"])
                    new = _spread(given, len(targets), both) if given else None
                    if given and new is None:
                        continue
                if prev is None or len(targets) > 2:
                    continue
                batch = []
                for i, (var, which) in enumerate(targets):
                    cur = new[i] if new else None
                    batch.append({"variable": var, "label": VAR_KO[var], "year": base_year + (which == "next"),
                                  "yearLabel": "내년" if which == "next" else "금년", "previous": prev[i], "current": cur,
                                  "changePp": round(cur - prev[i], 1) if cur is not None else None, "direction": direction,
                                  "previousMonth": int(g["month"]) if g.get("month") and 1 <= int(g["month"]) <= 12 else None,
                                  "unit": "%", "evidence": sent})
                if not all(valid_revision(r) for r in batch):
                    continue                 # 한 표현에서 읽은 값은 모두 통과해야 받는다
                for r in batch:              # 처음이면 받고, 이미 있으면 합치고, 한 번 어긋난 대상(None)은 계속 버린다
                    key = (r["variable"], r["year"])
                    seen[key] = _merge(seen[key], r) if seen.get(key) else (r if key not in seen else None)
    return [r for r in seen.values() if r]


def _revisions(text: str, title: str, day: str) -> list[dict[str, Any]]:
    """결정문 본문 -> 전망 수정폭. 추출 중 오류가 나도 수집은 계속한다(빈 목록)."""
    m = re.search(r"\((\d{4})\.", title)
    try:
        return outlook_revisions(text, int(m.group(1)) if m else int(day[:4]))
    except (ValueError, KeyError, IndexError, TypeError) as e:
        logging.getLogger(__name__).warning("전망 수정폭 추출 실패(%s)", type(e).__name__)
        return []


# ---------------------------------------------------------------- 수집

def _published(text: str) -> Optional[str]:
    """'2026-11-27 14:20:26.0'(기재부) 또는 RFC 822(연준·한국은행) -> KST 날짜. 못 읽으면 None."""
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


def parse_rss(xml: bytes | str, source: str, fixed_area: Optional[str] = None, *, body: bool = False,
              skip: Optional[str] = None) -> list[dict[str, Any]]:
    """RSS -> [{title, url, source, area, published, kind}]. 형식이 틀린 항목은 버린다.

    body=True 면 description 에서 excerpt(앞부분 발췌)와 revisions(한국은행 결정문의 전망 수정폭)도 만든다.
    """
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as e:
        raise PolicyError("RSS 형식이 아니다") from e
    out = []
    for item in root.iter("item"):
        title = clean_title(item.findtext("title") or "")
        url = _https(item.findtext("link") or "")
        day = _published(item.findtext("pubDate") or "")
        if not title or not day or not _HTTPS.match(url) or len(url) > 500 or (skip and re.search(skip, title)):
            continue
        area = fixed_area if fixed_area is not None else classify(title)
        row: dict[str, Any] = {"title": title, "url": url, "source": source, "published": day, "area": area,
                               "kind": kind_of(source, title, area)}
        if body:
            text = body_text(item.findtext("description") or "")
            row["excerpt"] = excerpt(text)
            row["revisions"] = _revisions(text, title, day) if source == BOK and row["kind"] == "decision" else []
        out.append(row)
    return out


def _get(url: str, http: Callable[..., Any]) -> bytes:
    try:
        resp = http(url, headers=UA, timeout=30)
    except requests.RequestException as e:
        raise PolicyError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise PolicyError(f"요청 실패(HTTP {resp.status_code})")
    if len(resp.content) > MAX_BYTES:
        raise PolicyError("응답이 너무 크다")
    return resp.content


def fetch(source: str, url: str, fixed_area: Optional[str], *, http: Callable[..., Any] = requests.get, body: bool = False,
          skip: Optional[str] = None) -> list[dict[str, Any]]:
    return parse_rss(_get(url, http), source, fixed_area, body=body, skip=skip)


def fetch_feed(feed: Feed, *, http: Callable[..., Any] = requests.get) -> list[dict[str, Any]]:
    return fetch(feed.source, feed.url, feed.area, http=http, body=feed.body, skip=feed.skip)


def fetch_fed_statement(url: str, *, http: Callable[..., Any] = requests.get) -> str:
    """연준 성명 페이지 -> 본문 글. 주소는 RSS 가 준 외부 값이라 연준 보도자료 주소 형식일 때만 받는다."""
    if not _FED_PAGE.match(url or ""):
        raise PolicyError("허용하지 않는 주소")
    return fed_statement_text(_get(url, http))


class PolicyStore:
    """정책 발표 목록 저장소(추가 전용). 같은 링크는 한 번만 들어간다.

    policy_items 는 목록(제목·링크·발표일), policy_details 는 주소별 발췌와 전망 수정폭이다.
    추출 규칙이 바뀌면 DETAIL_VERSION 을 올려 같은 주소에 새 판을 쌓고, 읽을 때는 현재 판만 본다.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, factory=ClosingConnection)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, items: Sequence[Mapping[str, Any]], fetched_at: str) -> int:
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

    def add_details(self, items: Sequence[Mapping[str, Any]], extracted_at: str, *, keep_empty: bool = False) -> int:
        """발췌·전망 수정폭을 현재 판으로 쌓는다. 'excerpt' 키가 있는 항목만 받고, 같은 (주소, 판)은 한 번만 들어간다.

        발췌도 수정폭도 없는 항목은 쌓지 않는다(RSS 에 본문이 나중에 채워지면 그때 들어간다).
        keep_empty=True 면 빈 줄도 남긴다(본문 페이지를 받아 봤다는 표시. 같은 페이지를 다시 받지 않는다).
        """
        added = 0
        with self._connect() as conn:
            for it in items:
                if "excerpt" not in it or not _HTTPS.match(str(it.get("url", ""))):
                    continue
                text = plain_text(it["excerpt"]).replace("\n", " ")       # 이미 만든 발췌다. 태그만 다시 지우고 한도만 지킨다
                if len(text) > EXCERPT_MAX:
                    text = text[: max(0, EXCERPT_MAX - 1)].rstrip() + "…" if EXCERPT_MAX > 0 else ""
                revs = [dict(r) for r in it.get("revisions") or [] if valid_revision(r)]
                if not (text or revs or keep_empty):
                    continue
                added += conn.execute("INSERT OR IGNORE INTO policy_details VALUES (?, ?, ?, ?, ?)",
                                      (it["url"], DETAIL_VERSION, text, json.dumps(revs, ensure_ascii=False),
                                       extracted_at)).rowcount
        return added

    def items(self, start: str = "0000-00-00", end: str = "9999-12-31", limit: int = 500) -> list[dict[str, Any]]:
        """[{url, title, source, area, published, kind, excerpt, revisions}] 최신 순. 발췌가 없으면 '', 수정폭이 없으면 []."""
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(
                "SELECT p.url, p.title, p.source, p.area, p.published, d.excerpt, d.revisions FROM policy_items p"
                " LEFT JOIN policy_details d ON d.url = p.url AND d.version = ? WHERE p.published BETWEEN ? AND ?"
                " ORDER BY p.published DESC, p.url LIMIT ?", (DETAIL_VERSION, start, end, max(1, min(limit, 1000))))]
        for r in rows:
            r["kind"] = kind_of(r["source"], r["title"], r["area"])
            r["excerpt"] = r["excerpt"] or ""
            try:
                revs = json.loads(r["revisions"] or "[]")
            except ValueError:
                revs = []
            r["revisions"] = [x for x in revs if isinstance(x, dict) and valid_revision(x)] if isinstance(revs, list) else []
        return rows

    def without_details(self, source: str, limit: int = 50) -> list[dict[str, Any]]:
        """현재 판의 발췌가 아직 없는 항목(최신 순)."""
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(
                "SELECT p.url, p.title, p.area, p.published FROM policy_items p LEFT JOIN policy_details d"
                " ON d.url = p.url AND d.version = ? WHERE p.source = ? AND d.url IS NULL"
                " ORDER BY p.published DESC, p.url LIMIT ?", (DETAIL_VERSION, source, max(1, min(limit, 1000))))]


# ---------------------------------------------------------------- 화면 묶음

def by_area(items: Sequence[Mapping[str, Any]], per_area: int = 6) -> list[dict[str, Any]]:
    """분야별 최신 순 목록. 분야가 빈 항목은 뺀다. 분야 순서는 AREA_ORDER. 발췌가 있는 항목에만 excerpt 가 붙는다."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in sorted(items, key=lambda x: (x["published"], x["url"]), reverse=True):
        if it.get("area"):
            row = {"date": it["published"], "title": it["title"], "source": it["source"], "url": it["url"],
                   "kind": kind_of(it["source"], it["title"], it["area"])}
            if it.get("excerpt"):
                row["excerpt"] = it["excerpt"]
            groups.setdefault(it["area"], []).append(row)
    order = {a: i for i, a in enumerate(AREA_ORDER)}
    return [{"area": a, "total": len(v), "items": v[:per_area]}
            for a, v in sorted(groups.items(), key=lambda kv: order.get(kv[0], len(order)))]


def outlook(items: Sequence[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """전망 수정폭을 읽은 가장 최근 한국은행 결정문. 없으면 None."""
    for it in sorted(items, key=lambda x: (x["published"], x["url"]), reverse=True):
        if it.get("source") == BOK and it.get("revisions") and kind_of(BOK, it["title"], it.get("area", "")) == "decision":
            return {"statementDate": it["published"], "title": it["title"], "source": BOK, "url": it["url"],
                    "items": [dict(r) for r in it["revisions"]],
                    "note": "한국은행 통화정책방향 결정문의 문장에서 '직전 전망치 → 이번 전망치'를 자동으로 읽은 값입니다. "
                            "근거 문장을 함께 싣습니다. 이번 값이 문장에 없으면 방향만 표시하고, 읽지 못한 항목은 싣지 않습니다."}
    return None


def view(items: Sequence[Mapping[str, Any]], today: str, window_days: int = 60) -> Optional[dict[str, Any]]:
    """화면용 묶음. 실을 항목이 없으면 None."""
    areas = by_area(items)
    if not areas:
        return None
    return {"asOf": today, "windowDays": window_days, "count": sum(a["total"] for a in areas), "areas": areas,
            "sources": sorted({i["source"] for a in areas for i in a["items"]}),
            "kinds": dict(KIND_KO), "excerptMax": EXCERPT_MAX, "outlookRevisions": outlook(items),
            "note": "정부·중앙은행의 공식 보도자료 제목과 링크입니다. 한국은행·연준 항목에는 본문 앞부분 발췌"
                    f"({EXCERPT_MAX}자 이내)를 함께 싣습니다. 분야는 출처와 제목의 낱말로 나눈 것이며, 평가나 해석은 덧붙이지 않았습니다."}


def sync(store: PolicyStore, *, http: Callable[..., Any] = requests.get, now: Optional[datetime] = None) -> dict[str, Any]:
    """출처별로 받아 저장한다. 한 출처가 실패해도 나머지는 계속한다.

    연준 FOMC 성명은 발췌가 아직 없는 것만 본문 페이지를 받는다(한 번에 FED_PAGE_LIMIT 건, 성명당 한 번).
    """
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched = added = details = 0
    failed: list[str] = []
    for feed in SOURCES:
        try:
            items = fetch_feed(feed, http=http)
        except PolicyError as e:
            failed.append(f"{feed.label}: {e}")
            continue
        fetched += len(items)
        added += store.add(items, stamp)
        details += store.add_details(items, stamp)
    statements = [it for it in store.without_details(FED) if kind_of(FED, it["title"]) == "decision"]
    for it in statements[:FED_PAGE_LIMIT]:
        try:
            text = fetch_fed_statement(it["url"], http=http)
        except PolicyError as e:
            failed.append(f"{FED} 성명 본문: {e}")
            break                            # 같은 서버다. 한 번 실패하면 이번에는 더 두드리지 않는다
        details += store.add_details([{"url": it["url"], "excerpt": excerpt(text), "revisions": []}], stamp, keep_empty=True)
    return {"fetched": fetched, "added": added, "details": details, "failed": failed}


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="정책 발표 수집")
    p.add_argument("--db", default=str(Path(__file__).resolve().parent.parent / "data" / "macro.sqlite3"))
    p.add_argument("--check", action="store_true", help="저장하지 않고 분류·발췌·전망 수정폭만 출력")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.check:
        items: list[dict[str, Any]] = []
        for feed in SOURCES:
            try:
                items += fetch_feed(feed)
            except PolicyError as e:
                print(f"{feed.label}: {e}", file=sys.stderr)
        for a in by_area(items, per_area=50):
            print(f"[{a['area']}] {a['total']}건")
            for i in a["items"]:
                print(f"  {i['date']} {i['source']} {KIND_KO[i['kind']]} | {i['title']}")
                if i.get("excerpt"):
                    print(f"      발췌: {i['excerpt']}")
        latest = outlook(items)
        for r in latest["items"] if latest else []:
            now_value = f"{r['current']}%" if r["current"] is not None else f"({r['direction']})"
            print(f"전망 수정 {latest['statementDate']} {r['year']}년 {r['label']}: {r['previous']}% -> {now_value}")
        print(f"분류되지 않아 싣지 않는 항목: {sum(1 for i in items if not i['area'])}건")
        return 0
    res = sync(PolicyStore(args.db))
    print(f"받음 {res['fetched']}건, 새로 저장 {res['added']}건, 발췌 {res['details']}건" + (f", 실패: {res['failed']}" if res["failed"] else ""))
    return 0 if not res["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
