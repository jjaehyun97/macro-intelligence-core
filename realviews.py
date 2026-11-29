"""수집한 실제 지표로 만드는 화면 묶음: 세계 현황, 자산시장, 가계, 경기 스트레스.
build 는 여기에 직업군·산업별 금리 노출(sectors)과 기준선·전파 경로·시나리오(baselines)를 한 묶음으로 합친다.

여기서 내놓는 수치는 모두 ObservationStore 의 관측값이거나 그 값으로 한 단순 계산(전년 대비, 표준점수,
기간 수익률, 과거 결정 뒤 중앙값)이다. 전망·해석 문장은 만들지 않는다. 지표가 없으면 그 항목을 뺀다.
판정 기준(임계값)은 숨기지 않고 결과에 함께 싣는다.
"""
from __future__ import annotations

import logging
import statistics
from datetime import date, timedelta
from typing import Any, Callable, Mapping, Optional, Sequence

from . import sectors
from .collect import period_end

SOURCE_NAMES = {"ecos": "한국은행 ECOS", "fred": "FRED(세인트루이스 연준)", "bis": "BIS", "ecb": "ECB", "oecd": "OECD",
                "eurostat": "Eurostat", "worldbank": "World Bank", "bls": "미 노동통계국(BLS)", "bcb": "브라질 중앙은행",
                "ibge": "브라질 통계청(IBGE)", "upbit": "업비트", "coinbase": "Coinbase", "binance": "Binance",
                "treasury": "미 재무부", "coingecko": "CoinGecko", "gdelt": "GDELT"}
Row = tuple[date, str, float, str, str]          # (기간 끝 날짜, period, 값, 단위, 출처)


def _rows(obs: Any, indicator: str, as_of: str) -> list[Row]:
    out: list[Row] = []
    for r in obs.get_as_of(indicator, as_of):
        try:
            out.append((period_end(r["period"]), r["period"], float(r["value"]), r.get("unit") or "",
                        SOURCE_NAMES.get(str(r.get("source") or "").split(":")[0], "")))
        except (TypeError, ValueError):
            continue
    return out


def _before(rows: Sequence[Row], target: date, tolerance: int) -> Optional[Row]:
    """target 이전의 마지막 값. target 에서 tolerance 일보다 오래된 값이면 None(다른 시점을 비교하지 않는다)."""
    hit = None
    for r in rows:
        if r[0] > target:
            break
        hit = r
    return hit if hit and (target - hit[0]).days <= tolerance else None


def _tolerance(rows: Sequence[Row]) -> int:
    """관측 간격에 맞춘 허용 오차(일). 일간 10, 월간 45, 분기 100, 연간 200."""
    if len(rows) < 2:
        return 45
    gap = (rows[-1][0] - rows[-2][0]).days
    return 10 if gap <= 7 else 45 if gap <= 45 else 100 if gap <= 100 else 200


def _ago(rows: Sequence[Row], days: int) -> Optional[Row]:
    return _before(rows, rows[-1][0] - timedelta(days=days), _tolerance(rows)) if rows else None


def pct_change(rows: Sequence[Row], days: int) -> Optional[float]:
    old = _ago(rows, days)
    return None if old is None or old[2] == 0 else round((rows[-1][2] / old[2] - 1) * 100, 2)


def diff(rows: Sequence[Row], days: int) -> Optional[float]:
    old = _ago(rows, days)
    return None if old is None else round(rows[-1][2] - old[2], 4)


def yoy_series(rows: Sequence[Row]) -> list[Row]:
    """각 시점의 전년 대비 증감률(%) 시계열."""
    tol, out = _tolerance(rows), []
    for i, r in enumerate(rows):
        old = _before(rows[: i + 1], r[0] - timedelta(days=365), tol)
        if old is not None and old[2] != 0:
            out.append((r[0], r[1], round((r[2] / old[2] - 1) * 100, 2), "%", r[4]))
    return out


def zscore(values: Sequence[float], window: int = 120) -> Optional[float]:
    """마지막 값이 직전 window 개 값의 평균에서 몇 표준편차 떨어졌는지. 표본 12개 미만이면 None."""
    hist = list(values[-window - 1:-1])
    if len(hist) < 12:
        return None
    sd = statistics.pstdev(hist)
    return None if sd == 0 else round((values[-1] - statistics.fmean(hist)) / sd, 2)


def _point(rows: Sequence[Row], digits: int = 2) -> Optional[dict[str, Any]]:
    if not rows:
        return None
    _, period, value, unit, source = rows[-1]
    return {"value": round(value, digits), "unit": unit, "period": period, "source": source}


# ── 세계 현황 ──────────────────────────────────────────────────────────────
# (코드, 이름, 정책금리, 물가(종류, 지표), 성장(종류, 지표), 실업률, 경기선행지수)
COUNTRIES: tuple[tuple[str, str, Optional[str], Optional[tuple[str, str]], Optional[tuple[str, str]], Optional[str], Optional[str]], ...] = (
    ("KR", "한국", "KR_BASE_RATE", ("yoy", "KR_CPI"), ("val", "KR_GDP_YOY"), "KR_UNEMP_SA", "KR_CLI"),
    ("US", "미국", "FED_UPPER", ("yoy", "US_CPI"), ("yoy", "US_GDP_REAL"), "US_UNRATE", "US_CLI"),
    ("EU", "유로지역", "ECB_DFR", ("val", "EA_HICP_YOY"), None, "EA_UNEMP", None),
    ("JP", "일본", "POLICY_RATE_JP", ("val", "JP_CPI_YOY_WB"), ("val", "JP_GDP_GROWTH_WB"), None, "JP_CLI"),
    ("CN", "중국", "POLICY_RATE_CN", ("val", "CN_CPI_YOY_WB"), ("val", "CN_GDP_GROWTH_WB"), None, "CN_CLI"),
    ("GB", "영국", "POLICY_RATE_GB", None, None, None, None),
    ("BR", "브라질", "BR_SELIC", None, None, "BR_UNEMP", None),
    ("TR", "튀르키예", "POLICY_RATE_TR", ("val", "TR_CPI_YOY_WB"), None, None, None),
    ("ID", "인도네시아", "POLICY_RATE_ID", ("val", "ID_CPI_YOY_WB"), ("val", "ID_GDP_GROWTH_WB"), "ID_UNEMP_WB", "ID_CLI"),
    ("VN", "베트남", None, ("val", "VN_CPI_YOY_WB"), ("val", "VN_GDP_GROWTH_WB"), "VN_UNEMP_WB", None),
)
STANCE_BP = 25           # 최근 12개월 정책금리 변화가 이 값 이상이면 긴축·완화로 분류


def _metric(obs: Any, spec: Optional[tuple[str, str]], as_of: str) -> Optional[dict[str, Any]]:
    if spec is None:
        return None
    kind, ind = spec
    rows = _rows(obs, ind, as_of)
    return _point(yoy_series(rows) if kind == "yoy" else rows)


def policy_rate(rows: Sequence[Row]) -> Optional[dict[str, Any]]:
    """현재 정책금리, 12개월 변화(bp), 마지막으로 바뀐 시점. 기조는 12개월 변화의 부호로만 정한다."""
    point = _point(rows)
    if point is None:
        return None
    d12 = diff(rows, 365)
    bp = None if d12 is None else round(d12 * 100)
    last = None
    for prev, cur in zip(reversed(rows[:-1]), reversed(rows)):
        if cur[2] != prev[2]:
            last = {"period": cur[1], "bp": round((cur[2] - prev[2]) * 100)}
            break
    stance = None if bp is None else "tightening" if bp >= STANCE_BP else "easing" if bp <= -STANCE_BP else "neutral"
    return {**point, "change12mBp": bp, "stance": stance, "lastChange": last}


def world(obs: Any, as_of: str) -> Optional[dict[str, Any]]:
    countries = []
    for code, name, rate, cpi, gdp, unemp, cli in COUNTRIES:
        row = {"code": code, "name": name,
               "policyRate": policy_rate(_rows(obs, rate, as_of)) if rate else None,
               "inflation": _metric(obs, cpi, as_of), "growth": _metric(obs, gdp, as_of),
               "unemployment": _point(_rows(obs, unemp, as_of)) if unemp else None,
               "leadingIndex": _point(_rows(obs, cli, as_of)) if cli else None}
        if any(row[k] for k in ("policyRate", "inflation", "growth", "unemployment", "leadingIndex")):
            countries.append(row)
    if not countries:
        return None
    stances = [c["policyRate"]["stance"] for c in countries if c["policyRate"] and c["policyRate"]["stance"]]
    return {"asOf": as_of, "countries": countries, "stanceRuleBp": STANCE_BP,
            "stanceCount": {s: stances.count(s) for s in ("tightening", "neutral", "easing")},
            "worldGrowth": _point(_rows(obs, "WORLD_GDP_GROWTH_WB", as_of)),
            "note": "각 기관이 발표한 값입니다. 정책 기조는 최근 12개월 정책금리 변화의 부호로만 분류했고, 전망이 아닙니다. "
                    "연간 통계(World Bank)는 기준 연도가 다를 수 있습니다."}


# ── 자산시장 ──────────────────────────────────────────────────────────────
# (지표, 이름, 분류, 변화 표기: pct=수익률 %, bp=금리 변화 bp)
ASSETS: tuple[tuple[str, str, str, str], ...] = (
    ("KR_KOSPI", "코스피", "equity", "pct"), ("KR_KOSDAQ", "코스닥", "equity", "pct"), ("SP500", "S&P 500", "equity", "pct"),
    ("NASDAQ", "나스닥 종합", "equity", "pct"), ("NIKKEI225", "닛케이 225", "equity", "pct"),
    ("BTC_KRW", "비트코인(원)", "crypto", "pct"), ("ETH_KRW", "이더리움(원)", "crypto", "pct"), ("BTC_USD", "비트코인(달러)", "crypto", "pct"),
    ("WTI", "WTI 유가", "commodity", "pct"), ("BRENT", "브렌트 유가", "commodity", "pct"), ("COPPER", "구리", "commodity", "pct"),
    ("USDKRW", "원/달러 환율", "fx", "pct"), ("USDJPY", "엔/달러 환율", "fx", "pct"), ("DXY_BROAD", "달러지수(광의)", "fx", "pct"),
    ("KR_KTB3Y", "국고채 3년", "rate", "bp"), ("KR_KTB10Y", "국고채 10년", "rate", "bp"), ("UST10Y", "미 국채 10년", "rate", "bp"),
    ("VIX", "VIX 변동성지수", "vol", "pct"),
)
SPANS = (("w1", 7), ("m1", 30), ("m3", 91), ("y1", 365))
EVENT_ASSETS = ("KR_KOSPI", "KR_KOSDAQ", "USDKRW", "KR_KTB3Y")
EVENT_DAYS = 20          # 결정 뒤 거래일 수
EVENT_MIN_N = 3          # 사례가 이보다 적으면 통계를 내지 않는다


def _spark(rows: Sequence[Row], n: int = 60) -> list[float]:
    tail = rows[-260:]
    step = max(1, len(tail) // n)
    picked = tail[::-1][::step][::-1]
    return [round(r[2], 4) for r in picked]


def asset_cards(obs: Any, as_of: str) -> list[dict[str, Any]]:
    cards = []
    for ind, name, cls, mode in ASSETS:
        rows = _rows(obs, ind, as_of)
        if len(rows) < 2:
            continue
        daily = _tolerance(rows) <= 10
        change: dict[str, Optional[float]] = {}
        for key, days in SPANS:
            if not daily and key in ("w1", "m1", "m3"):        # 월간 지표: 주간 변화 없음, 1·3개월은 1·3개 시점 전과 비교
                back = {"m1": 1, "m3": 3}.get(key)
                old = rows[-1 - back][2] if back and len(rows) > back else None
                change[key] = None if not old else round((rows[-1][2] / old - 1) * 100, 2)
            elif mode == "bp":
                d = diff(rows, days)
                change[key] = None if d is None else round(d * 100, 1)
            else:
                change[key] = pct_change(rows, days)
        cards.append({"id": ind, "name": name, "cls": cls, "mode": mode, **(_point(rows, 4) or {}),
                      "change": change, "series": _spark(rows)})
    return cards


def decisions(rate_rows: Sequence[Row], meeting_dates: Sequence[str]) -> list[tuple[date, str]]:
    """과거 금통위 결정 (날짜, hike|hold|cut). 기준금리가 바뀐 날은 변경, 회의일에 그대로면 동결."""
    events: dict[date, str] = {}
    for prev, cur in zip(rate_rows, rate_rows[1:]):
        if cur[2] != prev[2]:
            events[cur[0]] = "hike" if cur[2] > prev[2] else "cut"
    first, last = (rate_rows[0][0], rate_rows[-1][0]) if rate_rows else (date.max, date.min)
    for m in meeting_dates:
        d = date.fromisoformat(m)
        if not first <= d <= last:
            continue
        # 변경이 회의 당일이나 다음 영업일에 반영된 경우 동결로 세지 않는다
        if not any(d <= e <= d + timedelta(days=4) for e in events):
            events[d] = "hold"
    return sorted(events.items())


def after_decisions(obs: Any, as_of: str, meeting_dates: Sequence[str]) -> Optional[dict[str, Any]]:
    """과거 결정 뒤 EVENT_DAYS 거래일 동안의 자산 움직임(중앙값·오른 비율). 예측이 아니라 지난 사례의 집계다."""
    events = decisions(_rows(obs, "KR_BASE_RATE", as_of), meeting_dates)
    modes = {a[0]: a for a in ASSETS}
    out_assets = []
    for ind in EVENT_ASSETS:
        rows = _rows(obs, ind, as_of)
        if len(rows) < EVENT_DAYS + 2:
            continue
        days = [r[0] for r in rows]
        moves: dict[str, list[float]] = {"hike": [], "hold": [], "cut": []}
        for d, label in events:
            base = max((i for i, x in enumerate(days) if x < d), default=None)       # 결정 전날 종가
            if base is None or base + EVENT_DAYS >= len(rows) or (d - days[base]).days > 7:
                continue
            a, b = rows[base][2], rows[base + EVENT_DAYS][2]
            moves[label].append((b - a) * 100 if modes[ind][3] == "bp" else (b / a - 1) * 100 if a else 0.0)
        stats = {}
        for label, xs in moves.items():
            stats[label] = None if len(xs) < EVENT_MIN_N else {
                "n": len(xs), "median": round(statistics.median(xs), 2), "upShare": round(sum(x > 0 for x in xs) / len(xs) * 100),
                "min": round(min(xs), 2), "max": round(max(xs), 2)}
        if any(stats.values()):
            out_assets.append({"id": ind, "name": modes[ind][1], "mode": modes[ind][3], "byDecision": stats,
                               "from": rows[0][1][:7], "source": rows[-1][4]})
    if not out_assets:
        return None
    return {"days": EVENT_DAYS, "minN": EVENT_MIN_N, "assets": out_assets,
            "note": f"과거 금통위 결정 전날 종가에서 {EVENT_DAYS}거래일 뒤까지의 변화를 결정 종류별로 모은 것입니다. "
                    "사례 수가 적고, 같은 기간의 다른 요인을 구분하지 않습니다. 예측이 아닙니다."}


def markets(obs: Any, as_of: str, meeting_dates: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    cards = asset_cards(obs, as_of)
    if not cards:
        return None
    return {"asOf": as_of, "assets": cards, "afterDecision": after_decisions(obs, as_of, meeting_dates),
            "note": "가격·금리는 각 출처의 발표값이고, 변화율은 그 값으로 계산했습니다. 기대수익률이나 전망은 싣지 않습니다."}


# ── 가계 ──────────────────────────────────────────────────────────────────
# (키, 지표, 이름, 계산: level|yoy|diff12, 나쁜 방향: high|low|None, 소수 자릿수)
HOUSEHOLD: tuple[tuple[str, str, str, str, Optional[str], int], ...] = (
    ("hhCreditYoy", "KR_HOUSEHOLD_CREDIT", "가계신용 잔액(전년 대비)", "yoy", "high", 1),
    ("housingLoanYoy", "KR_HOUSING_LOAN", "주택담보대출 잔액(전년 대비)", "yoy", "high", 1),
    ("mortgageRate", "KR_LOAN_RATE_MORTGAGE", "주택담보대출 금리(신규)", "level", "high", 2),
    ("hhLoanRate", "KR_LOAN_RATE_HH", "가계대출 금리(신규)", "level", "high", 2),
    ("aptSeoulYoy", "KR_APT_SEOUL", "서울 아파트 매매가격지수(전년 대비)", "yoy", "high", 1),
    ("housePriceCsi", "KR_HOUSE_PRICE_CSI", "주택가격전망 CSI", "level", "high", 0),
    ("ccsi", "KR_CCSI", "소비자심리지수", "level", "low", 1),
    ("hhDelinq", "KR_HH_DELINQ", "은행 가계대출 연체율", "level", "high", 2),
    ("cardDelinq", "KR_CARD_DELINQ", "카드대출 연체율", "level", "high", 2),
    ("cardCashYoy", "KR_CARD_CASH_ADV", "카드 현금서비스 이용액(전년 대비)", "yoy", "high", 1),
    ("marginLoanYoy", "KR_MARGIN_LOAN", "신용거래융자 잔액(전년 대비)", "yoy", "high", 1),
    ("investorDepositYoy", "KR_INVESTOR_DEPOSIT", "투자자예탁금(전년 대비)", "yoy", None, 1),
    ("expectedInflation", "KR_EXPECTED_INFLATION", "기대인플레이션율(1년)", "level", "high", 1),
)
WATCH_Z, WARNING_Z = 0.75, 1.5


def level_of(z: Optional[float], bad_when: Optional[str]) -> str:
    """표준점수가 나쁜 방향으로 WATCH_Z·WARNING_Z 를 넘으면 주의·경고. 방향이 없거나 z 가 없으면 안정으로 둔다."""
    if z is None or bad_when is None:
        return "stable"
    adverse = z if bad_when == "high" else -z
    return "warning" if adverse >= WARNING_Z else "watch" if adverse >= WATCH_Z else "stable"


def indicator(obs: Any, as_of: str, key: str, ind: str, name: str, calc: str, bad_when: Optional[str],
              digits: int) -> Optional[dict[str, Any]]:
    raw = _rows(obs, ind, as_of)
    rows = yoy_series(raw) if calc == "yoy" else raw
    if not rows:
        return None
    z = zscore([r[2] for r in rows])
    d12 = diff(rows, 365)
    return {"key": key, "id": ind, "name": name, "value": round(rows[-1][2], digits), "unit": "%" if calc == "yoy" else rows[-1][3],
            "period": rows[-1][1], "source": rows[-1][4], "change12m": None if d12 is None else round(d12, 2),
            "z": z, "badWhen": bad_when, "level": level_of(z, bad_when), "series": [round(r[2], 2) for r in rows[-36:]]}


# 행동 패턴: (id, 제목, 누구, [(지표 키, 값 종류, 비교, 기준, 설명)]). 조건을 채운 개수로 단계를 정한다.
PATTERNS: tuple[tuple[str, str, str, tuple[tuple[str, str, str, float, str], ...]], ...] = (
    ("housing-rush", "주택 매수 쏠림", "무주택 실수요자, 주택 매수를 앞둔 가구", (
        ("housePriceCsi", "value", ">=", 110, "주택가격전망 CSI가 110 이상(상승 예상 우세)"),
        ("aptSeoulYoy", "value", ">=", 3, "서울 아파트 매매가격이 전년 대비 3% 이상 상승"),
        ("housingLoanYoy", "value", ">=", 5, "주택담보대출 잔액이 전년 대비 5% 이상 증가"))),
    ("leveraged-investing", "빚을 낸 투자 확대", "주식·가상자산 개인 투자자", (
        ("marginLoanYoy", "value", ">=", 20, "신용거래융자 잔액이 전년 대비 20% 이상 증가"),
        ("investorDepositYoy", "value", ">=", 20, "투자자예탁금이 전년 대비 20% 이상 증가"))),
    ("repayment-burden", "상환 부담 누적", "변동금리 차주, 다중채무자, 자영업 가구", (
        ("mortgageRate", "change12m", ">=", 0.3, "주택담보대출 금리가 1년 전보다 0.3%p 이상 상승"),
        ("hhDelinq", "change12m", ">", 0, "은행 가계대출 연체율이 1년 전보다 상승"),
        ("cardDelinq", "change12m", ">", 0, "카드대출 연체율이 1년 전보다 상승"),
        ("cardCashYoy", "value", ">=", 5, "카드 현금서비스 이용액이 전년 대비 5% 이상 증가"))),
)


def patterns(indicators: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key = {i["key"]: i for i in indicators}
    out = []
    for pid, title, who, conds in PATTERNS:
        checks = []
        for key, field, op, limit, text in conds:
            item = by_key.get(key)
            value = item.get(field) if item else None
            if value is None:
                continue
            met = value >= limit if op == ">=" else value > limit
            checks.append({"key": key, "text": text, "met": bool(met), "value": value,
                           "unit": "%p" if field == "change12m" else item["unit"], "period": item["period"]})
        if not checks:
            continue
        n = sum(c["met"] for c in checks)
        level = "warning" if n >= 2 and n >= len(checks) - 1 else "watch" if n >= 1 else "stable"
        out.append({"id": pid, "title": title, "who": who, "level": level, "met": n, "total": len(checks), "checks": checks})
    return out


def household(obs: Any, as_of: str) -> Optional[dict[str, Any]]:
    items = [x for x in (indicator(obs, as_of, *spec) for spec in HOUSEHOLD) if x]
    if not items:
        return None
    return {"asOf": as_of, "indicators": items, "patterns": patterns(items),
            "rule": {"watchZ": WATCH_Z, "warningZ": WARNING_Z},
            "note": "지표는 한국은행 ECOS 발표값입니다. 단계는 과거 대비 표준점수와 화면에 적은 기준으로 정한 규칙 판정이며, "
                    "개별 가구에 대한 진단이 아닙니다."}


# ── 경기 스트레스(정책 진단 탭) ────────────────────────────────────────────
# (지표, 이름, 계산, 나쁜 방향, 가중치). 묶음 안의 가중치 합은 1.
STRESS = {
    "domestic": (("KR_RETAIL", "소매판매(전년 대비)", "yoy", "low", 0.2), ("KR_EMPLOYED", "취업자 수(전년 대비)", "yoy", "low", 0.2),
                 ("KR_HOUSEHOLD_CREDIT", "가계신용(전년 대비)", "yoy", "high", 0.2), ("KR_APT_SEOUL", "서울 아파트값(전년 대비)", "yoy", "high", 0.15),
                 ("USDKRW", "원/달러 환율", "level", "high", 0.15), ("KR_EXPORTS", "수출(전년 대비)", "yoy", "low", 0.1)),
    "global": (("WTI", "WTI 유가", "level", "high", 0.35), ("US_CPI", "미국 소비자물가(전년 대비)", "yoy", "high", 0.35),
               ("DXY_BROAD", "달러지수(광의)", "level", "high", 0.3)),
}


def stress(obs: Any, as_of: str) -> Optional[dict[str, Any]]:
    out: dict[str, Any] = {}
    for group, specs in STRESS.items():
        rows = []
        for ind, name, calc, bad_when, weight in specs:
            item = indicator(obs, as_of, ind, ind, name, calc, bad_when, 2)
            if item and item["z"] is not None:
                rows.append({"id": ind, "label": name, "value": item["value"], "unit": item["unit"], "period": item["period"],
                             "source": item["source"], "z": item["z"], "badWhen": bad_when, "weight": weight})
        total = sum(r["weight"] for r in rows)
        if not rows or total <= 0:
            continue
        for r in rows:                       # 빠진 지표가 있으면 남은 지표로 가중치를 다시 나눈다
            r["weight"] = round(r["weight"] / total, 4)
        out[group] = rows
    if not out:
        return None
    return {"asOf": as_of, **{g: out.get(g, []) for g in STRESS},
            "note": "표준점수(z)는 각 지표의 최근 값이 지난 기간 평균에서 얼마나 벗어났는지입니다(일간 120일, 월·분기 120개 시점 이내)."}


def _part(name: str, make: Callable[[], Any]) -> Any:
    """나중에 더한 묶음 하나. 만들다 실패하면 그 키만 None 이 되고 나머지 묶음은 그대로 나간다.
    사유는 예외 종류만 로그에 남긴다(값·경로는 남기지 않는다)."""
    try:
        return make()
    except Exception as e:
        logging.getLogger(__name__).warning("화면 묶음 %s 실패(%s)", name, type(e).__name__)
        return None


def build(obs: Any, as_of: str, meeting_dates: Sequence[str] = (),
          configs: Optional[Mapping[str, Mapping[str, Any]]] = None,
          selections: Optional[Mapping[str, Mapping[str, Any]]] = None) -> dict[str, Any]:
    """화면 묶음의 `real` 키. 만들 수 없는 부분은 None.

    world·markets·household·stress 는 이 모듈이, sectors(직업군·산업별 금리 노출)는 sectors 가,
    targets(통계적 기준선)·transmission(금리 전파 경로)·scenarios(시나리오 가정 경로와 과거 자산 움직임)는 baselines 가 만든다.
    configs 는 기준선 설정 {대상 id: 설정}(learning.active_configs). 없으면 기본 설정이다.
    selections 는 점수로 고른 설정의 선택 정보 {대상 id: {selectedOn, status}}(learning.active_selections)다."""
    from . import baselines          # baselines 가 이 모듈을 불러오므로 함수 안에서 가져온다(순환 방지)
    return {"world": world(obs, as_of), "markets": markets(obs, as_of, meeting_dates),
            "household": household(obs, as_of), "stress": stress(obs, as_of),
            "sectors": _part("sectors", lambda: sectors.build(obs, as_of)),
            "targets": _part("targets", lambda: baselines.build_targets(obs, as_of, configs, selections)),
            "transmission": _part("transmission", lambda: baselines.build_transmission(obs, as_of, meeting_dates)),
            "scenarios": _part("scenarios", lambda: baselines.build_scenarios(obs, as_of, meeting_dates))}
