"""수집한 실제 지표로 만드는 화면 묶음: 세계 현황, 자산시장, 가계, 경기 스트레스, 정책 발표.
build 는 여기에 직업군·산업별 금리 노출(sectors)과 기준선·전파 경로·시나리오(baselines)를 한 묶음으로 합친다.

여기서 내놓는 수치는 모두 ObservationStore 의 관측값이거나 그 값으로 한 단순 계산(전년 대비, 표준점수, 기간 수익률,
두 금리의 차, 과거 결정 뒤 중앙값)이다. 계산한 값에는 계산식(formula)을 함께 싣는다. 기관이 발표한 전망은 기관 이름·대상 연도·
조회일과 함께 그대로 옮기고, 이 모듈이 전망이나 해석 문장을 만들지는 않는다. 지표가 없으면 그 항목을 뺀다.
판정 기준(임계값)은 숨기지 않고 결과에 함께 싣고, 공식 기준인지 개발자가 정한 기준인지(official)를 항목마다 밝힌다.
"""
from __future__ import annotations

import bisect
import logging
import statistics
from datetime import date, timedelta
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence

from . import sectors
from .collect import forecast_key, period_end

SOURCE_NAMES = {"ecos": "한국은행 ECOS", "fred": "FRED(세인트루이스 연준)", "bis": "BIS", "ecb": "ECB", "oecd": "OECD",
                "eurostat": "Eurostat", "worldbank": "World Bank", "bls": "미 노동통계국(BLS)", "bcb": "브라질 중앙은행",
                "ibge": "브라질 통계청(IBGE)", "upbit": "업비트", "coinbase": "Coinbase", "binance": "Binance",
                "treasury": "미 재무부", "coingecko": "CoinGecko", "gdelt": "GDELT", "imf": "IMF",
                "ofr": "미 금융조사국(OFR)", "estat": "일본 정부통계(e-Stat)"}
Row = tuple[date, str, float, str, str]          # (기간 끝 날짜, period, 값, 단위, 출처)
# 기간 끝에서 기준일까지 이 일수를 넘으면 오래됨(stale)으로 표시한다. 개발자가 정한 값이다(공식 기준 없음)
STALE_AFTER = {"D": 7, "W": 21, "M": 92, "Q": 190, "A": 730}
STALE_NOTE = ("stale 은 값의 기간 끝에서 기준일까지 지난 날이 일간 7일, 주간 21일, 월간 92일, 분기 190일, 연간 730일을 넘었다는 표시입니다. "
              "이 일수는 개발자가 정한 기준입니다. 값은 지우지 않고 마지막 기준일 그대로 보여 줍니다.")
DEV = "개발자가 정한 기준"


class _Cached:
    """한 번의 build 안에서 같은 지표를 여러 묶음이 다시 읽지 않게 한다. get_as_of 결과만 기억한다."""

    def __init__(self, obs: Any) -> None:
        self._obs, self._memo = obs, {}

    def get_as_of(self, indicator: str, as_of: str, period: Optional[str] = None) -> list[dict[str, Any]]:
        key = (indicator, as_of, period)
        if key not in self._memo:
            self._memo[key] = self._obs.get_as_of(indicator, as_of) if period is None else self._obs.get_as_of(indicator, as_of, period)
        return list(self._memo[key])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._obs, name)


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


def frequency(rows: Sequence[Row]) -> str:
    """관측 주기. 기간 표기로 가른다: YYYY 연(A), YYYYQn 분기(Q), YYYY-MM 월(M), 날짜는 일(D).
    날짜 표기인데 최근 간격의 중앙값이 6일 이상이면 주(W), 월 표기인데 80일 이상이면 분기(Q. 분기 값을 첫 달로 적는 계열)다."""
    p = rows[-1][1]
    if len(p) == 4:
        return "A"
    if "Q" in p:
        return "Q"
    tail = rows[-6:]
    gaps = sorted((b[0] - a[0]).days for a, b in zip(tail, tail[1:]))
    gap = gaps[len(gaps) // 2] if gaps else 0
    if len(p) == 7:
        return "Q" if gap >= 80 else "M"
    return "W" if gap >= 6 else "D"


def freshness(rows: Sequence[Row], as_of: str) -> dict[str, Any]:
    """주기, 기간 끝에서 기준일까지 지난 날, 오래됨 표시. 멈춘 계열도 값은 그대로 두고 표시만 한다."""
    freq = frequency(rows)
    age = max(0, (date.fromisoformat(as_of) - rows[-1][0]).days)
    return {"frequency": freq, "ageDays": age, "stale": age > STALE_AFTER[freq]}


# ── 두 지표로 계산하는 값 ──────────────────────────────────────────────────
class Derived(NamedTuple):
    a: str
    b: str
    op: str            # diff: a − b, ratio: a ÷ b × 100
    unit: str
    formula: str       # 화면에 그대로 싣는 계산식


_SCALE = {"천달러": 1e3, "백만달러": 1e6, "십억달러": 1e9}       # ratio 는 두 값의 단위를 맞춘 뒤 나눈다
DERIVED: dict[str, Derived] = {
    "KR_TERM_10Y3Y": Derived("KR_KTB10Y", "KR_KTB3Y", "diff", "%p", "국고채 10년 금리 − 국고채 3년 금리"),
    "KR_KTB3Y_BASE": Derived("KR_KTB3Y", "KR_BASE_RATE", "diff", "%p", "국고채 3년 금리 − 한국은행 기준금리"),
    "KR_MSB91_BASE": Derived("KR_MSB91", "KR_BASE_RATE", "diff", "%p", "통안증권 91일 금리 − 한국은행 기준금리"),
    "KR_CREDIT_SPREAD_AA": Derived("KR_CORP_AA3Y", "KR_KTB3Y", "diff", "%p", "회사채 3년(AA-) 금리 − 국고채 3년 금리"),
    "KR_CREDIT_SPREAD_BBB": Derived("KR_CORP_BBB3Y", "KR_KTB3Y", "diff", "%p", "회사채 3년(BBB-) 금리 − 국고채 3년 금리"),
    "KR_CP_MSB91": Derived("KR_CP91", "KR_MSB91", "diff", "%p", "CP 91일 금리 − 통안증권 91일 금리"),
    "KR_US_10Y": Derived("KR_KTB10Y", "UST10Y", "diff", "%p", "국고채 10년 금리 − 미 국채 10년 금리"),
    "KR_US_POLICY": Derived("KR_BASE_RATE", "FED_UPPER", "diff", "%p", "한국은행 기준금리 − 미 연방기금금리 목표 범위 상단"),
    "US_TERM_10Y2Y": Derived("UST10Y", "UST2Y", "diff", "%p", "미 국채 10년 금리 − 미 국채 2년 금리"),
    "KR_LOAN_DEPOSIT_SPREAD": Derived("KR_LOAN_RATE_STOCK", "KR_DEPOSIT_RATE_STOCK", "diff", "%p",
                                      "총대출 금리(잔액 기준) − 총수신 금리(잔액 기준)"),
    "KR_ST_DEBT_TO_RESERVES": Derived("KR_ST_EXT_DEBT", "KR_FX_RESERVES", "ratio", "%",
                                      "단기외채 ÷ 외환보유액 × 100 (같은 분기 말 값끼리)"),
}


def _join(a: Row, b: Row, spec: Derived) -> Optional[Row]:
    if spec.op == "diff":
        value = a[2] - b[2]
    else:
        sa, sb = _SCALE.get(a[3]), _SCALE.get(b[3])
        if not sa or not sb or b[2] == 0:          # 단위를 모르면 나누지 않는다
            return None
        value = a[2] * sa / (b[2] * sb) * 100
    source = a[4] if a[4] == b[4] else "·".join(x for x in (a[4], b[4]) if x)
    return (a[0], a[1], round(value, 4), spec.unit, source)


def derived_rows(obs: Any, key: str, as_of: str) -> list[Row]:
    """두 지표로 계산한 시계열. 기간 끝 날짜가 같은 값끼리만 계산한다(분기 말과 그 달 말은 같은 날짜다).
    한쪽에만 값이 있는 날은 건너뛴다. 다른 날의 값을 끌어다 쓰지 않는다."""
    spec = DERIVED[key]
    other = {r[0]: r for r in _rows(obs, spec.b, as_of)}
    out = []
    for r in _rows(obs, spec.a, as_of):
        row = _join(r, other[r[0]], spec) if r[0] in other else None
        if row:
            out.append(row)
    return out


def series_of(obs: Any, ind: str, as_of: str) -> list[Row]:
    return derived_rows(obs, ind, as_of) if ind in DERIVED else _rows(obs, ind, as_of)


def _components(obs: Any, key: str, as_of: str, day: date) -> list[dict[str, Any]]:
    """계산에 쓴 두 값(같은 날짜)."""
    out = []
    for ind in (DERIVED[key].a, DERIVED[key].b):
        hit = next((r for r in reversed(_rows(obs, ind, as_of)) if r[0] == day), None)
        if hit:
            out.append({"id": ind, "value": round(hit[2], 4), "unit": hit[3], "period": hit[1], "source": hit[4]})
    return out


def _part(name: str, make: Callable[[], Any]) -> Any:
    """묶음 하나. 만들다 실패하면 그 키만 None 이 되고 나머지 묶음은 그대로 나간다.
    사유는 예외 종류만 로그에 남긴다(값·경로는 남기지 않는다)."""
    try:
        return make()
    except Exception as e:
        logging.getLogger(__name__).warning("화면 묶음 %s 실패(%s)", name, type(e).__name__)
        return None


# ── 세계 현황 ──────────────────────────────────────────────────────────────
class Series(NamedTuple):
    indicator: str
    kind: str = "val"          # val: 발표값 그대로, yoy: 수준 값으로 전년 대비 계산
    alt: bool = False          # 대체 계열인가(연간 통계, 월간 정책금리, 전 영업일 평균 환율). 쓰이면 fallback 이 True 다


def _s(*ids: str) -> tuple[Series, ...]:
    """후보 계열 목록. 이름 앞에 ~ 를 붙이면 대체 계열, yoy: 를 붙이면 전년 대비를 계산한다."""
    out = []
    for i in ids:
        alt, name = i.startswith("~"), i.lstrip("~")
        out.append(Series(name[4:], "yoy", alt) if name.startswith("yoy:") else Series(name, "val", alt))
    return tuple(out)


class Country(NamedTuple):
    """나라별 지표 후보. 항목마다 후보 가운데 기간 끝이 가장 늦은 계열을 쓴다(같으면 앞에 적은 것).
    연간 World Bank 값(_WB) 같은 대체 계열(~)은 더 새 월·분기 값이 없을 때만 쓰이고, 그때 fallback 이 True 다."""
    code: str
    name: str
    rate: tuple[Series, ...] = ()
    inflation: tuple[Series, ...] = ()
    growth: tuple[Series, ...] = ()
    unemployment: tuple[Series, ...] = ()
    leading: tuple[Series, ...] = ()
    confidence: tuple[Series, ...] = ()
    bond10y: tuple[Series, ...] = ()
    fx: tuple[Series, ...] = ()
    prefix: str = ""           # 전망 지표 이름의 앞머리(<앞머리>_GDP_FCST_OECD). 비우면 code


COUNTRIES: tuple[Country, ...] = (
    Country("KR", "한국", _s("KR_BASE_RATE"), _s("yoy:KR_CPI"), _s("KR_GDP_YOY", "~KR_GDP_GROWTH_WB"), _s("KR_UNEMP_SA"), _s("KR_CLI"),
            _s("KR_BCI"), _s("KR_KTB10Y"), _s("USDKRW_CLOSE", "~USDKRW")),
    Country("US", "미국", _s("FED_UPPER"), _s("yoy:US_CPI"), _s("yoy:US_GDP_REAL", "~US_GDP_GROWTH_WB"), _s("US_UNRATE"), _s("US_CLI"),
            _s("US_BCI"), _s("UST10Y")),
    Country("EU", "유로지역", _s("ECB_DFR", "~POLICY_RATE_EA"), _s("EA_HICP_YOY"), _s("EA_GDP_YOY"), _s("EA_UNEMP"), (), (),
            _s("EA_10Y"), prefix="EA"),
    Country("JP", "일본", _s("POLICY_RATE_JP_D", "~POLICY_RATE_JP"), _s("JP_CPI_YOY", "JP_CPI_YOY_ESTAT", "~JP_CPI_YOY_WB"),
            _s("JP_GDP_YOY", "~JP_GDP_GROWTH_WB"), _s("JP_UNEMP"), _s("JP_CLI"), _s("JP_BCI"), _s("JP_10Y_M"), _s("USDJPY_BIS", "USDJPY")),
    Country("CN", "중국", _s("POLICY_RATE_CN_D", "~POLICY_RATE_CN"), _s("CN_CPI_YOY", "~CN_CPI_YOY_WB"),
            _s("CN_GDP_YOY", "~CN_GDP_GROWTH_WB"), (), _s("CN_CLI"), _s("CN_BCI"), (), _s("USDCNY_BIS", "USDCNY")),
    Country("GB", "영국", _s("POLICY_RATE_GB_D", "~POLICY_RATE_GB"), _s("GB_CPI_YOY"), _s("GB_GDP_YOY"), _s("GB_UNEMP"), _s("GB_CLI"),
            _s("GB_BCI"), _s("GB_10Y_M"), _s("USDGBP")),
    Country("BR", "브라질", _s("BR_SELIC", "~POLICY_RATE_BR"), _s("BR_CPI_YOY"), _s("BR_GDP_YOY"), _s("BR_UNEMP"), _s("BR_CLI"), (), (),
            _s("USDBRL")),
    Country("TR", "튀르키예", _s("POLICY_RATE_TR_D", "~POLICY_RATE_TR"), _s("TR_CPI_YOY", "TR_HICP_YOY", "~TR_CPI_YOY_WB"),
            _s("TR_GDP_YOY"), _s("TR_UNEMP"), _s("TR_CLI"), (), (), _s("USDTRY")),
    Country("ID", "인도네시아", _s("POLICY_RATE_ID_D", "~POLICY_RATE_ID"), _s("ID_CPI_YOY", "~ID_CPI_YOY_WB"),
            _s("ID_GDP_YOY", "~ID_GDP_GROWTH_WB"), _s("~ID_UNEMP_WB"), _s("ID_CLI"), (), (), _s("USDIDR", "~ID_USD_FX_WB")),
    Country("VN", "베트남", (), _s("VN_CPI_YOY", "~VN_CPI_YOY_WB"), _s("~VN_GDP_GROWTH_WB"), _s("~VN_UNEMP_WB"), (), (), (),
            _s("~VN_USD_FX_WB")),
)
STANCE_BP = 25           # 최근 12개월 정책금리 변화가 이 값 이상이면 긴축·완화로 분류(개발자가 정한 기준)
_BASIS = {"inflation": {"M": "전년동월비", "Q": "전년동기비", "A": "연간 상승률"},
          "growth": {"M": "전년동월비", "Q": "전년동기비", "A": "연간 성장률"}}
# 기관 전망: 변수 -> 기관 꼬리표 -> 전망을 수집하는 나라 앞머리. 지표 이름은 <앞머리>_<GDP|CPI>_FCST_<꼬리표>
FORECASTS: dict[str, dict[str, tuple[str, ...]]] = {
    "growth": {"OECD": ("KR", "US", "JP", "CN", "GB", "BR", "TR", "ID", "EA", "WORLD"),
               "IMF": ("KR", "US", "JP", "CN", "GB", "BR", "TR", "ID", "EA", "WORLD", "VN"), "WB": ("VN",)},
    "inflation": {"OECD": ("KR", "US", "JP", "CN", "BR", "TR", "ID"), "IMF": ("VN",)},
}
_FCST_CODE = {"growth": "GDP", "inflation": "CPI"}
_FCST_LABEL = {"growth": "성장률", "inflation": "물가상승률"}
PUBLICATIONS = {"OECD": "OECD 경제전망(Economic Outlook)", "IMF": "IMF 세계경제전망(World Economic Outlook)",
                "WB": "World Bank 세계경제전망(Global Economic Prospects)"}


def _pick(obs: Any, as_of: str, specs: Sequence[Series]) -> Optional[tuple[str, list[Row], bool]]:
    """후보 가운데 기간 끝이 가장 늦은 계열 (지표, 값, 대체 계열인가). 같으면 앞에 적은 것. 값이 하나도 없으면 None."""
    best: Optional[tuple[str, list[Row], bool]] = None
    for spec in specs:
        raw = _rows(obs, spec.indicator, as_of)
        rows = yoy_series(raw) if spec.kind == "yoy" else raw
        if rows and (best is None or rows[-1][0] > best[1][-1][0]):
            best = (spec.indicator, rows, spec.alt)
    return best


def _metric(obs: Any, as_of: str, specs: Sequence[Series], field: str = "") -> Optional[dict[str, Any]]:
    """나라 지표 한 칸. 값·기준 시점·출처에 더해 어느 지표를 썼는지(indicator), 주기와 오래됨 표시,
    대체 계열을 썼는지(fallback)를 싣는다. fallback 은 더 새 월·분기(정책금리는 일간) 값이 없어 연간 통계 같은
    대체 계열로 채운 칸이다. 후보가 대체 계열 하나뿐인 칸(베트남 성장률 등)도 True 다."""
    hit = _pick(obs, as_of, specs)
    if hit is None:
        return None
    ind, rows, alt = hit
    fresh = freshness(rows, as_of)
    out = {**(_point(rows) or {}), "indicator": ind, **fresh, "fallback": alt}
    if field in _BASIS:
        out["basis"] = _BASIS[field][fresh["frequency"] if fresh["frequency"] in _BASIS[field] else "M"]
    return out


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


def forecast_of(obs: Any, ind: str, as_of: str) -> Optional[dict[str, Any]]:
    """기관 전망 한 계열: 올해(아직 끝나지 않은 해)와 그 뒤 해의 값. 값마다 대상 연도를 싣는다.
    retrieved 는 그 값을 받아 온 날(vintage)이다. 기관이 판을 낸 날이 아니다."""
    year = int(as_of[:4])
    rows = [r for r in obs.get_as_of(ind, as_of) if str(r["period"]) == str(year)]
    rows += [r for r in obs.get_as_of(forecast_key(ind), as_of) if str(r["period"]).isdigit() and int(r["period"]) > year]
    values = []
    for r in rows:
        try:
            values.append({"year": int(r["period"]), "value": round(float(r["value"]), 2)})
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return {"indicator": ind, "unit": "%", "retrieved": max(str(r.get("vintage") or "") for r in rows) or None,
            "source": SOURCE_NAMES.get(str(rows[-1].get("source") or "").split(":")[0], ""), "values": values}


def forecasts(obs: Any, prefix: str, as_of: str) -> list[dict[str, Any]]:
    """한 나라(또는 WORLD)의 기관 전망 목록. 수집된 것만 싣는다."""
    out = []
    for variable, by_tag in FORECASTS.items():
        for tag, prefixes in by_tag.items():
            if prefix not in prefixes:
                continue
            item = forecast_of(obs, f"{prefix}_{_FCST_CODE[variable]}_FCST_{tag}", as_of)
            if item:
                out.append({"variable": variable, "label": _FCST_LABEL[variable], "publication": PUBLICATIONS[tag], **item})
    return out


def _foreign_meetings(today: date) -> dict[str, dict[str, Any]]:
    from . import extsources          # 수집 모듈은 필요할 때만 불러온다
    return {m["country"]: {"bank": m["name"], "date": m["decision"], "start": m["start"], "daysLeft": m["daysLeft"],
                           "source": m["source"], "checked": m["checked"], "note": m["note"]}
            for m in extsources.central_bank_meetings(today) if m.get("decision")}


def next_meetings(as_of: str, upcoming: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
    """나라 코드별 다음 통화정책회의. 한국은 저장된 금통위 일정(upcoming), 미국·유로·일본·영국은 정적 일정 파일에서 읽는다.
    일정 페이지 주소는 싣지 않는다. 파일에 남은 일정이 없는 은행은 빼고, 파일을 못 읽어도 한국 일정은 나간다."""
    today = date.fromisoformat(as_of)
    out = _part("world.meetings", lambda: _foreign_meetings(today)) or {}
    later = sorted(d for d in upcoming if d > as_of)
    if later:
        out["KR"] = {"bank": "한국은행 금융통화위원회", "date": later[0], "start": later[0],
                     "daysLeft": (date.fromisoformat(later[0]) - today).days, "source": "한국은행 통화정책방향 결정회의 일정",
                     "checked": None, "note": ""}
    return out


def world(obs: Any, as_of: str, upcoming: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    meets = _part("world.nextMeeting", lambda: next_meetings(as_of, upcoming)) or {}
    countries = []
    for c in COUNTRIES:
        hit = _pick(obs, as_of, c.rate)
        rate = None
        if hit:
            rate = {**(policy_rate(hit[1]) or {}), "indicator": hit[0], **freshness(hit[1], as_of), "fallback": hit[2]}
        row = {"code": c.code, "name": c.name, "policyRate": rate,
               "inflation": _metric(obs, as_of, c.inflation, "inflation"), "growth": _metric(obs, as_of, c.growth, "growth"),
               "unemployment": _metric(obs, as_of, c.unemployment), "leadingIndex": _metric(obs, as_of, c.leading),
               "businessConfidence": _metric(obs, as_of, c.confidence), "bond10y": _metric(obs, as_of, c.bond10y),
               "fx": _metric(obs, as_of, c.fx),
               "forecasts": _part("world.forecasts", lambda: forecasts(obs, c.prefix or c.code, as_of)) or [],
               "nextMeeting": meets.get(c.code)}
        if any(row[k] for k in ("policyRate", "inflation", "growth", "unemployment", "leadingIndex")):
            countries.append(row)
    if not countries:
        return None
    stances = [c["policyRate"]["stance"] for c in countries if c["policyRate"] and c["policyRate"]["stance"]]
    return {"asOf": as_of, "countries": countries, "stanceRuleBp": STANCE_BP,
            "stanceCount": {s: stances.count(s) for s in ("tightening", "neutral", "easing")},
            "worldGrowth": _point(_rows(obs, "WORLD_GDP_GROWTH_WB", as_of)),
            "worldForecasts": _part("world.worldForecasts", lambda: forecasts(obs, "WORLD", as_of)) or [],
            "staleAfterDays": dict(STALE_AFTER),
            "note": "각 기관이 발표한 값입니다. 정책 기조는 최근 12개월 정책금리 변화의 부호로만 분류했고, 전망이 아닙니다. "
                    "월·분기 값이 없는 칸만 연간 통계(World Bank)로 채웠고 그 칸은 fallback 으로 표시합니다.",
            "forecastNote": "전망(forecasts)은 OECD·IMF·World Bank 가 발표한 값을 그대로 옮긴 것이며 이 서비스의 예측이 아닙니다. "
                            "올해 값도 연간 실적이 확정되기 전의 전망치입니다. retrieved 는 값을 받아 온 날이고, 기관이 그 판을 낸 날은 싣지 못합니다.",
            "meetingNote": "다음 회의일은 각 중앙은행이 공개한 일정입니다. 한국 밖의 일정은 사람이 확인해 적어 둔 파일에서 읽으며 "
                           "checked 가 확인한 날입니다. 일정이 바뀌면 파일을 고치기 전까지 반영되지 않습니다.",
            "staleNote": STALE_NOTE}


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
    ("USDKRW_CLOSE", "원/달러 환율(종가 15:30)", "fx", "pct"), ("JPYKRW", "원/100엔 환율", "fx", "pct"),
    ("CNYKRW", "원/위안 환율", "fx", "pct"), ("GOLD_M", "금(월평균)", "commodity", "pct"),
)
# 같은 자산의 다른 출처. 기간 끝이 더 늦은 쪽을 쓰고, 바꿔 썼으면 카드에 substituted 로 표시한다
ASSET_ALTS: dict[str, tuple[str, ...]] = {"USDJPY": ("USDJPY_BIS",), "COPPER": ("COPPER_ECOS",)}
ASSET_NOTES = {"USDKRW": "매매기준율입니다. 전 영업일 은행 간 거래를 거래량으로 가중평균한 값이라 그날 종가가 아닙니다.",
               "USDKRW_CLOSE": "서울 외환시장 15:30 종가입니다.", "GOLD_M": "월평균 가격입니다.", "COPPER": "월평균 가격입니다."}
SPANS = (("w1", 7), ("m1", 30), ("m3", 91), ("y1", 365))
EVENT_ASSETS = ("KR_KOSPI", "KR_KOSDAQ", "USDKRW", "KR_KTB3Y")
# 화면 id -> 종가 계열. 왼쪽 계열(매매기준율)은 전 영업일 거래 평균을 다음 영업일 날짜로 발표하므로 그대로 쓰면 하루 어긋난다
EVENT_CLOSE = {"USDKRW": "USDKRW_CLOSE"}
EVENT_DAYS = 20          # 결정 뒤 거래일 수(대표 구간. byDecision 은 이 구간이다)
EVENT_HORIZONS = (1, 5, 20)
EVENT_MIN_N = 3          # 사례가 이보다 적으면 통계를 내지 않는다
SHORT_SERIES = 30        # 새로 더한 항목(금리차·보조 지표·스트레스 지표)의 추이 점 수. 응답 크기를 줄이려고 카드(60)보다 짧게 둔다


def _spark(rows: Sequence[Row], n: int = 60) -> list[float]:
    tail = rows[-260:]
    step = max(1, len(tail) // n)
    picked = tail[::-1][::step][::-1]
    return [round(r[2], 4) for r in picked]


def asset_cards(obs: Any, as_of: str) -> list[dict[str, Any]]:
    cards = []
    for ind, name, cls, mode in ASSETS:
        hit = _pick(obs, as_of, _s(ind, *ASSET_ALTS.get(ind, ())))
        if hit is None or len(hit[1]) < 2:
            continue
        used, rows, _ = hit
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
        card = {"id": ind, "name": name, "cls": cls, "mode": mode, **(_point(rows, 4) or {}), "change": change, "series": _spark(rows),
                "indicator": used, "substituted": used != ind, **freshness(rows, as_of)}
        if ind in ASSET_NOTES:
            card["note"] = ASSET_NOTES[ind]
        cards.append(card)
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


def shift_back(rows: Sequence[Row]) -> list[Row]:
    """'전 영업일 거래 평균'을 다음 영업일 날짜로 발표하는 계열(매매기준율)을 거래가 있던 날 기준으로 옮긴다.
    i 번째 값에 i−1 번째 날짜를 준다. 종가가 아니라 그날 평균이다."""
    return [(rows[i - 1][0], rows[i - 1][1], rows[i][2], rows[i][3], rows[i][4]) for i in range(1, len(rows))]


def _move(rows: Sequence[Row], days: Sequence[date], d: date, horizon: int, bp: bool) -> Optional[float]:
    """결정일 d 전 마지막 거래일 값에서 horizon 거래일 뒤 값까지의 변화. 그 구간이 계열에 없으면 None."""
    base = bisect.bisect_left(days, d) - 1
    if base < 0 or base + horizon >= len(rows) or (d - days[base]).days > 7:
        return None
    a, b = rows[base][2], rows[base + horizon][2]
    return (b - a) * 100 if bp else (b / a - 1) * 100 if a else 0.0


def _stats(xs: Sequence[float]) -> Optional[dict[str, Any]]:
    if len(xs) < EVENT_MIN_N:
        return None
    return {"n": len(xs), "median": round(statistics.median(xs), 2), "upShare": round(sum(x > 0 for x in xs) / len(xs) * 100),
            "min": round(min(xs), 2), "max": round(max(xs), 2)}


def after_decisions(obs: Any, as_of: str, meeting_dates: Sequence[str]) -> Optional[dict[str, Any]]:
    """과거 결정 뒤 1·5·20 거래일 동안의 자산 움직임(중앙값·오른 비율). 예측이 아니라 지난 사례의 집계다.

    기준은 결정 전 영업일 종가다. 원/달러는 종가 계열(USDKRW_CLOSE)을 쓰고, 종가 계열이 그 사례를 덮지 못하면
    매매기준율을 하루 당겨(shift_back) 그날 평균으로 대신한다. 몇 건을 그렇게 했는지 fallback.n 에 싣는다."""
    events = decisions(_rows(obs, "KR_BASE_RATE", as_of), meeting_dates)
    modes = {a[0]: a for a in ASSETS}
    out_assets = []
    for ind in EVENT_ASSETS:
        close_id = EVENT_CLOSE.get(ind)
        main = _rows(obs, close_id or ind, as_of)
        alt = shift_back(_rows(obs, ind, as_of)) if close_id else []
        if max(len(main), len(alt)) < EVENT_DAYS + 2:
            continue
        series = [(rows, [r[0] for r in rows]) for rows in (main, alt) if rows]
        bp, by_h, alt_n = modes[ind][3] == "bp", {}, 0
        for h in EVENT_HORIZONS:
            moves: dict[str, list[float]] = {"hike": [], "hold": [], "cut": []}
            for d, label in events:
                for rows, days in series:
                    m = _move(rows, days, d, h, bp)
                    if m is not None:
                        moves[label].append(m)
                        alt_n += 1 if h == EVENT_DAYS and rows is alt else 0
                        break
            by_h[str(h)] = {label: _stats(xs) for label, xs in moves.items()}
        if not any(by_h[str(EVENT_DAYS)].values()):
            continue
        first = min(rows[0] for rows, _ in series)
        fallback = None
        if close_id and alt_n:
            fallback = {"series": ind, "n": alt_n,
                        "rule": "종가 계열이 없는 사례는 매매기준율(전 영업일 거래 평균)을 하루 당겨 그날 평균으로 대신했습니다."}
        out_assets.append({"id": ind, "name": modes[ind][1], "mode": modes[ind][3], "byDecision": by_h[str(EVENT_DAYS)],
                           "from": first[1][:7], "source": (main or alt)[-1][4], "byHorizon": by_h,
                           "series": close_id if close_id and main else ind, "priceBasis": "close" if main else "prev_day_average",
                           "fallback": fallback})
    if not out_assets:
        return None
    return {"days": EVENT_DAYS, "minN": EVENT_MIN_N, "assets": out_assets, "horizons": list(EVENT_HORIZONS),
            "note": f"과거 금통위 결정 전날 종가에서 {EVENT_DAYS}거래일 뒤까지의 변화를 결정 종류별로 모은 것입니다. "
                    "사례 수가 적고, 같은 기간의 다른 요인을 구분하지 않습니다. 예측이 아닙니다.",
            "baseRule": "기준은 결정 전 영업일 종가이고, 1·5·20거래일 뒤 종가와 비교합니다(byHorizon). 1거래일 뒤는 결정 당일 종가입니다. "
                        "원/달러는 15:30 종가 계열을 씁니다. 매매기준율은 전 영업일 거래 평균이라 그대로 쓰면 하루 어긋나기 때문입니다."}


CURVES: tuple[tuple[str, str, tuple[tuple[str, str, float], ...]], ...] = (
    ("KR", "국고채 수익률곡선", (("KR_KTB1Y", "1년", 1), ("KR_KTB2Y", "2년", 2), ("KR_KTB3Y", "3년", 3), ("KR_KTB5Y", "5년", 5),
                         ("KR_KTB10Y", "10년", 10), ("KR_KTB20Y", "20년", 20), ("KR_KTB30Y", "30년", 30), ("KR_KTB50Y", "50년", 50))),
    ("US", "미 국채 수익률곡선", (("UST3M", "3개월", 0.25), ("UST1Y", "1년", 1), ("UST2Y", "2년", 2), ("UST5Y", "5년", 5),
                          ("UST10Y", "10년", 10), ("UST30Y", "30년", 30))),
)


def _bp(rows: Sequence[Row], days: int) -> Optional[float]:
    d = diff(rows, days)
    return None if d is None else round(d * 100, 1)


def curves(obs: Any, as_of: str) -> list[dict[str, Any]]:
    """만기별 금리. 점마다 기준일이 다를 수 있어 점마다 period 를 싣는다. 두 점 이상 있어야 곡선으로 낸다."""
    out = []
    for key, name, specs in CURVES:
        points = []
        for ind, tenor, years in specs:
            rows = _rows(obs, ind, as_of)
            if rows:
                points.append({"id": ind, "tenor": tenor, "years": years, "value": round(rows[-1][2], 3), "period": rows[-1][1],
                               "change1mBp": _bp(rows, 30), "change1yBp": _bp(rows, 365), **freshness(rows, as_of)})
        if len(points) >= 2:
            last = _rows(obs, points[-1]["id"], as_of)[-1]
            out.append({"key": key, "name": name, "unit": "%", "source": last[4], "period": max(p["period"] for p in points),
                        "points": points})
    return out


# (지표 또는 계산 이름, 화면 이름, 묶음: term 장단기 | policy 기준금리 대비 | credit 신용 | external 내외 금리차 | us 미국)
SPREADS: tuple[tuple[str, str, str], ...] = (
    ("KR_TERM_10Y3Y", "장단기 금리차(국고채 10년 − 3년)", "term"),
    ("KR_KTB3Y_BASE", "국고채 3년 − 기준금리", "policy"),
    ("KR_MSB91_BASE", "통안증권 91일 − 기준금리", "policy"),
    ("KR_CREDIT_SPREAD_AA", "신용스프레드(회사채 AA- 3년 − 국고채 3년)", "credit"),
    ("KR_CREDIT_SPREAD_BBB", "신용스프레드(회사채 BBB- 3년 − 국고채 3년)", "credit"),
    ("KR_CP_MSB91", "CP 91일 − 통안증권 91일", "credit"),
    ("KR_US_10Y", "한미 10년 금리차(국고채 − 미 국채)", "external"),
    ("KR_US_POLICY", "한미 정책금리차(기준금리 − 연방기금금리 상단)", "external"),
    ("US_TERM_10Y2Y", "미 장단기 금리차(10년 − 2년)", "us"),
    ("US_10Y3M", "미 장단기 금리차(10년 − 3개월)", "us"),
    ("US_IG_OAS", "미 투자등급 회사채 스프레드", "us"),
    ("US_TERM_PREMIUM10Y", "미 10년 기간프리미엄(Kim-Wright)", "us"),
)
SPREAD_GROUPS = {"term": "장단기 금리차", "policy": "기준금리 대비", "credit": "신용스프레드", "external": "내외 금리차", "us": "미국"}


def spread_item(obs: Any, as_of: str, ind: str, name: str, group: str) -> Optional[dict[str, Any]]:
    """금리차 하나. 계산한 값이면 derived 가 True 이고 계산식과 계산에 쓴 두 값을 함께 싣는다. 변화는 bp 다."""
    rows = series_of(obs, ind, as_of)
    if not rows:
        return None
    spec = DERIVED.get(ind)
    return {"id": ind, "name": name, "group": group, "value": round(rows[-1][2], 3), "unit": "%p", "period": rows[-1][1],
            "source": rows[-1][4], "derived": spec is not None, "formula": spec.formula if spec else "출처 기관이 발표한 값",
            "components": _components(obs, ind, as_of, rows[-1][0]) if spec else [],
            "change": {key: _bp(rows, days) for key, days in SPANS}, "changeUnit": "bp",
            "z": zscore([r[2] for r in rows]), "series": _spark(rows, SHORT_SERIES), **freshness(rows, as_of)}


def spreads(obs: Any, as_of: str) -> list[dict[str, Any]]:
    return [x for x in (spread_item(obs, as_of, *spec) for spec in SPREADS) if x]


# (묶음 키, 제목, 종류: flow 순매수 합계 | level 수준과 전년 대비, [(지표, 이름)])
MARKET_FACTS: tuple[tuple[str, str, str, tuple[tuple[str, str], ...]], ...] = (
    ("flows", "외국인 순매수", "flow", (("KR_FOREIGN_NET", "외국인 순매수(유가증권시장)"), ("KR_FOREIGN_NET_KOSDAQ", "외국인 순매수(코스닥시장)"))),
    ("valuation", "주식 가치평가", "level", (("KR_KOSPI_PER", "코스피 주가이익비율(PER)"), ("KR_KOSPI_DIVYIELD", "코스피 배당수익률"))),
    ("housing", "주택 매매·전세 가격", "level", (
        ("KR_JEONSE_APT", "아파트 전세가격지수(KB·전국)"), ("KR_JEONSE_APT_SEOUL", "아파트 전세가격지수(KB·서울)"),
        ("KR_JEONSE_PRICE", "주택 전세가격지수(KB·총지수)"), ("KR_REB_HOUSE_PRICE", "주택 매매가격지수(부동산원·전국)"),
        ("KR_REB_JEONSE_PRICE", "주택 전세가격지수(부동산원·전국)"), ("KR_APT_TRADE", "아파트 매매 실거래가격지수(전국)"),
        ("KR_REAL_HOUSE_PRICE", "실질 주택가격지수(BIS)"))),
    ("fx", "원화 실효환율", "level", (("KR_REER", "원화 실질실효환율(BIS)"), ("KR_NEER", "원화 명목실효환율(BIS)"))),
    ("us", "미국 기대인플레이션", "level", (("US_BEI10Y", "미 10년 기대인플레이션(BEI)"),)),
)
FLOW_SUMS = (5, 20)      # 순매수 합계를 내는 거래일 수


def fact(obs: Any, as_of: str, ind: str, name: str, kind: str) -> Optional[dict[str, Any]]:
    """자산시장 보조 지표 하나. level 은 수준과 전년 대비(yoy %, change12m 차이), flow 는 최근 5·20거래일 합계를 싣는다."""
    rows = _rows(obs, ind, as_of)
    if not rows:
        return None
    out = {"id": ind, "name": name, **(_point(rows) or {}), **freshness(rows, as_of)}
    if kind == "flow":
        out["sums"] = {f"d{n}": (round(sum(r[2] for r in rows[-n:]), 1) if len(rows) >= n else None) for n in FLOW_SUMS}
        out["formula"] = "최근 5·20거래일의 일별 순매수를 더한 값"
        out["series"] = [round(r[2], 1) for r in rows[-SHORT_SERIES:]]
    else:
        d12 = diff(rows, 365)
        out.update(yoy=pct_change(rows, 365), change12m=None if d12 is None else round(d12, 2),
                   series=[round(r[2], 2) for r in rows[-24:]] if frequency(rows) in ("M", "Q", "A") else _spark(rows, SHORT_SERIES))
    return out


def market_facts(obs: Any, as_of: str) -> list[dict[str, Any]]:
    out = []
    for key, title, kind, specs in MARKET_FACTS:
        items = [x for x in (fact(obs, as_of, ind, name, kind) for ind, name in specs) if x]
        if items:
            out.append({"key": key, "title": title, "kind": kind, "items": items})
    return out


def markets(obs: Any, as_of: str, meeting_dates: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    cards = asset_cards(obs, as_of)
    if not cards:
        return None
    return {"asOf": as_of, "assets": cards, "afterDecision": after_decisions(obs, as_of, meeting_dates),
            "curves": _part("markets.curves", lambda: curves(obs, as_of)) or [],
            "spreads": _part("markets.spreads", lambda: spreads(obs, as_of)) or [], "spreadGroups": dict(SPREAD_GROUPS),
            "more": _part("markets.more", lambda: market_facts(obs, as_of)) or [],
            "staleAfterDays": dict(STALE_AFTER), "staleNote": STALE_NOTE,
            "spreadNote": "금리차는 같은 날짜의 두 발표 금리를 뺀 값이고 계산식을 항목마다 적었습니다. 한쪽에만 값이 있는 날은 계산하지 않습니다. "
                          "z 는 그 금리차가 최근 120개 시점 평균에서 얼마나 벗어났는지입니다.",
            "note": "가격·금리는 각 출처의 발표값이고, 변화율은 그 값으로 계산했습니다. 기대수익률이나 전망은 싣지 않습니다."}


# ── 가계 ──────────────────────────────────────────────────────────────────
# (키, 지표, 이름, 계산: level|yoy, 나쁜 방향: high|low|None, 소수 자릿수, 묶음)
HOUSEHOLD: tuple[tuple[str, str, str, str, Optional[str], int, str], ...] = (
    ("hhCreditYoy", "KR_HOUSEHOLD_CREDIT", "가계신용 잔액(전년 대비)", "yoy", "high", 1, "debt"),
    ("housingLoanYoy", "KR_HOUSING_LOAN", "주택담보대출 잔액(전년 대비)", "yoy", "high", 1, "debt"),
    ("mortgageRate", "KR_LOAN_RATE_MORTGAGE", "주택담보대출 금리(신규)", "level", "high", 2, "rate"),
    ("hhLoanRate", "KR_LOAN_RATE_HH", "가계대출 금리(신규)", "level", "high", 2, "rate"),
    ("aptSeoulYoy", "KR_APT_SEOUL", "서울 아파트 매매가격지수(전년 대비)", "yoy", "high", 1, "housing"),
    ("housePriceCsi", "KR_HOUSE_PRICE_CSI", "주택가격전망 CSI", "level", "high", 0, "sentiment"),
    ("ccsi", "KR_CCSI", "소비자심리지수", "level", "low", 1, "sentiment"),
    ("hhDelinq", "KR_HH_DELINQ", "은행 가계대출 연체율", "level", "high", 2, "delinquency"),
    ("cardDelinq", "KR_CARD_DELINQ", "카드대출 연체율", "level", "high", 2, "delinquency"),
    ("cardCashYoy", "KR_CARD_CASH_ADV", "카드 현금서비스 이용액(전년 대비)", "yoy", "high", 1, "delinquency"),
    ("marginLoanYoy", "KR_MARGIN_LOAN", "신용거래융자 잔액(전년 대비)", "yoy", "high", 1, "investing"),
    ("investorDepositYoy", "KR_INVESTOR_DEPOSIT", "투자자예탁금(전년 대비)", "yoy", None, 1, "investing"),
    ("expectedInflation", "KR_EXPECTED_INFLATION", "기대인플레이션율(1년)", "level", "high", 1, "sentiment"),
    # 2026-11-30 추가. 방향을 정하기 어려운 지표(고정금리 비중, 예대금리차)는 나쁜 방향을 두지 않는다
    ("hhDebtGdp", "KR_HH_DEBT_GDP", "GDP 대비 가계신용 비율", "level", "high", 1, "debt"),
    ("dsrHh", "KR_DSR_HH", "가계 원리금상환비율(BIS DSR)", "level", "high", 1, "debt"),
    ("solePropLoanYoy", "KR_SOLE_PROP_LOAN", "개인사업자(비법인기업) 대출(전년 대비)", "yoy", "high", 1, "debt"),
    ("jeonseLoanYoy", "KR_JEONSE_LOAN", "전세자금대출 잔액(전년 대비)", "yoy", "high", 1, "debt"),
    ("creditLoanRate", "KR_LOAN_RATE_CREDIT", "일반신용대출 금리(신규)", "level", "high", 2, "rate"),
    ("jeonseLoanRate", "KR_LOAN_RATE_JEONSE", "전세자금대출 금리(신규)", "level", "high", 2, "rate"),
    ("mortgageRateVar", "KR_LOAN_RATE_MORTGAGE_VAR", "변동형 주택담보대출 금리(신규)", "level", "high", 2, "rate"),
    ("mortgageRateFix", "KR_LOAN_RATE_MORTGAGE_FIX", "고정형 주택담보대출 금리(신규)", "level", "high", 2, "rate"),
    ("loanDepositSpread", "KR_LOAN_DEPOSIT_SPREAD", "예대금리차(잔액 기준)", "level", None, 2, "rate"),
    ("fixedShareHh", "KR_FIXED_SHARE_HH", "가계대출 고정금리 비중(신규)", "level", None, 1, "rate"),
    ("fixedShareMortgage", "KR_FIXED_SHARE_MORTGAGE", "주택담보대출 고정금리 비중(신규)", "level", None, 1, "rate"),
    ("jeonseAptYoy", "KR_JEONSE_APT", "아파트 전세가격지수(KB·전국, 전년 대비)", "yoy", "high", 1, "housing"),
    ("unsoldHousing", "KR_UNSOLD_HOUSING", "미분양 주택(전국)", "level", "high", 0, "housing"),
    ("hhDelinq1m", "KR_HH_DELINQ_1M", "은행 가계대출 연체율(1개월 이상)", "level", "high", 2, "delinquency"),
    ("cardDelinq1m", "KR_CARD_DELINQ_1M", "은행 신용카드대출 연체율(1개월 이상)", "level", "high", 2, "delinquency"),
    ("csiHhDebt", "KR_CSI_HH_DEBT_OUTLOOK", "가계부채전망 CSI", "level", "high", 0, "sentiment"),
    ("csiRate", "KR_CSI_RATE_OUTLOOK", "금리수준전망 CSI", "level", "high", 0, "sentiment"),
)
HOUSEHOLD_GROUPS = {"debt": "부채 규모·상환 부담", "rate": "대출 금리", "housing": "주택·전세", "delinquency": "연체·급전",
                    "investing": "빚을 낸 투자", "sentiment": "심리·전망"}
WATCH_Z, WARNING_Z = 0.75, 1.5          # 표준점수 단계 기준. 개발자가 정한 값이다
AVG_MIN_N = 12           # 수집 기간 평균을 내는 최소 표본 수


def level_of(z: Optional[float], bad_when: Optional[str]) -> str:
    """표준점수가 나쁜 방향으로 WATCH_Z·WARNING_Z 를 넘으면 주의·경고. 방향이 없거나 z 가 없으면 안정으로 둔다."""
    if z is None or bad_when is None:
        return "stable"
    adverse = z if bad_when == "high" else -z
    return "warning" if adverse >= WARNING_Z else "watch" if adverse >= WATCH_Z else "stable"


def indicator(obs: Any, as_of: str, key: str, ind: str, name: str, calc: str, bad_when: Optional[str],
              digits: int, group: str = "") -> Optional[dict[str, Any]]:
    """지표 하나의 값·1년 전 대비·표준점수·단계. avg 는 수집 기간(avgFrom 부터) 전체의 평균이고 vsAvg 는 그 평균과의 차다.
    소수 첫째 자리로만 발표되는 지표(연체율)는 1년 전과의 차가 0으로 묶이기 쉬워, 평균과의 비교를 함께 싣는다."""
    raw = series_of(obs, ind, as_of)
    rows = yoy_series(raw) if calc == "yoy" else raw
    if not rows:
        return None
    values = [r[2] for r in rows]
    z = zscore(values)
    d12 = diff(rows, 365)
    avg = statistics.fmean(values) if len(values) >= AVG_MIN_N else None
    out = {"key": key, "id": ind, "name": name, "value": round(rows[-1][2], digits), "unit": "%" if calc == "yoy" else rows[-1][3],
           "period": rows[-1][1], "source": rows[-1][4], "change12m": None if d12 is None else round(d12, 2),
           "z": z, "badWhen": bad_when, "level": level_of(z, bad_when), "series": [round(r[2], 2) for r in rows[-36:]],
           "group": group, "calc": calc, "avg": None if avg is None else round(avg, 2), "avgFrom": rows[0][1], "avgN": len(values),
           "vsAvg": None if avg is None else round(rows[-1][2] - avg, 2), "derived": ind in DERIVED, **freshness(rows, as_of)}
    if ind in DERIVED:
        out["formula"] = DERIVED[ind].formula
    return out


class Cond(NamedTuple):
    key: str
    field: str                 # value | change12m
    op: str                    # ">=" ">" 기준값과 비교, ">avg" 수집 기간 평균보다 높은가, ">both" 기준값과 평균을 모두 넘는가
    limit: Optional[float]
    text: str                  # {avg}, {since} 는 그 지표의 수집 기간 평균과 시작 시점으로 채운다
    official: bool             # 공식 기준인가. False 면 개발자가 정한 기준이다
    basis: str                 # 기준의 출처와 설명


_AVG_BASIS = ("한국은행 「금융안정 상황」이 연체율을 장기평균과 견주는 방식을 따랐습니다. 다만 평균은 이 서비스가 수집한 기간으로 "
              "계산한 값이라 한국은행의 장기평균과 다를 수 있습니다(평균 계산은 개발자 기준).")
# 행동 패턴: (id, 제목, 누구, 조건들). 조건을 채운 개수로 단계를 정한다(단계 규칙은 개발자가 정한 것).
PATTERNS: tuple[tuple[str, str, str, tuple[Cond, ...]], ...] = (
    ("housing-rush", "주택 매수 쏠림", "무주택 실수요자, 주택 매수를 앞둔 가구", (
        Cond("housePriceCsi", "value", ">both", 100, "주택가격전망 CSI가 100과 {since} 이후 평균({avg})을 모두 넘음", True,
             "100은 상승·하락 응답이 같은 수준입니다(한국은행 소비자동향조사). 평균을 함께 넘는지 보는 조건은 개발자가 더했습니다."),
        Cond("aptSeoulYoy", "value", ">=", 3, "서울 아파트 매매가격이 전년 대비 3% 이상 상승", False, DEV),
        Cond("housingLoanYoy", "value", ">=", 5, "주택담보대출 잔액이 전년 대비 5% 이상 증가", False, DEV))),
    ("leveraged-investing", "빚을 낸 투자 확대", "주식·가상자산 개인 투자자", (
        Cond("marginLoanYoy", "value", ">=", 20, "신용거래융자 잔액이 전년 대비 20% 이상 증가", False, DEV),
        Cond("investorDepositYoy", "value", ">=", 20, "투자자예탁금이 전년 대비 20% 이상 증가", False, DEV))),
    ("repayment-burden", "상환 부담 누적", "변동금리 차주, 다중채무자, 자영업 가구", (
        Cond("mortgageRate", "change12m", ">=", 0.3, "주택담보대출 금리가 1년 전보다 0.3%p 이상 상승", False,
             DEV + ". 참고: 금융위원회가 2025-05-20 발표한 스트레스 DSR 의 스트레스 금리는 1.50%p(지방 주택담보대출 0.75%p)입니다."),
        Cond("hhDelinq", "value", ">avg", None, "은행 가계대출 연체율이 {since} 이후 평균({avg}%)보다 높음", False, _AVG_BASIS),
        Cond("cardDelinq", "value", ">avg", None, "카드대출 연체율이 {since} 이후 평균({avg}%)보다 높음", False, _AVG_BASIS),
        Cond("cardCashYoy", "value", ">=", 5, "카드 현금서비스 이용액이 전년 대비 5% 이상 증가", False, DEV))),
)
PATTERN_RULE = "조건을 2개 이상이면서 (판정한 조건 수 − 1)개 이상 채우면 경고, 1개 이상이면 주의, 없으면 안정입니다. 개발자가 정한 규칙입니다."


def patterns(indicators: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key = {i["key"]: i for i in indicators}
    out = []
    for pid, title, who, conds in PATTERNS:
        checks = []
        for c in conds:
            item = by_key.get(c.key)
            value = item.get(c.field) if item else None
            avg = item.get("avg") if item else None
            if value is None or (c.op in (">avg", ">both") and avg is None):       # 값이나 평균이 없으면 그 조건은 판정하지 않는다
                continue
            if c.op == ">avg":
                met, threshold = value > avg, avg
            elif c.op == ">both":
                met, threshold = value > c.limit and value > avg, max(c.limit, avg)
            else:
                met, threshold = (value >= c.limit if c.op == ">=" else value > c.limit), c.limit
            checks.append({"key": c.key, "text": c.text.format(avg=avg, since=item.get("avgFrom")), "met": bool(met), "value": value,
                           "unit": "%p" if c.field == "change12m" else item["unit"], "period": item["period"],
                           "threshold": threshold, "official": c.official, "basis": c.basis})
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
            "rule": {"watchZ": WATCH_Z, "warningZ": WARNING_Z, "official": False, "pattern": PATTERN_RULE,
                     "level": "지표별 단계는 최근 값이 직전 120개 시점 평균에서 나쁜 방향으로 벗어난 정도(표준점수)로 정합니다. "
                              "0.75 이상 주의, 1.5 이상 경고이며 개발자가 정한 기준입니다."},
            "groups": dict(HOUSEHOLD_GROUPS), "staleAfterDays": dict(STALE_AFTER), "staleNote": STALE_NOTE,
            "note": "지표는 한국은행 ECOS·BIS 발표값이거나 그 값으로 한 계산입니다. 단계는 과거 대비 표준점수와 화면에 적은 기준으로 정한 "
                    "규칙 판정이며, 개별 가구에 대한 진단이 아닙니다. 조건마다 공식 기준인지 개발자 기준인지 적었습니다."}


# ── 경기 스트레스(정책 진단 탭) ────────────────────────────────────────────
# (지표, 이름, 계산, 나쁜 방향, 가중치). 묶음 안의 가중치 합은 1. 지표 선택과 가중치는 개발자가 정했다.
STRESS = {
    "domestic": (("KR_RETAIL", "소매판매(전년 대비)", "yoy", "low", 0.2), ("KR_EMPLOYED", "취업자 수(전년 대비)", "yoy", "low", 0.2),
                 ("KR_HOUSEHOLD_CREDIT", "가계신용(전년 대비)", "yoy", "high", 0.2), ("KR_APT_SEOUL", "서울 아파트값(전년 대비)", "yoy", "high", 0.15),
                 ("USDKRW", "원/달러 환율", "level", "high", 0.15), ("KR_EXPORTS", "수출(전년 대비)", "yoy", "low", 0.1)),
    "global": (("WTI", "WTI 유가", "level", "high", 0.35), ("US_CPI", "미국 소비자물가(전년 대비)", "yoy", "high", 0.35),
               ("DXY_BROAD", "달러지수(광의)", "level", "high", 0.3)),
}
_Z_BASIS = ("최근 값이 직전 120개 시점 평균에서 벗어난 정도(표준점수)가 0.75 이상이면 주의, 1.5 이상이면 경고입니다. "
            "공식 기준이 없어 개발자가 정한 기준입니다.")


class Gauge(NamedTuple):
    """공식 기준이나 계산식을 밝혀 싣는 스트레스 지표. watch·warning 은 값이 그 수를 '넘으면' 주의·경고다.
    둘 다 None 이면 표준점수(개발자 기준)로 단계를 정한다."""
    id: str
    label: str
    group: str                 # domestic | global
    digits: int
    watch: Optional[float]
    warning: Optional[float]
    official: bool
    source: str                # 기준의 출처 기관·문서
    basis: str                 # 기준 설명


GAUGES: tuple[Gauge, ...] = (
    Gauge("US_NFCI", "시카고 연준 금융여건지수(NFCI)", "global", 3, 0.0, None, True, "시카고 연준(NFCI 안내)",
          "1971년 이후 평균이 0, 표준편차가 1이 되게 만든 지수입니다. 양수는 평균보다 긴축적인 금융여건, 음수는 완화적인 여건입니다. "
          "0을 넘으면 주의로 표시합니다. 경고 단계의 공식 기준은 없습니다."),
    Gauge("US_OFR_FSI", "미 금융조사국 금융스트레스지수(OFR FSI)", "global", 3, 0.0, None, True, "미 금융조사국(OFR)",
          "0이면 스트레스가 평상 수준, 양수면 평균보다 높고 음수면 낮습니다. 0을 넘으면 주의로 표시합니다."),
    Gauge("US_STLFSI", "세인트루이스 연준 금융스트레스지수(STLFSI4)", "global", 3, 0.0, None, False, "세인트루이스 연준 발표값",
          "0을 넘는지로 본 것은 개발자가 정한 기준입니다. 지수 설명 원문(0 = 평상 수준)을 이번에 직접 확인하지 못했습니다."),
    Gauge("KR_CREDIT_SPREAD_AA", "신용스프레드(회사채 AA- 3년 − 국고채 3년)", "domestic", 3, None, None, False, "", _Z_BASIS),
    Gauge("KR_ST_DEBT_TO_RESERVES", "단기외채/외환보유액", "domestic", 1, None, 100.0, False, "",
          "단기외채가 외환보유액을 넘는지(100%)를 보는 관행적 잣대입니다. 공식 판정 기준이 아니라 개발자가 고른 기준입니다."),
    Gauge("KR_DSR_HH", "가계 원리금상환비율(BIS DSR)", "domestic", 1, None, None, False, "",
          _Z_BASIS + " 금융위원회의 차주 단위 DSR 규제(은행 40%, 제2금융권 50%)는 개별 차주의 한도라 이 값과 개념이 다릅니다."),
    Gauge("KR_CREDIT_GAP", "신용갭(BIS·민간신용/GDP 추세 이탈)", "domestic", 1, None, 9.0, True, "BIS Quarterly Review 2018년 3월호",
          "BIS 분석에서 은행위기 조기경보의 최적 임계값이 9%p 였습니다. 같은 글은 바젤Ⅲ 경기대응완충자본이 신용갭 10%p 초과에서 "
          "최대가 되게 설계됐다고 적습니다(BCBS 2010). 9를 넘으면 경고로 표시합니다."),
)
# 값을 싣지 못하거나 화면 값과 개념이 다른 공식 기준. 조사 보고서(2026-11-29)가 원문에서 확인한 숫자다
STRESS_REFERENCES: tuple[dict[str, Any], ...] = (
    {"id": "BOK_FSI", "label": "한국은행 금융불안지수(FSI)", "unit": "지수", "official": True, "available": False,
     "thresholds": [{"label": "주의", "value": 12}, {"label": "위기", "value": 24}],
     "source": "한국은행 「금융안정 상황」(2026년 9월)", "checked": "2026-11-29",
     "text": "지수 값이 보고서(PDF)로만 공개돼 이 화면에는 싣지 못하고 단계 기준만 적습니다."},
    {"id": "BORROWER_DSR", "label": "차주 단위 DSR 규제", "unit": "%", "official": True, "available": False,
     "thresholds": [{"label": "은행", "value": 40}, {"label": "제2금융권", "value": 50}],
     "source": "금융위원회(2021-10-26 발표)", "checked": "2026-11-29",
     "text": "개별 차주의 대출 한도에 쓰는 비율입니다. 화면의 가계 DSR(BIS)은 가계 전체의 소득 대비 원리금 상환 비율이라 직접 견주지 않습니다."},
    {"id": "STRESS_DSR_RATE", "label": "스트레스 DSR 의 스트레스 금리", "unit": "%p", "official": True, "available": False,
     "thresholds": [{"label": "일반", "value": 1.5}, {"label": "지방 주택담보대출", "value": 0.75}],
     "source": "금융위원회(2025-05-20 발표)", "checked": "2026-11-29",
     "text": "대출 한도를 계산할 때 금리에 더하는 가산 폭입니다. 가계 탭의 '주택담보대출 금리 1년 변화' 조건을 읽을 때 견줄 수 있는 공식 수치입니다."},
)


def gauge(obs: Any, as_of: str, g: Gauge) -> Optional[dict[str, Any]]:
    rows = series_of(obs, g.id, as_of)
    if not rows:
        return None
    value, z = rows[-1][2], zscore([r[2] for r in rows])
    if g.watch is None and g.warning is None:
        rule, level = "zscore", (level_of(z, "high") if z is not None else None)
    else:
        rule = "threshold"
        level = "warning" if g.warning is not None and value > g.warning else "watch" if g.watch is not None and value > g.watch else "stable"
    spec = DERIVED.get(g.id)
    return {"id": g.id, "label": g.label, "group": g.group, "value": round(value, g.digits), "unit": rows[-1][3], "period": rows[-1][1],
            "source": rows[-1][4], "level": level, "rule": rule,
            "threshold": {"watch": g.watch, "warning": g.warning, "watchZ": WATCH_Z if rule == "zscore" else None,
                          "warningZ": WARNING_Z if rule == "zscore" else None},
            "official": g.official, "basisSource": g.source, "basis": g.basis, "z": z,
            "derived": spec is not None, "formula": spec.formula if spec else None,
            "components": _components(obs, g.id, as_of, rows[-1][0]) if spec else [],
            "series": _spark(rows, SHORT_SERIES) if frequency(rows) in ("D", "W") else [round(r[2], 3) for r in rows[-24:]],
            **freshness(rows, as_of)}


def stress(obs: Any, as_of: str) -> Optional[dict[str, Any]]:
    out: dict[str, Any] = {}
    for group, specs in STRESS.items():
        rows = []
        for ind, name, calc, bad_when, weight in specs:
            item = indicator(obs, as_of, ind, ind, name, calc, bad_when, 2)
            if item and item["z"] is not None:
                rows.append({"id": ind, "label": name, "value": item["value"], "unit": item["unit"], "period": item["period"],
                             "source": item["source"], "z": item["z"], "badWhen": bad_when, "weight": weight,
                             "official": False, "rule": "zscore", "frequency": item["frequency"], "ageDays": item["ageDays"],
                             "stale": item["stale"]})
        total = sum(r["weight"] for r in rows)
        if not rows or total <= 0:
            continue
        for r in rows:                       # 빠진 지표가 있으면 남은 지표로 가중치를 다시 나눈다
            r["weight"] = round(r["weight"] / total, 4)
        out[group] = rows
    gauges = _part("stress.gauges", lambda: [x for x in (gauge(obs, as_of, g) for g in GAUGES) if x]) or []
    if not out and not gauges:
        return None
    return {"asOf": as_of, **{g: out.get(g, []) for g in STRESS}, "gauges": gauges,
            "references": [dict(r) for r in STRESS_REFERENCES],
            "rule": {"official": False, "watchZ": WATCH_Z, "warningZ": WARNING_Z, "text": _Z_BASIS,
                     "weights": "국내·세계 묶음의 지표 선택과 가중치는 개발자가 정했습니다. 공식 지수가 아닙니다."},
            "staleAfterDays": dict(STALE_AFTER), "staleNote": STALE_NOTE,
            "gaugeNote": "gauges 는 공식 기준이나 계산식을 밝혀 싣는 지표입니다. official 이 true 면 basisSource 기관이 밝힌 기준이고, "
                         "false 면 개발자가 정한 기준입니다. references 는 값을 싣지 못하거나 개념이 달라 견주지 않는 공식 기준입니다.",
            "note": "표준점수(z)는 각 지표의 최근 값이 지난 기간 평균에서 얼마나 벗어났는지입니다(일간 120일, 월·분기 120개 시점 이내)."}


# ── 정책 발표(본문 발췌·전망 수정폭) ───────────────────────────────────────
POLICY_WINDOW_DAYS = 130     # 한국은행 경제전망은 2·5·8·11월에 나온다. 직전 전망 회의가 항상 들어오게 잡은 창(개발자가 정한 값)
POLICY_STATEMENTS = 2        # 기관별로 싣는 최근 결정문 수


def policy(items: Sequence[Mapping[str, Any]], today: str) -> Optional[dict[str, Any]]:
    """정책 진단 탭에 싣는 정책 발표 묶음: 한국은행 결정문의 전망 수정폭과 최근 결정문·성명의 본문 발췌.

    items 는 policyfeed.PolicyStore.items() 의 결과다. 값은 원문에서 그대로 읽은 것이고 요약·해석을 더하지 않는다.
    발췌는 외부 글이므로 화면은 글자로만 그려야 한다. 실을 것이 없으면 None."""
    from . import policyfeed          # 수집 모듈은 필요할 때만 불러온다
    start = (date.fromisoformat(today) - timedelta(days=POLICY_WINDOW_DAYS)).isoformat()
    recent = [it for it in items if start <= str(it.get("published") or "") <= today]
    statements: list[dict[str, Any]] = []
    for source in (policyfeed.BOK, policyfeed.FED):
        rows = [it for it in recent if it.get("source") == source and it.get("excerpt")
                and policyfeed.kind_of(source, it["title"], it.get("area", "")) == "decision"]
        rows.sort(key=lambda x: (x["published"], x["url"]), reverse=True)
        statements += [{"date": it["published"], "title": it["title"], "source": source, "url": it["url"], "kind": "decision",
                        "excerpt": it["excerpt"]} for it in rows[:POLICY_STATEMENTS]]
    outlook = policyfeed.outlook(recent)
    if not statements and outlook is None:
        return None
    return {"asOf": today, "windowDays": POLICY_WINDOW_DAYS, "outlookRevisions": outlook, "statements": statements,
            "excerptMax": policyfeed.EXCERPT_MAX,
            "note": "한국은행 통화정책방향 결정문과 미 연준 FOMC 성명의 원문 앞부분 발췌, 그리고 한국은행 결정문 문장에서 읽은 "
                    "전망 수정폭(직전 전망 → 이번 전망)입니다. 요약이나 해석을 더하지 않았습니다."}


def build(obs: Any, as_of: str, meeting_dates: Sequence[str] = (),
          configs: Optional[Mapping[str, Mapping[str, Any]]] = None,
          selections: Optional[Mapping[str, Mapping[str, Any]]] = None,
          upcoming: Sequence[str] = ()) -> dict[str, Any]:
    """화면 묶음의 `real` 키. 만들 수 없는 부분은 None. 묶음 하나가 실패해도 나머지는 나간다.

    world·markets·household·stress 는 이 모듈이, sectors(직업군·산업별 금리 노출)는 sectors 가,
    targets(통계적 기준선)·transmission(금리 전파 경로)·scenarios(시나리오 가정 경로와 과거 자산 움직임)는 baselines 가 만든다.
    configs 는 기준선 설정 {대상 id: 설정}(learning.active_configs). 없으면 기본 설정이다.
    selections 는 점수로 고른 설정의 선택 정보 {대상 id: {selectedOn, status}}(learning.active_selections)다.
    upcoming 은 앞으로의 금통위 회의일 목록이다(세계 현황의 한국 다음 회의일)."""
    from . import baselines          # baselines 가 이 모듈을 불러오므로 함수 안에서 가져온다(순환 방지)
    obs = _Cached(obs)
    return {"world": _part("world", lambda: world(obs, as_of, upcoming)),
            "markets": _part("markets", lambda: markets(obs, as_of, meeting_dates)),
            "household": _part("household", lambda: household(obs, as_of)), "stress": _part("stress", lambda: stress(obs, as_of)),
            "sectors": _part("sectors", lambda: sectors.build(obs, as_of)),
            "targets": _part("targets", lambda: baselines.build_targets(obs, as_of, configs, selections)),
            "transmission": _part("transmission", lambda: baselines.build_transmission(obs, as_of, meeting_dates)),
            "scenarios": _part("scenarios", lambda: baselines.build_scenarios(obs, as_of, meeting_dates))}
