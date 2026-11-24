"""Feature 생성기 (tasks 3.3): 저장소의 as-of 값 -> 6대 에이전트 입력 지표.

build(store, as_of) 는 시점 as_of(YYYY-MM-DD)에 공개돼 있던 값만 쓴다. 같은 저장소 상태와
같은 as_of 면 항상 같은 출력이 나온다(재현성). 계산할 수 없는 피처는 만들지 않는다.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable, Optional, Protocol

from . import analytics as an

AGENTS = ("inflation", "growth", "labor", "financial", "global", "centralbank")
INFLATION_TARGET = 2.0
YEAR_OBS = 250          # 일별 계열의 1년 표본 수(영업일 기준)
VIX_CRISIS, FX_CRISIS_PCT, SPREAD_CRISIS_Z = 30.0, 2.0, 2.5


class Store(Protocol):
    def get_as_of(self, indicator: str, as_of: str) -> list[dict[str, Any]]: ...


class _Ctx:
    def __init__(self, store: Store, as_of: str) -> None:
        self.store, self.as_of = store, as_of
        self.cache: dict[str, list[dict[str, Any]]] = {}
        self.out: dict[str, list[dict[str, Any]]] = {a: [] for a in AGENTS}
        self.inputs: dict[str, dict[str, Any]] = {}

    def rows(self, ind: str) -> list[dict[str, Any]]:
        if ind not in self.cache:
            rows = self.store.get_as_of(ind, self.as_of)
            self.cache[ind] = rows
            if rows:
                self.inputs[ind] = {"period": rows[-1]["period"], "vintage": rows[-1]["vintage"],
                                    "source": rows[-1]["source"], "n": len(rows)}
        return self.cache[ind]

    def by_period(self, ind: str) -> dict[str, float]:
        return {r["period"]: r["value"] for r in self.rows(ind)}

    def last(self, ind: str) -> Optional[dict[str, Any]]:
        rows = self.rows(ind)
        return rows[-1] if rows else None

    def days_ago(self, ind: str, days: int) -> Optional[float]:
        """일별 계열에서 최신 관측일로부터 days 일 전(또는 그 직전) 값."""
        rows = self.rows(ind)
        if not rows:
            return None
        cut = (date.fromisoformat(rows[-1]["period"]) - timedelta(days=days)).isoformat()
        old = [r for r in rows if r["period"] <= cut]
        return old[-1]["value"] if old else None

    def add(self, agent: str, fid: str, label: str, value: Optional[float], unit: str, as_of: str, digits: int = 2) -> None:
        if value is not None:
            self.out[agent].append({"id": fid, "label": label, "value": round(value, digits), "unit": unit, "as_of": as_of})


def _monthly(c: _Ctx, agent: str, ind: str, name: str, *, level: Optional[str] = None, yoy: bool = True,
             mom: bool = False, extra: Optional[Callable[[dict[str, float], str], None]] = None) -> None:
    s = c.by_period(ind)
    if not s:
        return
    p = max(s)
    if level:
        c.add(agent, f"{ind}.level", name, s[p], level, p, 2)
    if yoy:
        c.add(agent, f"{ind}.yoy", f"{name} 전년동기비", an.yoy(s, p), "%", p)
    if mom:
        c.add(agent, f"{ind}.mom", f"{name} 전월비", an.mom(s, p), "%", p)
    if extra:
        extra(s, p)


def _daily_level_chg(c: _Ctx, agent: str, ind: str, name: str, unit: str, *, pct: bool, digits: int = 2) -> None:
    cur = c.last(ind)
    if not cur:
        return
    c.add(agent, f"{ind}.level", name, cur["value"], unit, cur["period"], digits)
    old = c.days_ago(ind, 30)
    if pct:
        c.add(agent, f"{ind}.chg_1m", f"{name} 1개월 변화율", an.pct_change(cur["value"], old), "%", cur["period"])
    else:
        c.add(agent, f"{ind}.chg_1m", f"{name} 1개월 변화", an.diff(cur["value"], old), "%p", cur["period"], 3)


def build(store: Store, as_of: str) -> dict[str, Any]:
    """{as_of, features{agent: [...]}, crisis_conditions, warnings, inputs} 를 돌려준다."""
    date.fromisoformat(as_of)
    c = _Ctx(store, as_of)

    # ── 물가
    def cpi_extra(s: dict[str, float], p: str) -> None:
        now, prev, q = an.yoy(s, p), an.yoy(s, an.shift_period(p, -1)), an.yoy(s, an.shift_period(p, -3))
        c.add("inflation", "KR_CPI.yoy_prev", "소비자물가 전년동기비(전월)", prev, "%", an.shift_period(p, -1))
        c.add("inflation", "KR_CPI.yoy_chg_3m", "소비자물가 상승률의 3개월 전 대비 변화", an.diff(now, q), "%p", p)
        c.add("inflation", "KR_CPI.target_gap", "물가목표(2%) 대비 갭", None if now is None else now - INFLATION_TARGET, "%p", p)

    _monthly(c, "inflation", "KR_CPI", "소비자물가", mom=True, extra=cpi_extra)
    _monthly(c, "inflation", "KR_CORE_CPI", "근원물가(식료품·에너지 제외)", extra=lambda s, p: c.add(
        "inflation", "KR_CORE_CPI.yoy_prev", "근원물가 전년동기비(전월)", an.yoy(s, an.shift_period(p, -1)), "%", an.shift_period(p, -1)))
    _monthly(c, "inflation", "KR_IMPORT_PRICE", "수입물가(원화 기준)")
    _monthly(c, "inflation", "KR_INFL_OUTLOOK_CSI", "물가수준전망 CSI(100 초과=상승 전망 우세)", level="지수", yoy=False,
             extra=lambda s, p: c.add("inflation", "KR_INFL_OUTLOOK_CSI.chg_3m", "물가수준전망 CSI 3개월 변화",
                                      an.diff(s[p], s.get(an.shift_period(p, -3))), "p", p, 1))

    # ── 성장
    for ind, name in (("KR_GDP_QOQ", "실질 GDP 전기비(계절조정)"), ("KR_GDP_YOY", "실질 GDP 전년동기비")):
        cur = c.last(ind)
        if cur:
            c.add("growth", f"{ind}.level", name, cur["value"], "%", cur["period"], 1)
    _monthly(c, "growth", "KR_EXPORTS", "수출금액", extra=lambda s, p: c.add(
        "growth", "KR_EXPORTS.yoy_3m_avg", "수출금액 전년동기비 3개월 평균",
        an.mean([an.yoy(s, an.shift_period(p, -i)) for i in range(3)], min_n=3), "%", p))
    _monthly(c, "growth", "KR_IP", "전산업생산(계절조정)")
    _monthly(c, "growth", "KR_RETAIL", "소매판매(계절조정)")
    _monthly(c, "growth", "KR_CCSI", "소비자심리지수(100=장기평균)", level="지수", yoy=False,
             extra=lambda s, p: c.add("growth", "KR_CCSI.chg_1m", "소비자심리지수 전월 대비 변화",
                                      an.diff(s[p], s.get(an.shift_period(p, -1))), "p", p, 1))

    # ── 고용
    _monthly(c, "labor", "KR_UNEMP_SA", "실업률(계절조정)", level="%", yoy=False,
             extra=lambda s, p: c.add("labor", "KR_UNEMP_SA.chg_3m", "실업률(계절조정) 3개월 변화",
                                      an.diff(s[p], s.get(an.shift_period(p, -3))), "%p", p, 1))
    _monthly(c, "labor", "KR_UNEMP", "실업률(원계열)", yoy=False,
             extra=lambda s, p: c.add("labor", "KR_UNEMP.chg_1y", "실업률 전년동월 대비 변화", an.yoy_diff(s, p), "%p", p, 1))
    _monthly(c, "labor", "KR_EMPLOYED", "취업자 수", yoy=False,
             extra=lambda s, p: c.add("labor", "KR_EMPLOYED.chg_1y", "취업자 수 전년동월 대비 증감", an.yoy_diff(s, p), "천명", p, 0))

    # ── 금융환경
    _daily_level_chg(c, "financial", "USDKRW", "원/달러 환율(상승=원화 약세)", "원", pct=True, digits=1)
    fx = c.rows("USDKRW")
    fx_move: Optional[float] = None
    if len(fx) >= 2:
        vals = [r["value"] for r in fx][-6:]
        moves = [abs(m) for m in (an.pct_change(b, a) for a, b in zip(vals, vals[1:])) if m is not None]
        fx_move = max(moves) if moves else None
        c.add("financial", "USDKRW.max_daily_move_5d", "원/달러 최근 5영업일 최대 일간 변동률(절대값)", fx_move, "%", fx[-1]["period"])
        c.add("financial", "USDKRW.z_1y", "원/달러 1년 Z-score",
              an.zscore(fx[-1]["value"], [r["value"] for r in fx[-YEAR_OBS:]], min_n=60), "σ", fx[-1]["period"])
    _monthly(c, "financial", "KR_HOUSING_LOAN", "예금은행 주택관련대출", extra=lambda s, p: c.add(
        "financial", "KR_HOUSING_LOAN.chg_1m", "예금은행 주택관련대출 전월 대비 증감",
        None if an.diff(s[p], s.get(an.shift_period(p, -1))) is None else an.diff(s[p], s.get(an.shift_period(p, -1))) / 1000,
        "조원", p))
    _monthly(c, "financial", "KR_HOUSE_PRICE", "주택매매가격지수", mom=True)
    base, ktb3 = c.last("KR_BASE_RATE"), c.last("KR_KTB3Y")
    if base and ktb3:
        c.add("financial", "KR_KTB3Y.spread_vs_base", "국고채 3년 − 기준금리 스프레드", ktb3["value"] - base["value"], "%p", ktb3["period"], 3)
    corp = c.last("KR_CORP_AA3Y")
    if corp and ktb3:
        c.add("financial", "KR_CREDIT_SPREAD.level", "회사채(AA-) 3년 − 국고채 3년 신용스프레드", corp["value"] - ktb3["value"], "%p", corp["period"], 3)
    kospi = c.last("KR_KOSPI")
    if kospi:
        c.add("financial", "KR_KOSPI.chg_1m", "KOSPI 1개월 변화율", an.pct_change(kospi["value"], c.days_ago("KR_KOSPI", 30)), "%", kospi["period"])

    # ── 대외
    fed = c.last("FED_UPPER")
    if fed:
        c.add("global", "FED_UPPER.level", "미 연준 정책금리 상단", fed["value"], "%", fed["period"])
        c.add("global", "FED_UPPER.chg_3m", "미 연준 정책금리 3개월 변화", an.diff(fed["value"], c.days_ago("FED_UPPER", 91)), "%p", fed["period"])
        if base:
            c.add("global", "KR_US.policy_gap", "한국 기준금리 − 미 정책금리 상단", base["value"] - fed["value"], "%p", base["period"])
    _daily_level_chg(c, "global", "UST2Y", "미 국채 2년 금리", "%", pct=False)
    _daily_level_chg(c, "global", "UST10Y", "미 국채 10년 금리", "%", pct=False)
    _daily_level_chg(c, "global", "DXY_BROAD", "달러지수(광의)", "지수", pct=True)
    _daily_level_chg(c, "global", "WTI", "WTI 유가", "달러/배럴", pct=True)
    vix = c.rows("VIX")
    vix_max: Optional[float] = None
    if vix:
        vix_max = max(r["value"] for r in vix[-5:])
        c.add("global", "VIX.level", "VIX 변동성지수", vix[-1]["value"], "지수", vix[-1]["period"])
        c.add("global", "VIX.max_5d", "VIX 최근 5거래일 최고", vix_max, "지수", vix[-1]["period"])
        c.add("global", "VIX.z_1y", "VIX 1년 Z-score",
              an.zscore(vix[-1]["value"], [r["value"] for r in vix[-YEAR_OBS:]], min_n=60), "σ", vix[-1]["period"])
    hy = c.last("US_HY_SPREAD")
    if hy:
        c.add("global", "US_HY_SPREAD.level", "미 하이일드 스프레드", hy["value"], "%p", hy["period"])
    _monthly(c, "global", "US_CPI", "미 소비자물가")
    _monthly(c, "global", "US_UNRATE", "미 실업률", level="%", yoy=False)

    # ── 중앙은행
    spread_z: Optional[float] = None
    if base:
        c.add("centralbank", "KR_BASE_RATE.level", "한국은행 기준금리", base["value"], "%", base["period"])
        for days, tag, label in ((91, "3m", "3개월"), (365, "12m", "12개월")):
            c.add("centralbank", f"KR_BASE_RATE.chg_{tag}", f"기준금리 {label} 전 대비 변화",
                  an.diff(base["value"], c.days_ago("KR_BASE_RATE", days)), "%p", base["period"])
        base_by = c.by_period("KR_BASE_RATE")
        for ind, name in (("KR_CD91", "CD 91일"), ("KR_MSB1Y", "통안증권 1년")):
            rows = c.rows(ind)
            hist = [r["value"] - base_by[r["period"]] for r in rows if r["period"] in base_by]
            if not hist:
                continue
            c.add("centralbank", f"{ind}.spread_vs_base", f"{name} − 기준금리 스프레드", hist[-1], "%p", rows[-1]["period"], 3)
            if ind == "KR_MSB1Y" and len(hist) > 21:
                c.add("centralbank", "KR_MSB1Y.spread_chg_1m", "통안증권 1년 스프레드의 1개월 변화", hist[-1] - hist[-22], "%p", rows[-1]["period"], 3)
            if ind == "KR_CD91":
                spread_z = an.zscore(hist[-1], hist[-YEAR_OBS:], min_n=60)
                c.add("centralbank", "KR_CD91.spread_z_1y", "CD 91일 스프레드 1년 Z-score", spread_z, "σ", rows[-1]["period"])

    warnings = [f"{a}: 입력 지표 없음 -> 결측 처리" for a in AGENTS if not c.out[a]]
    crisis = {
        "vix_ge_30_last_5d": None if vix_max is None else vix_max >= VIX_CRISIS,
        "usdkrw_daily_move_ge_2pct_last_5d": None if fx_move is None else fx_move >= FX_CRISIS_PCT,
        "short_spread_z_ge_2_5": None if spread_z is None else spread_z >= SPREAD_CRISIS_Z,
    }
    warnings += [f"crisis: {k} 판정 불가(이력 부족)" for k, v in crisis.items() if v is None]
    return {"as_of": as_of, "features": c.out, "crisis_conditions": crisis, "warnings": warnings, "inputs": c.inputs}
