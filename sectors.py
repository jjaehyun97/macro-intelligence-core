"""직업군·산업별 금리 노출 묶음: 공식 통계 사실 카드와 공식을 밝힌 단순 계산.

- 사실: 산업별 대출금, 취업자 수, 기업경영분석 비율, 가계금융복지조사 가구 평균 등 발표 통계 그대로다.
  값마다 기준 시점(period)·수집 경로(source)·원통계와 작성기관(stat)을 싣는다.
- 계산: "잔액 × 금리 변화폭" 같은 한 줄 공식뿐이다. 공식·입력값·가정을 결과에 함께 싣는다.
- 손으로 정한 점수(−2~+2 등)나 전망 문장은 만들지 않는다. 자료가 없으면 그 항목의 값은 None 이다.
- 직업군과 통계 분류의 대응(GROUPS)은 근사다. 근거와 한계는 각 묶음의 basis 와 docs/macro/sectors.md 에 적는다.

realviews 가 이 모듈을 부를 수 있으므로 여기서는 realviews 를 가져오지 않는다(순환 방지).
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Callable, NamedTuple, Optional, Sequence

from .collect import period_end

SOURCE_NAMES = {"ecos": "한국은행 ECOS", "fred": "FRED(세인트루이스 연준)"}
# (id, 이름, 기준금리 변화폭 %p)
SCENARIOS: tuple[tuple[str, str, float], ...] = (
    ("cut25", "기준금리 0.25%p 인하", -0.25), ("hold", "동결", 0.0), ("hike25", "기준금리 0.25%p 인상", 0.25))
ASSUMPTION = ("기준금리 변화폭만큼 대출·예금 금리가 바뀌고, 그 금리가 잔액 전체에 바로 적용된다고 가정한 계산입니다. "
              "고정금리 대출, 만기가 남은 예금, 가산금리 변화는 반영하지 않았으므로 실제 변화와 다릅니다. 전망이 아닙니다.")
NOTE = ("사실 카드는 각 기관이 발표한 통계이고, 변화율은 그 값으로 계산했습니다. 직업군과 통계 분류의 대응은 근사이며 "
        "근거를 묶음마다 적었습니다. 기업경영분석 비율은 외부감사 대상 법인기업 기준이라 소규모 사업체는 빠져 있습니다.")
TO_JO = {"십억원": 1e-3, "백만원": 1e-6, "천원": 1e-9, "원": 1e-12}          # 조원으로 바꾸는 배수
TO_EOK = {"십억원": 10.0}                                                  # 억원으로 바꾸는 배수

# 한국표준산업분류 대분류. MN 은 기업경영분석이 M·N 을 합쳐 발표하는 묶음이다.
IND = {"ALL": "전산업", "C": "제조업", "F": "건설업", "G": "도소매업", "H": "운수·창고업", "I": "숙박·음식점업",
       "J": "정보통신업", "K": "금융·보험업", "L": "부동산업", "M": "전문·과학·기술 서비스업",
       "MN": "전문·과학기술·사업지원 서비스업", "O": "공공행정", "P": "교육 서비스업"}
HH = {"ALL": "전체 가구", "REGULAR": "상용근로자 가구", "TEMP": "임시·일용근로자 가구", "SELF": "자영업자 가구",
      "NOJOB": "기타(무직 등) 가구"}

STAT_LOAN = "예금취급기관 산업별대출금(한국은행)"
STAT_SOLE = "예금은행 산업별대출금 중 개인사업자(한국은행)"
STAT_EMP = "경제활동인구조사(국가데이터처)"
STAT_FIN = "기업경영분석 분기(한국은행, 외부감사 대상 법인기업)"
STAT_HFS = "가계금융복지조사(국가데이터처·금융감독원·한국은행), 전가구 평균"
STAT_RATE = "예금은행 가중평균금리(한국은행)"
STAT_DELINQ = "은행대출금 연체율(은행연합회)"

Row = tuple[date, str, float, str, str]          # (기간 끝 날짜, period, 값, 단위, 수집 경로 이름)


class Spec(NamedTuple):
    """사실 카드 하나. kind=level 은 1년 전 대비 %, ratio 는 1년 전 대비 %p 를 함께 낸다."""
    id: str                 # 카탈로그 지표 ID
    label: str
    stat: str               # 원통계와 작성기관
    kind: str = "level"
    digits: int = 1
    jo: bool = False        # 금액을 조원으로 바꿔 싣는다
    minus: str = ""         # 있으면 같은 시점의 이 지표를 뺀 차이를 싣는다(예대금리차)
    formula: str = ""       # 차이처럼 계산한 값이면 그 공식

    @property
    def key(self) -> str:
        return f"{self.id}-{self.minus}" if self.minus else self.id


def loan(code: str) -> Spec:
    return Spec(f"KR_INDLOAN_{code}", f"{IND[code]} 대출금 잔액", STAT_LOAN, jo=True)


def sole(code: str) -> Spec:
    name = "개인사업자 대출 잔액(전 업종)" if code == "ALL" else f"{IND[code]} 개인사업자 대출 잔액"
    return Spec(f"KR_SOLELOAN_{code}", name, STAT_SOLE, jo=True)


def emp(code: str, label: str = "") -> Spec:
    return Spec(f"KR_EMP_{code}", label or f"{IND[code]} 취업자 수", STAT_EMP, digits=0)


FIN_ITEMS = (("ICR", "이자보상비율"), ("OPM", "매출액영업이익률"), ("INTSALES", "금융비용대매출액"),
             ("DEBT", "부채비율"), ("BORROWDEP", "차입금의존도"), ("BORROWSALES", "차입금대매출액"))
HFS_ITEMS = (("DEBT", "가구당 금융부채"), ("INCOME", "가구당 경상소득(전년도)"), ("REPAY", "가구당 원리금상환액(전년도)"),
             ("DEPOSIT", "가구당 예금(수시·적립·예치식 저축)"))


def fin(code: str) -> tuple[Spec, ...]:
    return tuple(Spec(f"KR_FIN_{k}_{code}", f"{IND[code]} {name}", STAT_FIN, "ratio", 2) for k, name in FIN_ITEMS)


def hfs(code: str) -> tuple[Spec, ...]:
    return tuple(Spec(f"KR_HFS_{k}_{code}", f"{HH[code]} {name}", STAT_HFS) for k, name in HFS_ITEMS)


def _fin(code: str, item: str) -> Spec:
    return next(s for s in fin(code) if s.id == f"KR_FIN_{item}_{code}")


def _hfs(code: str, item: str) -> Spec:
    return next(s for s in hfs(code) if s.id == f"KR_HFS_{item}_{code}")


class Calc(NamedTuple):
    """공식을 밝힌 계산 하나. fn(입력값들, 금리 변화폭 %p) -> 값 또는 None."""
    id: str
    label: str
    unit: str
    mode: str               # delta: 지금 대비 변화분, level: 시나리오에서의 값
    formula: str
    inputs: tuple[Spec, ...]
    fn: Callable[[Sequence[float], float], Optional[float]]
    digits: int = 1
    skip: Optional[Callable[[Sequence[float]], Optional[str]]] = None       # 입력값으로 보아 계산하면 안 될 때 그 사유


def loan_interest(spec: Spec) -> Calc:
    """대출금 잔액 × 금리 변화폭. 입력 단위는 십억원, 결과는 억원."""
    return Calc(f"loanInterest.{spec.id}", f"{spec.label.replace(' 잔액', '')} 연 이자비용 변화", "억원", "delta",
                "대출금 잔액 × 금리 변화폭", (spec,), lambda v, dr: v[0] * dr / 100, 0)


def interest_to_sales(code: str) -> Calc:
    return Calc(f"interestToSales.{code}", f"{IND[code]} 매출액 대비 이자비용 변화", "%p", "delta",
                "차입금대매출액 × 금리 변화폭", (_fin(code, "BORROWSALES"),), lambda v, dr: v[0] * dr / 100, 3)


LOSS_NOTE = "영업손실 업종(이자보상비율 0 이하)이라 계산하지 않습니다. 이 공식은 영업이익이 양수일 때만 뜻이 있습니다."


def _coverage(v: Sequence[float], dr: float) -> Optional[float]:
    """금리 변화를 반영한 이자보상비율. 영업손실(이자보상비율 0 이하)이면 None.

    손실 업종은 이자비용이 늘수록 비율이 0 쪽으로 가까워져, 금리를 올리면 나아지는 것처럼 보이기 때문이다."""
    icr, cost, borrow = v
    after = cost + borrow * dr / 100
    return None if icr <= 0 or cost <= 0 or after <= 0 else icr * cost / after


def coverage(code: str) -> Calc:
    return Calc(f"coverage.{code}", f"{IND[code]} 이자보상비율(금리 변화 반영)", "%", "level",
                "이자보상비율 × 금융비용대매출액 ÷ (금융비용대매출액 + 차입금대매출액 × 금리 변화폭)",
                (_fin(code, "ICR"), _fin(code, "INTSALES"), _fin(code, "BORROWSALES")), _coverage, 1,
                lambda v: LOSS_NOTE if v[0] <= 0 else None)


def hh_interest(code: str) -> Calc:
    return Calc(f"hhInterest.{code}", f"{HH[code]} 연 이자 부담 변화", "만원", "delta",
                "가구당 금융부채 × 금리 변화폭", (_hfs(code, "DEBT"),), lambda v, dr: v[0] * dr / 100, 1)


def hh_income_share(code: str) -> Calc:
    return Calc(f"hhIncomeShare.{code}", f"{HH[code]} 소득 대비 이자 부담 변화", "%p", "delta",
                "가구당 금융부채 × 금리 변화폭 ÷ 가구당 경상소득",
                (_hfs(code, "DEBT"), _hfs(code, "INCOME")),
                lambda v, dr: None if v[1] <= 0 else v[0] * dr / v[1], 2)


def deposit_interest(code: str) -> Calc:
    return Calc(f"depositInterest.{code}", f"{HH[code]} 연 예금 이자 변화", "만원", "delta",
                "가구당 예금 × 금리 변화폭", (_hfs(code, "DEPOSIT"),), lambda v, dr: v[0] * dr / 100, 1)


def industry_calcs(code: str) -> tuple[Calc, ...]:
    return interest_to_sales(code), coverage(code)


class Group(NamedTuple):
    id: str                 # 웹 occupations 의 id 와 같다
    name: str
    classes: tuple[str, ...]            # 대응시킨 통계 분류 이름
    basis: str                          # 대응 근거와 한계
    facts: tuple[Spec, ...]
    calcs: tuple[Calc, ...] = ()
    headline: str = ""                  # 대표로 보여 줄 계산의 id


RATE_CORP = Spec("KR_LOAN_RATE_CORP", "기업대출 금리(신규취급액)", STAT_RATE, "ratio", 2)
RATE_SME = Spec("KR_LOAN_RATE_SME", "중소기업대출 금리(신규취급액)", STAT_RATE, "ratio", 2)
RATE_CREDIT = Spec("KR_LOAN_RATE_CREDIT", "일반신용대출 금리(신규취급액)", STAT_RATE, "ratio", 2)
RATE_HH = Spec("KR_LOAN_RATE_HH", "가계대출 금리(신규취급액)", STAT_RATE, "ratio", 2)
RATE_DEPOSIT = Spec("KR_DEPOSIT_RATE", "저축성수신 금리(신규취급액)", STAT_RATE, "ratio", 2)
RATE_LOAN_STOCK = Spec("KR_LOAN_RATE_STOCK", "총대출 금리(잔액 기준)", STAT_RATE, "ratio", 2)
RATE_DEPOSIT_STOCK = Spec("KR_DEPOSIT_RATE_STOCK", "총수신 금리(잔액 기준)", STAT_RATE, "ratio", 2)
SPREAD = Spec("KR_LOAN_RATE_STOCK", "예대금리차(잔액 기준)", STAT_RATE, "ratio", 2, minus="KR_DEPOSIT_RATE_STOCK",
              formula="총대출 금리(잔액 기준) − 총수신 금리(잔액 기준), 같은 달끼리")
USDKRW = Spec("USDKRW", "원/달러 환율(매매기준율)", "주요국 통화의 대원화환율(서울외국환중개)", digits=1)

GROUPS: tuple[Group, ...] = (
    Group("bank", "은행·보험 등 금융업", ("K 금융 및 보험업",),
          "한국표준산업분류 K(금융 및 보험업) 취업자와, 은행 이자 이익에 직접 닿는 예대금리차·연체율·대출 잔액을 싣는다. "
          "은행·보험·증권을 나눈 월간 고용 통계는 ECOS 에 없어 취업자는 K 전체 값이다. 금리 변화에 따른 은행 손익은 "
          "공식 하나로 계산할 수 없어 시나리오 계산을 내지 않는다.",
          (emp("K"), RATE_LOAN_STOCK, RATE_DEPOSIT_STOCK, SPREAD, loan("ALL"),
           Spec("KR_HOUSEHOLD_CREDIT", "가계신용 잔액", "가계신용(한국은행)", jo=True),
           Spec("KR_CORP_DELINQ", "은행 기업대출 연체율", STAT_DELINQ, "ratio", 2),
           Spec("KR_HH_DELINQ", "은행 가계대출 연체율", STAT_DELINQ, "ratio", 2))),
    Group("securities", "증권·자산운용", ("K 금융 및 보험업",),
          "증권·자산운용은 K(금융 및 보험업)의 일부다. 따로 나눈 고용·재무 통계가 ECOS 에 없어 취업자는 K 전체 값이고, "
          "업황은 거래대금·투자자예탁금·신용융자 같은 시장 통계로 본다. 금리 변화에 따른 영향은 공식 하나로 계산할 수 없어 "
          "시나리오 계산을 내지 않는다.",
          (emp("K"),
           Spec("KR_KOSPI_TURNOVER", "KOSPI 일평균 거래대금", "주식시장 통계(한국거래소)", digits=2, jo=True),
           Spec("KR_KOSDAQ_TURNOVER", "KOSDAQ 일평균 거래대금", "주식시장 통계(한국거래소)", digits=2, jo=True),
           Spec("KR_INVESTOR_DEPOSIT", "투자자예탁금(월말)", "증시주변자금동향(금융투자협회)", jo=True),
           Spec("KR_MARGIN_LOAN", "신용거래융자 잔액(월말)", "증시주변자금동향(금융투자협회)", jo=True),
           Spec("KR_KTB3Y", "국고채 3년 금리", "시장금리(한국은행)", "ratio", 2))),
    Group("construction", "건설·부동산 개발", ("F 건설업", "L 부동산업"),
          "건설사는 F(건설업), 시행사·중개업은 L(부동산업)로 분류된다. 기업경영분석 분기 조사에는 부동산업이 없어 "
          "재무비율은 건설업만 싣는다.",
          (loan("F"), loan("L"), emp("F"), emp("L"), *fin("F"),
           Spec("KR_UNSOLD_HOUSING", "미분양 주택(전국)", "미분양주택현황(국토교통부)", digits=0),
           Spec("KR_CONSTRUCTION_DONE", "건설기성액(경상, 월)", "건설경기동향조사(국가데이터처)", digits=2, jo=True)),
          (loan_interest(loan("F")), loan_interest(loan("L")), *industry_calcs("F")), "interestToSales.F"),
    Group("smallbiz", "내수 자영업", ("G 도매 및 소매업", "I 숙박 및 음식점업", "종사상지위: 자영업자"),
          "음식점·카페·소매점은 G(도매 및 소매업)·I(숙박 및 음식점업)에 속한다. 대출은 예금은행의 개인사업자 대출, "
          "가구 재무는 가계금융복지조사에서 가구주가 자영업자인 가구의 평균이다. 기업경영분석 비율은 같은 업종의 "
          "외부감사 대상 법인 값이라 자영업자의 재무 상태가 아니다.",
          (sole("ALL"), sole("G"), sole("I"), emp("G"), emp("I"), emp("SELF", "자영업자 수"), *hfs("SELF"), RATE_SME,
           *fin("G"), *fin("I")),
          (loan_interest(sole("ALL")), loan_interest(sole("G")), loan_interest(sole("I")), hh_interest("SELF"),
           hh_income_share("SELF"), *industry_calcs("G"), *industry_calcs("I")), "hhIncomeShare.SELF"),
    Group("exporter", "수출 제조업", ("C 제조업",),
          "수출 기업만 나눈 고용·대출·재무 통계는 없다. C(제조업) 전체 값이며 내수 제조업이 섞여 있다. "
          "수출 흐름은 관세청 수출금액과 환율로 본다.",
          (loan("C"), emp("C"), *fin("C"), Spec("KR_EXPORTS", "수출금액(월)", "수출입 총괄(관세청)", digits=0), USDKRW),
          (loan_interest(loan("C")), *industry_calcs("C")), "interestToSales.C"),
    Group("importer", "수입 의존 업종", ("H 운수 및 창고업",),
          "예시 업종(항공사·여행사·원자재 수입 유통) 가운데 통계로 나뉘는 것은 항공이 속한 H(운수 및 창고업)뿐이다. "
          "여행사(N)와 수입 유통(G)은 들어 있지 않고, 육상·해상 운송이 섞여 있다. 수입 비용은 수입물가지수·환율·유가로 본다.",
          (loan("H"), emp("H"), *fin("H"),
           Spec("KR_IMPORT_PRICE", "수입물가지수(원화 기준)", "수입물가지수(한국은행)", digits=2), USDKRW,
           Spec("WTI", "WTI 유가", "원유 현물가격(미 에너지정보청, FRED 수록)", digits=2)),
          (loan_interest(loan("H")), *industry_calcs("H")), "interestToSales.H"),
    Group("startup", "스타트업·벤처", ("J 정보통신업", "M 전문, 과학 및 기술 서비스업"),
          "스타트업을 가르는 산업 분류는 없다. 벤처기업이 많은 J(정보통신업)·M(전문, 과학 및 기술 서비스업)으로 근사한다. "
          "기업경영분석은 외부감사 대상 법인만 조사하므로 초기 기업은 빠져 있고, M 은 N(사업지원 서비스업)과 합친 값이다. "
          "벤처투자 금액 통계는 ECOS 에 없다.",
          (loan("J"), loan("M"), emp("J"), emp("M"), *fin("J"), *fin("MN"), RATE_SME),
          (loan_interest(loan("J")), loan_interest(loan("M")), *industry_calcs("J"), *industry_calcs("MN")),
          "interestToSales.J"),
    Group("public", "공무원·공기업·교사", ("O 공공행정, 국방 및 사회보장 행정", "P 교육 서비스업", "종사상지위: 상용근로자"),
          "취업자는 O(공공행정, 국방 및 사회보장 행정)·P(교육 서비스업) 값이다(사립 교육기관 포함, 공기업은 업종별로 흩어져 "
          "들어 있지 않다). 가구 재무는 가구주가 상용근로자인 가구 전체의 평균이며 공무원만 나눈 값이 아니다.",
          (emp("O"), emp("P"), emp("REGULAR", "상용근로자 수"), *hfs("REGULAR"), RATE_HH, RATE_DEPOSIT),
          (hh_interest("REGULAR"), hh_income_share("REGULAR"), deposit_interest("REGULAR")), "hhIncomeShare.REGULAR"),
    Group("freelancer", "프리랜서·플랫폼 노동자", ("종사상지위: 고용원 없는 자영업자", "종사상지위: 임시·일용근로자"),
          "프리랜서·플랫폼 노동자를 직접 세는 월간 통계는 ECOS 에 없다. 종사상지위 가운데 '고용원이 없는 자영업자'와 "
          "'임시·일용근로자'로 근사한다. 가구 재무는 가구주가 임시·일용근로자인 가구의 평균이다.",
          (emp("SELF_SOLO", "고용원 없는 자영업자 수"), emp("TEMP", "임시근로자 수"), emp("DAILY", "일용근로자 수"),
           *hfs("TEMP"), RATE_CREDIT),
          (hh_interest("TEMP"), hh_income_share("TEMP")), "hhIncomeShare.TEMP"),
    Group("retiree", "은퇴·이자소득 생활자 (참고)", ("가구주 종사상지위: 기타(무직 등)",),
          "가계금융복지조사에서 가구주 종사상지위가 '기타(무직 등)'인 가구의 평균이다. 은퇴자만 나눈 값이 아니며 "
          "실업자·학생 가구가 섞여 있다. 예금 금리는 예금은행 저축성수신 금리다.",
          (*hfs("NOJOB"), RATE_DEPOSIT),
          (deposit_interest("NOJOB"), hh_interest("NOJOB")), "depositInterest.NOJOB"),
)
BASELINE = Group("all", "전산업·전체 가구(비교 기준)", ("전산업", "전체 가구"),
                 "직업군별 값을 견줄 기준이다. 전산업 대출금·취업자·재무비율과 전체 가구 평균을 싣는다.",
                 (loan("ALL"), Spec("KR_EMPLOYED", "취업자 수", STAT_EMP, digits=0), *fin("ALL"), *hfs("ALL"),
                  RATE_CORP, RATE_HH, RATE_DEPOSIT),
                 (loan_interest(loan("ALL")), *industry_calcs("ALL"), hh_interest("ALL"), hh_income_share("ALL"),
                  deposit_interest("ALL")), "interestToSales.ALL")
BASE_RATE = Spec("KR_BASE_RATE", "한국은행 기준금리", "한국은행 기준금리", "ratio", 2)


# 다른 화면도 쓰는 기존 지표. 일일 수집이 이미 채우므로 산업·직업군 백필 대상에서 뺀다.
SHARED = frozenset({"KR_BASE_RATE", "KR_EMPLOYED", "KR_HOUSEHOLD_CREDIT", "KR_HH_DELINQ", "KR_INVESTOR_DEPOSIT",
                    "KR_MARGIN_LOAN", "KR_KTB3Y", "KR_EXPORTS", "KR_IMPORT_PRICE", "KR_LOAN_RATE_HH", "USDKRW", "WTI"})


def indicator_ids(own_only: bool = False) -> list[str]:
    """이 묶음이 읽는 카탈로그 지표 ID(중복 없이, 정의한 순서). own_only 면 이 묶음 때문에 추가한 지표만."""
    out: dict[str, None] = {BASE_RATE.id: None}
    for g in (*GROUPS, BASELINE):
        for s in (*g.facts, *(i for c in g.calcs for i in c.inputs)):
            out[s.id] = None
            if s.minus:
                out[s.minus] = None
    return [i for i in out if not (own_only and i in SHARED)]


class _Reader:
    """한 번의 build 안에서 같은 지표를 다시 읽지 않게 한다."""

    def __init__(self, obs: Any, as_of: str) -> None:
        self.obs, self.as_of, self.cache = obs, as_of, {}

    def rows(self, indicator: str) -> list[Row]:
        if indicator not in self.cache:
            out: list[Row] = []
            for r in self.obs.get_as_of(indicator, self.as_of):
                try:
                    out.append((period_end(r["period"]), r["period"], float(r["value"]), r.get("unit") or "",
                                SOURCE_NAMES.get(str(r.get("source") or "").split(":")[0], "")))
                except (TypeError, ValueError):
                    continue
            self.cache[indicator] = out
        return self.cache[indicator]

    def series(self, spec: Spec) -> list[Row]:
        rows = self.rows(spec.id)
        if not spec.minus:
            return rows
        other = {r[1]: r[2] for r in self.rows(spec.minus)}
        return [(d, p, round(v - other[p], 6), "%p", s) for d, p, v, _, s in rows if p in other]


def year_ago(rows: Sequence[Row]) -> Optional[Row]:
    """마지막 값의 1년 전 값. 월·분기·연간은 같은 달·분기·직전 해만, 일간은 1년 전 날짜에서 10일 이내의 마지막 값만 쓴다."""
    if not rows:
        return None
    last = rows[-1]
    if len(last[1]) == 10:
        target, hit = last[0] - timedelta(days=365), None
        for r in rows:
            if r[0] > target:
                break
            hit = r
        return hit if hit and (target - hit[0]).days <= 10 else None
    want = f"{int(last[1][:4]) - 1}{last[1][4:]}"
    return next((r for r in reversed(rows) if r[1] == want), None)


def _shown(spec: Spec, value: float, unit: str) -> tuple[float, str]:
    """화면에 실을 값과 단위. jo 면 금액을 조원으로 바꾼다(모르는 단위는 그대로)."""
    if spec.jo and unit in TO_JO:
        return round(value * TO_JO[unit], spec.digits), "조원"
    return round(value, spec.digits), unit


def fact(reader: _Reader, spec: Spec) -> dict[str, Any]:
    out: dict[str, Any] = {"id": spec.key, "label": spec.label, "stat": spec.stat, "kind": spec.kind, "value": None,
                           "unit": None, "period": None, "source": None, "change": None, "formula": spec.formula or None}
    rows = reader.series(spec)
    if not rows:
        return out
    _, period, value, unit, source = rows[-1]
    shown, shown_unit = _shown(spec, value, unit)
    out.update(value=shown, unit=shown_unit, period=period, source=source)
    old = year_ago(rows)
    if old is not None and spec.kind == "ratio":
        out["change"] = {"kind": "pp", "value": round(value - old[2], 2), "from": old[1]}
    elif old is not None and old[2] != 0:
        out["change"] = {"kind": "pct", "value": round((value / old[2] - 1) * 100, 2), "from": old[1]}
    return out


def calc(reader: _Reader, spec: Calc) -> dict[str, Any]:
    inputs, values, periods = [], [], set()
    for s in spec.inputs:
        item = fact(reader, s)
        inputs.append({k: item[k] for k in ("id", "label", "value", "unit", "period", "source")})
        rows = reader.series(s)
        if not rows:
            continue
        _, period, value, unit, _ = rows[-1]
        periods.add(period)
        if spec.unit == "억원":                          # 금액 계산은 단위를 아는 경우에만 한다
            value = value * TO_EOK[unit] if unit in TO_EOK else None
        values.append(value)
    out = {"id": spec.id, "label": spec.label, "unit": spec.unit, "mode": spec.mode, "formula": spec.formula,
           "inputs": inputs, "byScenario": None, "skipped": None}      # skipped: 값은 있는데 계산하지 않은 사유
    if len(values) != len(spec.inputs) or None in values or len(periods) > 1:      # 기준 시점이 다른 값끼리 섞지 않는다
        return out
    why = spec.skip(values) if spec.skip else None
    if why:
        return {**out, "skipped": why}
    result = {}
    for sid, _, dr in SCENARIOS:
        value = spec.fn(values, dr)
        result[sid] = None if value is None else round(value, spec.digits) + 0.0     # −0.0 을 0.0 으로
    if all(v is None for v in result.values()):
        return out
    return {**out, "byScenario": result}


def group(reader: _Reader, g: Group) -> dict[str, Any]:
    calcs = [calc(reader, c) for c in g.calcs]
    ok = {c["id"] for c in calcs if c["byScenario"] is not None}
    return {"id": g.id, "name": g.name, "classes": list(g.classes), "basis": g.basis,
            "facts": [fact(reader, s) for s in g.facts], "calcs": calcs,
            "headline": g.headline if g.headline in ok else None}


def build(obs: Any, as_of: str) -> Optional[dict[str, Any]]:
    """화면 묶음의 직업군·산업별 금리 노출 부분. 어느 묶음에도 값이 하나도 없으면 None."""
    reader = _Reader(obs, as_of)
    groups = [group(reader, g) for g in GROUPS]
    baseline = group(reader, BASELINE)
    if not any(f["value"] is not None for g in (*groups, baseline) for f in g["facts"]):
        return None
    rate = fact(reader, BASE_RATE)
    return {"asOf": as_of,
            "baseRate": None if rate["value"] is None else {k: rate[k] for k in ("value", "unit", "period", "source")},
            "scenarios": [{"id": sid, "label": label, "deltaPp": dr} for sid, label, dr in SCENARIOS],
            "assumption": ASSUMPTION, "groups": groups, "baseline": baseline, "note": NOTE}
