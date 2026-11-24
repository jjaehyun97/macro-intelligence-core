"""데이터 소스 레지스트리와 확보 가능 여부 점검 (tasks 1.5, 5.1).

`Macro_Intelligence_데이터소스_목록.txt` 의 소스를 한 번씩 실제로 호출해
"지금 쓸 수 있는가"를 판정한다. 값은 저장하지 않는다(점검 전용).

상태:
- ok        : 호출 성공, 기대한 내용 확인
- limited   : 키 없이 제한된 범위로만 성공(예: ECOS 샘플 키 10행)
- need_key  : 환경변수에 키가 없어 호출하지 않음
- fail      : 호출했으나 실패(오류 유형만 기록)
- manual    : API 가 없어 파일·수동 경로만 가능(호출하지 않음)

키는 URL·헤더에만 쓰고, 결과·로그에는 넣지 않는다.

실행: python -m macro.sources [--priority 1] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import requests

UA = {"User-Agent": "macro-intelligence-probe/0.1"}


@dataclass(frozen=True)
class Source:
    id: str
    name: str
    priority: int                 # 1: MVP 필수, 2: 이후, 3: 선택
    method: str                   # KEY | OPEN | CRAWL | MANUAL
    use: str                      # 쓰는 곳
    url: str = ""                 # {ENV_NAME} 자리에 키를 넣는다
    expect: str = ""              # 응답 본문에 있어야 하는 정규식
    env: tuple[str, ...] = ()     # 필요한 환경변수
    headers: dict[str, str] = field(default_factory=dict)
    open_url: str = ""            # 키가 없을 때 쓸 수 있는 제한 경로
    fallback: str = ""            # 이 소스가 막혔을 때의 대체 경로


@dataclass(frozen=True)
class Probe:
    id: str
    name: str
    priority: int
    method: str
    status: str
    detail: str
    fallback: str


_ECOS = "https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/5/722Y001/D/20261101/20261124/0101000"

SOURCES: tuple[Source, ...] = (
    # --- 1. 한국 공식 통계
    Source("ecos", "한국은행 ECOS", 1, "KEY", "물가·성장·금융환경, 가계 행동",
           _ECOS.replace("{key}", "{ECOS_API_KEY}"), r"DATA_VALUE", ("ECOS_API_KEY",),
           open_url=_ECOS.replace("{key}", "sample"), fallback="샘플 키(요청당 10행)로 구간을 잘라 조회"),
    Source("kosis", "통계청 KOSIS", 1, "KEY", "성장·고용",
           "https://kosis.kr/openapi/Param/statisticsParameterData.do?method=getList&apiKey={KOSIS_API_KEY}"
           "&itmId=T80+&objL1=0+&format=json&jsonVD=Y&prdSe=M&newEstPrdCnt=1&orgId=101&tblId=DT_1DA7102S",
           r"PRD_DE", ("KOSIS_API_KEY",), fallback="ECOS 재수록 통계(실업률 901Y027, 산업생산·소매판매 901Y033)"),
    Source("rone", "한국부동산원 R-ONE", 1, "KEY", "금융환경, 가계 행동",
           "https://www.reb.or.kr/r-one/openapi/SttsApiTbl.do?KEY={RONE_API_KEY}&Type=json&pIndex=1&pSize=1",
           r"STATBL_ID", ("RONE_API_KEY",), fallback="ECOS 주택매매가격지수(901Y062)"),
    Source("datagokr", "공공데이터포털(실거래가·관세청)", 2, "KEY", "성장·대외, 가계 행동",
           env=("DATA_GO_KR_API_KEY",), fallback="ECOS 수출입 통계(901Y118)"),
    Source("fisis", "금감원 FISIS", 2, "KEY", "금융환경(연체율·카드론)",
           "http://fisis.fss.or.kr/openapi/statisticsListSearch.json?lang=kr&auth={FISIS_API_KEY}&lrgDiv=A&smlDiv=A",
           r"list_nm|result", ("FISIS_API_KEY",), fallback="ECOS 예금은행 연체율"),
    Source("freesis", "금융투자협회 FreeSIS", 2, "MANUAL", "자산시장(신용융자)",
           fallback="공식 API 없음. 파일 내려받기 또는 그라운딩 보조"),
    Source("krx", "한국거래소 KRX Open API", 2, "KEY", "자산시장(지수·수급)",
           "http://data-dbg.krx.co.kr/svc/apis/idx/kospi_dd_trd?basDd=20261120", r"OutBlock_1",
           ("KRX_API_KEY",), {"AUTH_KEY": "{KRX_API_KEY}"}, fallback="ECOS 주식시장 일별(802Y001)"),
    Source("dart", "OpenDART", 1, "KEY", "직업군 영향, 자산시장",
           "https://opendart.fss.or.kr/api/list.json?crtfc_key={DART_API_KEY}&page_count=1",
           r'"status":"0(00|13)"', ("DART_API_KEY",)),
    Source("bok_press", "한국은행 통화정책방향 결정회의 일정·의결문", 1, "CRAWL", "중앙은행 에이전트",
           "https://www.bok.or.kr/portal/singl/crncyPolicyDrcMtg/listYear.do?mtgSe=A&menuNo=200755",
           r"통화정책방향 결정회의"),
    Source("korea_kr", "정책브리핑 RSS", 2, "CRAWL", "정책 진단",
           "https://www.korea.kr/rss/policy.xml", r"<item>",
           fallback="RSS 주소 확인 필요. 한국은행·연준 RSS와 그라운딩으로 대체"),
    # --- 2. 미국·글로벌 공식 통계
    Source("fred", "FRED 공개 CSV", 1, "OPEN", "대외·금융환경",
           "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL&cosd=2026-01-01", r"CPIAUCSL"),
    Source("alfred", "ALFRED vintage(FRED API)", 1, "KEY", "미국 백테스트 기준",
           "https://api.stlouisfed.org/fred/series/observations?series_id=CPIAUCSL&api_key={FRED_API_KEY}"
           "&file_type=json&limit=1&realtime_start=2020-01-01&realtime_end=2020-12-31",
           r"observations", ("FRED_API_KEY",),
           fallback="키가 없으면 미국 지표는 최신 수정치만 사용(revised_fallback 표시)"),
    Source("bls", "BLS Public Data API", 1, "OPEN", "미국 물가·고용 상세",
           "https://api.bls.gov/publicAPI/v1/timeseries/data/CUUR0000SA0", r"REQUEST_SUCCEEDED",
           fallback="FRED 동일 시리즈"),
    Source("bea", "BEA API", 2, "KEY", "미국 GDP·PCE",
           "https://apps.bea.gov/api/data?UserID={BEA_API_KEY}&method=GETDATASETLIST&ResultFormat=JSON",
           r"DatasetName", ("BEA_API_KEY",), fallback="FRED(GDPC1, PCEPILFE)"),
    Source("treasury", "U.S. Treasury Fiscal Data", 2, "OPEN", "정책 진단(미국 재정)",
           "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/debt_to_penny"
           "?sort=-record_date&page[size]=1", r"tot_pub_debt_out_amt"),
    Source("fed_press", "연준 발표문 RSS", 1, "CRAWL", "중앙은행 에이전트",
           "https://www.federalreserve.gov/feeds/press_monetary.xml", r"<item>"),
    Source("eia", "EIA Open Data", 2, "KEY", "대외(원유)",
           "https://api.eia.gov/v2/petroleum/pri/spt/data/?api_key={EIA_API_KEY}&frequency=daily&data[0]=value&length=1",
           r'"response"', ("EIA_API_KEY",), fallback="FRED(DCOILWTICO, DCOILBRENTEU)"),
    Source("worldbank", "World Bank API", 2, "OPEN", "대외(성장률)",
           "https://api.worldbank.org/v2/country/KR/indicator/NY.GDP.MKTP.KD.ZG?format=json&per_page=2", r'"value"'),
    Source("imf", "IMF DataMapper", 2, "OPEN", "대외(전망)",
           "https://www.imf.org/external/datamapper/api/v1/NGDP_RPCH/KOR", r"NGDP_RPCH",
           fallback="자동 호출 차단(403). World Bank·OECD·BIS로 대체"),
    Source("oecd", "OECD Data API", 2, "OPEN", "대외(경기선행지수)",
           "https://sdmx.oecd.org/public/rest/dataflow/OECD.SDD.STES/DSD_STES@DF_CLI", r"DF_CLI"),
    Source("bis", "BIS Data Portal", 2, "OPEN", "다국가 정책금리·신용",
           "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M.KR?lastNObservations=1&format=csv", r"KR"),
    # --- 3. 시장 데이터
    Source("upbit", "업비트 시세", 1, "OPEN", "자산시장(코인)",
           "https://api.upbit.com/v1/ticker?markets=KRW-BTC,KRW-ETH", r"trade_price"),
    Source("binance", "바이낸스 시세", 1, "OPEN", "김치 프리미엄",
           "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT", r'"price"',
           fallback="코인베이스 공개 시세"),
    Source("coinbase", "코인베이스 시세", 1, "OPEN", "김치 프리미엄(대체)",
           "https://api.coinbase.com/v2/prices/BTC-USD/spot", r'"amount"'),
    Source("coingecko", "CoinGecko", 2, "OPEN", "시가총액·도미넌스",
           "https://api.coingecko.com/api/v3/global", r"market_cap_percentage"),
    # --- 4. 뉴스·텍스트
    Source("naver_news", "네이버 검색 API(뉴스)", 1, "KEY", "News Engine",
           "https://openapi.naver.com/v1/search/news.json?query=%EA%B8%B0%EC%A4%80%EA%B8%88%EB%A6%AC&display=1",
           r'"items"', ("NAVER_CLIENT_ID", "NAVER_CLIENT_SECRET"),
           {"X-Naver-Client-Id": "{NAVER_CLIENT_ID}", "X-Naver-Client-Secret": "{NAVER_CLIENT_SECRET}"},
           fallback="기관 RSS + GDELT + 그라운딩"),
    Source("gdelt", "GDELT", 2, "OPEN", "대외·지정학",
           "https://api.gdeltproject.org/api/v2/doc/doc?query=tariff&mode=timelinevol&format=json&timespan=1w",
           r"timeline"),
    # --- 8. 다국가
    Source("ecb", "ECB Data Portal", 2, "OPEN", "유로존",
           "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV?lastNObservations=1&format=csvdata",
           r"OBS_VALUE"),
    Source("eurostat", "Eurostat API", 2, "OPEN", "유로존",
           "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_manr"
           "?geo=EA&coicop=CP00&lastTimePeriod=1", r'"value"'),
    Source("estat", "일본 e-Stat", 2, "KEY", "일본", env=("ESTAT_APP_ID",), fallback="BIS·IMF·FRED 재수록"),
    Source("evds", "튀르키예 TCMB EVDS", 3, "KEY", "튀르키예", env=("EVDS_API_KEY",), fallback="BIS·IMF"),
    Source("bcb", "브라질 BCB SGS", 3, "OPEN", "브라질",
           "https://api.bcb.gov.br/dados/serie/bcdata.sgs.432/dados/ultimos/1?formato=json", r'"valor"'),
    Source("ibge", "브라질 IBGE", 3, "OPEN", "브라질",
           "https://servicodados.ibge.gov.br/api/v3/agregados/6381/periodos/-1/variaveis/4099?localidades=N1[all]",
           r"resultados"),
)


def _fill(template: str, env: dict[str, str]) -> str:
    return re.sub(r"\{([A-Z0-9_]+)\}", lambda m: env.get(m.group(1), ""), template)


def _hit(url: str, headers: dict[str, str], expect: str, http: Callable[..., Any]) -> tuple[bool, str]:
    detail = "unknown"
    for _ in range(2):  # 일시적 오류(시간 초과, 429)에 대비해 한 번 더 시도한다
        try:
            resp = http(url, headers={**UA, **headers}, timeout=20)
        except Exception as e:  # 메시지에 키가 든 URL 이 섞일 수 있어 유형만 남긴다
            detail = type(e).__name__
            continue
        if resp.status_code != 200:
            detail = f"HTTP {resp.status_code}"
            if resp.status_code in (429, 500, 502, 503, 504):
                continue
            return False, detail
        if expect and not re.search(expect, resp.text or ""):
            return False, "응답에 기대한 내용이 없음"
        return True, f"{len(resp.text or '')}자 수신"
    return False, detail


def probe(src: Source, *, env: Optional[dict[str, str]] = None, http: Callable[..., Any] = requests.get) -> Probe:
    env = {k: (v or "").strip() for k, v in (os.environ if env is None else env).items()}

    def done(status: str, detail: str) -> Probe:
        return Probe(src.id, src.name, src.priority, src.method, status, detail, src.fallback)

    if src.method == "MANUAL":
        return done("manual", "API 없음")
    has_key = all(env.get(k) for k in src.env)
    if src.env and has_key and src.url:
        ok, detail = _hit(_fill(src.url, env), {k: _fill(v, env) for k, v in src.headers.items()}, src.expect, http)
        if ok:
            return done("ok", detail)
        if not src.open_url:
            return done("fail", f"키 사용: {detail}")
    if src.env and not src.open_url:
        return done("need_key", "환경변수 없음: " + ", ".join(k for k in src.env if not env.get(k)))
    url = src.open_url if src.env else src.url
    ok, detail = _hit(url, {}, src.expect, http)
    if not ok:
        return done("fail", detail)
    return done("limited" if src.env else "ok", detail + (" (키 없이 제한 경로)" if src.env else ""))


def probe_all(priority: Optional[int] = None, **kw: Any) -> list[Probe]:
    return [probe(s, **kw) for s in SOURCES if priority is None or s.priority <= priority]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="데이터 소스 확보 가능 여부 점검")
    ap.add_argument("--priority", type=int, default=None, help="이 우선순위 이하만 점검")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    results = probe_all(args.priority)
    if args.json:
        print(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=1))
    else:
        for r in results:
            print(f"[{r.priority}] {r.status:9} {r.id:11} {r.name} — {r.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
