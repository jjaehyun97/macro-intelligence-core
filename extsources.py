"""키 없이 열려 있는 해외·시장 소스 수집기 (BIS, ECB, OECD, IMF, Eurostat, World Bank, BLS, 미 재무부,
미 금융조사국(OFR), 일본 통계 대시보드(e-Stat), 바이낸스, CoinGecko, GDELT, 브라질 BCB·IBGE)와
주요 중앙은행 회의 일정(정적 파일) 읽기.

수집 함수는 모두 `collect.Fetch` 와 같은 모양이다: (Indicator, start, end) -> [{period, value, source_url}].
응답 본문은 외부 입력이므로 숫자로 바뀌지 않는 값은 버리고, 형식이 다르면 IngestError 를 낸다.
카탈로그의 code 만 URL 에 들어가며 사용자 입력은 쓰지 않는다.
period 표기는 collect 와 같다: D=YYYY-MM-DD, M=YYYY-MM, Q=YYYYQn, A=YYYY.
"""
from __future__ import annotations

import csv
import io
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import requests
import yaml

from .catalog import SOURCES, Indicator
from .ingest import IngestError

UA = {"User-Agent": "macro-intelligence/0.1"}
TIMEOUT = 40
GDELT_GAP = 6.0     # GDELT 는 5초에 1회로 제한한다
_last_gdelt = 0.0
Http = Callable[..., Any]


def _get(url: str, http: Http, headers: Optional[dict[str, str]] = None) -> Any:
    try:
        resp = http(url, timeout=TIMEOUT, headers={**UA, **(headers or {})})
    except requests.RequestException as e:
        raise IngestError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise IngestError(f"요청 실패(HTTP {resp.status_code})")
    return resp


def _json(url: str, http: Http) -> Any:
    try:
        return _get(url, http).json()
    except ValueError as e:
        raise IngestError("JSON 이 아닌 응답") from e


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


# 기관마다 다른 기간 표기를 이 프로젝트 표기로 맞춘다: 2026-Q3 -> 2026Q3, 2026-M09 -> 2026-09
_PERIOD = {"D": re.compile(r"^(\d{4})-(\d{2})-(\d{2})"), "M": re.compile(r"^(\d{4})-M?(\d{2})(?!\d)"),
           "Q": re.compile(r"^(\d{4})-?Q([1-4])$"), "A": re.compile(r"^(\d{4})$")}
_JOIN = {"D": "{}-{}-{}", "M": "{}-{}", "Q": "{}Q{}", "A": "{}"}


def norm_period(raw: Any, cycle: str) -> Optional[str]:
    """주기에 맞는 표기로 바꾼다. 그 주기의 기간이 아니면 None(다른 주기의 행이 섞여 들어오지 않게 한다)."""
    m = _PERIOD[cycle].match(str(raw).strip())
    return _JOIN[cycle].format(*m.groups()) if m else None


def _bound(d: date, cycle: str) -> str:
    return {"D": d.isoformat(), "M": d.isoformat()[:7], "Q": f"{d.year}Q{(d.month - 1) // 3 + 1}", "A": str(d.year)}[cycle]


def _rows(pairs: Any, start: date, end: date, cycle: str, url: str) -> list[dict[str, Any]]:
    """(period, value) 쌍을 걸러 정렬한다. period 는 주기별 표기로 맞추고 [start, end] 가 든 기간만 남긴다."""
    lo, hi = _bound(start, cycle), _bound(end, cycle)
    seen: dict[str, float] = {}
    for period, value in pairs:
        p, v = norm_period(period, cycle), _num(value)
        if v is not None and p is not None and lo <= p <= hi:
            seen[p] = v
    return [{"period": p, "value": seen[p], "source_url": url} for p in sorted(seen)]


# ── SDMX CSV (BIS, ECB, OECD, IMF): code = "<dataflow>/<series key>[#열=값&열=값]"
# '#' 뒤는 응답에서 한 계열만 고르는 조건이다. 여러 나라를 한 요청으로 받아(키에 JPN+CHN+…) 지표별로 나눠 쓸 때 붙인다.
# 같은 주소는 잠깐 기억해 두므로 조건만 다른 지표들은 요청 한 번을 같이 쓴다(OECD 는 시간당 60건 제한).

_SDMX = {
    "bis": ("https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/{version}/{key}?startPeriod={start}&format=csv", {}),
    "ecb": ("https://data-api.ecb.europa.eu/service/data/{flow}/{key}?startPeriod={start}&format=csvdata", {}),
    "oecd": ("https://sdmx.oecd.org/public/rest/data/{flow}/{key}?startPeriod={start}&format=csvfile",
             {"Accept": "application/vnd.sdmx.data+csv"}),
    "imf": ("https://api.imf.org/external/sdmx/2.1/data/{flow}/{key}?startPeriod={start}",
            {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0"}),
}
_BIS_VERSION = {"WS_TC": "2.0"}       # BIS 는 흐름마다 버전이 다르다. 여기 없으면 1.0
SDMX_TTL = 300.0                      # 묶음 요청 응답을 기억해 두는 시간(초)
_sdmx_cache: dict[str, tuple[float, str]] = {}


def _sdmx_start(start: date, cycle: str) -> str:
    return {"D": start.isoformat(), "M": start.isoformat()[:7], "Q": f"{start.year}-Q{(start.month - 1) // 3 + 1}",
            "A": str(start.year)}[cycle]


def _sdmx_text(url: str, headers: dict[str, str], http: Http, shared: bool, clock: Callable[[], float]) -> str:
    now = clock()
    for k in [k for k, (at, _) in _sdmx_cache.items() if now - at > SDMX_TTL]:
        del _sdmx_cache[k]
    if shared and url in _sdmx_cache:
        return _sdmx_cache[url][1]
    text = _get(url, http, headers).text.lstrip("﻿")
    if shared:
        _sdmx_cache[url] = (now, text)
    return text


def fetch_sdmx(ind: Indicator, start: date, end: date, *, http: Http = requests.get,
               clock: Callable[[], float] = time.monotonic) -> list[dict]:
    template, headers = _SDMX[ind.source]
    path, _, select = ind.code.partition("#")
    flow, _, key = path.partition("/")
    want = dict(part.split("=", 1) for part in select.split("&") if "=" in part)
    url = template.format(flow=flow, key=key, start=_sdmx_start(start, ind.cycle), version=_BIS_VERSION.get(flow, "1.0"))
    reader = csv.DictReader(io.StringIO(_sdmx_text(url, headers, http, bool(want), clock)))
    names = reader.fieldnames or []
    if not {"TIME_PERIOD", "OBS_VALUE", *want} <= set(names):
        raise IngestError("SDMX CSV 형식이 아니다")
    head = names[:names.index("TIME_PERIOD")]       # 기간 앞의 열(차원·계열 속성)이 같으면 같은 계열이다
    series: set[tuple[str, ...]] = set()
    pairs = []
    for r in reader:
        if any(r.get(col) != val for col, val in want.items()):
            continue
        series.add(tuple(r.get(col) or "" for col in head))
        pairs.append((r["TIME_PERIOD"], r["OBS_VALUE"]))
    if len(series) > 1:
        raise IngestError(f"{ind.id}: SDMX 키가 하나의 계열을 가리키지 않는다({len(series)}개)")
    return _rows(pairs, start, end, ind.cycle, url)


def fetch_eurostat(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """code = "<dataset>?<차원 필터>". JSON-stat 응답에서 time 차원만 편다(필터로 나머지는 1개여야 한다)."""
    url = (f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{ind.code}"
           f"&sinceTimePeriod={start.isoformat()[:7]}")
    data = _json(url, http)
    try:
        index, values = data["dimension"]["time"]["category"]["index"], data["value"]
    except (KeyError, TypeError) as e:
        raise IngestError("Eurostat 응답 형식이 다르다") from e
    return _rows(((p, values.get(str(i))) for p, i in index.items()), start, end, ind.cycle, url)


def fetch_worldbank(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """code = "<국가>/<지표>[?source=<DB 번호>]". 연간. 세계경제전망(GEP)은 지표 뒤에 ?source=27 을 붙인다."""
    country, _, series = ind.code.partition("/")
    url = (f"https://api.worldbank.org/v2/country/{country}/indicator/{series}{'&' if '?' in series else '?'}"
           f"format=json&per_page=200&date={start.year}:{end.year}")
    data = _json(url, http)
    if not isinstance(data, list) or len(data) < 2 or not isinstance(data[1], list):
        raise IngestError("World Bank 응답 형식이 다르다")
    return _rows(((r.get("date"), r.get("value")) for r in data[1]), start, end, "A", url)


def fetch_bls(ind: Indicator, start: date, end: date, *, post: Http = requests.post) -> list[dict]:
    """code = 시리즈 ID. 공개 v1 은 한 번에 10년, 하루 25회까지다."""
    url = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
    body = {"seriesid": [ind.code], "startyear": str(max(start.year, end.year - 9)), "endyear": str(end.year)}
    try:
        resp = post(url, json=body, timeout=TIMEOUT, headers=UA)
    except requests.RequestException as e:
        raise IngestError(f"요청 실패({type(e).__name__})") from e
    if resp.status_code != 200:
        raise IngestError(f"요청 실패(HTTP {resp.status_code})")
    data = resp.json()
    if data.get("status") != "REQUEST_SUCCEEDED":
        raise IngestError("BLS 요청 거부(일일 한도 가능)")
    series = (data.get("Results") or {}).get("series") or [{}]
    pairs = ((f"{r.get('year')}-{str(r.get('period'))[1:]}", r.get("value"))
             for r in series[0].get("data", []) if str(r.get("period", "")).startswith("M") and r.get("period") != "M13")
    return _rows(pairs, start, end, "M", url + ind.code)


def fetch_treasury(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """code = "<엔드포인트>:<필드>". 일별."""
    endpoint, _, field = ind.code.partition(":")
    url = (f"https://api.fiscaldata.treasury.gov/services/api/fiscal_service/{endpoint}"
           f"?fields=record_date,{field}&filter=record_date:gte:{start.isoformat()}&sort=record_date&page[size]=10000")
    rows = _json(url, http).get("data")
    if not isinstance(rows, list):
        raise IngestError("Treasury 응답 형식이 다르다")
    return _rows(((r.get("record_date"), r.get(field)) for r in rows), start, end, "D", url)


def fetch_binance(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """일봉 종가(UTC). 1000일씩 나눠 받는다."""
    pairs: list[tuple[str, Any]] = []
    cursor = int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp() * 1000)
    stop = int(datetime(end.year, end.month, end.day, tzinfo=timezone.utc).timestamp() * 1000)
    url = ""
    while cursor <= stop:
        url = f"https://api.binance.com/api/v3/klines?symbol={ind.code}&interval=1d&startTime={cursor}&limit=1000"
        batch = _json(url, http)
        if not isinstance(batch, list) or not batch:
            break
        pairs += [(datetime.fromtimestamp(c[0] / 1000, timezone.utc).date().isoformat(), c[4]) for c in batch]
        if len(batch) < 1000:
            break
        cursor = int(batch[-1][0]) + 86_400_000
    return _rows(pairs, start, end, "D", url)


_COINGECKO = {"btc_dominance": ("market_cap_percentage", "btc"), "total_mcap_usd": ("total_market_cap", "usd")}


def fetch_coingecko(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """전체 시장 스냅샷. 무료 경로는 과거 값을 주지 않으므로 조회한 날 하루치만 쌓인다."""
    url = "https://api.coingecko.com/api/v3/global"
    group, key = _COINGECKO[ind.code]
    try:
        value = _json(url, http)["data"][group][key]
    except (KeyError, TypeError) as e:
        raise IngestError("CoinGecko 응답 형식이 다르다") from e
    return _rows([(end.isoformat(), value)], start, end, "D", url)


def fetch_gdelt(ind: Indicator, start: date, end: date, *, http: Http = requests.get,
                sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> list[dict]:
    """code = 검색어. 전 세계 기사 중 검색어가 차지하는 비중(%)의 일별 추이."""
    global _last_gdelt
    wait = GDELT_GAP - (clock() - _last_gdelt)
    if _last_gdelt and wait > 0:
        sleep(wait)
    _last_gdelt = clock()
    url = (f"https://api.gdeltproject.org/api/v2/doc/doc?query={quote(ind.code)}&mode=timelinevol&format=json"
           f"&startdatetime={start:%Y%m%d}000000&enddatetime={end:%Y%m%d}235959")
    timeline = _json(url, http).get("timeline") or [{}]
    pairs = ((f"{d['date'][:4]}-{d['date'][4:6]}-{d['date'][6:8]}", d.get("value"))
             for d in timeline[0].get("data", []) if isinstance(d.get("date"), str) and len(d["date"]) >= 8)
    return _rows(pairs, start, end, "D", url)


def fetch_bcb(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """code = SGS 시리즈 번호. 일별 시리즈는 한 번에 10년까지다."""
    url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{ind.code}/dados?formato=json"
           f"&dataInicial={start:%d/%m/%Y}&dataFinal={end:%d/%m/%Y}")
    rows = _json(url, http)
    if not isinstance(rows, list):
        raise IngestError("BCB 응답 형식이 다르다")
    pairs = ((f"{r['data'][6:]}-{r['data'][3:5]}-{r['data'][:2]}", r.get("valor"))
             for r in rows if isinstance(r, dict) and isinstance(r.get("data"), str) and len(r["data"]) == 10)
    return _rows(pairs, start, end, "D", url)


def fetch_ibge(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """code = "<집계표>/<변수>". 월별."""
    table, _, var = ind.code.partition("/")
    url = (f"https://servicodados.ibge.gov.br/api/v3/agregados/{table}/periodos/{start:%Y%m}-{end:%Y%m}"
           f"/variaveis/{var}?localidades=N1[all]")
    try:
        serie = _json(url, http)[0]["resultados"][0]["series"][0]["serie"]
    except (KeyError, IndexError, TypeError) as e:
        raise IngestError("IBGE 응답 형식이 다르다") from e
    return _rows(((f"{p[:4]}-{p[4:6]}", v) for p, v in serie.items()), start, end, "M", url)


OFR_CSV = "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv"


def fetch_ofr(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """미 금융조사국(OFR) 금융스트레스지수. code = 열 이름("OFR FSI", "Credit" 등). 파일 하나에 2000년부터 전부 들어 있다."""
    reader = csv.DictReader(io.StringIO(_get(OFR_CSV, http).text.lstrip("﻿")))
    if not reader.fieldnames or not {"Date", ind.code} <= set(reader.fieldnames):
        raise IngestError("OFR CSV 형식이 다르다")
    return _rows(((r["Date"], r[ind.code]) for r in reader), start, end, "D", OFR_CSV)


def _estat_time(raw: Any) -> str:
    """e-Stat 대시보드의 시점 표기를 바꾼다: 20261000 -> 2026-10, 20263Q00 -> 2026Q3. 그 밖의 표기는 그대로 둬 걸러지게 한다."""
    t = str(raw)
    if len(t) == 8 and t[5] == "Q":
        return f"{t[:4]}Q{t[4]}"
    return f"{t[:4]}-{t[4:6]}" if len(t) == 8 and t.isdigit() else t


def fetch_estat(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    """일본 통계 대시보드(e-Stat). code = 지표 코드(IndicatorCode). 전국(00000) 값만 받는다. 월·분기."""
    url = (f"https://dashboard.e-stat.go.jp/api/1.0/Json/getData?Lang=EN&IndicatorCode={ind.code}"
           f"&RegionCode=00000&TimeFrom={start:%Y%m}00")
    try:
        body = _json(url, http)["GET_STATS"]
        status = str(body["RESULT"]["status"])
    except (KeyError, TypeError) as e:
        raise IngestError("e-Stat 응답 형식이 다르다") from e
    if status == "1":                               # 정상 종료, 해당 구간에 데이터 없음
        return []
    try:
        objs = body["STATISTICAL_DATA"]["DATA_INF"]["DATA_OBJ"]
    except (KeyError, TypeError) as e:
        raise IngestError(f"e-Stat 요청 거부(status {status})" if status != "0" else "e-Stat 응답 형식이 다르다") from e
    values = [o.get("VALUE") for o in (objs if isinstance(objs, list) else [objs]) if isinstance(o, dict)]
    pairs = ((_estat_time(v.get("@time")), v.get("$")) for v in values
             if isinstance(v, dict) and v.get("@regionCode", "00000") == "00000")
    return _rows(pairs, start, end, ind.cycle, url)


# ── 주요 중앙은행 회의 일정: 수집기가 아니라 사람이 공식 일정 페이지를 확인해 옮겨 둔 정적 파일을 읽는다.
MEETINGS_PATH = Path(__file__).with_name("cb_meetings.yaml")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def central_bank_meetings(today: date, *, path: Optional[Path] = None) -> list[dict[str, Any]]:
    """은행별로 today 이후 첫 회의를 돌려준다. 남은 일정이 없으면 decision 이 None 이고 stale 이 True 다(파일을 갱신해야 한다).

    [{bank, name, country, start, decision, daysLeft, source, checked, note, stale}]. 일정 페이지 주소는 내보내지 않는다."""
    try:
        with open(path or MEETINGS_PATH, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        checked, banks = str(data["checked"]), list(data["banks"])
    except (OSError, yaml.YAMLError, KeyError, TypeError) as e:
        raise IngestError("중앙은행 회의 일정 파일을 읽을 수 없다") from e
    out = []
    for b in banks:
        try:
            meetings = sorted((str(m[0]), str(m[-1])) for m in b["meetings"])
            base = {"bank": str(b["id"]), "name": str(b["name"]), "country": str(b["country"]), "source": str(b["source"]),
                    "checked": checked, "note": str(b.get("note") or "")}
        except (KeyError, TypeError, IndexError) as e:
            raise IngestError("중앙은행 회의 일정 파일 형식이 다르다") from e
        if not all(_ISO.match(d) for pair in meetings for d in pair) or any(a > z for a, z in meetings):
            raise IngestError(f"중앙은행 회의 일정 날짜가 잘못됐다: {base['bank']}")
        nxt = next(((a, z) for a, z in meetings if z >= today.isoformat()), None)
        out.append({**base, "start": nxt and nxt[0], "decision": nxt and nxt[1],
                    "daysLeft": nxt and (date.fromisoformat(nxt[1]) - today).days, "stale": nxt is None})
    return out


ALL_FETCHERS: dict[str, Callable[..., list[dict]]] = {
    "bis": fetch_sdmx, "ecb": fetch_sdmx, "oecd": fetch_sdmx, "imf": fetch_sdmx, "eurostat": fetch_eurostat,
    "worldbank": fetch_worldbank, "bls": fetch_bls, "treasury": fetch_treasury, "binance": fetch_binance,
    "coingecko": fetch_coingecko, "gdelt": fetch_gdelt, "bcb": fetch_bcb, "ibge": fetch_ibge,
    "ofr": fetch_ofr, "estat": fetch_estat,
}
# 수집에 쓰는 것은 카탈로그가 허용하는 소스 이름뿐이다. imf·ofr·estat 은 catalog.SOURCES 에 이름이 올라오면 저절로 등록된다.
FETCHERS: dict[str, Callable[..., list[dict]]] = {k: f for k, f in ALL_FETCHERS.items() if k in SOURCES}
