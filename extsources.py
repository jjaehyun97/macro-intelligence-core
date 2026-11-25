"""키 없이 열려 있는 해외·시장 소스 수집기 (BIS, ECB, OECD, Eurostat, World Bank, BLS, 미 재무부,
바이낸스, CoinGecko, GDELT, 브라질 BCB·IBGE).

모든 함수는 `collect.Fetch` 와 같은 모양이다: (Indicator, start, end) -> [{period, value, source_url}].
응답 본문은 외부 입력이므로 숫자로 바뀌지 않는 값은 버리고, 형식이 다르면 IngestError 를 낸다.
카탈로그의 code 만 URL 에 들어가며 사용자 입력은 쓰지 않는다.
"""
from __future__ import annotations

import csv
import io
import time
from datetime import date, datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import quote

import requests

from .catalog import Indicator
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


def _rows(pairs: Any, start: date, end: date, cycle: str, url: str) -> list[dict[str, Any]]:
    """(period, value) 쌍을 걸러 정렬한다. period 는 주기에 맞는 길이로 자른다."""
    width = {"D": 10, "M": 7, "A": 4}[cycle]
    lo, hi = start.isoformat()[:width], end.isoformat()[:width]
    seen: dict[str, float] = {}
    for period, value in pairs:
        p, v = str(period)[:width], _num(value)
        if v is not None and len(p) == width and lo <= p <= hi:
            seen[p] = v
    return [{"period": p, "value": seen[p], "source_url": url} for p in sorted(seen)]


# ── SDMX CSV (BIS, ECB, OECD): code = "<dataflow>/<series key>"

_SDMX = {
    "bis": ("https://stats.bis.org/api/v2/data/dataflow/BIS/{flow}/1.0/{key}?startPeriod={start}&format=csv", {}),
    "ecb": ("https://data-api.ecb.europa.eu/service/data/{flow}/{key}?startPeriod={start}&format=csvdata", {}),
    "oecd": ("https://sdmx.oecd.org/public/rest/data/{flow}/{key}?startPeriod={start}&format=csvfile",
             {"Accept": "application/vnd.sdmx.data+csv"}),
}


def fetch_sdmx(ind: Indicator, start: date, end: date, *, http: Http = requests.get) -> list[dict]:
    template, headers = _SDMX[ind.source]
    flow, _, key = ind.code.partition("/")
    since = start.isoformat() if ind.cycle == "D" else start.isoformat()[:7]
    url = template.format(flow=flow, key=key, start=since)
    reader = csv.DictReader(io.StringIO(_get(url, http, headers).text.lstrip("﻿")))
    if not reader.fieldnames or not {"TIME_PERIOD", "OBS_VALUE"} <= set(reader.fieldnames):
        raise IngestError("SDMX CSV 형식이 아니다")
    return _rows(((r["TIME_PERIOD"], r["OBS_VALUE"]) for r in reader), start, end, ind.cycle, url)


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
    """code = "<국가>/<지표>". 연간."""
    country, _, series = ind.code.partition("/")
    url = (f"https://api.worldbank.org/v2/country/{country}/indicator/{series}"
           f"?format=json&per_page=200&date={start.year}:{end.year}")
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


FETCHERS: dict[str, Callable[..., list[dict]]] = {
    "bis": fetch_sdmx, "ecb": fetch_sdmx, "oecd": fetch_sdmx, "eurostat": fetch_eurostat, "worldbank": fetch_worldbank,
    "bls": fetch_bls, "treasury": fetch_treasury, "binance": fetch_binance, "coingecko": fetch_coingecko,
    "gdelt": fetch_gdelt, "bcb": fetch_bcb, "ibge": fetch_ibge,
}
