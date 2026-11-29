"""지표 카탈로그 로더와 검증 (tasks 1.3).

카탈로그(`catalog.yaml`)는 "무엇을 어디서 가져오는가"의 단일 기준이다.
수집기·피처·문서가 모두 이 파일을 읽으므로, 형식 오류는 로드 시점에 바로 실패시킨다.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml

PATH = Path(__file__).with_name("catalog.yaml")
SOURCES = ("ecos", "fred", "upbit", "coinbase", "bis", "ecb", "oecd", "eurostat", "worldbank", "bls", "treasury",
           "binance", "coingecko", "gdelt", "bcb", "ibge", "imf", "ofr", "estat")
CYCLES = ("D", "M", "Q", "A")
AGENTS = ("inflation", "growth", "labor", "financial", "global", "centralbank", "market", "household")
STATUSES = ("active", "planned")


class CatalogError(ValueError):
    pass


@dataclass(frozen=True)
class Indicator:
    id: str
    name: str
    source: str
    code: str
    cycle: str
    unit: str
    agent: str
    lag_days: int = 0
    status: str = "active"
    terms: str = ""

    @property
    def active(self) -> bool:
        return self.status == "active"


def parse(data: Any) -> dict[str, Indicator]:
    if not isinstance(data, dict) or not isinstance(data.get("indicators"), list):
        raise CatalogError("카탈로그에 indicators 목록이 없다")
    out: dict[str, Indicator] = {}
    for i, raw in enumerate(data["indicators"]):
        try:
            ind = Indicator(**raw)
        except TypeError as e:
            raise CatalogError(f"{i}번째 항목의 필드가 잘못됐다: {e}") from e
        where = f"{ind.id}:"
        if not ind.id or ind.id in out:
            raise CatalogError(f"{where} id 가 비었거나 중복이다")
        for name, value, allowed in (("source", ind.source, SOURCES), ("cycle", ind.cycle, CYCLES),
                                     ("agent", ind.agent, AGENTS), ("status", ind.status, STATUSES)):
            if value not in allowed:
                raise CatalogError(f"{where} {name}={value!r} 는 허용값이 아니다")
        if isinstance(ind.lag_days, bool) or not isinstance(ind.lag_days, int) or not -31 <= ind.lag_days <= 120:
            raise CatalogError(f"{where} lag_days 가 범위를 벗어났다")
        if ind.active and not ind.code:
            raise CatalogError(f"{where} active 지표에는 code 가 필요하다")
        if ind.active and ind.source == "ecos" and "/" not in ind.code:
            raise CatalogError(f"{where} ecos code 는 '통계표/항목' 형식이다")
        if not ind.name or not ind.unit:
            raise CatalogError(f"{where} name·unit 이 필요하다")
        out[ind.id] = ind
    return out


@lru_cache(maxsize=1)
def load(path: Optional[Path] = None) -> dict[str, Indicator]:
    with open(path or PATH, encoding="utf-8") as fh:
        return parse(yaml.safe_load(fh))


def active(path: Optional[Path] = None) -> list[Indicator]:
    return [i for i in load(path).values() if i.active]
