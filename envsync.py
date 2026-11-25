"""다른 프로젝트의 .env 에서 데이터 소스 인증키만 골라 이 프로젝트 .env 로 옮긴다.

    python -m macro.envsync "C:/path/other/.env" ["C:/path/another/.env" ...]

- 값은 화면·로그에 출력하지 않는다. 옮긴 키의 이름만 출력한다.
- 대상 .env 에 이미 값이 있는 키는 건드리지 않는다. 대상 파일의 다른 줄도 그대로 둔다.
- 옮기는 키는 WANTED 에 적힌 것뿐이다(다른 프로젝트의 무관한 비밀값은 가져오지 않는다).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Optional, Sequence

TARGET = Path(__file__).resolve().parent.parent / ".env"
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_SAFE_VALUE = re.compile(r"^[\x21-\x7e]+$")   # 공백·줄바꿈·제어문자 없는 값만 옮긴다

# 이 프로젝트가 쓰는 이름 -> 다른 프로젝트에서 쓰였을 법한 이름들
WANTED: dict[str, tuple[str, ...]] = {
    "ECOS_API_KEY": ("ECOS_KEY", "BOK_API_KEY", "BOK_ECOS_API_KEY", "ECOS_AUTH_KEY"),
    "FRED_API_KEY": ("FRED_KEY",),
    "KOSIS_API_KEY": ("KOSIS_KEY",),
    "RONE_API_KEY": ("REB_API_KEY", "R_ONE_API_KEY", "RONE_KEY"),
    "DART_API_KEY": ("OPENDART_API_KEY", "OPEN_DART_API_KEY", "DART_KEY"),
    "NAVER_CLIENT_ID": ("NAVER_API_CLIENT_ID", "NAVER_SEARCH_CLIENT_ID"),
    "NAVER_CLIENT_SECRET": ("NAVER_API_CLIENT_SECRET", "NAVER_SEARCH_CLIENT_SECRET"),
    "FISIS_API_KEY": ("FISIS_KEY", "FSS_API_KEY", "FSS_FISIS_API_KEY"),
    "KRX_API_KEY": ("KRX_AUTH_KEY", "KRX_KEY"),
    "DATA_GO_KR_API_KEY": ("DATA_GO_KR_SERVICE_KEY", "DATA_GO_KR_KEY", "PUBLIC_DATA_API_KEY",
                           "DATA_PORTAL_API_KEY", "MOLIT_API_KEY"),
    "BEA_API_KEY": ("BEA_KEY",),
    "EIA_API_KEY": ("EIA_KEY",),
    "ESTAT_APP_ID": ("ESTAT_API_KEY", "E_STAT_APP_ID"),
    "EVDS_API_KEY": ("EVDS_KEY", "TCMB_API_KEY"),
}


def parse(text: str) -> dict[str, str]:
    """KEY=VALUE 줄만 읽는다. 따옴표는 벗기고, 빈 값·주석은 버린다."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m or line.lstrip().startswith("#"):
            continue
        value = m.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if value:
            out[m.group(1)] = value
    return out


def pick(source: dict[str, str]) -> dict[str, str]:
    """source 에서 WANTED 에 해당하는 키만, 이 프로젝트의 이름으로 바꿔 돌려준다."""
    out: dict[str, str] = {}
    for name, aliases in WANTED.items():
        for candidate in (name, *aliases):
            value = source.get(candidate, "")
            if value and _SAFE_VALUE.match(value):
                out[name] = value
                break
    return out


def merge(target_text: str, found: dict[str, str]) -> tuple[str, list[str]]:
    """대상 .env 본문에 없는(또는 값이 빈) 키만 더한다. (새 본문, 더한 키 이름) 반환."""
    have = parse(target_text)
    add = {k: v for k, v in found.items() if k not in have}
    if not add:
        return target_text, []
    kept = [ln for ln in target_text.splitlines()
            if not ((m := _LINE.match(ln)) and m.group(1) in add and not ln.lstrip().startswith("#"))]
    lines = kept + ["", "# macro.envsync 로 다른 프로젝트 .env 에서 옮김"] + [f"{k}={v}" for k, v in add.items()]
    return "\n".join(lines).lstrip("\n") + "\n", list(add)


def sync(sources: Sequence[Path], target: Path = TARGET) -> dict[str, list[str]]:
    found: dict[str, str] = {}
    unreadable: list[str] = []
    for src in sources:
        try:
            for k, v in pick(parse(src.read_text(encoding="utf-8-sig"))).items():
                found.setdefault(k, v)
        except (OSError, UnicodeDecodeError):
            unreadable.append(str(src))
    before = target.read_text(encoding="utf-8-sig") if target.exists() else ""
    text, added = merge(before, found)
    if added:
        target.write_text(text, encoding="utf-8", newline="\n")
    have = parse(text)
    return {"added": added, "already": sorted(k for k in WANTED if k in have and k not in added),
            "missing": sorted(k for k in WANTED if k not in have), "unreadable": unreadable}


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not args:
        print("사용법: python -m macro.envsync <다른 프로젝트 .env 경로> [...]")
        return 2
    res = sync([Path(a) for a in args])
    print(f"새로 옮긴 키({len(res['added'])}): {', '.join(res['added']) or '없음'}")
    print(f"이미 있던 키({len(res['already'])}): {', '.join(res['already']) or '없음'}")
    print(f"아직 없는 키({len(res['missing'])}): {', '.join(res['missing']) or '없음'}")
    if res["unreadable"]:
        print(f"읽지 못한 파일: {', '.join(res['unreadable'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
