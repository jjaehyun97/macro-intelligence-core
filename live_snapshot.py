"""금통위 T-1 전향적(Live) 예측 스냅샷 생성·동결 (tasks.md 0.1).

    python -m macro.live_snapshot --meeting-date 2026-11-26 [--dry-run] [--no-llm]

수집 -> 지표 가공 -> 6대 에이전트 -> 결정론 확률 -> 해시 동결 순서로 돈다.
회의일 당일 이후에는 실행을 거부한다(사후 기록 방지).
"""
from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import agents, forecast, freeze, ingest

ROOT = Path(__file__).resolve().parent.parent
RECORD_DIR = ROOT / "docs" / "live-track-record"
DB_PATH = ROOT / "data" / "macro.sqlite3"
KST = timezone(timedelta(hours=9))
INFLATION_TARGET = 2.0

ECOS_DAILY = {
    "KR_BASE_RATE": ("722Y001", "0101000"),
    "KR_KTB3Y": ("817Y002", "010200000"),
    "KR_MSB1Y": ("817Y002", "010400001"),
    "KR_CD91": ("817Y002", "010502000"),
    "USDKRW": ("731Y001", "0000001"),
}
ECOS_MONTHLY = {
    "KR_CPI": ("901Y009", "0"),
    "KR_CORE_CPI": ("901Y010", "DB"),
    "KR_EXPORTS": ("901Y118", "T002"),
    "KR_CCSI": ("511Y002", "FME/99988"),
    "KR_UNEMP": ("901Y027", "I61BC"),
    "KR_HOUSING_LOAN": ("151Y005", "11110A0"),
}
FRED = {"VIX": "VIXCLS", "UST2Y": "DGS2", "UST10Y": "DGS10", "DXY_BROAD": "DTWEXBGS",
        "WTI": "DCOILWTICO", "FED_UPPER": "DFEDTARU"}


def _ym(d: date, months_back: int = 0) -> str:
    idx = d.year * 12 + (d.month - 1) - months_back
    return f"{idx // 12}{idx % 12 + 1:02d}"


def _ym_shift(ym: str, months_back: int) -> str:
    return _ym(date(int(ym[:4]), int(ym[4:]), 1), months_back)


def collect(today: date, ecos: Callable[..., list] = ingest.ecos_rows,
            fred: Callable[..., list] = ingest.fred_rows) -> tuple[dict[str, Any], list[str]]:
    """원자료 수집. 실패한 계열은 건너뛰고 경고에 남긴다(부분 실패 허용)."""
    raw: dict[str, Any] = {}
    warnings: list[str] = []

    def safe(name: str, fn: Callable[[], Any]) -> None:
        try:
            raw[name] = fn()
        except ingest.IngestError as e:
            warnings.append(f"{name} 수집 실패: {e}")

    d = lambda x: x.strftime("%Y%m%d")  # noqa: E731
    for name, (stat, item) in ECOS_DAILY.items():
        safe(name, lambda: {
            "latest": ecos(stat, "D", d(today - timedelta(days=13)), d(today), item),
            "prev_1m": ecos(stat, "D", d(today - timedelta(days=43)), d(today - timedelta(days=30)), item),
        })
    for name, (stat, item) in ECOS_MONTHLY.items():
        def monthly(stat=stat, item=item):
            recent = ecos(stat, "M", _ym(today, 4), _ym(today), item)
            if not recent:
                return {"recent": [], "year_ago": []}
            p = recent[-1]["time"]
            return {"recent": recent, "year_ago": ecos(stat, "M", _ym_shift(p, 13), _ym_shift(p, 12), item)}
        safe(name, monthly)
    safe("KR_BASE_RATE_M", lambda: ecos("722Y001", "M", _ym(today, 9), _ym(today), "0101000"))
    start = (today - timedelta(days=400)).isoformat()
    for name, sid in FRED.items():
        safe(name, lambda: fred(sid, start))
    return raw, warnings


def _feat(fid: str, label: str, value: float, unit: str, as_of: str, digits: int = 2) -> dict[str, Any]:
    return {"id": fid, "label": label, "value": round(value, digits), "unit": unit, "as_of": as_of}


def _pct(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0


def _groups(rows: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r.get("item") or "", {})[r["time"]] = r["value"]
    return out


def _monthly_stats(series: Optional[Mapping]) -> list[dict[str, Any]]:
    """항목(그룹)별 최신값·전월값·전년동월값·전년전월값."""
    if not series or not series.get("recent"):
        return []
    recent, ago = _groups(series["recent"]), _groups(series.get("year_ago", []))
    out = []
    for item, by_time in recent.items():
        p = max(by_time)
        out.append({"item": item, "period": p, "now": by_time[p], "prev": by_time.get(_ym_shift(p, 1)),
                    "year_ago": ago.get(item, {}).get(_ym_shift(p, 12)),
                    "year_ago_prev": ago.get(item, {}).get(_ym_shift(p, 13))})
    return out


def _daily_pair(series: Optional[Mapping]) -> tuple[Optional[dict], Optional[dict]]:
    if not series or not series.get("latest"):
        return None, None
    prev = series.get("prev_1m") or []
    return series["latest"][-1], (prev[-1] if prev else None)


def _fred_asof(rows: list[dict], cutoff: str) -> Optional[dict]:
    older = [r for r in rows if r["time"] <= cutoff]
    return older[-1] if older else None


def build_features(raw: Mapping[str, Any], today: date) -> tuple[dict[str, list], dict[str, Optional[bool]], list[str]]:
    """원자료 -> 에이전트별 지표, Crisis 조건, 경고. 순수 함수(같은 입력이면 같은 출력)."""
    f: dict[str, list] = {a: [] for a in agents.AGENT_ROLES}
    warn: list[str] = []

    # 물가
    for key, name in (("KR_CPI", "소비자물가"), ("KR_CORE_CPI", "근원물가(식료품·에너지 제외)")):
        for s in _monthly_stats(raw.get(key))[:1]:
            if s["year_ago"]:
                yoy = _pct(s["now"], s["year_ago"])
                f["inflation"].append(_feat(f"{key}.yoy", f"{name} 전년동월비", yoy, "%", s["period"]))
                if key == "KR_CPI":
                    f["inflation"].append(_feat("KR_CPI.target_gap", "물가목표(2%) 대비 갭", yoy - INFLATION_TARGET, "%p", s["period"]))
            if s["prev"] and s["year_ago_prev"]:
                f["inflation"].append(_feat(f"{key}.yoy_prev", f"{name} 전년동월비(전월)", _pct(s["prev"], s["year_ago_prev"]), "%", _ym_shift(s["period"], 1)))
            if s["prev"]:
                f["inflation"].append(_feat(f"{key}.mom", f"{name} 전월비", _pct(s["now"], s["prev"]), "%", s["period"]))

    # 성장
    for s in _monthly_stats(raw.get("KR_EXPORTS"))[:1]:
        if s["year_ago"]:
            f["growth"].append(_feat("KR_EXPORTS.yoy", "수출금액 전년동월비", _pct(s["now"], s["year_ago"]), "%", s["period"]))
        if s["prev"] and s["year_ago_prev"]:
            f["growth"].append(_feat("KR_EXPORTS.yoy_prev", "수출금액 전년동월비(전월)", _pct(s["prev"], s["year_ago_prev"]), "%", _ym_shift(s["period"], 1)))
    for s in _monthly_stats(raw.get("KR_CCSI"))[:1]:
        f["growth"].append(_feat("KR_CCSI.level", "소비자심리지수(100=장기평균)", s["now"], "지수", s["period"], 1))
        if s["prev"] is not None:
            f["growth"].append(_feat("KR_CCSI.chg_1m", "소비자심리지수 전월 대비 변화", s["now"] - s["prev"], "p", s["period"], 1))

    # 고용
    for i, s in enumerate(_monthly_stats(raw.get("KR_UNEMP"))):
        f["labor"].append(_feat(f"KR_UNEMP[{i}].level", f"{s['item']}", s["now"], "%", s["period"], 1))
        if s["year_ago"] is not None:
            f["labor"].append(_feat(f"KR_UNEMP[{i}].chg_1y", f"{s['item']} 전년동월 대비 변화", s["now"] - s["year_ago"], "%p", s["period"], 1))

    # 금융환경
    base, base_prev = _daily_pair(raw.get("KR_BASE_RATE"))
    fx, fx_prev = _daily_pair(raw.get("USDKRW"))
    fx_max_move: Optional[float] = None
    if fx:
        f["financial"].append(_feat("USDKRW.level", "원/달러 환율", fx["value"], "원", fx["time"], 1))
        if fx_prev:
            f["financial"].append(_feat("USDKRW.chg_1m", "원/달러 1개월 변화율(+는 원화 약세)", _pct(fx["value"], fx_prev["value"]), "%", fx["time"]))
        vals = [r["value"] for r in raw["USDKRW"]["latest"]][-6:]
        if len(vals) >= 2:
            fx_max_move = max(abs(_pct(b, a)) for a, b in zip(vals, vals[1:]))
            f["financial"].append(_feat("USDKRW.max_daily_move_5d", "원/달러 최근 5영업일 최대 일간 변동률(절대값)", fx_max_move, "%", fx["time"]))
    for s in _monthly_stats(raw.get("KR_HOUSING_LOAN"))[:1]:
        if s["prev"] is not None:
            f["financial"].append(_feat("KR_HOUSING_LOAN.chg_1m", "예금은행 주택관련대출 전월 대비 증감", (s["now"] - s["prev"]) / 1000, "조원", s["period"]))
        if s["year_ago"]:
            f["financial"].append(_feat("KR_HOUSING_LOAN.yoy", "예금은행 주택관련대출 전년동월비", _pct(s["now"], s["year_ago"]), "%", s["period"]))
    spreads = {}
    for key, name in (("KR_KTB3Y", "국고채 3년"), ("KR_MSB1Y", "통안증권 1년"), ("KR_CD91", "CD 91일")):
        cur, _ = _daily_pair(raw.get(key))
        if cur and base:
            spreads[key] = _feat(f"{key}.spread_vs_base", f"{name} − 기준금리 스프레드", cur["value"] - base["value"], "%p", cur["time"], 3)
    if "KR_KTB3Y" in spreads:
        f["financial"].append(spreads["KR_KTB3Y"])

    # 대외
    def fred_latest(name: str) -> tuple[Optional[dict], Optional[dict], list]:
        rows = raw.get(name) or []
        if not rows:
            return None, None, []
        return rows[-1], _fred_asof(rows, (today - timedelta(days=30)).isoformat()), rows

    for name, label, unit in (("WTI", "WTI 유가", "달러/배럴"), ("DXY_BROAD", "달러지수(광의)", "지수")):
        cur, prev, _ = fred_latest(name)
        if cur:
            f["global"].append(_feat(f"{name}.level", label, cur["value"], unit, cur["time"]))
            if prev:
                f["global"].append(_feat(f"{name}.chg_1m", f"{label} 1개월 변화율", _pct(cur["value"], prev["value"]), "%", cur["time"]))
    for name, label in (("UST2Y", "미 국채 2년 금리"), ("UST10Y", "미 국채 10년 금리")):
        cur, prev, _ = fred_latest(name)
        if cur:
            f["global"].append(_feat(f"{name}.level", label, cur["value"], "%", cur["time"]))
            if prev:
                f["global"].append(_feat(f"{name}.chg_1m", f"{label} 1개월 변화", cur["value"] - prev["value"], "%p", cur["time"]))
    vix, _, vix_rows = fred_latest("VIX")
    vix_max_5d: Optional[float] = None
    if vix:
        f["global"].append(_feat("VIX.level", "VIX 변동성지수", vix["value"], "지수", vix["time"]))
        vix_max_5d = max(r["value"] for r in vix_rows[-5:])
        f["global"].append(_feat("VIX.max_5d", "VIX 최근 5거래일 최고", vix_max_5d, "지수", vix["time"]))
        hist = [r["value"] for r in vix_rows[-252:]]
        if len(hist) >= 60 and statistics.pstdev(hist) > 0:
            f["global"].append(_feat("VIX.z_1y", "VIX 1년 Z-score", (vix["value"] - statistics.fmean(hist)) / statistics.pstdev(hist), "σ", vix["time"]))
    fed, _, _ = fred_latest("FED_UPPER")
    if fed and base:
        f["global"].append(_feat("FED_UPPER.level", "미 연준 정책금리 상단", fed["value"], "%", fed["time"]))
        f["global"].append(_feat("KR_US.policy_gap", "한국 기준금리 − 미 정책금리 상단", base["value"] - fed["value"], "%p", base["time"]))

    # 중앙은행 (의결문 텍스트 미수집: 금리 이력과 단기 스프레드만 사용)
    if base:
        f["centralbank"].append(_feat("KR_BASE_RATE.level", "한국은행 기준금리", base["value"], "%", base["time"]))
        hist_m = raw.get("KR_BASE_RATE_M") or []
        for months, label in ((3, "3개월"), (9, "9개월")):
            past = [r for r in hist_m if r["time"] <= _ym(today, months)]
            if past:
                f["centralbank"].append(_feat(f"KR_BASE_RATE.chg_{months}m", f"기준금리 {label} 전 대비 변화", base["value"] - past[-1]["value"], "%p", base["time"]))
        for key in ("KR_CD91", "KR_MSB1Y", "KR_KTB3Y"):
            if key in spreads:
                f["centralbank"].append({**spreads[key], "id": spreads[key]["id"] + ".cb"})
    warn.append("centralbank: 의결문·의사록 텍스트 미수집(금리 이력·스프레드만 사용)")

    for agent, feats in f.items():
        if not feats:
            warn.append(f"{agent}: 입력 지표 없음 -> 결측 처리")

    crisis = {
        "vix_ge_30_last_5d": None if vix_max_5d is None else vix_max_5d >= 30.0,
        "usdkrw_daily_move_ge_2pct_last_5d": None if fx_max_move is None else fx_max_move >= 2.0,
        "short_spread_z_ge_2_5": None,  # 스프레드 이력 미확보 -> 판정 불가
    }
    warn.append("crisis: 단기 스프레드 Z-score 조건은 이력 미확보로 판정 불가")
    return f, crisis, warn


def _code_hashes() -> dict[str, str]:
    return {p.name: "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).resolve().parent.glob("*.py"))}


def build_record(raw: Mapping[str, Any], *, meeting_date: date, now: datetime,
                 llm: Optional[Callable[[str, str], str]], llm_model: Optional[str],
                 extra_warnings: Optional[list[str]] = None) -> dict[str, Any]:
    """원자료와 LLM 호출기로 봉인된 스냅샷 레코드를 만든다(저장은 하지 않는다)."""
    if now.tzinfo is None:
        raise ValueError("now 는 시간대가 있어야 한다")
    today = now.astimezone(KST).date()
    if today >= meeting_date:
        raise ValueError(f"회의일({meeting_date}) 당일 이후에는 사전 스냅샷을 만들 수 없다 (오늘 {today} KST)")

    features, crisis_conditions, warnings = build_features(raw, today)
    signals = [agents.run_agent(a, features[a], llm) for a in agents.AGENT_ROLES]
    pressure, quality = forecast.pressure_index(signals)
    probs = forecast.ordinal_probs(pressure)
    crisis = forecast.crisis_prob(crisis_conditions)
    inputs = {"features": features, "raw": raw,
              "sources": {"ecos": ingest.ecos_url("{STAT}", "{CYCLE}", "{START}", "{END}", "{ITEM}"),
                          "fred": ingest.FRED_CSV + "?id={SERIES}"}}
    stamp = meeting_date.strftime("%Y%m%d")
    return freeze.seal({
        "schema_version": "2.0",
        "forecast_id": f"fc_BOK_NEXT_{stamp}",
        "run_id": f"snap_BOK_{stamp}",
        "target": "BOK_RATE",
        "horizon": "NEXT_MEETING",
        "meeting_date": meeting_date.isoformat(),
        "created_at": now.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs_vintage": today.isoformat(),
        "inputs_hash": freeze.sha256_of(inputs),
        "probs": {k: round(v, 4) for k, v in probs.items()},
        "crisis_prob": crisis,
        "crisis_conditions": crisis_conditions,
        "scenarios": {k: round(v, 4) for k, v in forecast.project_scenarios(probs, crisis).items()},
        "pressure_index": round(pressure, 4),
        "signal_quality": round(quality, 4),
        "temperature": forecast.PRIOR_PARAMS["temperature"],
        "model_version": forecast.MODEL_VERSION,
        "model_params": {**forecast.PRIOR_PARAMS, "weights": forecast.DEFAULT_WEIGHTS},
        "llm_model": llm_model if llm else None,
        "prompt_version": agents.PROMPT_VERSION,
        "agent_signals": signals,
        "data_source": "live",
        "code_hashes": _code_hashes(),
        "warnings": (extra_warnings or []) + warnings + [
            "model: 계수는 백테스트 적합값이 아닌 사전값(v0, 미보정)이다"],
        "inputs": inputs,
    })


def _make_llm(model: Optional[str]) -> tuple[Optional[Callable[[str, str], str]], Optional[str], Optional[str]]:
    """(llm, 모델명, 경고). 키가 없으면 llm 은 None."""
    from .llm import make_llm
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return make_llm(model)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="금통위 T-1 Live 예측 스냅샷 동결")
    ap.add_argument("--meeting-date", required=True, type=date.fromisoformat)
    ap.add_argument("--dry-run", action="store_true", help="저장하지 않고 결과만 출력")
    ap.add_argument("--no-llm", action="store_true", help="LLM 없이 결정론 경로만")
    ap.add_argument("--model", default=None)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    now = datetime.now(timezone.utc)
    raw, warnings = collect(now.astimezone(KST).date())
    llm, model, llm_warn = (None, None, "LLM 미사용(--no-llm)") if args.no_llm else _make_llm(args.model)
    if llm_warn:
        warnings.append(llm_warn)
    try:
        record = build_record(raw, meeting_date=args.meeting_date, now=now, llm=llm, llm_model=model,
                              extra_warnings=warnings)
    except ValueError as e:
        print(f"중단: {e}")
        return 2

    print(f"forecast_id   : {record['forecast_id']}  (created_at {record['created_at']})")
    print(f"probs         : {record['probs']}")
    print(f"crisis_prob   : {record['crisis_prob']}  {record['crisis_conditions']}")
    print(f"pressure_index: {record['pressure_index']}  signal_quality {record['signal_quality']}")
    for s in record["agent_signals"]:
        state = "ABSTAIN" if s["abstain"] else f"{s['direction']} {s['strength']} {s['trend']}"
        print(f"  - {s['agent']:<12} {state}  {s.get('rationale', '')}")
    for w in record["warnings"]:
        print(f"  ! {w}")
    print(f"inputs_hash   : {record['inputs_hash']}")
    print(f"payload_hash  : {record['payload_hash']}")
    if args.dry_run:
        print("dry-run: 저장하지 않음")
        return 0

    path = RECORD_DIR / f"{record['run_id']}.json"
    try:
        freeze.write_once(path, record)
    except FileExistsError:
        print(f"중단: 이미 동결된 스냅샷이 있다 ({path})")
        return 3
    freeze.SnapshotStore(DB_PATH).append(record)
    print(f"동결 저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
