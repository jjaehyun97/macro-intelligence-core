"""통계적 기준선 예측, 금리 전파 경로, 시나리오 가정 경로 (대시보드·시나리오 탭의 실데이터 묶음).

한국은행 기준금리 말고는 전망 모형이 없다. 그래서 모형 예측을 흉내 내지 않고 다음 셋만 낸다.

1. 통계적 기준선(build_targets): 과거에 같은 길이 기간 동안 실제로 얼마나 오르내렸는지를 센 경험 빈도.
   환율·시장금리·주가는 과거 h일 변화의 분포, 정책금리는 직전 변경 방향을 조건으로 한 전이 빈도다.
   과거 구간 워크포워드 채점(RPS·Brier)을 무변화·무작위 기준과 나란히 싣는다. 기준선이 더 못하면 못하다고 싣는다.
2. 전파 경로(build_transmission): 최근 기준금리 변경 뒤 시장금리 → 대출금리 → 가계대출 → 주택가격 → 소비 지표의 실제 변화.
3. 시나리오(build_scenarios): 현재 실제 기준금리에서 출발하는 '정의된 가정 경로'와 과거 결정 뒤 실제 자산 움직임.

값은 모두 ObservationStore 의 관측값이거나 그 값의 단순 계산이다. 값마다 기준 시점과 출처 기관을 싣고 source_url 은 내보내지 않는다.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Mapping, NamedTuple, Optional, Sequence

from . import realviews as rv          # 모듈 수준에서는 rv 의 속성을 쓰지 않는다(realviews 가 이 모듈을 불러와도 순환하지 않게)
from .forecast import CRISIS_PROB_BY_COUNT, CRISIS_PROB_MULTI
from .model import brier, rps

Row = tuple[date, str, float, str, str]          # realviews.Row 와 같다: (기간 끝 날짜, period, 값, 단위, 출처)
H_DAYS: dict[str, int] = {"1M": 30, "3M": 91, "6M": 182, "12M": 365}      # 달력 일수(realviews.SPANS 와 같은 기준)
LABELS = ("down", "hold", "up")      # 순서가 있는 3구간. 확률 벡터와 RPS 는 이 순서다
MIN_SAMPLES = 250        # 끝난 과거 구간이 이보다 적으면 확률을 내지 않는다
ALPHA = 1.0              # 0% 확률을 피하려고 구간마다 더하는 가상 표본
SHRINK_DAYS = 180        # 조건부 빈도를 전체 빈도 쪽으로 당기는 가상 표본(일)
RECENT_DAYS = 182        # 직전 변경을 '최근'으로 보는 기간(일)
STEP_DAYS = 7            # 워크포워드 채점 간격(주 1회)
EPS = 1e-9
NO_CHANGE = (0.0, 1.0, 0.0)          # 무변화 기준: 보합에 100%
UNIFORM = (1 / 3, 1 / 3, 1 / 3)      # 무작위 기준: 세 구간 같은 확률
CONDS = ("none", "dir", "dir_recent")
STATE_NAMES = {"none": ("조건 없음",),
               "dir": ("변경 이력 없음", "직전 변경이 인상", "직전 변경이 인하"),
               "dir_recent": ("변경 이력 없음", "직전 변경이 인상(6개월 이내)", "직전 변경이 인상(6개월 넘음)",
                              "직전 변경이 인하(6개월 이내)", "직전 변경이 인하(6개월 넘음)")}


class Target(NamedTuple):
    id: str
    name: str
    indicator: str
    kind: str                        # policy(정책금리) | price(환율·시장금리·주가)
    mode: str                        # pct(변화율 %) | bp(금리 변화 bp)
    band: float                      # 보합으로 보는 폭(mode 단위). 정책금리는 0
    labels: tuple[str, str, str]     # LABELS 순서(하락·인하, 보합·동결, 상승·인상)
    short: tuple[str, str, str]
    core: bool                       # 웹 mock.ts 의 targets 에 있는 대상인가
    note: str                        # 현재 값이 무엇인지


_RATE = ("인하", "동결", "인상")
_MOVE = ("하락", "보합", "상승")
TARGETS: tuple[Target, ...] = (
    Target("BOK", "한국은행 기준금리", "KR_BASE_RATE", "policy", "bp", 0.0, _RATE, _RATE, True, "기준금리"),
    Target("FED", "미국 연방기금금리", "FED_UPPER", "policy", "bp", 0.0, _RATE, _RATE, True, "목표 범위 상단"),
    Target("USDKRW", "원/달러 환율", "USDKRW", "price", "pct", 1.5, ("하락(원화 강세)", "보합", "상승(원화 약세)"), _MOVE, True, "매매기준율"),
    Target("KTB3Y", "국고채 3년 금리", "KR_KTB3Y", "price", "bp", 10.0, _MOVE, _MOVE, False, "시장금리(일별)"),
    Target("KOSPI", "코스피", "KR_KOSPI", "price", "pct", 3.0, _MOVE, _MOVE, False, "지수"),
)
TARGET_BY_ID = {t.id: t for t in TARGETS}
MODEL_COVERED = ("BOK",)             # 전망 모형(순서형 로짓)이 따로 있는 대상. 기준선은 비교용이다
WINDOWS: tuple[Optional[int], ...] = (730, 1825, None)     # 창 길이 후보(일). None 은 전체 기간


# ── 설정 ──────────────────────────────────────────────────────────────────
def default_config(target: Target) -> dict[str, Any]:
    return {"window": None, "cond": "dir"} if target.kind == "policy" else {"window": 1825, "cond": "none"}


def normalize(config: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """설정을 {window, cond} 로 정리한다. 형식이 틀리면 ValueError."""
    window, cond = (config or {}).get("window"), (config or {}).get("cond", "none")
    if cond not in CONDS:
        raise ValueError(f"알 수 없는 cond: {cond!r}")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < MIN_SAMPLES):
        raise ValueError(f"window 는 {MIN_SAMPLES} 이상의 정수이거나 None 이어야 한다: {window!r}")
    return {"window": window, "cond": cond}


def candidates(target: Target) -> list[dict[str, Any]]:
    """자기개선 루프가 견주는 설정 후보. 정책금리는 조건, 그 밖은 창 길이를 바꾼다."""
    if target.kind == "policy":
        return [{"window": None, "cond": c} for c in CONDS]
    return [{"window": w, "cond": "none"} for w in WINDOWS]


def version_of(target: Target, config: Mapping[str, Any]) -> str:
    cfg = normalize(config)
    tag = ("all" if cfg["window"] is None else f"w{cfg['window']}") + ("" if cfg["cond"] == "none" else "-" + cfg["cond"])
    return f"baseline:{target.id}@{tag}"


# ── 계산 ──────────────────────────────────────────────────────────────────
def grid(rows: Sequence[Row]) -> tuple[Optional[date], list[Optional[float]]]:
    """관측값을 달력 일 단위로 편다(시작일, 날마다의 값). 관측이 없는 날은 직전 값을 쓰되,
    관측 간격 허용치(일간 10일, 월간 45일 …)보다 오래된 값은 쓰지 않는다(None)."""
    if not rows:
        return None, []
    tol, start = rv._tolerance(rows), rows[0][0]
    out: list[Optional[float]] = [None] * ((rows[-1][0] - start).days + 1)
    for i, cur in enumerate(rows):
        a = (cur[0] - start).days
        b = (rows[i + 1][0] - start).days if i + 1 < len(rows) else a + 1
        for j in range(a, min(b, a + tol + 1)):
            out[j] = cur[2]
    return start, out


def change_of(target: Target, base: float, value: float) -> Optional[float]:
    """base 에서 value 까지의 변화. pct 는 변화율(%), bp 는 금리 차(bp)."""
    if target.mode == "bp":
        return round((value - base) * 100, 4)
    return None if base == 0 else round((value / base - 1) * 100, 4)


def classify(target: Target, change: float) -> int:
    """LABELS 의 위치. 변화가 보합 폭을 '넘어야' 상승·하락이다(딱 그 폭이면 보합)."""
    return 2 if change > target.band + EPS else 0 if change < -target.band - EPS else 1


def _states(values: Sequence[Optional[float]], cond: str) -> tuple[list[int], int]:
    """날마다의 상태 번호와 상태 수. 그날까지의 값만 쓴다(미래 정보 없음)."""
    if cond == "none":
        return [0] * len(values), 1
    out: list[int] = []
    prev: Optional[float] = None
    direction, since = 0, 0
    for i, v in enumerate(values):
        if v is not None:
            if prev is not None and abs(v - prev) > EPS:
                direction, since = (1 if v > prev else 2), i
            prev = v
        if cond == "dir" or direction == 0:
            out.append(direction)
        else:
            out.append((1 if i - since <= RECENT_DAYS else 2) + (0 if direction == 1 else 2))
    return out, len(STATE_NAMES[cond])


class Engine:
    """한 대상·한 기간(h일)의 계산 틀. 과거 구간의 분류를 미리 세어 두어 어느 시점의 빈도든 바로 낸다.

    구간 i 는 i 일에서 i+h 일까지의 변화다. 시점 t 에는 i+h <= t 인 구간(이미 끝난 구간)만 쓴다."""

    def __init__(self, values: Sequence[Optional[float]], target: Target, h: int, config: Optional[Mapping[str, Any]] = None) -> None:
        cfg = normalize(config)
        self.values, self.target, self.h, self.window, self.cond = values, target, h, cfg["window"], cfg["cond"]
        n = len(values)
        self.change: list[Optional[float]] = [None] * n
        self.cls: list[Optional[int]] = [None] * n
        for i in range(n - h):
            a, b = values[i], values[i + h]
            c = None if a is None or b is None else change_of(target, a, b)
            if c is not None:
                self.change[i], self.cls[i] = c, classify(target, c)
        self.state, self.n_states = _states(values, self.cond)
        self.pref = [[[0] * (n + 1) for _ in LABELS] for _ in range(self.n_states)]
        for i in range(n):
            s, c = self.state[i], self.cls[i]
            for st in range(self.n_states):
                for k in range(3):
                    self.pref[st][k][i + 1] = self.pref[st][k][i] + (1 if st == s and k == c else 0)

    def _span(self, t: int) -> tuple[int, int]:
        hi = max(0, t - self.h + 1)
        return (0 if self.window is None else max(0, hi - self.window)), hi

    def counts(self, t: int) -> list[list[int]]:
        """시점 t 에 끝나 있던 구간의 상태별 [하락, 보합, 상승] 개수."""
        lo, hi = self._span(t)
        return [[p[hi] - p[lo] for p in st] for st in self.pref]

    def probs(self, t: int) -> Optional[list[float]]:
        """시점 t 의 [하락, 보합, 상승] 확률. 끝난 구간이 MIN_SAMPLES 보다 적으면 None."""
        counts = self.counts(t)
        total = [sum(st[k] for st in counts) for k in range(3)]
        n = sum(total)
        if n < MIN_SAMPLES:
            return None
        base = [(c + ALPHA) / (n + 3 * ALPHA) for c in total]
        if self.n_states == 1:
            return base
        own = counts[self.state[t]]             # 지금과 같은 상태였던 날만 세고, 표본이 적을수록 전체 빈도 쪽으로 당긴다
        return [(own[k] + SHRINK_DAYS * base[k]) / (sum(own) + SHRINK_DAYS) for k in range(3)]

    def sample(self, t: int) -> list[float]:
        lo, hi = self._span(t)
        return [c for c in self.change[lo:hi] if c is not None]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _walk(eng: Engine, start: date, step: int = STEP_DAYS) -> Optional[dict[str, Any]]:
    """워크포워드 채점: 과거 시점마다 그때까지 끝난 구간만으로 확률을 내고, 그 뒤 실제 결과로 채점한다."""
    items: list[tuple[str, float, float, int]] = []
    for t in range(len(eng.values) - 1 - eng.h, -1, -step):      # 결과가 확정된 가장 최근 시점부터 거슬러 올라간다
        y = eng.cls[t]
        p = None if y is None else eng.probs(t)
        if p is not None:
            items.append(((start + timedelta(days=t)).isoformat(), rps(p, y), brier(p, y), y))
    if not items:
        return None
    items.reverse()
    ys = [i[3] for i in items]
    ours = {"rps": _mean([i[1] for i in items]), "brier": _mean([i[2] for i in items])}
    ref = {name: {"rps": _mean([rps(p, y) for y in ys]), "brier": _mean([brier(p, y) for y in ys])}
           for name, p in (("NoChange", NO_CHANGE), ("Uniform", UNIFORM))}
    out: dict[str, Any] = {
        "n": len(items), "from": items[0][0], "to": items[-1][0],
        "nIndependent": (date.fromisoformat(items[-1][0]) - date.fromisoformat(items[0][0])).days // eng.h + 1,
        "rps": round(ours["rps"], 4), "brier": round(ours["brier"], 4),
        "outcomeShare": {k: round(ys.count(i) / len(ys) * 100, 1) for i, k in enumerate(LABELS)}, "items": items}
    for name, r in ref.items():
        out["rps" + name], out["brier" + name] = round(r["rps"], 4), round(r["brier"], 4)
        out["skillVs" + name] = None if r["rps"] <= 0 else round(1 - ours["rps"] / r["rps"], 4)
        out["beats" + name] = ours["rps"] < r["rps"]
    return out


def _summary(items: Sequence[tuple[str, float, float, int]]) -> dict[str, Any]:
    """채점 시점 목록의 요약(건수, 구간, RPS 와 두 기준의 RPS). items 는 _walk 의 items 와 같은 모양이다."""
    ys = [i[3] for i in items]
    return {"n": len(items), "from": items[0][0], "to": items[-1][0], "rps": round(_mean([i[1] for i in items]), 4),
            "rpsNoChange": round(_mean([rps(NO_CHANGE, y) for y in ys]), 4),
            "rpsUniform": round(_mean([rps(UNIFORM, y) for y in ys]), 4)}


def policy_events(values: Sequence[Optional[float]], lo: int, hi: int) -> tuple[int, int]:
    """lo~hi 일 사이의 (금리 변경 횟수, 방향 전환 횟수). 방향 전환은 인상 뒤 인하, 인하 뒤 인상이다.

    하루 간격으로 센 구간은 수백 개여도 서로 겹친다. 정책금리의 독립 사례는 구간 수가 아니라 이 횟수에 가깝다."""
    changes = turns = direction = 0
    prev: Optional[float] = None
    for v in values[max(0, lo):hi + 1]:
        if v is None:
            continue
        if prev is not None and abs(v - prev) > EPS:
            now = 1 if v > prev else 2
            changes += 1
            turns += 1 if direction and now != direction else 0
            direction = now
        prev = v
    return changes, turns


def walk_forward(rows: Sequence[Row], target: Target, config: Optional[Mapping[str, Any]], horizon: str,
                 *, step: int = STEP_DAYS) -> Optional[dict[str, Any]]:
    """한 기간의 워크포워드 채점. 채점할 시점이 없으면 None. items 는 (예측 시점, RPS, Brier, 실제 구간) 목록."""
    start, values = grid(rows)
    return None if start is None else _walk(Engine(values, target, H_DAYS[horizon], config), start, step)


def forecast(rows: Sequence[Row], target: Target, config: Optional[Mapping[str, Any]] = None) -> dict[str, Optional[list[float]]]:
    """마지막 관측 시점에서 본 기간별 [하락, 보합, 상승] 확률. 표본이 부족한 기간은 None."""
    _, values = grid(rows)
    cfg = config or default_config(target)
    return {hz: (Engine(values, target, h, cfg).probs(len(values) - 1) if values else None) for hz, h in H_DAYS.items()}


def value_on(rows: Sequence[Row], due: date) -> Optional[Row]:
    """기한 날의 값(그날 이전 마지막 관측). 기한 이후 관측이 아직 없으면 None(값이 확정되지 않았다)."""
    if not rows or rows[-1][0] < due:
        return None
    return rv._before(rows, due, rv._tolerance(rows))


def to_pct(probs: Sequence[float]) -> dict[str, int]:
    """확률(합 1) -> 정수 %(합 100). 최대 잔여법."""
    raw = [p / sum(probs) * 100 for p in probs]
    out = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: 100 - sum(out)]:
        out[i] += 1
    return dict(zip(LABELS, out))


def _quantile(xs: Sequence[float], q: float) -> float:
    """정렬된 값의 q 분위(선형 보간)."""
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _fmt(value: float, unit: str) -> str:
    if unit in ("%", "%p"):
        return f"{value:.2f}{unit}"
    return f"{value:,.1f}원" if unit == "원" else f"{value:,.2f}"


# ── 전망 대상별 기준선 ────────────────────────────────────────────────────
def _distribution(eng: Engine, t: int, base: float) -> dict[str, Any]:
    xs = sorted(eng.sample(t))
    unit, bp = ("bp" if eng.target.mode == "bp" else "%"), eng.target.mode == "bp"
    out: dict[str, Any] = {"days": eng.h, "n": len(xs), "nIndependent": len(xs) // eng.h, "changeUnit": unit}
    for key, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9)):
        c = _quantile(xs, q)
        out[key] = round(c, 2)
        out["level" + key[0].upper() + key[1:]] = round(base + c / 100 if bp else base * (1 + c / 100), 4)
    return out


def _signal(target: Target, values: Sequence[Optional[float]], month: Engine, t: int) -> tuple[str, str]:
    """경계 단계와 그 규칙. 예측이 아니라 '지금 움직임이 과거에 비해 얼마나 큰가'만 본다."""
    if target.kind == "policy":
        changed = any(a is not None and b is not None and abs(a - b) > EPS
                      for a, b in zip(values[max(0, t - 91):t], values[max(0, t - 91) + 1:t + 1]))
        return ("watch" if changed else "stable"), "최근 91일 안에 금리가 바뀌었으면 주의, 아니면 안정"
    rule = "최근 30일 변화가 과거 30일 변화 분포의 10~90% 범위 밖이면 주의, 2.5~97.5% 범위 밖이면 경고"
    xs = sorted(month.sample(t))
    old = values[t - 30] if t >= 30 else None
    cur = None if old is None or values[t] is None else change_of(target, old, values[t])
    if cur is None or len(xs) < MIN_SAMPLES:
        return "stable", rule
    if cur < _quantile(xs, 0.025) or cur > _quantile(xs, 0.975):
        return "warning", rule
    return ("watch" if cur < _quantile(xs, 0.1) or cur > _quantile(xs, 0.9) else "stable"), rule


def _outcome_rule(target: Target) -> str:
    base = "기준일 값과 기간 말(달력 30·91·182·365일 뒤, 그날 관측이 없으면 직전 관측) 값을 비교합니다. "
    if target.kind == "policy":
        return base + "기간 말 값이 더 높으면 인상, 낮으면 인하, 같으면 동결입니다."
    band = f"{target.band:g}{'bp' if target.mode == 'bp' else '%'}"
    kind = "금리 변화가" if target.mode == "bp" else "변화율이"
    return base + f"{kind} +{band} 초과면 상승, −{band} 미만이면 하락, 그 사이는 보합입니다."


def _verdict(score: Mapping[str, Optional[Mapping[str, Any]]]) -> str:
    def names(key: str, want: bool) -> str:
        return "·".join(h for h, s in score.items() if s and s[key] is want) or "없음"
    return (f"과거 워크포워드 채점(RPS): 무변화 기준보다 나은 기간 {names('beatsNoChange', True)}, 못한 기간 {names('beatsNoChange', False)}. "
            f"무작위 기준보다 나은 기간 {names('beatsUniform', True)}, 못한 기간 {names('beatsUniform', False)}.")


SELECTION_NOTE = ("이 설정은 자기개선 루프가 전체 이력의 워크포워드 점수가 가장 좋은 후보로 고른 것입니다. 그래서 이 대상의 "
                  "워크포워드 점수에는 설정 선택이 들어가 있어 순수한 표본 외 점수가 아닙니다. 선택일 뒤에 낸 예측만의 점수(scoreAfter)가 "
                  "표본 외 점수이고, 그 예측의 결과가 확정돼야 채워집니다.")


def _selection(selection: Optional[Mapping[str, Any]], walks: Mapping[str, Optional[Mapping[str, Any]]]) -> Optional[dict[str, Any]]:
    """점수로 고른 설정의 선택 정보와 선택일 뒤 시점만의 점수. 선택 정보가 없거나 날짜가 틀리면 None."""
    on = (selection or {}).get("selectedOn")
    try:
        date.fromisoformat(on)          # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    after = {}
    for hz, wf in walks.items():
        items = [i for i in (wf or {}).get("items", []) if i[0] >= on]
        after[hz] = _summary(items) if items else None
    return {"selectedOn": on, "status": (selection or {}).get("status"), "scoreAfter": after, "note": SELECTION_NOTE}


def target_view(obs: Any, as_of: str, target: Target, config: Optional[Mapping[str, Any]] = None,
                selection: Optional[Mapping[str, Any]] = None) -> Optional[dict[str, Any]]:
    """대상 하나의 현재 값·기준선 확률·워크포워드 성적. 확률을 낼 표본이 없으면 None.

    selection 은 이 설정이 점수로 고른 설정일 때의 선택 정보({selectedOn, status}, learning.active_selections)다."""
    rows = rv._rows(obs, target.indicator, as_of)
    start, values = grid(rows)
    if start is None:
        return None
    try:
        cfg = normalize(config) if config else default_config(target)
    except ValueError:
        cfg = default_config(target)             # 저장된 설정이 깨졌으면 기본 설정으로 낸다
    t, last = len(values) - 1, rows[-1]
    engines = {hz: Engine(values, target, h, cfg) for hz, h in H_DAYS.items()}
    probs = {hz: e.probs(t) for hz, e in engines.items()}
    if not any(probs.values()):
        return None
    walks = {hz: _walk(e, start) for hz, e in engines.items()}
    score: dict[str, Any] = {hz: wf and {k: v for k, v in wf.items() if k != "items"} for hz, wf in walks.items()}
    detail: dict[str, Any] = {}
    for hz, e in engines.items():
        if probs[hz] is None:
            detail[hz] = None
        elif target.kind == "price":
            detail[hz] = _distribution(e, t, last[2])
        else:
            own = e.counts(t)[e.state[t]]
            changes, turns = policy_events(values, e._span(t)[0], t)
            detail[hz] = {"days": e.h, "n": sum(sum(st) for st in e.counts(t)), "nState": sum(own),
                          "state": STATE_NAMES[e.cond][e.state[t]],
                          # share: 지금과 같은 상태였던 구간의 실제 비율(보정 전). changes·turns: 표본에 든 금리 변경·방향 전환 횟수
                          "share": {k: round(c / sum(own) * 100, 1) for k, c in zip(LABELS, own)} if sum(own) else None,
                          "changes": changes, "turns": turns}
    ref = next(hz for hz in ("3M", "1M", "6M", "12M") if probs[hz])         # 한 줄 요약과 주간 변화의 기준 기간
    p, pct = probs[ref], to_pct(probs[ref])
    k = 2 if p[2] >= p[0] else 0
    week = engines[ref].probs(t - 7) if t >= 7 else None
    signal, signal_rule = _signal(target, values, engines["1M"], t)
    months = {"1M": "1개월", "3M": "3개월", "6M": "6개월", "12M": "12개월"}[ref]
    if target.kind == "policy":
        # 한 줄 요약은 보정한 확률이 아니라 실제로 센 비율로 쓴다(확률은 그 비율을 전체 빈도 쪽으로 당긴 값이라 서로 다르다)
        e, d = engines[ref], detail[ref]
        own = e.counts(t)[e.state[t]]
        where = f"과거 {months} 구간" if e.cond == "none" else f"{d['state']}이던 과거 {months} 구간"
        events = f"금리 변경 {d['changes']}회·방향 전환 {d['turns']}회에서 나온 표본입니다(통계적 기준선, 전망 모형 아님)."
        if sum(own):
            share = to_pct(own)
            adjusted = "" if e.n_states == 1 else " 기준선 확률은 이 비율을 전체 빈도 쪽으로 보정한 값입니다."
            headline = (f"{where} {sum(own):,}개 가운데 금리가 더 오른 비율 {share['up']}%, 내린 비율 {share['down']}%, "
                        f"그대로인 비율 {share['hold']}%였습니다.{adjusted} {events}")
        else:
            headline = (f"{where}이 없어 전체 과거 구간의 빈도를 씁니다(오른 비율 {pct['up']}%, 내린 비율 {pct['down']}%, "
                        f"그대로인 비율 {pct['hold']}%). {events}")
    else:
        band = f"{target.band:g}{'bp' if target.mode == 'bp' else '%'}"
        headline = (f"과거 {months} 구간에서 {band} 넘게 오른 비율 {pct['up']}%, 내린 비율 {pct['down']}%, "
                    f"그 사이 {pct['hold']}%였습니다(통계적 기준선, 전망 모형 아님).")
    current = _fmt(last[2], last[3])
    lower = rv._rows(obs, "FED_LOWER", as_of) if target.id == "FED" else []
    if lower and lower[-1][1] == last[1]:              # 목표 범위 하단을 수집하고 있을 때만 범위로 적는다
        current = f"{lower[-1][2]:.2f}~{last[2]:.2f}%"
    return {
        "id": target.id, "name": target.name, "indicator": target.indicator, "kind": target.kind, "core": target.core,
        "modelCovered": target.id in MODEL_COVERED, "isBaseline": True, "method": "empirical_frequency",
        "config": cfg, "version": version_of(target, cfg),
        "current": current, "currentValue": round(last[2], 4), "unit": last[3], "period": last[1], "source": last[4],
        "currentNote": f"{target.note} · {last[1]} 기준",
        "labels": dict(zip(LABELS, target.labels)), "shortLabels": dict(zip(LABELS, target.short)),
        "horizons": {hz: (to_pct(pr) if pr else None) for hz, pr in probs.items()},
        "detail": detail, "score": score, "verdict": _verdict(score),
        "confidence": None,                      # 기준선은 신뢰도 점수를 만들지 않는다. 표본 수와 워크포워드 성적을 본다
        "weeklyChange": {"label": f"{target.short[k]} 확률", "horizon": ref,
                         "deltaPp": None if week is None else round((p[k] - week[k]) * 100, 1)},
        "signal": signal, "signalRule": signal_rule, "headline": headline, "headlineHorizon": ref,
        "outcomeRule": _outcome_rule(target),
        "selection": _selection(selection, walks),      # 점수로 고른 설정이 아니면 None
    }


def build_targets(obs: Any, as_of: str, configs: Optional[Mapping[str, Mapping[str, Any]]] = None,
                  selections: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Optional[dict[str, Any]]:
    """전망 대상별 통계적 기준선. configs 는 {대상 id: 설정}(learning.active_configs). 없으면 기본 설정.
    selections 는 {대상 id: {selectedOn, status}}(learning.active_selections). 점수로 고른 설정에만 있다."""
    items = [x for x in (target_view(obs, as_of, t, (configs or {}).get(t.id), (selections or {}).get(t.id)) for t in TARGETS) if x]
    if not items:
        return None
    selected = [x["name"] for x in items if x["selection"]]
    extra = [f"{'·'.join(selected)}의 설정은 자기개선 루프가 전체 이력 점수로 골랐습니다. 그 대상의 워크포워드 점수는 순수한 표본 외 "
             "점수가 아니며, 선택일 뒤 시점만의 점수를 selection.scoreAfter 에 따로 싣습니다."] if selected else []
    return {
        "asOf": as_of, "isBaseline": True, "horizonDays": dict(H_DAYS), "targets": items,
        "rule": {"minSamples": MIN_SAMPLES, "smoothing": ALPHA, "shrinkDays": SHRINK_DAYS, "recentDays": RECENT_DAYS,
                 "scoreStepDays": STEP_DAYS},
        "method": "통계적 기준선입니다. 과거에 같은 길이 기간 동안 실제로 오르내린 비율(경험 빈도)을 그대로 확률로 씁니다. "
                  "정책금리는 직전 변경 방향이 같았던 시기만 따로 세고, 표본이 적으면 전체 빈도 쪽으로 당깁니다. "
                  "경제 지표나 뉴스를 보고 판단하는 전망 모형이 아닙니다.",
        "scoreMethod": "워크포워드 채점: 과거 시점마다 그때까지 끝난 구간만으로 확률을 내고 그 뒤 실제 결과와 비교했습니다. "
                       "RPS·Brier 는 낮을수록 좋습니다. 무변화 기준은 보합 100%, 무작위 기준은 세 구간 1/3씩입니다.",
        "caveats": ["하루 간격으로 센 구간은 서로 겹칩니다. 독립 표본 수는 건수가 아니라 nIndependent(기간 길이로 나눈 값)에 가깝습니다.",
                    "과거 분포가 앞으로도 같다는 보장이 없습니다. 급변기에는 기준선이 무변화·무작위 기준보다 못할 수 있고, 그 경우 score 에 그대로 나옵니다.",
                    "한국은행 기준금리는 따로 전망 모형이 있습니다. 여기의 BOK 는 그 모형과 견줄 기준선입니다.",
                    "값은 현재 시점에 저장된 수치로 계산했습니다(시세·정책금리는 사후 수정이 거의 없습니다).",
                    "정책금리의 한 줄 요약(headline)은 실제로 센 비율이고, 확률은 그 비율을 전체 빈도 쪽으로 보정한 값이라 서로 다릅니다. "
                    "구간 수가 많아도 독립 사례는 금리 변경·방향 전환 횟수(detail 의 changes·turns)에 가깝습니다.", *extra],
    }


# ── 전파 경로 ────────────────────────────────────────────────────────────
# (단계 키, 이름, [(지표, 이름, 변화 표기: bp|pct|diff)])
STAGES: tuple[tuple[str, str, tuple[tuple[str, str, str], ...]], ...] = (
    ("policy", "기준금리", (("KR_BASE_RATE", "한국은행 기준금리", "bp"),)),
    ("market", "시장금리", (("KR_CD91", "CD 91일", "bp"), ("KR_KTB3Y", "국고채 3년", "bp"), ("KR_KTB10Y", "국고채 10년", "bp"))),
    ("lending", "대출금리", (("KR_LOAN_RATE_HH", "가계대출 금리(신규)", "bp"), ("KR_LOAN_RATE_MORTGAGE", "주택담보대출 금리(신규)", "bp"))),
    ("credit", "가계대출", (("KR_HOUSING_LOAN", "예금은행 주택관련대출 잔액", "pct"), ("KR_HOUSEHOLD_CREDIT", "가계신용 잔액", "pct"))),
    ("housing", "주택가격", (("KR_APT_SEOUL", "서울 아파트 매매가격지수", "pct"), ("KR_HOUSE_PRICE", "주택매매가격지수(전국)", "pct"))),
    ("consumption", "소비", (("KR_RETAIL", "소매판매액지수", "pct"), ("KR_CCSI", "소비자심리지수", "diff"))),
)
_CHANGE_UNIT = {"bp": "bp", "pct": "%", "diff": "p"}
BEFORE_MAX_DAYS = 200    # 월·분기 지표의 '변경 전 값'으로 쓸 수 있는 가장 오래된 기간(변경일 기준 일수)


def _period_start(period: str) -> date:
    if len(period) == 4:
        return date(int(period), 1, 1)
    if "Q" in period:
        return date(int(period[:4]), int(period[5]) * 3 - 2, 1)
    return date(int(period[:4]), int(period[5:]), 1) if len(period) == 7 else date.fromisoformat(period)


def cycle_of(period: str, daily: bool) -> str:
    """지표의 발표 주기. 일간이 아니면 기간 표기로 가른다: YYYYQn 분기(Q), YYYY-MM 월(M), YYYY 연(A), 그 밖의 날짜는 주(W)."""
    if daily:
        return "D"
    if "Q" in period:
        return "Q"
    return {4: "A", 7: "M"}.get(len(period), "W")


def _since(obs: Any, as_of: str, since: date) -> list[dict[str, Any]]:
    """since(기준금리 변경일) 전후의 단계별 실제 변화."""
    stages = []
    for key, label, specs in STAGES:
        items = []
        for ind, name, mode in specs:
            rows = rv._rows(obs, ind, as_of)
            if not rows:
                continue
            daily = rv._tolerance(rows) <= 10
            # 월·분기 지표는 발표가 늦어, 변경 직전 기간이 아직 안 나왔으면 그 전 기간이 '변경 전 값'이 된다
            before = rv._before(rows, since - timedelta(days=1), 10 if daily else BEFORE_MAX_DAYS)
            last = rows[-1]
            after = last if (last[0] >= since if daily else _period_start(last[1]) > since) else None
            change = None
            if before and after:
                a, b = before[2], after[2]
                change = round((b - a) * 100, 1) if mode == "bp" else round(b - a, 2) if mode == "diff" \
                    else (round((b / a - 1) * 100, 2) if a else None)
            items.append({
                "id": ind, "name": name, "mode": mode, "unit": _CHANGE_UNIT[mode], "cycle": cycle_of(last[1], daily),
                "source": last[4], "before": before and {"value": round(before[2], 4), "period": before[1]},
                "latest": after and {"value": round(after[2], 4), "period": after[1]}, "change": change,
                "move": None if change is None else "up" if change > 0 else "down" if change < 0 else "flat",
                "status": "ok" if change is not None else "no_before" if before is None else "no_data_after"})
        if items:
            stages.append({"key": key, "label": label, "indicators": items})
    return stages


def build_transmission(obs: Any, as_of: str, meeting_dates: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    """기준금리 → 시장금리 → 대출금리 → 가계대출 → 주택가격 → 소비: 최근 기준금리 변경 뒤의 실제 변화(사실만).

    변경 이력이 없으면 None. 같은 방향 변경이 이어진 구간의 첫 변경일(cycle) 기준 변화도 함께 낸다."""
    rates = rv._rows(obs, "KR_BASE_RATE", as_of)
    changes = [(cur[0], prev[2], cur[2]) for prev, cur in zip(rates, rates[1:]) if abs(cur[2] - prev[2]) > EPS]
    if not changes:
        return None
    label = "hike" if changes[-1][2] > changes[-1][1] else "cut"
    run = [changes[-1]]
    for c in reversed(changes[:-1]):                 # 같은 방향 변경이 이어진 구간
        if (c[2] > c[1]) != (label == "hike"):
            break
        run.insert(0, c)
    last, first = run[-1], run[0]
    return {
        "asOf": as_of, "order": [s[0] for s in STAGES],
        "lastChange": {"date": last[0].isoformat(), "label": label, "bp": round((last[2] - last[1]) * 100),
                       "from": last[1], "to": last[2]},
        "cycle": {"start": first[0].isoformat(), "label": label, "changes": len(run),
                  "totalBp": round((last[2] - first[1]) * 100), "from": first[1], "to": last[2]},
        "decisions": [{"date": d.isoformat(), "label": lb} for d, lb in rv.decisions(rates, meeting_dates) if d >= first[0]],
        "sinceLastChange": {"since": last[0].isoformat(), "stages": _since(obs, as_of, last[0])},
        "sinceCycleStart": None if len(run) == 1 else {"since": first[0].isoformat(), "stages": _since(obs, as_of, first[0])},
        "rule": "변경 전 값은 변경일 전에 끝난 마지막 기간의 값입니다. 변경 뒤 값은 일간 지표는 변경일 이후 최신값, "
                "월·분기 지표는 변경일 뒤에 시작한 기간의 최신값입니다. 그런 값이 아직 없으면 변화를 내지 않습니다(no_data_after).",
        "note": "각 지표의 발표값을 변경 전후로 비교한 사실입니다. 같은 기간의 다른 요인(대외 금리, 규제, 경기)을 구분하지 않으므로 "
                "기준금리 변경의 효과라고 단정할 수 없습니다. 월·분기 통계는 변경 뒤 값이 나오기까지 1~3개월 걸립니다.",
    }


# ── 시나리오 ──────────────────────────────────────────────────────────────
SCENARIO_DECISION = {"BASE": "hold", "HAWKISH": "hike", "DOVISH": "cut", "CRISIS": None}
FLAT_BAND = {"pct": 0.5, "bp": 5.0}      # 중앙값이 이 폭 안이면 방향을 flat 으로 적는다


def build_scenarios(obs: Any, as_of: str, meeting_dates: Sequence[str] = ()) -> Optional[dict[str, Any]]:
    """시나리오별 금리 경로(정의된 가정)와 과거 같은 종류 결정 뒤 실제 자산 움직임. 기준금리가 없으면 None.

    경로는 views.SCENARIO_META 의 정의(월별 bp)를 현재 실제 기준금리에 더한 것이다. 예측이 아니라 가정이다."""
    from .views import SCENARIO_META, rate_path          # 순환 참조를 피하려고 여기서 불러온다
    rates = rv._rows(obs, "KR_BASE_RATE", as_of)
    if not rates:
        return None
    cur = rates[-1]
    scen = []
    for sid, (name, ko, steps) in SCENARIO_META.items():
        moves = [f"{i + 1}개월 뒤 {bp:+d}bp" for i, bp in enumerate(steps) if bp]
        scen.append({"id": sid, "name": name, "ko": ko, "ratePath": rate_path(cur[2], steps), "stepsBp": list(steps),
                     "isAssumption": True, "pathMethod": "assumption", "decision": SCENARIO_DECISION[sid],
                     "assumption": (", ".join(moves) if moves else "12개월 동안 변경 없음") + " (정의된 가정, 모형 예측 아님)"})
    after = rv.after_decisions(obs, as_of, meeting_dates)
    impacts = []
    for a in (after or {}).get("assets", []):
        row = {}
        for sid, decision in SCENARIO_DECISION.items():
            st = a["byDecision"].get(decision) if decision else None
            row[sid] = st and {"decision": decision, "n": st["n"], "median": st["median"], "upShare": st["upShare"],
                               "move": "up" if st["median"] > FLAT_BAND[a["mode"]] else
                                       "down" if st["median"] < -FLAT_BAND[a["mode"]] else "flat"}
        impacts.append({"id": a["id"], "name": a["name"], "mode": a["mode"], "unit": "bp" if a["mode"] == "bp" else "%",
                        "from": a["from"], "source": a.get("source"), "impacts": row})
    c0, c1 = CRISIS_PROB_BY_COUNT[0], CRISIS_PROB_BY_COUNT[1]
    return {
        "asOf": as_of, "currentRate": {"value": round(cur[2], 2), "unit": cur[3], "period": cur[1], "source": cur[4]},
        "scenarios": scen, "assetImpacts": impacts, "impactDays": after["days"] if after else None,
        "impactRule": {"flatBandPct": FLAT_BAND["pct"], "flatBandBp": FLAT_BAND["bp"], "minN": after["minN"] if after else None},
        # 시나리오 확률(dashboard 의 scenarios[].prob)이 어떻게 나온 값인지. 계산은 forecast.project_scenarios 가 한다
        "probMethod": {
            "formula": "동결 지속·추가 인상·인하 전환 확률 = 다음 회의 결정(동결·인상·인하)의 모형 확률 × (1 − 금융 불안 확률). "
                       "금융 불안 시나리오 확률 = 금융 불안 확률",
            "crisisByCount": {"none": c0, "one": c1, "multi": CRISIS_PROB_MULTI},
            "note": f"금융 불안 확률은 조건 충족 개수로 고르는 규칙값입니다(0개 {c0:.0%}, 1개 {c1:.0%}, 2개 이상 {CRISIS_PROB_MULTI:.0%}). "
                    "모형이 추정한 값이 아닙니다. 모형의 값은 다음 회의 결정 확률뿐이며 3개월 확률이 아닙니다."},
        "note": "금리 경로는 시나리오 정의에 따른 가정이며 예측이 아닙니다. 시나리오 확률은 한국은행 금리 모형의 다음 회의 확률에 "
                "(1 − 금융 불안 확률)을 곱한 값이고, 금융 불안 확률은 조건 충족 개수로 정한 규칙값입니다. "
                "자산 영향은 과거 금통위의 같은 종류 결정(동결·인상·인하) 뒤 실제 움직임의 중앙값이고, "
                "위기 시나리오는 견줄 과거 사례가 부족해 비워 둡니다.",
    }


def build(obs: Any, as_of: str, meeting_dates: Sequence[str] = (),
          configs: Optional[Mapping[str, Mapping[str, Any]]] = None,
          selections: Optional[Mapping[str, Mapping[str, Any]]] = None) -> dict[str, Any]:
    """화면 묶음에 더할 세 키. 만들 수 없는 부분은 None."""
    return {"targets": build_targets(obs, as_of, configs, selections), "transmission": build_transmission(obs, as_of, meeting_dates),
            "scenarios": build_scenarios(obs, as_of, meeting_dates)}
