# macro — Macro Intelligence 코어

한국은행 기준금리의 다음 금통위 결과(인하·동결·인상) 확률과 Crisis 확률을 내는 백엔드 패키지다.
LLM은 방향과 강도만 판단하고, 확률은 Python 결정론 모형이 계산한다.

## 배치

이 저장소의 루트가 곧 `macro` 패키지다. **폴더 이름을 `macro`로** 받아, 그 부모 폴더에서 실행한다.

```bash
git clone <이 저장소> macro
pip install -r macro/requirements.txt
cp macro/.env.example .env          # 값 채우기(.env 는 커밋하지 않는다)
python -m pytest macro/tests -q
```

데이터(`data/macro.sqlite3`)와 스냅샷(`docs/live-track-record/`)은 부모 폴더 아래에 생긴다.

## 실행 순서

```bash
python -m macro.sources                       # 데이터 소스 사용 가능 여부 점검
python -m macro.collect --start 2018-06-01    # 과거 백필(최초 1회)
python -m macro.meetings --from 2021          # 금통위 일정·의결문
python -m macro.backtest                      # 계수 적합 + 백테스트 리포트
python -m macro.pipeline --collect            # 매일: 수집 후 예측 저장
uvicorn macro.api:app --port 8000             # API 서버 (/v1/docs)
```

## 모듈

| 모듈 | 역할 |
| --- | --- |
| `sources.py` | 데이터 소스 레지스트리와 점검 |
| `catalog.yaml`, `catalog.py` | 지표 카탈로그 |
| `ingest.py`, `collect.py` | 원자료 조회, vintage 단위 저장 |
| `store.py` | 관측값 저장소(추가 전용, as-of 조회) |
| `meetings.py` | 금통위 일정·의결문·결과 판정 |
| `analytics.py`, `features.py` | 결정론 연산, 에이전트 입력 생성 |
| `agents.py`, `llm.py` | 6대 LLM 에이전트, LLM 공급자 |
| `rules.py` | 규칙 기반 신호(LLM 대체 경로, 백테스트 주 경로) |
| `forecast.py`, `model.py` | 확률 산출, 계수 적합·성과 지표 |
| `backtest.py` | 금통위 스냅샷 백테스트 |
| `pipeline.py` | 일일 예측과 조기경보 |
| `freeze.py` | 해시 봉인, 추가 전용 예측 이력 |
| `views.py`, `api.py` | 화면용 응답 조립, REST API |
| `integrations.py` | 7대 지원 도구 비차단 어댑터 |
| `live_snapshot.py` | 스냅샷 1호(2026-11-26 회의)를 만든 초기 스크립트 |

자세한 문서는 문서 저장소의 `docs/macro/`에 있다.

## 원칙

- 외부 도구·LLM이 죽어도 코어는 멈추지 않는다.
- 관측값·의결문·예측은 추가 전용이다. 고쳐 쓰지 않는다.
- 비밀값은 환경변수에서만 읽고 로그·오류·응답에 남기지 않는다.
