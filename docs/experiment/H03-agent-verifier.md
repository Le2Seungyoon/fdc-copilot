# H03: agent-verifier

사전 등록 2026-12-08. 아래 "무엇이 답인가"는 전체 실행 전에 고정했다.

## 질문

LLM agent C(prompt v1)가 같은 경보 후보에서 규칙 검증 rule-v1(개발 검증 후 오경보 11/60, 놓침 1)보다 검증 후 오경보를 줄이는가? fault 놓침은 지키면서.

## 조건

- 앞단 탐지기와 후보: H02와 같다(`pca-recenter`, 개발 fold 후보 50건).
- agent: `fdc_copilot/agent/agent.py`, prompt `v1`, `max_steps` 10. 도구는 Plan 3의 L1~L3 8개, 맡은 wafer에만 묶인다.
- 백엔드: `ollama:qwen3:8b`, `ollama:qwen3.5:9b` (로컬 RTX 4070 Laptop 8GB, thinking 켬, temperature 0.2). Gemini는 사전 등록 시점에는 키가 없어 뺐다. 같은 날 키가 생겨 `gemini:gemini-2.5-flash`(무료 키, temperature 0.2)를 세 번째 후보로 추가했다. qwen 결과를 보기 전이고, 판정·선택 규칙은 바꾸지 않았다. 무료 키의 일일 요청 한도에 걸려 장애가 난 반복은 결과로 쓰지 않는다(설계 §5.3).
- thinking을 켠 이유: Plan 4는 thinking을 끄기로 했지만, 끄면 qwen3:8b가 도구를 부르지 않고 첫 메시지만 보고 답했고 도구 결과에 없는 수치를 근거로 썼다(스모크 실행). 켜면 wafer당 시간이 약 3배(약 50초)다.
- 반복: 백엔드마다 3번. 흔들림 폭(band) = 반복 사이 최소~최대.
- 기록: wandb group `verify|dev-loro-v1|lam-8d4e40f2`, run `agent-<model>-v1`(config `repeat`), Weave Evaluation `verify-dev`(rule-v1과 나란히).
- **공개해 둘 점:** prompt v1의 "How to work" 단락은 개발 후보 12건 스모크 실행(라벨을 보지 않고 도구 호출 여부만 확인)에서 agent가 도구를 부르지 않는 것을 보고 넣었다. 기록된 실행 전이다.

## 무엇이 답인가

- **모델 선택:** 모든 반복에서 놓침 ≤ 1인 모델 중 검증 후 오경보 평균이 낮은 것.
- **채택:** 고른 모델의 모든 반복이 개발 검증 후 오경보 < 11/60이고 놓침 ≤ 1.
- **기각:** 고른 모델의 가장 좋은 반복이 ≥ 11/60이거나, 어떤 반복이든 놓침 ≥ 2. 모든 반복에서 놓침 ≤ 1인 모델이 없어도 기각.
- **판정 보류:** 그 밖(band가 11/60을 걸침).
- 해상도: 정상 1장 = 1.7%p. band 안의 차이는 판정하지 않는다.
- 실행 중 장애·오류로 Uncertain이 된 wafer가 하나라도 있는 반복은 결과로 쓰지 않고 다시 돌린다(`-incomplete` 파일, wandb 미기록).
- 참고 지표(판정에 쓰지 않음): 근거 없는 수치 비율(근거 수치가 이번 wafer의 도구 출력 어딘가에 있는지만 본다. 어느 도구에서 왔는지, 프롬프트의 기준값인지는 가리지 않는 느슨한 검사다), fallback 비율, wafer당 LLM 호출 수, 원인 계통 정확도, 종료 레이어.

## 결과

## 관찰

## 판정

## 미검증
