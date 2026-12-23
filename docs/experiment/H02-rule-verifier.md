# H02: rule-verifier

사전 등록 2026-12-08. 아래 "무엇이 답인가"는 격자 탐색을 돌리기 전에 고정했다.

## 질문

규칙 검증 B(같은 도구를 고정 순서·고정 임계값으로 엮은 것)가 앞단 탐지기만 쓸 때보다 개발 fold의 검증 후 오경보를 줄이는가? fault 놓침은 지키면서.

## 조건

- 앞단 탐지기: `pca-recenter` (다른 회차 기준 + 대상 회차 첫 5장 평균 보정). 개발 fold 합계 오경보 35/60, fault 15/15.
- 검증: `src/fdc_copilot/verify/rules.py`의 `rule_verify`
  - L1: 앞단 score ≥ `high_score` → True
  - L2: 최근 `recent_n`장 중앙값으로 다시 잰 score ≤ `drift_rescore`이고, 최근 wafer와 이동 방향 cosine ≥ `drift_cosine` → False (조건 변화)
  - L3: 상위 3개 반응 센서가 보상 루프 서명과 맞는 정도 ≥ `loop_min` → True, 아니면 Uncertain
- 격자: `high_score` {3, 6, 10} × `drift_rescore` {1.0, 1.5, 2.0} × `drift_cosine` {0.0, 0.5} × `loop_min` {0.5, 1.0} = 36 trial. `recent_n` = 10 고정.
- 고르는 규칙: 놓침 합계 ≤ 1인 trial 중 검증 후 오경보 합계가 가장 낮은 것, 동률이면 Uncertain 비율이 낮은 것.
- wandb group `verify|dev-loro-v1|<data_version>`. 바닥 run은 `front-only`(검증 없이 모든 후보를 True로 둠).

## 무엇이 답인가

- **채택:** 고른 B의 개발 fold 검증 후 오경보 합계 ≤ 17/60(앞단 35/60의 절반 이하)이고 놓침 ≤ 1건.
- **기각:** 그 밖의 경우.
- 해상도: 정상 1장 = 1.7%p, fault 1건 = 6.7%p(개발 15건).
- **주의:** 격자를 같은 개발 fold로 고르고 평가하므로 개발 수치는 낙관적이다. 정직한 수치는 설정을 `configs/rule_b.yaml`로 얼린 뒤 여는 시험 회차(33)다. 이 가설의 판정은 개발 수치로만 한다.

## 결과

세팅 필요. 스캐폴딩 단계의 실행은 코드 동작 확인용이며 결과로 쓰지 않는다.

## 관찰

세팅 필요.

## 판정

세팅 필요.

## 미검증

세팅 필요.
