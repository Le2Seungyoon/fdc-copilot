# 실험 규칙


## 기록 규칙

| 항목 | 규칙 |
|---|---|
| 가설 문서 | `docs/experiment/H<id>-<slug>.md`. [_TEMPLATE.md](_TEMPLATE.md)를 복사한다. 질문 · 조건 · **무엇이 답인가(실행 전 고정, 해상도 포함)** · 결과 · 관찰 · 판정 · 미검증 |
| 원본 | 수치, 조건, 코드 커밋은 wandb에 둔다. 판단은 가설 문서에 쓴다. 둘은 `hypothesis=H<id>` 태그로 잇는다 |
| 리더보드 | wandb **group = 리더보드**(과제 × 평가 프로토콜 × 데이터 버전). 비교가 깨지면 `legacy` 태그로 group을 통째로 은퇴시킨다 |
| run 이름 | 후보 이름만 쓴다: `pca-meanshift`, `rule-v1`, `agent-gemini-v2` … HPO trial은 `trial-001` … |
| 바닥 run | 모든 리더보드에 `univariate-zscore`를 둔다 |
| run card | 선언값과 측정값(쓴 wafer 수, 제외 wafer, 데이터 해시, 코드 커밋, LLM 모델과 버전)을 남긴다 |
| agent trace | agent와 도구 함수는 `@weave.op`로 Weave에 기록한다. agent 버전 비교는 Weave Evaluations로 한다 |
| HPO | wandb sweep 또는 optuna. 탐색 범위는 기본값을 감싸야 하고, 축을 움직이면 결과가 실제로 변하는지 확인한다 |

## 평가 분할

`loro3-v1` (`fdc_copilot.data.split`): 회차 3개(29, 31, 33)를 하나씩 대상 회차로 두는 3 fold다.

- 기준 데이터는 나머지 두 회차의 정상 웨이퍼다.
- 대상 회차의 첫 정상 5장은 보정용이고 평가에서 뺀다.
- 평가 웨이퍼는 113장(정상 92, fault 21)이다.
- 리더보드 값은 3 fold 평균이다. 놓친 fault는 3 fold 합계도 함께 본다.

탐지기 선정 규칙은 [H04](H04-detector-benchmark.md#무엇이-답인가)를 따른다.

1. 놓친 fault ≤ 1
2. 단일값 판정 없음
3. agent 호출률이 낮은 것
4. 동률이면 지연 p95가 낮은 것

트랙은 두 개다([H12](H12-soft-vote.md)부터).

| 트랙 | 대상 | 현재 최선 (run-centered) |
|---|---|---|
| 전체 | 모든 탐지기 | `soft-adaptive+mcd`: 놓친 fault 0, agent 호출 16.8% |
| 확장형 | 고정 기준으로 추론만 하는 탐지기 (기준 데이터가 늘어도 추론 비용 일정, 웨이퍼마다 재학습 없음) | `soft-mcd+mcdfloor0.3`: 놓친 fault 1, agent 호출 24.0%<br>recall 우선 변형 `soft-mcd+mcdfloor0.3\|rfload`([H13](H13-rfload-rule.md)): 놓친 fault 0, agent 호출 27.5% |

## 고도화 절차

```
기준선 → 걸러내지 못한 오경보, 잘못 걸러낸 fault 분석 (도메인으로 해석)
      → 가설 하나 (축 하나만 바꿈) → 평가 → 기록 → 채택 / 기각 → 반복
```

## 가설 목록

| id | 문서 | 판정 |
|---|---|---|
| H01 | [적응형 PCA](H01-adaptive-pca.md) | 세팅 필요 |
| H02 | [규칙 검증 B](H02-rule-verifier.md) | 세팅 필요 |
| H03 | [agent 검증 C](H03-agent-verifier.md) | 세팅 필요 |
| H04 | [탐지기 기준선](H04-detector-benchmark.md) | 기준선 (판정 없음) |
| H05 | [실험별 중심 맞추기](H05-run-centered-reference.md) | 채택 (사후 기준) |
| H06 | [PyOD 후보 확장](H06-pyod-candidates.md) | 기각 (사후 기준) |
| H07 | [고차원용 후보 (ABOD, PCA+MCD, Feature Bagging)](H07-highdim-candidates.md) | 기각 (pca-mcd는 다음 후보로 남김) |
| H08 | [특징별 스케일 하한](H08-scale-floor.md) | 기각 (오경보는 줄지만 놓친 fault가 늚) |
| H09 | [최대 \|z\| OR 결합](H09-max-z-or.md) | 기각 |
| H10 | [pca-mcd 이동 창](H10-mcd-moving-window.md) | 기각 |
| H11 | [RBF 커널 폭](H11-kernel-width.md) | 기각 (포화는 풀림) |
| H12 | [soft voting (점수 기하평균)](H12-soft-vote.md) | 채택: 전체 최선 `soft-adaptive+mcd`, 확장형 최선 `soft-mcd+mcdfloor0.3` |
| H13 | [RF Load 도메인 규칙](H13-rfload-rule.md) | 기존 규칙으로는 기각, recall 우선 기준으로 채택 (확장형 recall 우선 변형) |
| H14 | [agent가 만드는 규칙](H14-agent-rule-authoring.md) | 사전 등록 (세팅 필요) |
| H15 | [OES·RFM 특징 추가](H15-oes-rfm-features.md) | 확장형 트랙에서 `ev+rfm` 약한 채택 (123장 기준), OES는 기각 |
| H16 | [블록별 점수 결합](H16-blockwise-scoring.md) | 기각 (gmean은 놓침, max는 호출 증가). OES는 근거로만 사용 |