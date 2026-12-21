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
