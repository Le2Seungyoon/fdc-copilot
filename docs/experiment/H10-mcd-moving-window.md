# H10: mcd-moving-window

## 질문

`pca-mcd`에 `pca-adaptive`와 같은 이동 창을 붙이면, 회차 안 drift로 생기는 오경보가 줄어 `pca-adaptive`보다 나아지는가?

근거는 다음과 같다.
- [H07](H07-highdim-candidates.md)에서 `pca-mcd+run-centered`는 놓친 fault가 0이고 지연이 1.1 ms였다. 하지만 회차 31 오경보가 18/31이었다.
- [오류 분석](../analysis/detector_errors.md)에서 회차 31 오경보는 Vat Valve가 두 값 사이를 오가는 것과 Endpt A의 drift에서 왔다. 이 둘은 `pca-adaptive`가 창을 갱신해서 피한 것들이다.

바꾸는 축은 **기준 갱신 방식 하나**다(고정 → 이동 창). 창 방식은 `pca-adaptive`와 같다.
- 창 크기는 40이다. 시작 창은 기준을 보정 평균으로 옮긴 것과 보정 웨이퍼다.
- 탐지기 자신이 통과시킨 웨이퍼(점수 ≤ 1)만 창에 넣고, 가장 오래된 것을 뺀다.
- 라벨은 쓰지 않는다.

## 조건

- 분할 `loro3-v1`, 평가 웨이퍼 113장(정상 92, fault 21), 전처리 `run-centered`.
- 대상: `pca-mcd-adaptive` (`fdc_copilot.detect.combine.AdaptiveWindow`가 `pca-mcd`를 감싼 것).
- 지연은 `pca-adaptive`처럼 "재학습 + 점수"의 상한이다. 재학습 1회에 out-of-fold 5회 학습이 들어 있어, `pca-adaptive`보다 느릴 것이다.
- 실행: `python scripts/benchmark_detectors.py --preprocess run-centered --detectors pca-mcd-adaptive --wandb --hypothesis H10 --merge`

## 무엇이 답인가

실행 전에 고정한다 (2026-12-11).

- **비교 대상:** `pca-adaptive+run-centered`. 놓친 fault 0, agent 호출률 18%.
- **채택:** H04 규칙을 통과하고, agent 호출률이 비교 대상보다 1%p 이상 낮으면 채택한다. 1%p 안쪽이면 지연 p95가 낮은 쪽이다.
- **함께 기록할 것 (판정과 무관):** `pca-mcd+run-centered`(고정 기준) 대비 회차별 오경보 변화. 특히 회차 31.
- **해상도:** fault 1건은 4.8%p, 호출률 1장은 평균 약 0.9%p다.
- **예상 (실행 전):** 회차 31 오경보는 크게 준다.
  - 창 40장에 out-of-fold 5분할이면 학습이 32장이다. 그만큼 MCD가 불안정해 한계가 흔들릴 수 있다.
  - 호출률은 `pca-adaptive`(18%)와 비슷할 것으로 보고, 채택 여부는 반반으로 본다.

## 결과

값은 3 fold 평균이다. 놓친 fault만 3 fold 합계다. 전처리는 모두 `run-centered`다.

| 후보 | 규칙 | 놓친 fault | 오경보율 | agent 호출률 | 직행 오경보율 | PR-AUC | p95 ms |
|---|---|---|---|---|---|---|---|
| pca-mcd (고정 기준) | 통과 | 0 | 26% | 32% | 0% | 0.97 | 1.1 |
| **pca-mcd-adaptive** | 탈락 | 3 (Cl2 -5, He, RF -12) | 18% | 21% | 1% | 0.72 | 709 |
| (비교) pca-adaptive | 통과 | 0 | 7% | 18% | 0% | 0.97 | 43–84 |

회차별 오경보는 다음과 같다(29 / 31 / 33).

| 후보 | 오경보 |
|---|---|
| pca-mcd | 5 / 18 / 1 |
| pca-mcd-adaptive | 6 / 4 / 7 |

fold `31+33->29`의 fault 점수는 다음과 같다. 1 이하가 놓친 것이다.

| 웨이퍼 | fault | 점수 |
|---|---|---|
| l2915 | TCP +50 | 9.53 |
| l2916 | RF -12 | 1.18 |
| l2917 | RF +10 | 6.28 |
| l2918 | Pr +3 | 26.38 |
| l2936 | TCP +10 | 1.25 |
| l2937 | BCl3 +5 | 1.70 |
| l2938 | Pr -2 | 38.75 |
| l2939 | Cl2 -5 | **0.48** |
| l2940 | He Chuck | **0.44** |

이 fold의 오경보는 정상 6장이다. 그중 l2906~l2908은 보정 직후의 웨이퍼다.

## 관찰

- **회차 31 오경보는 예상대로 크게 줄었다(18 → 4).** 창 갱신이 Vat Valve 변동과 Endpt A drift를 따라간다.
- **대신 회차 29와 33에서 오경보가 늘고, fault를 3건 놓쳤다.** PR-AUC가 0.97에서 0.72로 떨어져, 순위 성능 자체가 나빠졌다.
- 실행 전 우려대로, 창 40장을 out-of-fold 5분할하면 학습 데이터가 32장뿐이다. 이 크기에서는 MCD의 강건 공분산이 불안정해 보인다.
  - 회차 시작(보정 직후)에 오경보가 몰린다.
  - 회차 끝의 `Cl2 -5`, `He Chuck`이 0.5 아래로 떨어진다.
  - 둘 다 한계가 크게 흔들린다는 신호로 본다(추정).
- **지연이 709 ms로 가장 느리다.** 재학습마다 PCA+MCD를 6번(out-of-fold 5 + 전체 1) 학습하기 때문이다.

## 판정

**기각.** 놓친 fault 3건으로 규칙에서 탈락한다. 호출률(21%)도 비교 대상(18%)보다 높다.

## 미검증

- 창 크기를 늘리거나(예: 70), 창 안에서 한계를 out-of-fold 대신 다른 방식으로 잡으면 MCD가 안정되는지
- MCD의 `support_fraction`을 키우면(덜 강건하게) 작은 창에서 안정되는지
