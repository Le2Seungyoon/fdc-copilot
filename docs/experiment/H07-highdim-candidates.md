# H07: highdim-candidates

## 질문

샘플보다 특징이 많은 조건에 맞춘 PyOD 기법이, 현재 최선 `pca-adaptive+run-centered`보다 agent 호출을 더 줄이는가?

- 정상 기준 웨이퍼는 약 70장이고 특징은 76개다. 그래서 전체 공간의 거리, 밀도, 공분산이 불안정하다.
- 불량은 센서 몇 개만 틀어지는 경우가 많다. RF와 TCP 불량이 거의 모든 후보에서 빠진다(H04).
- 그래서 다음 세 기법을 본다.

| 후보 | 아이디어 |
|---|---|
| `sod-default` | 부분공간 이상탐지(SOD). 웨이퍼마다 이웃과 관련된 특징 부분공간을 골라, 그 안에서만 벗어난 정도를 본다 |
| `abod-default` | 각도 기반(fast ABOD). 거리 대신 이웃들을 향한 각도의 분산을 본다. 고차원 조건을 염두에 둔 방법이다 |
| `pca-mcd` | PCA로 분산 90%까지 줄인 뒤, 강건 공분산(MCD)으로 Mahalanobis 거리를 낸다. 이상치에 강한 T²에 해당한다. SPE(잔차)는 보지 않는다 |

Feature Bagging도 후보였다. PyOD 구현이 `combo` 패키지를 요구하는데 처음에는 설치돼 있지 않아 첫 실행에서 빠졌다. 이후 `combo`를 의존성에 추가하고 같은 판정 기준으로 추가 실행했다(아래 "추가 실행: Feature Bagging").

| 후보 | 아이디어 |
|---|---|
| `fbagging-lof` | Feature Bagging. 특징 일부(절반~전체 사이에서 무작위)만 뽑아 LOF를 10번 학습하고 점수를 평균한다. 고차원에서 LOF를 보완한다. `random_state=0` |

**SOD는 실행 단계에서 제외했다 (판정 기준과 무관).**
- PyOD의 `SOD.decision_function(X)`는 학습 데이터를 쓰지 않는다. 점수를 매길 웨이퍼 묶음 `X` 안에서만 이웃을 찾는다(`pyod/models/sod.py`의 `_snn`이 `X`로 `NearestNeighbors`를 학습한다).
- 그래서 웨이퍼 1장씩 점수를 낼 수 없다. 실제로 out-of-fold 묶음(15장)이 `n_neighbors=20`보다 작아 오류가 났다.
- 묶음으로 점수를 낸다 해도, 같은 회차의 다른 평가 웨이퍼가 점수에 들어가므로 실시간 판정 조건에 맞지 않는다.

바꾸는 축은 **후보 집합 하나**다. 전처리는 H05에서 채택한 `run-centered`이고, 나머지는 H04와 같다.

## 조건

- 분할 `loro3-v1`이고, 평가 웨이퍼는 113장(정상 92, fault 21)이다. 전처리는 `run-centered`다.
- 세 후보 모두 `PyODDetector` 래퍼를 쓴다. 한계는 out-of-fold 99% 분위수다. 하이퍼파라미터는 기본값이다. `pca-mcd`는 PCA 기준만 `PCAMonitor`와 같은 분산 90%로 두고, MCD는 `random_state=0`으로 고정했다.
- 실행: `python scripts/benchmark_detectors.py --preprocess run-centered --detectors abod-default,pca-mcd --wandb --hypothesis H07`

## 무엇이 답인가

실행 전에 고정한다 (2026-12-11).

- **비교 대상:** `pca-adaptive+run-centered`. 놓친 fault 0, agent 호출률 18%(3 fold 평균), p95 43~84 ms.
- **채택:** 다음을 모두 만족하는 후보가 있으면 채택한다.
  - H04 규칙(놓친 fault ≤ 1, 단일값 없음)을 통과한다.
  - agent 호출률이 비교 대상보다 1%p 이상 낮다.
  - 호출률이 1%p 안쪽으로 같으면 지연 p95가 낮은 쪽을 채택한다.
- **기각:** 위를 만족하는 후보가 없으면 기각한다.
- **함께 기록할 것 (판정과 무관):** 각 후보가 놓친 fault가 `pca-adaptive+run-centered`, `knn`, `kpca`, `lof`(run-centered)가 놓친 것과 겹치는지 적는다. H08(앙상블)로 갈지 정하는 근거가 된다.
- **해상도:** fault 1건은 4.8%p, 호출률 1장은 평균 약 0.9%p다.
- **예상 (실행 전):** 셋 다 채택되기는 어렵다고 본다. 정상 웨이퍼 약 70장 기준으로, 이웃 기반(SOD, ABOD)은 knn·lof와 비슷한 호출률(46~48%) 근처에 올 것이다. `pca-mcd`는 SPE가 없어서 PCA 계열보다 놓침이 많을 것이다.

## 결과

값은 3 fold 평균이다. 놓친 fault만 3 fold 합계다. 전처리는 모두 `run-centered`다.

| 후보 | 규칙 | 놓친 fault (3 fold 합계) | 오경보율 | agent 호출률 | 직행 오경보율 | PR-AUC | ROC-AUC | p95 ms |
|---|---|---|---|---|---|---|---|---|
| abod-default | 통과 | 0 | 61% | 68% | 0% | 0.95 | 0.98 | 10.68 |
| pca-mcd | 통과 | 0 | 26% | 32% | 0% | 0.97 | 0.99 | 1.13 |
| (비교) pca-adaptive | 통과 | 0 | 7% | 18% | 0% | 0.97 | 0.99 | 43–84 |

fold별 값은 다음과 같다. 가장 약한 fault 점수는 한계 대비 비율이다.

| fold | pca-mcd 오경보 | pca-mcd agent 호출 | pca-mcd 가장 약한 fault | pca-adaptive 오경보 | pca-adaptive agent 호출 |
|---|---|---|---|---|---|
| `31+33->29` | 5/29 | 11 | 1.04 | 0/29 | 6 |
| `29+33->31` | 18/31 | 19 | 3.23 | 0/31 | 2 |
| `29+31->33` | 1/32 | 6 | 1.57 | 7/32 | 13 |

놓친 fault가 겹치는지(run-centered 기준) 정리하면 다음과 같다.

| 후보 | 놓친 fault |
|---|---|
| pca-adaptive, pca-mcd, abod | 없음 |
| knn, kpca, lof | `RF -12` 1건. 셋 다 같은 웨이퍼다 (fold `31+33->29`) |

## 관찰

- **`pca-mcd`는 예상보다 좋았다.** SPE 없이도 fault를 하나도 놓치지 않았고, 순위 성능도 PCA 계열 최고 수준이다(PR-AUC 0.97). 실행 전에는 놓침이 많을 것으로 예상했는데, 틀렸다.
- **`pca-mcd`의 약점은 fold `29+33->31` 하나에 몰려 있다.** 오경보가 18/31이다. 나머지 두 fold는 오경보가 5와 1로, `pca-adaptive`와 비슷하거나 더 적다. 회차 31에서 정상 상태가 기준과 다르게 움직이는데, 고정된 한계가 이를 따라가지 못하는 것으로 보인다. `pca-adaptive`는 창을 갱신해서 이를 따라간다.
- **`pca-mcd`는 빠르다.** p95가 1.1 ms로, `pca-adaptive` 상한(43~84 ms)보다 수십 배 빠르다.
- **`abod`는 fault를 다 잡지만, 오경보가 61%다.** 정상 웨이퍼 약 70장에서 fast ABOD의 이웃 5개로는 정상 변동을 좁게 본다.
- **놓친 fault는 서로 겹친다.** 규칙을 통과한 후보가 놓친 것은 모두 같은 `RF -12` 1건이다. 그리고 놓친 것이 없는 후보가 셋이다. 그래서 H08(앙상블)로 recall을 올릴 여지는 거의 없다. 앙상블의 쓸모는 오경보를 줄이는 쪽이다. 예를 들어 `pca-adaptive`와 `pca-mcd`는 오경보가 많은 fold가 서로 다르다(31 대 33).

## 판정

**기각.**
- `pca-mcd`의 agent 호출률(32%)은 비교 대상 `pca-adaptive+run-centered`(18%)보다 14%p 높다. "1%p 이상 낮을 것"을 만족하지 못한다.
- `abod`의 호출률은 68%다.

다만 `pca-mcd`는 규칙을 통과한 후보 중 호출률 2위다. 지연까지 보면 가장 균형이 좋은 대안이므로, 다음 가설(한계 설정, 앙상블)의 후보로 남긴다.

## 추가 실행: Feature Bagging

판정 기준은 위 "무엇이 답인가"를 그대로 쓴다(첫 실행 전에 고정한 기준).

- 실행: `python scripts/benchmark_detectors.py --preprocess run-centered --detectors fbagging-lof --wandb --hypothesis H07`

| 후보 | 규칙 | 놓친 fault (3 fold 합계) | 오경보율 | agent 호출률 | 직행 오경보율 | PR-AUC | ROC-AUC | p95 ms |
|---|---|---|---|---|---|---|---|---|
| fbagging-lof | 통과 | 1 (`RF -12`) | 50% | 46% | 2% | 0.98 | 0.98 | 166.23 |
| (참고) lof-default | 통과 | 1 (`RF -12`) | 52% | 48% | 2% | 0.97 | 0.99 | 9.15 |

- **LOF 하나와 거의 같다.** 호출률 차이는 46% 대 48%로 2%p, 약 2장 차이다. 놓친 fault도 같은 `RF -12`다.
- **지연은 약 18배 늘었다.** LOF 10개를 돌리기 때문에 p95가 166 ms다.
- **판정: 기각.** 호출률 46%가 비교 대상 `pca-adaptive+run-centered`(18%)보다 높다.

## 미검증

- `pca-mcd`의 분산 기준(90%)과 MCD `support_fraction`을 바꾸면 fold `29+33->31`의 오경보가 줄어드는지
- `pca-mcd`에 SPE 한계를 함께 두면(T² 대신 강건 T² + SPE) 어떻게 되는지
- `pca-adaptive`와 `pca-mcd`를 합쳤을 때(예: 두 점수가 모두 1을 넘어야 경보) 오경보가 줄면서 recall이 유지되는지
- SOD를 학습 데이터 기준으로 다시 구현하면 어떻게 되는지 (PyOD 구현은 쓸 수 없음)
- Feature Bagging의 기본 탐지기를 LOF 대신 PCA 계열로 바꾸면 어떻게 되는지
