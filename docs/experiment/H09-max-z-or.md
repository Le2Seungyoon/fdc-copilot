# H09: max-z-or

## 질문

T²/SPE 계열 점수에 "가장 큰 단일 특징 |z|" 기준을 OR로 더하면, 놓친 fault가 줄어드는가? 그 대가로 오경보는 얼마나 느는가?

[오류 분석](../analysis/detector_errors.md)에서 다음을 확인했다.
- 회차 29에서 놓친 fault들은 특징 한두 개가 |z| 5~7로 뚜렷하게 벗어나 있다.
- 그런데 76개 특징을 합친 T²/SPE에서는 이 편차가 묻혀 점수가 1을 넘지 못한다.

바꾸는 축은 **경보 결합 방식 하나**다. 점수 = max(기존 탐지기 점수, `univariate-zscore` 점수)로 둔다. 각 점수는 자기 한계 대비 비율이라 1이 같은 의미다. 전처리는 `run-centered`이고, 나머지는 H04와 같다.

## 조건

- 분할 `loro3-v1`, 평가 웨이퍼 113장(정상 92, fault 21), 전처리 `run-centered`.
- 대상: `pca-recenter|maxz`, `pca-adaptive|maxz`, `pca-mcd|maxz`.
- `univariate-zscore`는 기본값을 그대로 쓴다. 중심은 보정 웨이퍼 평균이고, 한계는 기준 웨이퍼 최대 |z|의 99% 분위수다.
- 실행: `python scripts/benchmark_detectors.py --preprocess run-centered --detectors pca-recenter|maxz,pca-adaptive|maxz,pca-mcd|maxz --wandb --hypothesis H09 --merge`

## 무엇이 답인가

실행 전에 고정한다 (2026-12-11).

- **비교 대상:** `pca-adaptive+run-centered`. 놓친 fault 0, agent 호출률 18%.
- **채택:** H04 규칙을 통과하고, agent 호출률이 비교 대상보다 1%p 이상 낮은 변형이 있으면 채택한다. 1%p 안쪽이면 지연 p95가 낮은 쪽이다.
- **함께 기록할 것 (판정과 무관):** 결합 전 탐지기와 비교한 놓친 fault 수와 오경보 수의 변화.
- **해상도:** fault 1건은 4.8%p, 호출률 1장은 평균 약 0.9%p다.
- **예상 (실행 전):** 채택은 어렵다고 본다.
  - OR 결합은 경보를 늘리기만 하므로 호출률이 오른다. `univariate-zscore+run-centered` 혼자서도 오경보가 34%다.
  - `pca-adaptive`는 이미 놓친 fault가 0이라, 결합해도 이득은 없고 비용만 생긴다.
  - `pca-recenter`는 놓친 fault 3건 중 일부를 되찾지만, 호출률이 40%보다 오를 것이다.

## 결과

값은 3 fold 평균이다. 놓친 fault만 3 fold 합계다. 전처리는 모두 `run-centered`다.

| 후보 | 규칙 | 놓친 fault | 오경보율 | agent 호출률 | PR-AUC | p95 ms |
|---|---|---|---|---|---|---|
| pca-recenter (결합 전) | 탈락 | 3 (RF -12, Cl2 -5, He) | 42% | 40% | 0.98 | 0.05 |
| pca-recenter\|maxz | 탈락 | 2 (RF -12, Cl2 -5) | 43% | 42% | 0.98 | 0.05 |
| pca-adaptive (결합 전) | 통과 | 0 | 7% | 18% | 0.97 | 43–84 |
| pca-adaptive\|maxz | 통과 | 0 | 36% | 41% | 0.98 | 76 |
| pca-mcd (결합 전) | 통과 | 0 | 26% | 32% | 0.97 | 1.1 |
| pca-mcd\|maxz | 통과 | 0 | 44% | 46% | 0.94 | 2.6 |

회차별 오경보는 다음과 같다(29 / 31 / 33).

| 후보 | 결합 전 | 결합 후 |
|---|---|---|
| pca-recenter | 1 / 23 / 15 | 1 / 24 / 15 |
| pca-adaptive | 0 / 0 / 7 | 0 / 24 / 10 |
| pca-mcd | 5 / 18 / 1 | 5 / 27 / 9 |

## 관찰

- **놓친 fault는 거의 되찾지 못했다.** `pca-recenter`가 `He Chuck` 1건만 되찾았다. `RF -12`(l2916)와 `Cl2 -5`(l2939)는 단일 특징 |z|가 5.5 근처인데, `univariate-zscore` 한계(기준 최대 |z|의 99% 분위수)가 그보다 높다. 기준 회차 31·33에서 Vat Valve가 오가며 최대 |z| 분포를 키우기 때문으로 보인다.
- **오경보는 크게 늘었다.** 특히 `pca-adaptive`의 회차 31 오경보가 0에서 24로 늘었다. `univariate-zscore`는 창을 갱신하지 않고 보정 웨이퍼 평균에 고정돼 있어서, `pca-adaptive`가 피하던 Vat Valve 변동과 Endpt A drift를 그대로 경보로 낸다.
- 실행 전 예상대로, OR 결합은 경보를 늘리기만 하고 호출률이 올랐다.

## 판정

**기각.** 통과한 두 변형의 호출률(41%, 46%)이 비교 대상(18%)보다 높다.

## 미검증

- 최대 |z| 쪽에도 창 갱신을 붙이면(`pca-adaptive`와 같은 창을 공유) 회차 31 오경보가 사라지는지
