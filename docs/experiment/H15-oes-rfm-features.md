# H15: oes-rfm-features

## 질문

EV 요약 특징에 OES·RFM 요약 특징을 더하면, 놓친 fault를 늘리지 않고 agent 호출률을 낮출 수 있는가?

같은 데이터셋에는 EV(`MACHINE_Data.mat`) 외에 OES(`OES_DATA.mat`)와 RFM(`RFM_DATA.mat`)이 있다. 지금까지는 EV만 썼다. OES는 플라즈마 화학(식각 생성물, 가스 해리)을, RFM은 RF 정합과 고조파를 직접 본다. EV에서 약하게 보이는 fault(He Chuck, Cl2 ±5 등)가 다른 센서 그룹에서 더 크게 드러날 수 있다.

바꾸는 축은 **특징 집합 하나**다. 탐지기, 분할, 전처리, 한계 분위수, 라우팅 기준은 그대로 둔다.

## 조건

- 웨이퍼: 세 파일에 모두 있는 123장(정상 103, fault 20). EV 129장에서 다음을 뺐다.
  - OES에 없음: l2916(`RF -12`), l3306, l3325
  - RFM에 없음: l2902, l2919
  - 기존 제외: l3125(EV 3샘플)
- 분할: `loro3-v1`과 같은 규칙. 대상 회차의 첫 정상 5장은 보정용이다. 평가 웨이퍼는 108장(정상 88, fault 20)이다. 웨이퍼가 빠져서 회차 29의 보정 웨이퍼 구성이 EV 129장 기준과 다르다.
- 특징 집합 4개. EV 블록은 항상 맨 앞이다(`fdc_copilot.data.features`).

  | 집합 | 구성 | 특징 수 |
  |---|---|---|
  | `ev` | EV 19센서 × step 4·5 × 평균·표준편차 | 76 |
  | `ev+oes` | + OES 129채널 × 전체 구간 평균·표준편차 | 334 |
  | `ev+rfm` | + RFM 70채널 × 전체 구간 평균·표준편차 | 216 |
  | `ev+oes+rfm` | 전부 | 474 |

  OES에는 시간 축이 없어서 step으로 나누지 않고 전체 구간을 요약한다. RFM도 같은 방식으로 맞춘다.
- 전처리: `run-centered`(H05 채택).
- 판정 대상 탐지기: 트랙별 현재 최선.
  - 전체 트랙: `soft-adaptive+mcd`
  - 확장형 트랙: `soft-mcd+mcdfloor0.3`
- 참고용(판정 없음): `univariate-zscore`(바닥), `pca-adaptive`, `pca-mcd`.
- 실행:
  ```
  python scripts/benchmark_detectors.py --preprocess run-centered --wafers common \
    --features ev,ev+oes,ev+rfm,ev+oes+rfm \
    --detectors soft-adaptive+mcd,soft-mcd+mcdfloor0.3,univariate-zscore,pca-adaptive,pca-mcd \
    --out benchmark-h15.json --hypothesis H15
  ```
- run 이름: `<탐지기>+run-centered@<특징 집합>`. 결과는 `results/detect/loro3-v1/benchmark-h15.json`.

## 무엇이 답인가

실행 전에 고정한다. 비교 기준은 **같은 123장에서 잰 `ev`**다. EV 129장 기준 리더보드 값과 직접 비교하지 않는다.

- **채택:** 판정 대상 탐지기 중 하나라도, 어떤 특징 집합 X가 다음을 모두 만족하면 X를 채택한다.
  1. 놓친 fault(3 fold 합계)가 같은 탐지기의 `ev`보다 많지 않다.
  2. agent 호출률(3 fold 평균)이 같은 탐지기의 `ev`보다 **3%p 이상** 낮다.
  3. 단일값 fold가 없다.
- 여러 집합이 통과하면 호출률이 가장 낮은 것을 고른다. 차이가 1%p 안이면 특징 수가 적은 쪽을 고른다.
- **기각:** 두 탐지기 모두에서 통과하는 집합이 없다.
- **해상도:** fold당 평가 웨이퍼는 35~37장이다. 호출률 1장은 fold 평균으로 약 0.9%p, 3%p는 약 3장이다. fault 1건은 fold의 fault 수(6~8건)에 따라 recall 12~17%p다.

## 결과

123장, `run-centered`. 호출률·오경보율·PR-AUC는 3 fold 평균이고, 놓친 fault는 3 fold 합계다.

**판정 대상**

| 탐지기 | 특징 집합 | 놓친 fault | agent 호출률 | 오경보율 | PR-AUC | 규칙 |
|---|---|---|---|---|---|---|
| soft-adaptive+mcd | ev (기준) | 1 (He Chuck) | 15.7% | 5.5% | 0.99 | — |
| | ev+oes | 10 | 9.3% | 6.0% | 0.78 | 탈락 (놓침 증가) |
| | ev+rfm | 1 (He Chuck) | 42.0% | 45.1% | 0.95 | 탈락 (호출 증가) |
| | ev+oes+rfm | 3 (He Chuck, Cl2 +5, RF -12) | 8.4% | 4.8% | 0.94 | 탈락 (놓침 증가) |
| soft-mcd+mcdfloor0.3 | ev (기준) | 2 (Cl2 -5, He Chuck) | 21.0% | 14.0% | 0.95 | — |
| | ev+oes | 8 | 29.2% | 26.9% | 0.67 | 탈락 |
| | **ev+rfm** | **2 (TCP +10, He Chuck)** | **16.9%** | 10.8% | 0.95 | **통과 (−4.1%p)** |
| | ev+oes+rfm | 5 | 23.6% | 21.7% | 0.93 | 탈락 |

**fold별: `soft-mcd+mcdfloor0.3` ev → ev+rfm**

| fold | 오경보 | 잡은 fault | agent 호출 |
|---|---|---|---|
| 31+33→29 | 0 → 7 / 27 | 6 → 6 / 8 | 3 → 11 |
| 29+33→31 | 13 → 2 / 31 | 6 → 6 / 6 | 14 → 3 |
| 29+31→33 | 0 → 0 / 30 | 6 → 6 / 6 | 6 → 4 |

**참고용** (판정 없음): `pca-mcd`는 ev+rfm에서 놓친 fault 2 → 1, 호출 16% → 20%다. `univariate-zscore`는 ev+rfm에서 놓친 fault 0이지만 호출률이 60%다. OES를 넣으면 다섯 탐지기 모두 PR-AUC가 떨어졌다(0.94~0.99 → 0.67~0.83).

## 관찰

- **OES를 그대로 붙이면 탐지가 크게 나빠진다.** `ev+oes`에서 OES 특징이 334개 중 258개(77%)라, 특징별로 표준화하면 거리가 OES 변동에 끌려간다. fault가 바꾼 EV 변수의 신호가 묻힌다. 미검증에 적어 둔 블록 크기 불균형이 실제로 나타났다.
- **ev+oes+rfm은 호출률을 절반으로 줄이지만 fault를 더 놓친다.** `soft-adaptive+mcd`에서 호출률 15.7% → 8.4%, 놓친 fault 1 → 3이다. 한계가 넓어진 효과로 보인다.
- **ev+rfm의 통과는 fold마다 엇갈린다.** 회차 31 fold에서 오경보가 13 → 2로 크게 줄었고, 회차 29 fold에서는 0 → 7로 늘었다. 놓친 fault도 `Cl2 -5`에서 `TCP +10`으로 바뀌었다. 평균 4.1%p는 규칙(3%p)을 넘지만, 약 4장 차이라 해상도에 가깝다.
- **He Chuck은 어떤 조합에서도 판정 대상 탐지기가 놓친다.** 뒷면 He 압력 변화가 OES·RFM에도 크게 드러나지 않는 것으로 보인다.

## 판정

**규칙상 채택: 확장형 트랙에서 `ev+rfm`.** `soft-mcd+mcdfloor0.3+run-centered@ev+rfm`이 같은 123장의 `ev`보다 놓친 fault는 같고 agent 호출률이 4.1%p 낮다.

- 전체 트랙(`soft-adaptive+mcd`)에서는 통과한 집합이 없어 `ev`를 유지한다.
- OES는 이번 방식(전체 구간 요약을 그대로 연결)으로는 기각이다.
- 개선이 fold마다 엇갈리므로 이 채택은 약하다. 리더보드 트랙 표(EV 129장 기준)는 웨이퍼 집합이 달라 바꾸지 않는다.

## 미검증

- **블록 크기 불균형.** 특징마다 표준화하므로, 특징 수가 많은 OES 블록이 거리 기반 점수를 주도할 수 있다. 블록별 가중치나 블록별 PCA 축소는 이번에 바꾸지 않았다. 관찰대로라면 OES 기각의 주원인이므로 다음 가설 후보다.
- **OES·RFM을 step으로 나누지 않음.** RFM은 3.13초 간격 시간 열이 있어 step으로 나눌 수 있지만, OES와 맞추려고 전체 구간 요약만 썼다.
- **`RF -12`(l2916) 빠짐.** EV만으로 잡기 어려웠던 fault 하나가 평가에서 빠졌다. 같은 종류의 l3320은 남아 있다.
- **agent와 검증기는 그대로.** 근거 도구(`top_deviations` 등)는 EV만 본다. OES·RFM을 근거 레이어로 넣는 것은 별도 가설로 한다.
- **wandb에 기록하지 않음.** 이번 실행은 로컬 JSON(`benchmark-h15.json`)에만 남겼다.

- **블록 크기 불균형.** 특징마다 표준화하므로, 특징 수가 많은 OES 블록이 거리 기반 점수를 주도할 수 있다. 블록별 가중치나 블록별 PCA 축소는 이번에 바꾸지 않는다.
- **OES·RFM을 step으로 나누지 않음.** RFM은 3.13초 간격 시간 열이 있어 step으로 나눌 수 있지만, OES와 맞추려고 전체 구간 요약만 쓴다.
- **`RF -12`(l2916) 빠짐.** EV만으로 잡기 어려웠던 fault 하나가 평가에서 빠진다. 같은 종류의 l3320은 남아 있다.
- **agent와 검증기는 그대로.** 근거 도구(`top_deviations` 등)는 EV만 본다. OES·RFM을 근거 레이어로 넣는 것은 채택 후 별도 가설로 한다.
