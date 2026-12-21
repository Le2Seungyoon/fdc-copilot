# H01: adaptive-pca

## 질문

적응형 PCA(`pca-adaptive`, window 40)가 평균 보정(`pca-recenter`)보다 개발 fold에서 오경보를 줄이면서, fault를 놓치지 않는가?

검증 단계 없이 통계만 더 정교하게 하는 길(기준선 A)이 얼마나 가는지 보는 실험이다. agent 검증(C)과 비교하는 기준이 된다.

## 조건

- 분할: 개발 fold 2개 (`31->29`, `29->31`). 시험 회차(33)는 쓰지 않는다.
- 탐지 기준: 기준 회차 정상, 대상 회차 첫 5장은 보정용이고 평가에서 뺀다.
- 관리한계: 99%. PCA는 LOO 점수로, PyOD는 5-fold out-of-fold 점수로 잡는다.
- 비교 대상: `univariate-zscore`(바닥), `pca-static`, `pca-recenter`, `pca-adaptive`, PyOD 5종(`iforest-default`, `ocsvm-default`, `lof-default`, `knn-default`, `ecod-default`)
- 실행: `uv run python scripts/run_detectors.py --detectors all --hypothesis H01 --wandb`
- wandb group: `detect|dev-loro-v1|<data_version>`

## 무엇이 답인가

실행 전에 고정한다 (2026-12-08). 비교 기준값은 `pca-recenter`의 합계 오경보 35/60과 fault 탐지 15/15다(Challenge 재현에서 이미 측정).

- **채택:** 아래 두 조건을 모두 만족하면 채택한다.
  1. `pca-adaptive`의 합계 오경보가 29/60 이하다. 기준값보다 6건(10%p) 이상 적어야 한다.
  2. 합계 놓친 fault가 1건 이하다. 기준값 0건보다 1건 넘게 늘면 안 된다.
- **기각:** 둘 중 하나라도 만족하지 못하면 기각한다.
- **해상도:** 정상 1장은 1.7%p, fault 1건은 6.7%p다. fold별 결과도 따로 적는다. fold마다 정상 수가 29장, 31장뿐이라 fold 하나의 차이는 판정 근거로 쓰지 않는다.
- PyOD 결과는 참고용이다. 이 가설의 판정에는 쓰지 않는다.

## 결과

세팅 필요. 스캐폴딩 단계의 실행은 코드 동작 확인용이며 결과로 쓰지 않는다.

## 관찰

세팅 필요.

## 판정

세팅 필요.

## 미검증

세팅 필요.
