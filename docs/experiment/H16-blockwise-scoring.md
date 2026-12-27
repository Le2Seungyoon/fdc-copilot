# H16: blockwise-scoring

## 질문

센서 블록(EV, OES, RFM)마다 탐지기를 따로 두고 블록 점수를 합치면, H15처럼 특징을 그대로 이어 붙일 때보다 나은가? 특히 OES를 넣어도 놓친 fault가 늘지 않는가?

H15에서 OES를 이어 붙이면 놓친 fault가 8~10건으로 늘었다. `ev+oes`에서 OES 특징이 77%라 점수가 OES 변동에 끌려간 것으로 보았다. 블록마다 자기 한계에 대한 비율로 점수를 내면 블록 크기와 상관없이 블록끼리 같은 눈금에서 비교된다.

블록 점수는 대시보드 근거로도 쓴다. 웨이퍼마다 "어느 센서 그룹이 정상 범위를 벗어났는가"를 보여줄 수 있다.

바꾸는 축은 **블록을 합치는 방식 하나**(이어 붙이기 → 블록별 점수 결합)다. 특징 정의, 웨이퍼, 분할, 전처리는 H15와 같다.

## 조건

- H15와 같다. 123장, `run-centered`, 평가 웨이퍼 108장(정상 88, fault 20).
- 탐지기 `Blockwise`(`fdc_copilot.detect.combine`):
  - 블록마다 기본 탐지기를 따로 학습한다.
  - 블록 점수는 각자 한계에 대한 비율이다. `ratio()`가 있으면 그것을, 없으면 `score()`를 쓴다.
  - 결합 방식은 두 가지다.
    - `gmean`: 블록 점수의 기하평균
    - `max`: 블록 점수 중 최댓값 (어느 블록이든 넘으면 경보)
- 기본 탐지기: 트랙별 현재 최선. `soft-adaptive+mcd`(전체), `soft-mcd+mcdfloor0.3`(확장형).
- 후보 4개: `block-{gmean,max}:{soft-adaptive+mcd, soft-mcd+mcdfloor0.3}`
- 특징 집합 3개: `ev+oes`, `ev+rfm`, `ev+oes+rfm`. `ev` 하나면 블록이 하나라 기본 탐지기와 같으므로 돌리지 않는다.
- 실행:
  ```
  python scripts/benchmark_detectors.py --preprocess run-centered --wafers common \
    --features ev+oes,ev+rfm,ev+oes+rfm \
    --detectors block-gmean:soft-adaptive+mcd,block-max:soft-adaptive+mcd,block-gmean:soft-mcd+mcdfloor0.3,block-max:soft-mcd+mcdfloor0.3 \
    --out benchmark-h16.json --hypothesis H16
  ```

## 무엇이 답인가

실행 전에 고정한다. 기준은 **H15에서 같은 123장으로 잰, 같은 기본 탐지기의 `ev`**다.

| 기본 탐지기 | `ev` 놓친 fault | `ev` agent 호출률 |
|---|---|---|
| soft-adaptive+mcd | 1 | 15.7% |
| soft-mcd+mcdfloor0.3 | 2 | 21.0% |

- **채택:** 어떤 후보 × 특징 집합이 다음을 모두 만족하면 채택한다.
  1. 놓친 fault(3 fold 합계)가 기본 탐지기의 `ev`보다 많지 않다.
  2. agent 호출률(3 fold 평균)이 기본 탐지기의 `ev`보다 3%p 이상 낮다.
  3. 단일값 fold가 없다.
- 여러 개가 통과하면 트랙마다 호출률이 가장 낮은 것을 고른다. 차이가 1%p 안이면 특징 수가 적은 쪽을 고른다.
- 확장형 트랙은 H15의 `soft-mcd+mcdfloor0.3@ev+rfm`(놓친 fault 2, 16.9%)보다도 호출률이 1%p 이상 낮아야 그것을 대체한다.
- **OES 재평가:** OES가 들어간 집합(`ev+oes`, `ev+oes+rfm`) 중 하나라도 조건 1을 만족하면 "블록별 결합으로 OES를 넣어도 탐지가 나빠지지 않는다"로 기록한다. 아니면 "OES는 탐지에 쓰지 않고 근거로만 쓴다"로 기록한다.
- **기각:** 통과한 후보가 없다.
- **해상도:** H15와 같다. 호출률 1장 약 0.9%p, 3%p는 약 3장이다.

## 결과

(실행 후 작성)

## 관찰

## 판정

## 미검증

- 블록 안의 표준화와 탐지기는 그대로다. OES 129채널끼리의 상관(같은 피크를 세 위치에서 봄)은 블록 안의 PCA가 처리한다고 가정한다.
- 블록 가중치는 같게 둔다. 블록 가중치를 학습하지 않는다.
- `max`는 블록이 늘수록 오경보가 늘 수 있다. 블록마다 한계를 따로 보정하지 않는다(다중 비교 보정 없음).
