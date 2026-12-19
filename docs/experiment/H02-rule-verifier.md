# H02: rule-verifier

사전 등록 2026-12-08. 아래 "무엇이 답인가"는 격자 탐색을 돌리기 전에 고정했다.

## 질문

규칙 검증 B(같은 도구를 고정 순서·고정 임계값으로 엮은 것)가 앞단 탐지기만 쓸 때보다 개발 fold의 검증 후 오경보를 줄이는가? fault 놓침은 지키면서.

## 조건

- 앞단 탐지기: `pca-recenter` (다른 회차 기준 + 대상 회차 첫 5장 평균 보정). 개발 fold 합계 오경보 35/60, fault 15/15.
- 검증: `fdc_copilot/verify/rules.py`의 `rule_verify`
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

실행 2026-12-08. wandb group `verify|dev-loro-v1|lam-8d4e40f2` (`front-only`, `trial-001`~`trial-036`, `rule-v1`, 태그 `hypothesis=H02`). 고른 설정은 `configs/rule_b.yaml`에 얼렸다.

고른 설정: `high_score` 6, `recent_n` 10, `drift_rescore` 2.0, `drift_cosine` 0.5, `loop_min` 0.5

| fold | 앞단 오경보 | 검증 후 오경보 | fault 놓침 | Uncertain |
|---|---|---|---|---|
| 31→29 | 5/29 | 0/29 | 1/9 (TCP +10) | 0 |
| 29→31 | 30/31 | 11/31 | 0/6 | 0 |
| **합계** | **35/60 (58%)** | **11/60 (18%)** | **1/15** | 0 |

- 최종 Recall 14/15. 원인 계통(참고): 계통을 낸 fault 5건 중 2건 맞음.
- 종료 레이어: 후보 50건 중 L1 10, L2 25, L3 15.
- 격자 36개 중 놓침 ≤ 1인 것은 24개. 검증 후 오경보는 0.183~0.333 사이다. `drift_rescore` ≥ 1.5에서 `drift_cosine`을 0.0으로 풀면 모두 놓침 2건이었다(방향 조건이 fault를 지킨다).

## 관찰

- **조건 변화를 걸러내는 것은 L2다.** 걸러낸 정상 24장은 모두 L2(최근 10장 중앙값으로 다시 잰 score ≤ 2, 이동 방향 cosine ≥ 0.5)에서 끝났다. 29→31의 정상 30장 중 19장이 여기서 빠졌다.
- **남은 오경보 11장은 모두 29→31이다.** 1장은 앞단 score 7.6으로 L1에서 True가 됐다. 나머지 10장은 L3에서 True가 됐다. 최근 wafer 기준으로 다시 재도 score가 2~3.8로 남았고, 10장 모두 Vat Valve가 상위 3개에 있다(9장은 1위). 서명과 맞은 방식은 이렇다(2026-12-08 최종 리뷰에서 정정).
  - RF 서명 0.667(5장): Vat Valve와 RF Impedance 또는 RF Btm Rfl Pwr가 함께 상위
  - 압력·유량 서명 0.5(3장): Vat Valve 하나만 맞음
  - 압력·유량 서명 1.0(1장): Vat Valve와 Pressure가 함께 상위
  - TCP 서명 0.667(1장): TCP Tuner와 Endpt A
  - 약점은 "Vat Valve 하나로 맞는 것"보다 넓다. RF 서명이 압력·유량 서명과 Vat Valve를 공유해서, 이 회차처럼 Vat Valve가 흔들리면 센서 하나만 더 걸려도 RF 2/3로 0.5를 넘는다. Vat Valve 하나만 막는 규칙은 10장 중 3장만 고친다.
- **놓친 fault(TCP +10, 31→29)는 작은 fault다.** 앞단 score 1.5로 겨우 경보가 났고, 최근 wafer 기준으로 다시 재면 0.9로 내려간다. 이동 방향도 최근 wafer와 비슷했다(cosine 0.77). 규칙으로는 조건 변화와 구분하지 못했다.
- 고른 값 중 `drift_rescore` 2.0과 `loop_min` 0.5가 격자의 끝값이다. `high_score` 6과 10은 결과가 똑같아 정렬 순서상 앞의 6이 골라졌다.
- `drift_rescore` 2.0이 끝값이므로, 더 넓히면 오경보가 더 줄 수도 있지만, 놓침과 맞바꿀 가능성이 크다. 이 가설에서는 넓히지 않았다.

## 판정

**채택.** 검증 후 오경보 11/60 ≤ 17/60, 놓침 1건 ≤ 1. 단, 같은 개발 fold로 고르고 평가했으므로 낙관적인 수치다. agent C는 이 `rule-v1`과 같은 후보, 같은 지표로 비교한다.

## 미검증

- 시험 회차(33) 수치. 구성이 모두 얼려진 뒤 B와 C를 함께 연다.
- `recent_n`(10 고정)과 서명 정의를 바꾸는 효과.
- 원인 계통 정확도는 L1에서 끝난 fault에 계통을 내지 않아 표본이 5건뿐이다.
