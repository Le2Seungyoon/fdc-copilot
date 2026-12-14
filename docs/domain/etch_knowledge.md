# 식각 공정 지식 (agent 지식의 원천)

> **이 문서의 해석은 가설이다.** 센서 의미는 TCP 플라즈마 식각 장비에 대한 일반 지식이다. 보상 루프는 이 데이터에서 본 반응 패턴으로 세운 가설이다. 수치 근거는 [개발 회차 fault 반응 분석](../analysis/fault_responses_dev.md)(`uv run python scripts/fault_responses.py`로 다시 만든다)에서 인용한다.
>
> **agent가 읽는 문서다.** 개별 wafer 이름과 wafer별 결과는 쓰지 않는다. 계통별 횟수는 개발 회차(29·31) fault 15건으로 센 값이다. 시험 회차(33) fault는 횟수에 쓰지 않았다. 평가 fault로 만든 지식은 평가 점수를 부풀린다.
>
> **공개해 둘 점:** 이 문서의 가설과 절 구성(특히 §2.3 "RF는 서명이 뚜렷하지 않다")은 2026-12-08 분할을 정하기 전에, 시험 회차를 포함한 21건을 모두 보고 처음 썼다. 분할 뒤에 횟수만 개발 회차로 다시 셌다. 개발 회차만으로도 같은 결론이 나오지만(RF 3건 중 Vat Valve·Pressure 각 2건), 시험 결과를 보고할 때 이 점을 함께 적는다.

장비: LAM 9600 TCP metal etcher, 주 식각 step 4·5. fault는 설정값을 일부러 바꾼 실험 fault다.

## 1. 센서 19개

| 센서 | 무엇을 재나 | 성격 |
|---|---|---|
| BCl3 Flow | BCl3 식각 가스 유량 (MFC) | 제어 대상 (설정값 추종) |
| Cl2 Flow | Cl2 식각 가스 유량 (MFC) | 제어 대상 |
| Pressure | 챔버 압력 | 제어 대상. Vat Valve로 맞춘다 |
| Vat Valve | 배기 쪽 스로틀 밸브 위치 | 압력 제어기의 조작량 |
| He Press | wafer 뒷면 냉각용 He 압력 (chuck) | 제어 대상 |
| TCP Top Pwr | 상부 코일(TCP) 소스 전력. 플라즈마 밀도를 정한다 | 제어 대상 |
| TCP Rfl Pwr | TCP 반사 전력 | 측정값. 정합 상태 |
| TCP Tuner, TCP Load | TCP 정합기의 가변 커패시터 위치 | 정합기의 조작량 |
| TCP Phase Err, TCP Impedance | TCP 쪽 위상 오차, 임피던스 | 측정값 |
| RF Btm Pwr | 하부 전극 바이어스 RF 전력. 이온 에너지를 정한다 | 제어 대상 |
| RF Pwr | 바이어스 쪽 전달 전력 | 측정값 |
| RF Btm Rfl Pwr | 바이어스 반사 전력 | 측정값. 정합 상태 |
| RF Tuner, RF Load | 바이어스 정합기의 가변 커패시터 위치 | 정합기의 조작량 |
| RF Phase Err, RF Impedance | 바이어스 쪽 위상 오차, 임피던스 | 측정값 |
| Endpt A | 광방출(OES) endpoint 신호 채널 A. 플라즈마 화학과 식각 생성물을 반영한다 | 측정값 |

제어 대상 변수는 설정값을 바꾸면 그 값으로 따라가지만, 정상 변동에 비해 이동폭이 작으면 기여도 순위가 낮게 나온다. 반대로 제어기의 **조작량**(Vat Valve, 정합기 커패시터)과 **플라즈마 측정값**(Endpt A, 임피던스)은 크게 움직인다. 그래서 바꾼 변수가 abs z 기준 1위인 fault는 개발 fault 15건 중 2건(He Chuck, BCl3 −5)뿐이다.

## 2. 보상 루프 가설

### 2.1 압력 제어 루프: 유량·압력 → Vat Valve, Pressure

- **무엇을 바꾸면:** Cl2·BCl3 유량, 또는 압력 설정값
- **무엇이 움직이나:** 압력 제어기가 Vat Valve를 열고 닫아 압력을 맞춘다. Vat Valve 위치와 Pressure가 함께 벗어난다.
- **근거 (abs z 상위 3개에 나온 횟수):**
  - 압력 fault 3건: Vat Valve 3/3, Pressure 3/3 (RF Load도 3/3)
  - Cl2 fault 2건: Vat Valve 2/2, Pressure 2/2
  - BCl3 fault 2건: Pressure 2/2, Vat Valve 2/2
- **판정에 쓰는 법:** Vat Valve와 Pressure가 함께 1~2위면 가스 유량 또는 압력 계통을 의심한다. 유량 fault(Cl2, BCl3)는 RF Load가 상위에 거의 없고(4건 중 1건), 압력 fault는 RF Load가 3건 모두 상위에 있다. 유량과 압력을 가르는 단서가 될 수 있지만, RF Load는 다른 계통에서도 자주 반응하므로 확신도가 낮은 단서다.

### 2.2 TCP 정합: TCP 전력 → RF Load, Endpt A, TCP Tuner

- **무엇을 바꾸면:** TCP Top Pwr(소스 전력)
- **무엇이 움직이나:** 플라즈마 밀도가 바뀌어 광방출(Endpt A)이 변한다. 플라즈마 임피던스가 바뀌어 TCP 정합기(TCP Tuner, TCP Load)와 바이어스 쪽 정합기(RF Load)도 움직인다.
- **근거:** TCP fault 4건에서 Endpt A 4/4, RF Load 4/4, TCP Tuner 3/4, TCP Load 1/4. 바꾼 변수 TCP Top Pwr의 순위는 9~14위다.
- **판정에 쓰는 법:** Endpt A와 TCP 정합기 변수가 함께 움직이면 TCP 소스 전력 계통을 의심한다.

### 2.3 바이어스 RF: 서명이 뚜렷하지 않다

- **무엇을 바꾸면:** RF Btm Pwr(바이어스 전력)
- **무엇이 움직이나 (관찰):** RF Load가 반응하지만, Pressure와 Vat Valve도 비슷하게 반응한다.
- **근거:** RF fault 3건에서 Vat Valve 2/3, RF Load 2/3, Pressure 2/3, RF Impedance 1/3.
- **판정에 쓰는 법:** RF 계통은 압력·유량 계통과 겹친다. Vat Valve·Pressure 반응에 RF Load나 RF Impedance가 함께 보이면 RF 가능성을 함께 올리고, 하나로 가리기 어려우면 Uncertain으로 남긴다.

### 2.4 He 냉각: 보상되지 않는다

- He Chuck fault 1건에서 He Press 자체가 1위였다. 뒷면 He는 다른 제어기가 보상하지 않는 것으로 보인다. He Press가 직접 벗어나면 그대로 원인으로 볼 수 있다.

## 3. 회차 조건 변화의 신호

회차는 몇 주 간격으로 돌았다. 회차마다 정상 wafer의 평균이 다르다 (step 4 평균, 개발 회차만).

| 회차 | Endpt A | Pressure | TCP Load |
|---|---|---|---|
| 29 | 1550 | 1189 | 27832 |
| 31 | 2550 | 1192 | 27794 |

- Endpt A는 회차 사이에 1.6배 넘게 차이가 난다(OES 창 오염, 챔버 상태 변화로 추정). 평균뿐 아니라 변수 사이의 관계도 회차마다 달라질 수 있다.
- **조건 변화와 fault를 가르는 법:** 같은 회차의 최근 wafer들이 **같은 방향으로 함께** 이동했으면 조건 변화(False 쪽)다. 최근 wafer는 기준 근처에 있는데 이 wafer만 벗어났고, 그 반응이 §2의 보상 루프 하나와 맞으면 fault(True 쪽)다.
- 최근 wafer 비교에는 라벨과 앞서 내린 판정을 쓰지 않는다.
