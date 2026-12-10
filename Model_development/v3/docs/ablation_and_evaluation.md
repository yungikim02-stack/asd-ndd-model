# v1과 v3의 GNN 제거 비교

이 실험은 기존 v1 실제 연결 조건의 GNN 메시지 전달 두 층을 제거하고, 같은 질환 분류 문제에서 성능과 세포 표현이 어떻게 바뀌는지 평가한다.

## 1. 바꾸는 부분

v1은 BioBERT 특징을 128차원으로 투영한 뒤, 각 층에서 GG 이웃과 DG 이웃의 정보를 별도 변환해 합산한다. 잔차·GELU·dropout·LayerNorm을 포함한 메시지 전달 블록이 두 개다. v3는 이 두 블록 전체를 제거하고 입력 투영의 출력으로 노드 벡터를 만든다.

```text
v1: text → 입력 투영 → 관계별 이웃 갱신 → 관계별 이웃 갱신 → node vector
v3: text → 입력 투영                                  → node vector
```

입력 투영은 `Linear(768,128) → LayerNorm → GELU`다. 같은 seed로 원 v1을 먼저 초기화하고 해당 모듈을 보존해, 남아 있는 파라미터의 초기값을 일치시킨다. 제거 전 레이어 수 2는 참조 설정이며, v3에서 실행되는 메시지 전달 레이어 수는 0이다.

원 v1 클래스의 특징 복원·attribute alignment·관계 대조학습·frozen prior export를 그대로 사용한다. 연결 목록은 관계 대조학습의 양성 쌍과 알려진 이웃의 false negative 제외에 계속 사용하며, v3 노드 forward에서는 adjacency로 이웃을 합산하지 않는다.

## 2. 유지하는 학습 목표

```text
E1 = 전체 노드 text 특징 cosine 복원
   + 0.1 × gene/disease attribute 대조학습
   + GG 관계 대조학습
   + DG 관계 대조학습

E2 = class-balanced 분류 CE
   + 0.1 × donor supervised contrastive loss
```

E1에는 외부 지식만 사용한다. GG·DG 관계 설명을 반영한 query와 대응 노드 벡터를 대조하며, 개인별 RNA·진단은 사용하지 않는다. 여기서는 v1과 같은 목표를 유지하기 때문에 유전자–유전자 대조학습도 남는다.

E2의 양성은 같은 세포 유형·영역에서 같은 진단을 가진 다른 donor다. 별도 `128→128→64` projection을 사용한다. 분류는 같은 donor/type/region 안의 세포 embedding 평균을 13개 질환 대표 벡터와 학습 가능한 Control 대표 벡터에 비교한다. 질환 대표 벡터 자체는 고정하고 공통 선형 투영과 temperature는 학습한다. v2의 donor→질환 prototype NCE로 바꾸지 않는다.

## 3. 공통 입력과 학습 범위

- 전체 20,610,023 singlet 세포·78,414유전자와 기존 annotation·전역 행 순서를 유지한다.
- 원 train 1,271 / validation 364 / test 185 donor 그룹·14개 진단을 유지한다.
- 동일 BioBERT 특징·GG 183,441개·DG 8,660개·질환 설명·관계 설명을 사용한다.
- E1은 seed 20261126에서 1,000 update, E2는 원 세 seed에서 각각 2,580 update 수행한다.
- E2의 sampler·표준화·학습률·loss 가중치·최대 bag 32세포·full-validation 선택 정책은 v1을 유지한다.
- 모든 train 세포가 매 epoch gradient 학습에 들어가는 방식은 아니다. 같은 bag 추출 정책에서 원 seed를 반복하며 최종 validation/test 그룹 평균은 해당 그룹의 전체 대상 세포를 사용한다.

v1 실제 연결의 저장 결과 3개를 재사용한다. v3는 한 조건만 새로 3회 학습한다. 각 모델의 primary seed 전체 세포 embedding에서 같은 고정 세포 패널을 추출한다.

## 4. 평가와 보고서

주 지표는 185개 test donor 그룹에서 계산한 **14분류 macro OVR AUROC**다. BA·Macro F1·Control recall·혼동행렬·질환 대 Control 조건부 AUROC를 함께 본다. 최종 donor 확률은 donor/type/region별 확률을 같은 가중치로 평균한다.

kNN은 원 16,000개 세포 패널·4,000개 query, cosine k=10·30·50과 같은 donor 이웃 제외 정책을 유지한다. 주 비교는 test query 454개 대 train reference 10,905개이며 세포 유형 안의 donor 평균, 그 다음 유형 동등 평균을 사용한다. UMAP은 모델별 독립 시각화이며 패널 간 좌표·거리를 직접 비교하지 않는다.

세 seed 평균±표준편차와 primary seed의 paired donor 비교를 구분한다. 같은 진단별 donor 재추출을 두 모델에 적용한 1,999회 bootstrap으로 `v3−v1`의 95% 구간을 계산한다. 정답/오답 차이의 exact McNemar 검정은 비교 한 개이며 AUROC 차이의 p값이 아니다.

## 5. 해석 기준

GNN을 제거하면 이웃 메시지 전달 외에도 해당 블록의 파라미터·dropout·정규화가 함께 빠진다. 따라서 결과는 이 GNN 블록을 추가하는 실용적 이득을 평가하며, 파라미터 수를 완전히 맞춘 순수 그래프 효과 검정은 아니다.

새 결과를 보고 기존 test를 다시 평가하는 확장 대조실험이며, 독립적인 확인 cohort 결과는 아니다. 세 seed도 새로운 세 test cohort를 뜻하지 않는다. 출처와 진단의 연관, canonical/source donor가 실제 사람 단위에서 중복되는지 확인되지 않은 부분은 기존 한계로 남는다.

높은 macro AUROC와 낮은 Control recall이 함께 나올 수 있으므로 정상 대조군 성능을 별도로 확인한다. v3에 GNN이 없다는 이유만으로 공식 MAP-KG를 재현했다고 설명하지 않는다. 공식의 다중모달 입력과 gated relation composition까지 동일하게 구현한 비교는 아니다.
