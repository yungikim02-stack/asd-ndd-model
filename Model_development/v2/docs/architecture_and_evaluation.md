# v2 설계와 평가 기준

v2의 질문은 **같은 질환 기반 입력과 대조학습을 쓸 때 Transformer가 MLP보다 유용한가**, 그리고 **실제 질환 memory가 무작위 memory보다 유용한가**다. 모든 새 contrastive loss에 질환이 참여한다.

## 1. 유전자·질환 지식 학습

노드는 유전자 78,414개와 외부 질환 13개다. Gene–gene 183,441개, 직접 사람 유전학 질환–유전자 8,660개 관계를 사용한다. 외부 설명은 고정 BioBERT로 인코딩한 기존 검증 자산을 사용한다.

E1의 목표는 다음 세 항이다.

```text
L_E1 = gene 특징 cosine 복원
     + 0.1 × 질환 그래프 view ↔ 질환 설명 view NCE
     + 질환 query → 관련 유전자 multi-positive NCE
```

첫 항은 재구성이며 contrastive loss가 아니다. 두 contrastive 항의 anchor에는 질환이 포함된다. 알려진 다중 질환–유전자 연결은 후보 안에서 모두 양성으로 처리한다. Gene–gene CL·유전자만의 attribute CL은 평가하지 않는다. 환자의 RNA나 진단 라벨은 E1에 넣지 않는다.

## 2. 모든 유전자를 유지하는 발현 근거

고정 E1 gene 벡터를 `H_g`, 질환 벡터를 `P_d`, 세포의 발현 가중치를 `x_cg=log1p(count_cg×10000/library_c)`라고 둔다.

```text
a_dg = exp(cos(P_d,H_g)/0.1 - max_g cos(P_d,H_g)/0.1)

global_c    = Σ_g x_cg H_g / Σ_g x_cg
evidence_cd = Σ_g x_cg a_dg H_g / Σ_g x_cg a_dg
```

질환별 상수 이동은 분자·분모에서 상쇄된다. 이는 고정된 질환 query의 knowledge score에 log-expression 가중치를 더한 attention 요약과 같다. 모든 78,414개 유전자에 대해 계산하며, count가 0인 항은 가중치가 0이다.

Global 1개와 질환별 13개, 총 14×128=1,792개 float32 값을 세포마다 저장한다. 약 147.7GB의 캐시는 세 조건이 공유한다. 정규화 분모는 세포·질환마다 계산한다. 이후 표준화 통계는 train donor에만 질량을 주고 동일 donor·type·region 균형 정책으로 계산한다.

이 단계는 **고정된 gene attention pooling**이다. 2,061만 세포에서 학습 가능한 78,414×78,414 self-attention을 계산하거나 원 MAP의 약물 token을 그대로 질환명으로 바꾼 모델은 아니다.

## 3. 결합과 질환 감독학습

입력은 발현 근거 14개, 질환 13개+정상 memory 14개, 공통 CELL 1개의 29개 토큰이다. Token 종류와 질환 slot을 구분한다. 정답에 따라 memory를 선택하지 않는다.

- MLP는 같은 토큰을 flatten해 결합한다.
- Transformer는 2층·4 heads·128차원·FFN 512를 사용한다.
- 무작위 memory 조건은 독립 고정 RNG로 만든 벡터를 입력에만 사용한다. 실제/무작위 memory의 L2 스케일과 학습 초기값을 맞춘다.

CELL 출력 128차원은 donor/type/region bag 안에서 평균한다. 분류 CE와 질환 NCE는 별도 head다.

```text
L_E2 = class-balanced clinical CE
     + 0.1 × NCE(projection(donor CELL), 실제 질환/정상 anchors)
```

정상 memory와 정상 NCE anchor는 동일한 trainable parameter다. 실제 질환 13개는 고정 E1 벡터다. 무작위 입력 조건도 NCE에는 실제 질환을 쓴다. 이 NCE는 표준 cosine-logit cross entropy이며 별도의 수학적 신규성을 주장하지 않는다. 개인별 진단 `y`는 loss의 정답으로만 사용한다.

## 4. 학습 예산과 디스크 처리

E1 한 번 1,000 update, E2 세 조건×세 seed의 9회 각 2,580 update다. Early stopping은 하지 않는다. 같은 seed에서는 같은 donor·세포 schedule과 초기값을 적용한다.

한 seed에서 예정된 train 행은 중복 제거 전에 최대 2,311,680개, float32 payload 약 16.57GB다. 전역 master row를 유지한 채 정렬해 RAM에 읽고 세 조건이 재사용한다. Validation panel도 같은 행을 공유한다.

Checkpoint는 validation donor/type/region당 최대 128세포인 고정 panel의 macro donor/class CE로 고른다. 이 panel 추출에는 진단값을 쓰지 않는다. 최종 validation/test와 primary seed 전체 세포 export에서는 대상 세포를 전부 사용한다. 따라서 전체 dataset을 보존하면서 학습·선택에는 사전에 고정한 bag·panel 정책을 적용한 실험이다.

## 5. 사전 고정한 비교

| 비교 | 질문 |
|---|---|
| 실제 memory Transformer − MLP | 유사한 파라미터 수와 같은 입력·loss에서 결합 구조가 기여하는가 |
| 실제 memory Transformer − 무작위 memory Transformer | 공통 발현 근거와 실제 질환 NCE 위에 입력 memory의 지식이 기여하는가 |

주 지표는 14분류 donor macro OVR AUROC다. BA·Macro F1·Control recall도 함께 본다. Cell type kNN은 primary seed의 label-free CELL 공간에서 계산한다. 원래 16,000개 패널·4,000개 query와 같은 donor 제외 정책, cosine k=10·30·50을 유지한다. 주 k=30은 test query 454개 / train reference 10,905개에서 유형 안의 donor 평균을 낸 뒤 유형을 동등 평균한다.

Primary seed에서 두 비교에 공통 진단별 donor bootstrap 1,999회를 사용한다. 개별 95% 구간이며 동시 보정은 하지 않는다. 정답/오답 차이의 exact McNemar 두 검정에는 BH-FDR을 적용한다. 이 p값은 AUROC 차이 검정이 아니다.

기존 v1 실제 연결 모델의 세 결과도 함께 표시하지만, 목표·입력·분류 head·validation 선택 정책이 달라 동일 구조의 causal control로 해석하지 않는다. 기존 test를 이미 확인한 뒤의 확장 실험이며 독립 cohort에서 확인한 결과는 아니다.
