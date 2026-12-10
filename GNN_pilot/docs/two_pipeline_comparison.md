# P1·P2 독립 설계도 안내

최종 재검토: 2026-11-12. 상태: **양 singlet 자료에서 252/252개 실행의 학습·평가·C3/C4 완료.** [실행 명세](execution_20261111.md)의 실제 범위·설정이 기준이며 최종 결과를 연결했다.

기존 통합 명세를 두 개의 독립 설계도로 분리했다.
실행 상세는 아래 각 문서가 기준이며, 이 문서는 두 파이프라인의 범위를 설명한다.

| 구분 | [P1 · 기존 loss](p1_native_loss.md) | [P2 · 진단 공통 loss](p2_diagnosis_loss.md) |
|---|---|---|
| 주질문 | 기존 학습 목표에서 어떤 GNN 방법이 좋은가? | 같은 진단 목표에서 어떤 GNN encoder가 좋은가? |
| 주비교 | scNET·scGNN 2.0·scGAE·CGCompass | 같은 네 모델에서 차용한 encoder |
| Encoder 진단 학습 | 없음 | 훈련 donor 진단만 사용 |
| 학습 목표 | 모델별 공식 native loss | Donor-balanced BCE + logit ranking |
| 반복·graph 처리 | Native stage·pruning·갱신을 명시한 예산 제한 변형 | 초기 topology 고정, Tensor encoder+head 학습 |
| 후단 주평가 | 유형별 별도 frozen scaler+logistic probe | 동일한 frozen probe; head 점수 저장, 별도 head AUROC 미산출 |
| 입력 민감도 | 독립 문서의 C3·C4 | 독립 문서의 C3·C4 |
| 결과 | P1 네 모델 비교표 | P2 네 encoder 비교표 |
| 전용 작업 폴더 | `GNN_pilot/P1/` | `GNN_pilot/P2/` |
| 설정 | `GNN_pilot/P1/configs/p1_native_loss_v1.yaml` | `GNN_pilot/P2/configs/p2_diagnosis_loss_v1.yaml` |
| 구현 | `GNN_pilot/P1/src/gnn_p1/` | `GNN_pilot/P2/src/gnn_p2/` |
| 실행 진입점 | `GNN_pilot/P1/scripts/` | `GNN_pilot/P2/scripts/` |
| 결과 폴더 | `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/` | `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/` |

**각 pipeline 안의 네 모델 비교가 중심이다.**
P1–P2 점수 변화에는 label 사용·목표·일부 학습 절차·graph의 차이가 포함된다.
이를 loss 하나만 바꾼 인과 효과로 해석하지 않는다.
P2는 원논문 전체 방법을 같은 loss로 실행한 것과 구분되는 encoder 차용 조건이다.

## 공통으로 유지하는 것

- Velmeshev singlet PFC 세 유형: 12,608세포·21 donor, 기존 주 3-fold.
- Perez singlet 150 DIV 세 유형: 10,148세포·6 line, 9개 LPO. 두 자료는 각각 학습한다.
- 총 optimizer update 3,000회와 3개 학습 seed.
- 같은 raw-count 원본, 적격 cell ID, donor 단위 집계, 주 AUROC·C3·C4의 의미.
- 원본·고정 checkpoint·완료 stage·label 접근·입력 지원·재입력 가능성의 기록.

세부 입력 변환·graph·최적화 변수는 각 문서에서 따로 정의한다.
P1에서 학습한 graph나 checkpoint를 P2에 제공하지 않는다.
각 모델의 native prior와 latent 차원이 같다고 가정하지 않는다.

## 첫 비교와 새 donor 검증

첫 비교는 **전체 cohort 발현을 이용한 transductive diagnosis-label holdout**이다.
평가 donor의 label은 loss·probe fitting에서 가리고 평가에 사용하며, 그 발현은 graph·encoder에 참여한다. 이 자료의 점수로 모델을 선정하면 후속 독립 검증이 필요하다.
C3/C4의 centroid·질환 축에 쓰는 행을 훈련 donor로 제한해도 이 조건부 성격은 달라지지 않는다.

후속 새 donor 평가에서는 평가 발현도 fitting에서 제외한다.
Node 수에 의존하는 구현은 adapter를 검증하고 별도 결과로 보고한다.
첫 비교와 새 donor 결과를 한 순위로 합치지 않는다.

## 실행 규모

주 GNN 네 모델의 encoder fit은 P1 24개, P2 144개로 총168개다.
P1은 자료·모델·seed별 label-free encoder를 fold 사이에서 공유한다.
P2는 각 fold/LPO에서 진단 mask를 바꿔 새로 학습한다.
GCN·MLP 기준선 84개를 더해 총252개 neural fit이며 별도로 양 자료의 PCA50 참조를 계산한다.
학습만 끝난 조건은 완료로 세지 않고 공통 평가·C3/C4까지 통과해야 한다.
정식 shuffled-label 재학습 순열은 이번 실행에 포함하지 않으며 p/q를 산출하지 않는다.
현재 완료 수·오류·산출물은 [실행 기록](execution_20261111.md)에서 확인한다.

[B안 전체 안내](training_allowed.md) · [P1 설계](p1_native_loss.md) · [P2 설계](p2_diagnosis_loss.md)
