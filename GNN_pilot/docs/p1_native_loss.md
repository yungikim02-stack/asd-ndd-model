# P1 — 기존 loss로 학습한 네 GNN의 실제 실행 계약

작성·최종 정리: 2026-11-12 · 서버: **d6**  
프로젝트: `/workspace/asd-ndd-model` · 실행: `run_20261111`  
상태: **Velmeshev·Perez의 36/36개 neural fit·표현 평가·C3/C4 완료, 독립 검사 34,559건 통과**

이 문서는 완료된 P1의 입력·학습·평가 조건을 기록한다.
최종 비교 보고서,
Figure·최종 독립 검토,
검증 결과를 함께 확인한다.
과거 제안과 정정 과정은 [실행 이력](execution_20261111.md)에 보존한다.

## 1. 비교 목적과 완료 범위

**모델별 기존 학습 목표를 사용할 때 어떤 GNN 방법이 세포 유형과 질환 상태를 잘 표현하는가?**
scNET·scGNN 2.0·scGAE·CGCompass를 비교하고 GCN AE·MLP AE를 기준선으로 두었다.
두 자료 × 6개 조건 × 3개 seed = **36 fit**이며, 이 중 네 GNN은 24 fit이다.
PCA50은 자료별 단일 fit 참조로서 36개 neural fit에 포함하지 않았다.

이번 P1은 **compact/context 변형 방법 비교**다. Gene panel·context·hidden·stage 예산을 제한했으며,
원논문 전체 모델 크기·전역 graph·대규모 사전학습을 완전히 재현한 조건이 아니다.

P1 encoder 학습 loss에는 진단 label을 사용하지 않았다. 진단은 후단 평가에 사용했다.
모든 trainable GNN·Transformer·AE는 무작위 초기화했으며 CGCompass의 기본 pretrained 경로는 해제했다.
외부 PPI·gene text·TF/염색체 관계 prior는 사용했고 출처와 hash를 보존했다.
[P2](p2_diagnosis_loss.md)는 진단 공통 loss로 학습하는 별도 파이프라인이다. 이 문서는 P2 최종 결과를 다루지 않는다.

## 2. 데이터·panel·정보 접근 범위

| 항목 | Velmeshev | Perez |
|---|---|---|
| 입력 | `Common/data/processed/velmeshev2019_singlets.h5ad` | `Common/data/processed/perez2025_organoid_singlets.h5ad` |
| 주분석 subset | PFC L2/3·L4·L5/6 | 150 DIV L2-3·L4·L5-6 |
| 세포·독립 그룹 | 12,608세포·21 donor: ASD 12/control 9 | 10,148세포·6 line: Dup15q 3/control 3 |
| 평가 분할 | 기존 `seed=20261105` donor 3-fold | 9개 leave-pair-out(LPO) |
| 학습 seed | 20261111·20261112·20261113 | 동일 |

세 유형 각각 그룹당 20세포 이상인 공통 cohort를 사용했다.
원본 `layers["counts"]`, `.X`와 annotation은 보존했다. 원본 singlet 전체 99,634/97,412세포를 모두 분석한 결과는 아니다.
Perez의 반복 LPO·학습 seed·세포 수를 독립 사람 수에 더하지 않는다. 6개 line이 서로 독립인 사람 6명이라는 의미도 아니다.
준비된 실제 입력·분할에 cell ID·gene·fold·manifest를 보존했다.

공통 RNA 값은 원본 전체 library 분모의 CP10K를 log1p한 값이다.
Label-free HVG variance와 사전 지정 C4 표적 8개로 **512-gene 실행 panel**을 정했다.
**CGCompass는 이 panel 중 고정 128 gene+CLS**를 사용했다. 다른 모델의 512개 입력과 실효 gene 수가 같지 않다.
scNET은 context별 gene 표준화, scGAE는 frozen global gene z-score, CGCompass는 51-bin 변환을 추가한다.
scGNN은 공통 logCP10K를 사용하며 공식 기본 raw-log1p 입력과의 차이를 선언했다.

### Context와 graph

- 주분석 세포를 label-free PCA15의 첫 성분 순서로 정렬하고 **256-cell 고정 context**로 나눴다.
  마지막 context는 중복 없는 filler로 채우고 직접 loss·최종 cell 출력에서는 filler를 제외했다.
- scNET·scGAE·GCN의 cell graph는 고정 context 내 PCA15 k25 이웃을 대칭화하고 self-loop를 포함했다.
  scGNN은 같은 context 안에서 stage별 Feature AE 표현으로 kNN graph를 갱신한 뒤 해당 graph stage에서 사용했다.
- CGCompass는 세포별 **gene graph**를 사용한다. 256-cell graph에서 세포 사이 메시지를 전달하는 조건이 아니다.
  고정 TF·공발현·염색체 관계와 gene→CLS 연결을 사용했다.
- PCA15 구성에 사용한 HVG 범위와 모델의 512-gene 값 입력은 구분한다.
  Context 사이의 cell edge를 보존한 전체 전역 graph 재현으로 해석하지 않는다.

### Transductive 평가

각 자료의 **전체 주분석 cohort 발현**으로 표현·gene 선택·graph를 학습했다.
후단 probe의 scaler·질환 분류기, C3 centroid, C4 축·대조 정의에는 해당 fold의 훈련 donor/line 행만 사용했다.
같은 그룹의 세포를 학습·평가 donor로 나누지 않았다.

평가 그룹의 발현도 encoder·graph fitting에 참여한 **transductive / diagnosis-label holdout**이다.
평가 그룹의 발현까지 제외한 새 donor 일반화 점수가 아니다.
두 자료에서 모델을 따로 학습했으므로 Velmeshev 가중치의 Perez 고정 전이 성능도 아니다.

## 3. 실제 모델·loss·readout·optimizer

| 조건 | 활성 학습 목표 | 최종 표현 | Optimizer |
|---|---|---|---|
| scNET | PPI edge 재구성 + 발현 MSE + 재구성 발현의 Pearson/PPI regularizer | Native cell branch, 32차원 | Adam lr1e-4, weight decay1e-5 |
| scGNN 2.0 · GAT | 초기 Feature AE·Graph AE, 두 EM cycle의 cluster AE·Feature AE·Graph AE | 마지막 완료 cycle의 GAT, 32차원 | Feature/cluster Adam lr1e-3, graph Adam lr1e-2 |
| scGAE · representation | expression MSE + 0.4×adjacency MSE | Clustering 전 마지막 linear GAT, 32차원 | TensorFlow Adam lr2e-3 |
| CGCompass | MVG masked MSE + MVC MSE + 10×ECS + DAB batch CE | 마스킹 없는 L2 정규화 CLS, 64차원 | 공식 Uni-Core 0.0.1 preset |

GCN AE·MLP AE는 발현 재구성 MSE의 32차원 기준선이다. PCA50은 같은 cohort·512-gene 입력의 고정 참조다.
모든 조건은 최종 checkpoint를 eval 모드로 다시 추출했다. 마지막 학습 batch의 dropout/cache를 기준 표현으로 쓰지 않았다.
GPU 학습 결과도 CPU canonical embedding을 따로 추출해 주평가와 C3/C4 callback을 CPU로 맞췄다.

### 3.1 scNET·scGNN의 명시적 변형

scNET은 native 세 loss 항을 유지했다. 0분산 Pearson에 정의된 값을 주는 epsilon 안정화를 사용했고,
고정 cell-splitting context를 하나의 전역 pruned graph로 보고하지 않았다.

scGNN은 `graph_AE_use_GAT=True`, 공식 기본 **unfit TRS=0**을 사용했다. LTMG를 새로 fit하지 않았다.
초기 Feature loss는 0.1×sum-MSE, 후기 Feature loss는 sum-MSE, Graph loss는 adjacency BCE,
cluster AE는 native Celltype regularizer와 L1 항이다. Stage별 optimizer를 새로 만들고 Feature weight를 복사하며 Graph AE는 재초기화했다.
Frozen 재입력은 저장된 Feature/cluster decoder 체인과 최종 GAT를 통과한다.

공통 logCP10K 입력·의도한 sparse row-average regularizer·compact clustering controller를 선언된 변형으로 유지했다.
상류 `np.matrix` 곱의 비의도적 dense 동작은 복원하지 않았다. Cycle마다 Louvain k를 다시 구하고 KMeans 전 cap30을 적용했으며,
공식 k_float EWMA·사후 trim controller를 그대로 복제한 조건은 아니다.
원 소스·수치 fixture 감사에 근거를 보존했다.

### 3.2 scGAE 전처리 정정

최종 채택 tag는 **`preprocessing_backend=scgae_global_zscore_v1`**이다.
공식 `normalize(..., scale=True)`를 반영해 전체 label-free cohort의 gene별 평균·표본 표준편차(ddof=1)를
float64로 계산하고 0표준편차는 1로 처리했다. 통계를 checkpoint에 저장하고 원본·C3/C4 변경 count에 같은 변환을 적용했다.
Prepared logCP10K 행렬 자체는 변경하지 않았다.

Scale이 누락된 초기 실행은 archive로 보존하고 최종 집계에서 제외했다.
Optional distance 항과 clustering/KL 단계는 수행하지 않았다.
전처리 검증 ·
보존 원장

### 3.3 CGCompass optimizer 정정

최종 채택 tag는 **`optimizer_backend=cgc_official_optimizer_v1`**이다.
`do_mvg/do_mvc/do_ecs/do_dab=True`, `do_cls/do_cce/explicit_zero_prob=False`, ECS threshold0.8을 사용했다.
DAB target은 실제 기술 batch인 `batch_capture`이며 진단·donor ID가 아니다.
`use_batch_labels=True`, `domain_spec_batchnorm=False`로 batch 정보는 native decoder·DAB 경로에 사용했다.

공식 cellClus와 Uni-Core 0.0.1의 FP32 Adam 수식, lr1e-4·betas(0.9,0.999)·eps1e-8·weight decay0,
global gradient norm clip1.0을 적용했다. Warmup은 500회이며 이후 stair decay는
`1e-4 × 0.95 ** floor(total_completed_updates / 300)`이다.
Scheduler(0)의 **첫 lr=0 호출도 총 3,000회에 포함**해 nonzero-LR 호출은 2,999회다.

이전 generic Adam lr1e-3·고정 LR·clip 미적용 run은 archive 후 공식 preset으로 다시 학습했다.
성능에 따른 설정 탐색 없이 누락된 preset만 정정했고 입력·mask·loss·readout은 유지했다.
고정 128 gene, deterministic quantile tie 처리, Bernoulli p0.4 masking(CLS 제외)은 현재 recipe다.
원 코드의 무작위 tie·정확한 mask 개수와의 차이도 완전한 수치 재현의 제한이다.
Optimizer 검증 ·
보존 원장

공식 근거:
[scNET](https://github.com/madilabcode/scNET/blob/35ae4485cc411850c1b9c7335067f0b671fa38db/scNET/MultyGraphModel.py),
[scGNN 2.0](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/scGNN_v2.py),
[scGAE](https://github.com/ZixiangLuo1161/scGAE/blob/70e512f8590155537efad8dd9f7c29adfab33232/scgae.py),
[CGCompass preset](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/exps/cellClus.sh).

## 4. 고정 학습 예산과 완료 상태

각 fit의 총예산은 **optimizer 호출 3,000회**였다. 최상 seed·epoch를 골라 보고하지 않았다.
scNET·scGAE·CGCompass와 GCN/MLP는 각 조건의 loss로 3,000회 실행했다.
scGNN의 실제 배분은 다음과 같다.

| Stage | Optimizer 호출 |
|---|---:|
| 초기 Feature AE | 500 |
| 초기 Graph AE | 500 |
| Cycle1: cluster AE 합계 / Feature / Graph | 500 / 250 / 250 |
| Cycle2: cluster AE 합계 / Feature / Graph | 500 / 250 / 250 |
| 합계 | 3,000 |

Cluster AE 예산은 해당 cycle의 K개 cluster에 균등하게 나누고 나머지를 고정 순서로 배정했다.
두 cycle을 완료한 모델·graph·cluster assignment를 최종 checkpoint에 보존했다.
Stage마다 별도 checkpoint를 모두 저장한 실행으로 설명하지 않는다.
같은 3,000회가 같은 세포 노출·FLOPs·최종 encoder의 실효 학습량·충분한 수렴을 뜻하지 않는다.
원논문의 전체 epoch 일정·수렴 조건까지 재현한 결과도 아니다.

## 5. 완료된 표현 평가와 집계

Donor/line×cell type별 적격 세포 표현을 평균했다.
각 fold×type에서 훈련 그룹만으로 StandardScaler와 balanced L2 logistic probe를 fit했다.
설정은 `C=1`, `solver=liblinear`, `max_iter=2000`, threshold0.5다.
P1의 label-free encoder는 같은 자료의 fold 사이에서 공유했다.

| 평가 축 | 실제 계산 |
|---|---|
| 주점수 | Type별 fold AUROC 평균 → 세 type 동일 가중 평균 → 세 학습 seed 평균 |
| 분류 보조 | Balanced accuracy, type·fold·seed별 값 |
| 세포 유형 보존 | 같은 donor/line 제외 cosine kNN purity, k10·30·50 |
| 교란 점검 | 조건·type 내 batch ASW, QC-only·batch-only probe |
| 상태 shift | Donor 균형 Energy·MMD·sliced Wasserstein 기술 통계, split-half 방향 안정성 |
| 입력 반응 | Frozen C3/C4, no-op, RNA 질량 대조, CGCompass bin audit |

Fold·seed의 확률을 합친 pooled AUROC나 모델별 거리 절댓값으로 주순위를 만들지 않았다.
표의 ±는 세 seed의 sample SD(ddof=1)이며 환자 표본 신뢰구간이 아니다.
Velmeshev의 1,000회 donor-block bootstrap CI는 고정 checkpoint·probe 예측·분할에 조건부다.
Perez에는 겹치는 9 LPO를 독립 pair로 취급한 AUROC CI를 만들지 않았다. C3 line bootstrap 구간은 탐색적이다.
진단 label 순열 p/q와 encoder·probe를 재학습한 전체 파이프라인 불확실성 검정은 수행하지 않았다.
이 검정은 완료된 항목으로 표시하지 않는다.

## 6. C3 — Marker 양성 대조

두 자료 모두 **평가 donor/line×source type당 최대 2개 query**, **20개 대조 묶음**을 사용했다.
Marker와 대조 후보는 공동 지원 128 gene에서 골랐고 C4 표적 8개를 제외했다.

1. 훈련 donor/line의 donor 균형 발현에서 목표 type 특이성이 높은 marker 10개를 골랐다.
2. 훈련 목표 type의 donor 평균 표현으로 조건별 평균을 구한 뒤 질환·대조 조건을 같은 가중치로 centroid에 합쳤다.
3. Query의 **원래 전체 library 1%** RNA를 marker의 훈련 목표 type 발현 비중에 따라 추가했다.
4. 훈련 source type의 발현·검출률로 매칭한 10-gene 대조 묶음 20개에도 같은 RNA 질량을 추가했다.
5. 원본·marker·대조를 같은 frozen encoder와 graph/token으로 재추론했다.

```text
접근량 = cosine_distance(원본, 목표 centroid) − cosine_distance(변경, 목표 centroid)
C3 효과 = marker 접근량 − 대조 20묶음의 평균 접근량
```

양수는 marker 효과가 RNA 질량을 맞춘 대조보다 크다는 뜻이다.
세포·반복 fold를 먼저 donor×source/target type 단위로 묶고 type 쌍·seed를 집계했다.
주조건은 `library_fixed`, 보조는 변경 count로 library를 다시 계산한 `recompute`다.
Marker·query·RNA와 모델에 무관한 deterministic 대조 recipe는 확인했다.
**실제 C3 대조 bundle 목록은 별도 저장되지 않아, 저장 파일만으로 각 bundle trace를 완전히 복구했다는 주장은 하지 않는다.**

## 7. C4 — 단일 유전자 입력 교란

| 항목 | Velmeshev | Perez |
|---|---|---|
| Query | 평가 control donor×type당 최대 2개 | 평가 control line×type당 최대 2개 |
| 표적 | CHD8·SHANK3·SYNGAP1·ARID1B | UBE3A·GABRB3·GABRA5·GABRG3 |
| 배수 | 원 count의 0.25·0.5배 | 원 count의 1.5·2.0배 |
| 대조 | 공동 지원 128 gene 중 훈련 control 발현·검출률 매칭 | 동일 |
| 유효 대조 수 | 실제 Δcount가 같은 유전자 20개 | 동일 |
| 정규화 | 주 `library_fixed`, 보조 `recompute` | 동일 |

모델 간 같은 query ID·대조 recipe를 사용했다. 표적과 C3 marker를 대조 후보에서 제외했다.
감소 실험은 대조 count가 충분해 음수가 되지 않는 유전자만 사용했고 20개 미만이면 `insufficient_controls`로 남겼다.
표적 count=0은 `zero_input_change`, 정의되지 않는 축은 `axis_undefined`로 구분했다.
N/A를 0 이동이나 성공으로 바꾸지 않았다. 실제 C4 대조 목록은 저장했다.

```text
a[type] = mean_train_disease(donor centroid) − mean_train_control(donor centroid)
u[type] = a[type] / ||a[type]||
t = dot(변경 표현 − 원본 표현, u[type])
rank = (대조 t < 표적 t인 수 + 0.5 × 수치 동점 수) / 20
```

축은 해당 type의 훈련 donor로만 만들고 변경 후 재학습하지 않았다.
양수는 훈련 질환 축 방향이고 rank0.76은 대조 대비 76백분위다. 정확도·p값·실제 질환 유발 확률이 아니다.
Raw count가 바뀐 조건을 주순위의 유효 분모로 사용했다. CGCompass는 count가 바뀌어도 bin이 그대로일 수 있어
bin 변화 여부를 별도 audit에 남겼고, bin이 바뀐 사례만 골라 주순위를 다시 만들지 않았다.
독립 검토에서 수정된 P1 세 seed의 축 미정의는 0건이었고 계산된 C3/C4 값은 finite였다.

## 8. Frozen 재입력과 해석 제한

가중치·전처리 통계·graph topology·gene/token ID·순서를 고정하고 query의 count만 바꿨다.
발현에 의존하는 feature·attention은 다시 계산했지만 kNN·HVG·공발현·centroid·질환 축은 다시 fit하지 않았다.
scNET의 query gene-feature 경로, scGNN의 저장된 imputation 체인, scGAE의 frozen scale,
CGCompass의 동일 token/edge와 bin 변환을 포함한 재입력을 확인했다.
GPU 원 표현은 보존하고 CPU canonical 표현과 같은 장치의 callback을 평가에 사용했다.

이 검사는 frozen 입력 민감도다. 실측 유전자 perturbation·인과 질환 기전·치료 반응의 정답 검증이 아니다.
0-count·대조 부족·미지원·bin 불변과 독립 donor/line 분모를 함께 읽어야 한다.
PCA50은 query seed20261111의 고정 참조라 세 seed GNN 교란 결과와 완전히 같은 세 query panel을 쓴 참조도 아니다.
기존 LLM 그림과 직접 수치를 비교하려면 cohort·입력·query·recipe를 맞춘 별도 평가가 필요하다.

## 9. 산출물·main qualification·독립 검사

| 구분 | 위치 |
|---|---|
| 설정 | `GNN_pilot/P1/configs/p1_native_loss_v1.yaml` |
| 구현 | `GNN_pilot/P1/src/gnn_p1/` |
| 공개 진입점 | `GNN_pilot/P1/scripts/train_native.py` |
| 현재 run | `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/` |
| 최종 독립 검토 | `Common/reports/gnn_benchmark/p1_complete_independent_review_20261112/` |

공개 진입점은 scGAE를 `train_scgae_scaled.py`, CGCompass를 `train_cgc_native_optimizer.py`로 연결한다.
공유 입력·분할·평가는 `Common/`을 사용한다. 학습·본평가 환경은 `.envs/gnn`, 독립 재집계·figure 환경은 `.envs/analysis`다.

학습 종료만으로 완료를 세지 않았다. `completion.json`, 3,000회 예산, 표현·C3/C4 표,
`shared_supported128_v2` 평가·교란 버전, 수정된 scGAE/CGCompass 계약 tag를 확인한 **36개 run만 main-qualified**다.
Main qualification 목록을 기준으로 한다.

독립 검사 34,559건은 세 seed의 fold/LPO·donor 분리·유형 coverage·finite/N/A·query·RNA 대조·CPU canonical SHA를 확인했다.
추가로 36개 로그의 마지막 step=3,000, scGAE 6개 checkpoint의 frozen scale,
CGCompass 6개의 optimizer source·실행 counter·마지막 LR를 확인했다.
Checkpoint 계약과
최종 검증에 근거가 있다.

## 10. P1 관찰 결과와 남은 연구

| 조건 | Velmeshev 평균 AUROC | Perez 평균 AUROC |
|---|---:|---:|
| scNET | 0.6049 | 0.7407 |
| scGNN 2.0 | 0.5185 | 0.5432 |
| scGAE | 0.5617 | 0.8025 |
| CGCompass | 0.5031 | 0.7654 |
| GCN AE | 0.5833 | 0.8025 |
| MLP AE | 0.6080 | 0.9012 |
| PCA50 고정 참조 | 0.7870 | 0.8148 |

관찰 평균에서 네 GNN 중 Velmeshev는 scNET, Perez는 scGAE가 상위였다.
단순 기준선을 일관되게 넘지 못했고 C3/C4까지 하나의 GNN이 모든 질문에서 상위인 결과도 아니다.
모델별 loss·prior·전처리·readout·실효 gene 수가 달라 구조 하나의 기여를 분리한 결과가 아니다.

따라서 P1만으로 새 모델에 차용할 GNN 구조를 확정하지 않는다.
새 donor의 발현까지 제외한 검증, 별도 cohort의 고정 전이, 입력·prior·loss·readout을 맞춘 구조별 대조,
실측 perturbation 검증은 후속 과제로 남는다. 이 항목들을 이번 완료 범위로 표시하지 않는다.
