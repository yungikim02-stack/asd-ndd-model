<!-- p2-full-followup-20261112-current -->
> **P2 전체 자료 재분석과 후속 검증 완료.** Velmeshev는 ACC·PFC 전체 99,634세포·31 donor·17유형, Perez는 50·100·150 DIV 전체 97,412세포·6 line·11유형을 표현에 보존했다. 표적 발현 방향·질환 marker와 signed perturbation·표현 분해·사전 검정/BH-FDR 결과와 그림을 갱신했다. Velmeshev 보고서 · Perez 보고서 · 독립 검증.

# P2 · 초기 subset의 진단 공통 loss 설계·실행 기록

이 문서는 **2026-11-11 subset 실행과 당시 완료 계약**을 보존한 기록이다. 아래의 ‘현재·이번 실행·완료’는 `run_20261111`의 Velmeshev PFC 12,608세포·Perez 150 DIV 10,148세포 범위를 뜻한다. 현재 전체 자료의 범위와 후속 분석은 [전체 P2 고정 설계](p2_full_followup_20261112.md)와 P2 안내를 따른다. 이전 수치·방법을 새 전체 자료의 완료 결과로 사용하지 않는다.

초기 설계: 2026-11-11 · 실행 계약 정리: 2026-11-12  
서버: d6  
프로젝트: /workspace/asd-ndd-model  
이전 subset 상태: **2026-11-12, 양 singlet 자료의 216/216개 main-qualified 실행에서 학습·평가·C3/C4 완료.** 실제 compact 설정·backend·평가 변경은 [실행 기록](execution_20261111.md)을 우선 적용한다.

아래 수치는 **`run_20261111`의 compact 실행값**이다. 초기 설계의 32-cell bag·20-query·100-control 제안은 자원 점검 후 각각 **8·2·20**으로 고정했다. 미구현 보조 분석과 후속 검증은 수행 항목과 구분한다. 최종 모델 비교는 P2 결과 보고서, 검증 증거는 독립 검토에 있다.

## 1. 이 파이프라인이 답할 질문

**같은 진단 분류·ranking 목표로 학습할 때 어떤 GNN encoder가 좋은 상태 표현을 만드는가?**
scNET·scGNN 2.0·scGAE·CGCompass에서 차용한 네 encoder를 이 파이프라인 안에서 비교한다.
각 모델의 기존 reconstruction·clustering·auxiliary loss는 사용하지 않는다.
진단을 입력으로 알려주는 대신 훈련 donor의 진단을 정답 채점표로 사용한다.

이 문서는 P2의 입력·실제 계산 경로·공통 loss·학습 예산·평가·C3/C4를 독립적으로 정의한다.
[P1](p1_native_loss.md)은 각 모델의 기존 loss를 유지하는 별도 파이프라인이다.
P2 결과는 원논문 완성형 모델의 성능이 아니라 **encoder를 차용해 진단으로 학습한 버전의 성능**이다.

## 2. 네 encoder에서 남기고 제외할 부분

| 조건 | 공통 head까지 남길 계산 경로 | 제외할 학습 요소 |
|---|---|---|
| **scNET encoder** | 발현 → cell/PPI 메시지 전달의 mutual encoder → cell branch encoder → cell embedding | PPI 재구성 전용 rows branch, feature decoder, native 재구성 loss·graph pruning 일정 |
| **scGNN 2.0 encoder · GAT** | 발현 → persistent feature encoder → persistent GAT graph encoder → cell embedding | native handler의 모델 재생성·NumPy 전환, cluster AE/EM controller, reconstruction loss |
| **scGAE encoder** | 발현·cell adjacency → 공식 graph-attention encoder → cell embedding | 발현·adjacency decoder, clustering 단계, 관련 loss |
| **CGCompass encoder** | Gene/value/text 특징 → gene GNN → Transformer → cell CLS/readout | MVG·MVC·ECS·DAB·CCE·CLS 등 native loss와 decoder |

각 cell embedding을 donor×유형으로 평균하고 **같은 형식의 선형 진단 head**에 연결한다.
GNN·AE·Transformer와 head는 무작위 초기화한다.
P1 checkpoint·P1에서 학습된 graph·P1 feature encoder로 먼저 학습시키지 않는다.
외부 PPI·gene text 특징은 고정 prior로 기록하며 네 모델의 prior가 같다고 가정하지 않는다.

### 2.1 실제로 학습 가능한 adapter가 필요하다

- **scNET:** cell readout에 직접 연결되지 않은 `rows_encoder`에 진단 gradient가 없는 것은 정상이다.
  PPI 정보를 전달하는 mutual encoder의 gene 경로와 cell 경로, `cols_encoder`, head를 검사한다.
  사용하지 않는 rows decoder를 cell 표현에 억지로 합치면 새 fusion 구조가 되므로 하지 않는다.
- **scGNN 2.0:** `graph_AE_use_GAT=True`를 명시한다.
  공식 handler는 embedding을 `detach→NumPy`로 반환하고 Graph AE를 다시 생성한다.
  이를 학습 함수로 이어 부르지 않는다. Feature·GAT module을 한 번 만들고 Tensor 상태로 head까지 연결한다.
  비미분 cluster/EM 루프는 주조건에서 제외한다. 따라서 scGAE와의 구분이 원래 완성형 비교보다 약해질 수 있다.
- **scGAE:** Tensor를 반환하는 encoder에 head를 붙인다. 본 실행은 Spektral 0.6의 attention 수식을 검증한 **`spektral_equations_torch_scaled_v2`** backend와 공통 AdamW를 사용한다. Native TF 초기 가중치를 복사하되 TF optimizer·dropout 궤적 동등성은 주장하지 않는다.
  NumPy를 반환하는 `embedding()`이나 native loss를 최적화하는 `train()`을 P2 학습용으로 호출하지 않는다.
  Optimizer 변수는 encoder와 head로 제한한다.
  공식 기본 `scale=True`를 반영해 전체 label-free 주 cohort의 logCP10K512에서 gene별 mean·표본 std(ddof=1)를 float64로 구하고 0분산 gene은 std=1로 둔다. 고정 통계는 `forward`·단일 context 재입력·C3/C4에 똑같이 적용한다. 전처리 tag는 `scgae_global_zscore_v1`이다.
  `tf.keras.utils.set_random_seed`로 Python·NumPy·TF 초기화를 고정하고 실제 초기 encoder weights를 보존한다. 통계는 checkpoint buffer와 `scaling_stats.npz`·`scaling.json`에 저장하고 SHA를 manifest에 연결한다. 이전 unscaled·unseeded 실행은 archive 이력이며 주결과로 채택하지 않는다.
- **CGCompass:** Tensor 경로의 encoder/`cell_emb`에 head를 붙인다.
  `test_clus.py`·`encode_batch`의 no-grad·NumPy 출력을 학습에 사용하지 않는다.
  `mask_ratio=0`으로 하고 native loss flags를 모두 끈다.
  Cell CLS는 미분 가능한 Tensor L2 정규화로 읽고 학습·평가에서 동일하게 쓴다.
  `use_batch_labels=False`, `domain_spec_batchnorm=False`로 명시하고 미사용 batch encoder도 optimizer에서 제외한다.
  `use_batch_labels=True`만으로 cell embedding에 batch가 추가되는 것은 아니다.
  공식 코드에서 batch conditioning이 실제로 적용되는 경로를 확인하고, P2 readout에는 진단·batch를 직접 넣지 않는다.

필요한 각 branch에 대해 `L_common`의 유한한 gradient와 실제 한 step parameter 변화를 확인한다.
쓰지 않는 decoder에 gradient가 없다는 이유로 실패 판정을 내리지 않는다. 실제 optimizer 대상과 gradient audit을 함께 확인하며 native module 안에 남는 미사용 변수는 의도한 학습 branch와 구분한다.
소실된 branch·새 fusion·원 구현과 다른 normalization은 변경 목록에 남긴다.
Tensor 연결과 공통 loss의 일치가 확인되지 않은 조건은 성공한 네 모델 비교로 포함하지 않는다.

공식 코드 근거:
[scNET](https://github.com/madilabcode/scNET/blob/35ae4485cc411850c1b9c7335067f0b671fa38db/scNET/MultyGraphModel.py),
[scGNN Feature AE](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/auto_encoders/feature_AE.py),
[scGNN Graph AE](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/auto_encoders/graph_AE.py),
[scGAE](https://github.com/ZixiangLuo1161/scGAE/blob/70e512f8590155537efad8dd9f7c29adfab33232/scgae.py),
[CGCompass](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/models/gene_model.py).

### 2.2 이번 실행의 크기·입력 제한

| 조건 | 입력·compact 구조 | Cell embedding 차원 |
|---|---|---:|
| scNET | 512 gene, cell/PPI mutual 경로, 256-cell context | 32 |
| scGNN 2.0 | 512 gene, feature hidden128, GAT hidden32·2 heads, 256-cell context | 32 |
| scGAE | 512 gene의 고정 gene scaling, attention64→32, 256-cell context | 32 |
| CGCompass | **128 gene+CLS**, hidden64, GNN3층·Transformer2층, 고정 gene text·관계 prior | **64** |

512 gene은 전체 label-free cohort의 HVG variance와 사전 C4 표적 8개로 정한다. CGCompass는 그 안의 128개 node를 사용하며 C4 표적을 예약한다. 같은 선형 head 형식은 입력 gene 수·prior·latent 차원까지 같다는 뜻이 아니다. GCN·MLP 기준선은 512-gene 입력과 32차원 출력을 사용한다.

C3 marker와 대조 후보는 모든 모델이 지원하는 **공동 128-gene 범위**로 맞춘다(`shared_supported128_v2`). 이 제한이 모델 전체의 발현 입력 배경까지 동일하게 만드는 것은 아니다. CGCompass의 값은 고정 gene 순서에서 cell별 quantile bin으로 바꾸므로 raw count가 변해도 실제 bin이 같을 수 있다. 실제 입력 변화 감사와 반응 분모를 함께 본다.

## 3. 데이터·graph·진단 접근 범위

| 항목 | 고정 범위 |
|---|---|
| 입력 | `/workspace/asd-ndd-model/Common/data/processed/velmeshev2019_singlets.h5ad` |
| 원본 | `layers["counts"]` 사용, 원본·`.X`·주석 보존 |
| Cohort | PFC의 L2/3·L4·L5/6, **12,608세포·21 donor: ASD 12/control 9** |
| 적격성 | 세 유형 모두 donor당 20세포 이상을 만족하는 기존 공통 목록 |
| 주분할 | 기존 `seed=20261105` donor 3-fold |
| 학습 seed | 20261111·20261112·20261113의 세 개 고정 |
| Metadata | 기존 singlet 목록·fold |

Perez singlet도 독립적으로 분석한다. 150 DIV의 L2-3·L4·L5-6, 10,148세포·6 line(조건별 3)을 사용하고 control·Dup15q line을 하나씩 제외한 9개 LPO에서 각각 다시 학습한다. 두 자료의 label과 가중치를 합치지 않는다. 실행 입력·범위는 [실행 기록](execution_20261111.md)에 정리했다.

실제 실행 입력은 준비된 Velmeshev·준비된 Perez의 고정 artifact다. 원래 전체 singlet의 모든 영역·DIV·cell type을 분석한 결과로 확대하지 않는다.

### 3.1 첫 비교는 진단 라벨만 가리는 transductive 조건

자료별 전체 주 cohort의 **라벨 없는 발현·그래프**를 전처리·feature 선택·prior fitting에 사용할 수 있다.
Cell-graph encoder는 평가 donor의 세포도 포함한 context에서 메시지를 전달한다. CGCompass·MLP는 학습 loss의 선택 bag을 forward하므로 모든 모델이 평가 세포를 같은 방식으로 노출하는 것은 아니다. 전체 발현에 조건부인 이 비교를 새 donor 일반화로 해석하지 않는다.
모든 결과에 `transductive / diagnosis-label holdout`을 표시한다.

공통 loss와 sampler의 진단별 연산에는 **훈련 donor의 label만** 사용한다.
평가 donor의 진단·pseudo-label·donor ID를 node feature·head 입력으로 넣지 않는다.
Hyperparameter·early stopping·graph를 평가 donor의 점수로 조절하지 않는다.
Cell type은 bag·평가 층을 구분하는 주석이며 head의 입력이나 별도 분류 정답으로 넣지 않는다.
CGCompass의 기술 batch 입력은 진단·donor ID로 대체하지 않는다.

### 3.2 주조건의 graph는 학습 중 고정

기존 loss와 묶인 모델별 반복·graph 갱신 절차를 P2에 자동으로 가져오지 않는다.
**Cell topology는 label-free 초기 graph로 고정하고, encoder와 head의 해당 파라미터를 공통 진단 loss로 학습한다.** Attention 외 feature encoder·선형층 등의 학습도 포함한다.

원본 전체 UMI 분모의 CP10K·log1p와 공통 PCA15를 사용한다. PCA 첫 성분으로 세포를 안정 정렬해 **256-cell context**로 나누고, 각 context 안에서 Euclidean kNN25의 directed 연결을 합쳐 무방향화한 뒤 self-loop를 포함한다. 마지막 context는 다른 고유 세포로 채우며 filler는 loss·출력에서 제외한다.
scNET·scGNN·scGAE와 GCN은 고정된 이 context와 연결 artifact를 공유한다. 원래 전역 graph를 그대로 학습한 조건은 아니다. Encoder별 self-message·adjacency 처리 차이는 유지한다.
PCA fitting에는 전체 주 cohort를 허용하고 graph hash를 공유한다.
이는 그래프 생성 k=25이며 평가 kNN purity의 k=30과 별개다.
scNET의 PPI와 CGCompass의 유전자 관계는 별도 고정 prior graph로 사용한다.
각 모델의 node gene·feature 변환·지원 mask는 기록하며 진단 DEG로 선택하지 않는다.

Feature·gene·공발현 초기화 중 P1 학습의 결과가 필요한 경로는 P2에 재사용하지 않는다.
따라서 P1의 native graph와 P2의 초기 graph가 항상 같다고 주장하지 않는다.
Topology 갱신·scNET pruning·scGNN 반복 효과는 후속 구조 대조로 별도 검증한다.

C3 centroid·C4 축·대조 후보를 계산할 **행**은 훈련 donor로 제한한다.
그 embedding도 전체-cohort graph에 조건부다. 이를 train-only encoder로 부르지 않는다.
주 C3/C4에서 전체 context를 train-only graph로 바꾸지 않는다.
발현까지 새 donor를 제외하는 검증은 후보 선정 후 별도 adapter·fitting 범위로 수행한다.

## 4. 공통 loss와 정확한 sampler

### 4.1 한 번의 update에서 무엇을 비교하는가

매 update마다 **모든 훈련 donor×세 유형**에서 `min(8, 해당 세포 수)`를 비복원 추출한다.
다음 update에는 같은 규칙으로 다시 뽑고 네 모델에 bag의 cell ID·순서를 공유한다.
모든 donor의 유형별 평균은 같은 가중치를 갖는다. 이 bag은 loss 대상이며 context graph에서 나머지 세포를 삭제한다는 뜻이 아니다.
두 진단이 모두 있는 기존 fold를 사용하고, 없는 fold는 invalid로 처리한다.

```text
z[d,c] = 해당 update의 donor d·유형 c bag embedding 평균
s[d,c] = wᵀ z[d,c] + b                 # sigmoid 전 logit
y[d]   = 질환군(ASD 또는 Dup15q)이면 1, control이면 0

유형 c의 L_diag
  = 0.5 × mean_disease_donor BCEWithLogits(s[d,c], 1)
  + 0.5 × mean_control_donor BCEWithLogits(s[d,c], 0)

유형 c의 L_rank
  = 같은 유형의 모든 훈련 disease donor p × control donor n pair의
    mean { max(0, margin − (s[p,c] − s[n,c])) }

L_common = mean_3types { L_diag + λ × L_rank }
실행 고정값: λ=1, margin=1
```

한 donor의 세포들을 독립 ASD/control pair로 세지 않는다.
Ranking에 sigmoid 확률을 넣지 않고 logit을 사용한다.
원래 latent 차원은 기록하되 네 head는 같은 `Linear(encoder_dim, 1)` 형식을 쓴다.
세 유형은 하나의 encoder·head를 공유한다. 최종 평가는 bag이 아닌 전체 적격 세포의 donor 평균을 사용한다.

### 4.2 목적함수·optimizer의 동등성

네 조건에 같은 BCE reduction·pair 평균·진단 가중치·λ·margin을 적용한다.
PyTorch·TensorFlow 구현의 loss·logit gradient 일치는 사전 수치 검증했다. 현재 주실행은 scGAE도 Torch backend를 쓴다.
네 encoder와 GCN·MLP 모두 **AdamW, learning rate=1e-4, weight decay=1e-4, eps=1e-8**을 사용한다. Encoder·head에 같은 decay 정책을 적용하며 scheduler·gradient clipping·native-loss pretraining은 쓰지 않는다.

Microbatch는 forward 계산을 나누는 수단이다.
**모든 bag의 donor 평균과 pair를 합쳐 정의한 loss 하나와 update 하나를 계산한다.**
Microbatch별 평균·ranking을 따로 최적화하거나 embedding을 detach해 저장하면 다른 목표가 된다.
CGCompass는 32-cell microbatch와 검증한 gradient checkpoint/recomputation을 사용한다. GPU finite-gradient 검사 묶음화도 원래 loss·gradient·optimizer 계산을 바꾸지 않는 별도 실행 backend로 기록한다.
Graph context·batch normalization 범위를 바꾸는 근사도 구현 변경으로 기록한다.
한 모델만 bag·context를 줄여 같은 조건이라고 부르지 않는다.

`training.tsv`에는 총 loss·진단 loss·ranking loss·활성 hinge 비율·누적 시간을 저장한다. 첫 step의 branch gradient audit와 checkpoint·장치별 실행 기록도 남긴다. Head norm·표현분산의 학습 시계열은 현재 저장하지 않으며 후속 계측 항목이다.
Head scale 확대만으로 margin을 만족하거나 진단 1차원으로 표현이 좁아지는 현상을 kNN·C3와 함께 점검한다.
실패를 본 뒤 모델별 native reconstruction loss를 추가해 주조건을 바꾸지 않는다.

BCE·margin ranking은 기존 방법이다. 이번 조합은 파일럿 공통 목표의 제안이며 세계 최초 loss라는 주장은 하지 않는다.
[BCE 정의](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html),
[ranking 정의](https://docs.pytorch.org/docs/stable/generated/torch.nn.MarginRankingLoss.html).
훈련에서 ASD/control이 분리되는 현상은 목표의 일부다. 독립적인 질환 신호 발견으로 채점하지 않는다.
C3/C4의 표적·교란 방향·교란 후 정답은 공통 loss에 넣지 않는다.

## 5. 같은 학습 횟수와 성능 평가

각 fold×seed×조건에 **3,000회 실제 optimizer update**를 고정했다.
Warm-up·native-loss pretraining은 하지 않는다. 하나의 encoder+head optimizer를 쓰며 microbatch마다 step하지 않는다.
세 seed를 모두 보고하고 마지막 checkpoint를 주결과로 쓴다.
성능을 보고 모델별 최적 epoch·seed를 선택하거나 일부 조건만 추가 학습하지 않는다.
이는 optimizer 호출 횟수를 맞춘 예산이다. 같은 epoch·FLOPs·전체 세포 노출·메시지 수·수렴 정도를 보장하지 않는다. 같은 bag loss를 계산해도 cell-graph 모델의 context 계산과 CGCompass·MLP의 선택 bag 계산은 다르다. 실행 시간·메모리는 CPU/GPU와 동시 작업 조건에도 영향을 받으므로 구조 자체의 속도 순위로 해석하지 않는다.
미수렴은 예산 내 결과의 한계이며 구조 열등함으로 결론내리지 않는다.

주비교는 encoder를 고정한 뒤 **같은 후단 probe**로 수행한다.
훈련 donor 평균에 StandardScaler + balanced L2 logistic regression을 fit한다.
`C=1`, `liblinear`, `max_iter=2000`, threshold=0.5다.
각 **fold×모델×seed×cell type**마다 훈련 donor만으로 scaler·probe를 별도로 fit한다.
세 유형을 합쳐 학습하는 shared 진단 head와 유형별 frozen probe를 구분한다.
`head_scores.npy`는 저장하지만 **학습 head AUROC의 별도 공통 보고는 현재 미구현**이다. 유형별 frozen probe AUROC와 혼동하지 않는다.
평가용 원본 표현은 최종 checkpoint의 eval 재추출값으로 고정하고 C3/C4도 같은 표현을 기준으로 쓴다. GPU 학습은 동일 weights의 CPU canonical embedding을 평가에 사용하고 원래 GPU embedding·재추출 SHA·강제 no-op 오차를 별도로 보존한다.

| 평가 축 | 지표 |
|---|---|
| **주점수** | 유형별 fold AUROC 평균 → 세 유형 동일 가중 평균 → 세 학습 seed 평균 |
| 분류 보조 | Frozen probe의 balanced accuracy, 유형·fold·seed별 성능 |
| 세포 유형 | 같은 donor 이웃 제외 kNN purity: k=30, 보조 10·50 |
| 교란 | 조건·유형 내 batch ASW, QC-only·batch-only 성능. Covariate-only 추가 분류는 현재 미구현 |
| 상태 차이 | Donor 균형 Energy·MMD·sliced Wasserstein, 유형별 축 안정성 |
| 입력 반응 | C3·C4·no-op·질량 대조·dose 반응 |
| 실용성 | Coverage·runtime·memory·완료 상태 |

서로 다른 fold의 좌표·확률을 합친 벡터·pooled OOF AUROC를 주결과로 쓰지 않는다.
거리가 크거나 UMAP에서 진단이 잘 벌어지는 것만으로 우수 모델을 고르지 않는다.
진단 목표에 맞춘 학습은 cell type 정보를 줄일 수 있다. AUROC·kNN purity·C3를 함께 보고 질환 구분과 세포 정체성 보존의 tradeoff를 기록한다. C3 반응 자체를 질환 shift의 정확성으로 해석하지 않는다.
세 주유형 중 하나가 실패하면 macro의 분모를 바꾸지 않고 미완료로 남긴다.
기준선은 **같은 진단 공통 loss의 단순 GCN·MLP**와 같은 transductive fitting 범위의 PCA+probe다.
PCA 자체를 진단으로 학습했다고 부르지 않는다. 네 GNN encoder가 주비교다.

### 불확실성과 지도학습 순열

Velmeshev의 완료된 집계는 고정 checkpoint·고정 주분할에 대해 fold×진단 안에서 donor를 1,000회 복원 추출한다.
같은 donor의 모든 유형·모델·학습 seed를 블록으로 유지하고 매번 fold→유형→seed 평균을 재계산한다.
고정 probe 예측을 재사용하고 매 재표집에서 encoder·probe를 다시 fit하지 않는다.
이는 조건부 구간이며 encoder 재학습·구조 선정까지 포함한 전체 불확실성은 아니다.
C3/C4는 세포를 먼저 donor별 평균으로 묶고 같은 donor 블록으로 재표집한다.
세 학습 seed의 표본 SD는 초기화·학습 변동이며 독립 donor 반복의 SD가 아니다. Perez의 6개 line을 재사용한 9개 LPO는 독립 환자 9쌍이 아니며 형식적인 LPO bootstrap CI는 제시하지 않는다.

정식 label permutation은 **donor 라벨을 섞은 뒤 encoder·head·probe와 선정까지 재학습**해야 한다.
이미 진단으로 학습한 embedding을 고정하고 라벨만 섞은 p값을 주검정으로 사용하지 않는다.
초기 설계의 5개 shuffled-label 재학습 점검과 정식 순열은 이번 실행에 포함하지 않았다. 향후 5개 점검을 하더라도 유의성 검정이 되지는 않는다. 현재 p/q는 `not_computed`다.

## 6. C3 — Marker 양성 대조

**진단을 맞히도록 학습한 뒤에도 세포 유형 marker의 의미에 반응하는가?**

1. 훈련 donor의 type-specificity로 공동 지원128 gene 안에서 유형별 marker 상위10개를 정하고 C4 표적은 제외한다. 이는 현재 실행의 marker 선정법이다.
2. 다른 유형의 평가 세포를 donor/line×원래 유형당 최대 **2개**, 모델 간 공통 ID로 고정 추출한다.
3. 훈련 donor 행에서 목표 유형 centroid를 만든다. Donor 평균 후 진단·donor 비중을 맞춘다.
4. 원래 query library **1%**의 가상 RNA를 marker의 훈련 목표 유형 발현 비중으로 분배한다.
5. 발현·검출률 매칭 대조 유전자 묶음에도 같은 총 RNA를 준다. 대조는 **20묶음**이다.
6. Frozen encoder·원래 context graph에서 원본·marker·대조를 재입력한다.

```text
접근량 = cosine_distance(원본 표현, 목표 centroid)
       − cosine_distance(변경 표현, 목표 centroid)
C3 효과 = marker 접근량 − matched-control 접근량 평균
```

평가 donor 행은 centroid에서 제외하지만 전체 context graph에는 남는다.
세포 → donor×source/target 유형 → 유형쌍의 동일 가중치로 집계한다.
양수 donor 수·평균·조건부 구간·유형쌍별 결과를 네 encoder와 PCA에 대해 그린다.
진단 성능이 높아도 C3·kNN이 무너지면 세포 정체성 손실로 기록한다.
1%·query2·대조20은 이번 compact 실행값이다. 기존 LLM 그림과 직접 수치를 비교하려면 같은 recipe·query로 재평가해야 한다.

## 7. C4 — 단일 유전자 입력 교란

**진단 방향의 이동이 실제 표적 변경에 특이적인가, 같은 RNA 증가·감소에도 나타나는가?**

| 항목 | 고정 조건 |
|---|---|
| Query | 평가 control donor/line×유형당 최대 **2세포**, 모델 간 공통 ID |
| Velmeshev 표적·배수 | CHD8·SHANK3·SYNGAP1·ARID1B, 원래 count의 **0.5·0.25배** |
| Perez 표적·배수 | UBE3A·GABRB3·GABRA5·GABRG3, 원래 count의 **1.5·2.0배** |
| 대조 후보 | 공동 지원128 gene에서 훈련 control의 평균 발현·검출률 매칭, 표적·C3 marker 제외 |
| 질량 | 각 query의 표적 Δcount와 동일한 실제 증가·감소량으로 대조 조절 |
| 유효 대조 | **20개**를 요구하며 20개 미만은 `insufficient_controls` |

음수 count가 필요한 대조는 제외하고 유효 수·질량 오차를 기록한다.
Query의 발현으로 질량을 맞출 수 있으나 모델 반응·평가 진단으로 대조를 고르지 않는다.
각 **유형·fold·모델·seed**에서 훈련 donor의 원래 embedding으로 축을 고정한다.

```text
a[c] = mean_train_disease(donor centroid[c]) − mean_train_control(donor centroid[c])
u[c] = a[c] / ||a[c]||
t = dot(변경 표현 − 원본 표현, u[c])
rank = (대조 t < 표적 t인 수 + 0.5×동점 수) / 유효 대조 수
```

원래 축·centroid·reference 좌표를 교란 뒤 다시 계산하지 않는다. 유형을 섞은 축은 쓰지 않는다.
양수는 해당 자료의 학습 질환군(ASD 또는 Dup15q) 방향이며 P2에서 그 분리는 학습 목표에 포함됐다.
따라서 양수 donor 수만으로 생물학적 성공을 선언하지 않고 대조 대비 특이성·dose 반응·축의 평가 성능을 함께 본다.
축이 약하면 탐색적 방향이고 0 축은 N/A다. Rank는 상대 순위이지 정확도나 p값이 아니다.
Rank·표적−대조 투영·방향 donor 수·이동량을 보고하며 모델 내부 RMS scale과 no-op 오차를 함께 남긴다.

## 8. C3/C4의 frozen 재입력 조건

- 가중치·원래 topology·reference 좌표를 고정하고 query 하나의 count만 변경한다.
  Feature·발현 의존 attention은 다시 계산하되 전체 kNN·PPI·HVG·공발현을 새로 fit하지 않는다.
- scGAE는 저장한 mean/std를 그대로 사용하며 변경 query를 넣어 scaling 통계를 다시 구하지 않는다.
- scNET의 query는 cell branch와 gene feature에 영향을 주는 경로 모두에서 갱신한다.
- scGNN feature→GAT는 저장한 같은 Tensor 모듈로 재추론한다. 새 encoder를 생성하거나 native loss로 다시 학습하지 않는다.
- CGCompass는 query별 token ID·순서·실제 edge를 고정해 원본·표적·모든 대조가 공유한다.
  `eval()`만 적용한 채 loader의 무작위 edge/token 선택을 다시 실행하지 않는다.
- 원본 표현 재현·반복 no-op·factor=1을 확인한다. 실제 count·모델 입력·token 변화도 저장한다.
- `zero_input_change`, `unsupported_gene`, `input_transform_no_change`, `embedding_change_at_noise_floor`를 구분한다.
  전체/유효 query 분모·표적 count=0 비율을 보고하고 반응한 세포만 고르지 않는다.
- 기본은 원래 library 분모 고정, 보조는 변경 후 재계산이다. 둘 다 실제 RNA 질량을 대조와 맞춘다.
  가상 소수 count는 원본 관측 UMI를 덮어쓰지 않는다.
- 주변 세포로 전파된 변화와 query 연결 재계산은 별도 보조 조건이다.
  주결과에서 context graph를 train-only로 바꾸거나 교란 후 checkpoint를 갱신하지 않는다.

무작위 edge 표집 근거:
[CGCompass dataset](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/data/single_cell_dataset.py).
미지원 adapter·표적은 `unsupported`로 보고하고 성공한 모델만으로 네 모델 교란 비교 완료라고 쓰지 않는다.

## 9. 실행 순서와 산출물

1. Cohort·label mask·node feature·graph hash·선형 head·loss 수식·optimizer·budget를 고정한다.
2. 작은 공통 panel에서 네 adapter의 Tensor 경로·의도한 branch gradient·loss 수치 일치·no-op를 점검한다.
3. 각 donor fold/LPO에서 encoder를 새로 초기화해 아래 수의 fit을 수행한다.
   다른 fold의 진단을 학습한 checkpoint를 재사용하지 않는다.
4. Encoder를 고정하고 동일 probe·shift·C3/C4를 평가한다.
5. **P2 네 encoder 비교표**에 AUROC·kNN·C3·C4·coverage·비용·학습 완료를 함께 제시한다.

| 자료 | 네 GNN | GCN·MLP | P2 전체 fit |
|---|---:|---:|---:|
| Velmeshev: 3-fold×3seed | 36 | 18 | 54 |
| Perez: 9-LPO×3seed | 108 | 54 | 162 |
| 합계 | **144** | **72** | **216** |

P1의 36fit을 더하면 전체 neural fit은 252개이며 양 자료의 PCA50은 별도 고정 참조다. P2의 자료×모델×seed 집계는 36묶음이며 각 묶음 안의 3fold 또는 9LPO를 모두 요구한다. 일부 fold·seed를 완료했다고 전체 순위를 확정하지 않는다.

P2 전용 작업은 **`/workspace/asd-ndd-model/GNN_pilot/P2/`** 아래에 모은다.

| 구분 | 프로젝트 루트 기준 경로 | 내용 |
|---|---|---|
| 설정 | `GNN_pilot/P2/configs/p2_diagnosis_loss_v1.yaml` | 진단 공통 loss·sampler·예산·seed·평가 설정 |
| 구현 | `GNN_pilot/P2/src/gnn_p2/` | Tensor adapter·공통 진단 loss·공통 trainer |
| 실행 진입점 | `GNN_pilot/P2/scripts/` | 학습·표현 추출·C3/C4·보고서 실행기 |
| 결과 | `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/` | Run별 checkpoint·표·그림·로그·manifest |

공통 입력·분할·평가 코드는 `Common/`, 공유할 원본 모델 자산은 `GNN_pilot/assets/`를 사용한다.
P2 학습 checkpoint와 실행 결과는 P2 결과 폴더에 저장한다.
공개 실행기는 `Common/src`와 `GNN_pilot/P2/src`를 module 경로에 연결해 `gnn_p2`를 사용한다. P2 README의 현재 실행 안내을 기준으로 한다. `train_diagnosis.py --model scgae`는 scaled_v2로 직접 연결하며 GPU 감독기의 특수 redirect에 의존하지 않는다. 구 TF compiled 경로는 현재 주실행 진입점이 아니다.
P1의 구현·설정·결과를 P2 경로에 섞지 않는다.

YAML·Python 구현과 실행 산출물은 생성되어 있으며 양 자료의 남은 학습·평가를 추적 중이다. 학습 manifest의 3,000-update 종료만으로 최종 완료를 세지 않는다. 수정된 backend 계약·CPU canonical 재입력·공통 평가·C3/C4와 `completion.json`을 확인하고 주집계에서 채택한 실행만 센다. `evaluation.json`의 `embedding_evaluated_perturbation_pending`은 embedding 평가 단계의 기록이므로 최종 완료 판정으로 쓰지 않는다.
Run에는 code/asset hash·변경 module·optimizer 변수·label 접근·graph·loss bag·완료 step을 저장한다.
주결과의 모델 선택은 탐색으로 보고하고 test를 본 뒤 loss·λ·gene·graph를 조절하지 않는다.
선정까지 포함한 검증은 outer 훈련 안의 inner 선정 또는 별도 뇌 cohort에서 수행한다.
새 donor 단계는 평가 발현까지 encoder·graph 학습에서 제외하고 모델별 추론 adapter를 검증한다.
특히 scNET의 세포 축 parameter와 scGAE의 고정 adjacency 크기를 확인한다.
구조 효과는 이후 공통 모델 안에서 해당 모듈만 바꾸는 대조로 분리한다.
C3/C4는 입력 민감도이며 실측 perturbation 후 전사체나 치료 반응의 정답 검증은 아니다.
