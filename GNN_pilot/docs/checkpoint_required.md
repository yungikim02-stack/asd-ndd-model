# GNN 비교안 A — 공개 사전학습 체크포인트 고정

작성일: 2026-11-11  
설계 재점검: 2026-11-11 — 모델 목록 유지, 평가 계약·고정 추론 통과 조건 보완.  
작업 위치: /workspace/asd-ndd-model  
상태: 조사·설계. 설치·가중치 다운로드·모델 실행은 수행하지 않았다.

**목표는 여러 GNN을 비교해 구조 차용의 후보를 찾는 것이다.**
이 안에서는 공개된 사전학습 GNN과 입력 자산을 사용하고 Velmeshev에서 encoder를 추가 학습하지 않는다.
학습을 허용하는 별도 설계는 [비교안 B](training_allowed.md)에 있다.

## 1. 비교 모델

| 모델 | 그래프와 주요 구조 | 관찰할 차이·차용 후보 | 사전학습 |
|---|---|---|---|
| **CGCompass** | 세포마다 gene graph. TF–target·공발현·염색체 관계, GNN + Transformer, gene text 특징 | 관계별 메시지 전달과 전역 attention을 함께 사용하는 방식 | 대규모 세포 자료의 자기지도 사전학습 |
| **scDeepSort, human Brain** | 발현을 edge 가중치로 사용하는 cell–gene 이분 그래프. 수정한 GraphSAGE, 유전자별 공유 confidence | 발현 가중 aggregation과 유전자별 신뢰도 조정 | 참조 atlas의 cell type 라벨을 사용한 지도 사전학습 |

두 조건 모두 GNN을 사용하므로 GNN 모델 간 성능 비교가 된다.
CGCompass 하나에 비GNN baseline을 붙여 이를 GNN 모델 간 비교라고 부르던 이전 구성은 대체한다.

CGCompass는 범용 세포 표현과 zero-shot 실험, 공식 사전학습 가중치를 제공한다.
공식 압축파일 목록에서 CGCompass_pretrain_weights.pt와 noGNN 대조 가중치를 확인했다.
[원논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC12485608/),
[공식 배포](https://zenodo.org/records/14650474)

scDeepSort는 참조 atlas에서 학습한 weighted GNN으로 새 세포를 처리하는 모델이다.
공식 문서에 pretrained 추론이 있고 human Brain이 지원 조직으로 기재되어 있다.
공식 release API에서 pretrained.tar.gz 배포 항목도 확인했다.
별도 학습 예제의 Brain 지정만을 사전학습 모델의 존재 근거로 사용한 것은 아니다.
[원논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC8643674/),
[공식 pretrained 추론](https://scdeepsort.readthedocs.io/en/master/get_started.html),
[지원 조직](https://github.com/ZJUFanLab/scDeepSort/wiki/Human-tissues-and-cell-types),
[배포](https://github.com/ZJUFanLab/scDeepSort/releases/tag/scDeepSort)

scDeepSort는 질환 전용 모델이 아니다. cell type을 학습한 표현에 동일 유형 내부의 질환 정보도
남아 있는지를 이번 실험에서 평가한다. 사전학습 annotation의 유형·성숙도 차이를 기록한다.
미리 질환 성능이 좋다고 가정하지 않는다.

**공개 경로·코드 검토와 실제 로딩 검증은 구분한다.**
이번에는 가중치 본문을 내려받아 로딩하지 않았으므로 두 모델 모두 실행 전 자산·입력 검증이 필요하다.
scDeepSort의 reference gene feature·지원 발현 자료도 checkpoint와 함께 준비해야 한다.

## 2. Baseline

| 기준선 | 역할 |
|---|---|
| CGCompass 공식 noGNN 사전학습 모델 | 같은 사전학습 자료에서 그래프를 사용한 시스템의 이득을 보는 대조 |
| scDeepSort의 GNN 입력 cell feature | GNN 이전의 발현 가중 gene-feature projection에 이미 신호가 있는지 확인 |
| 훈련 fold PCA | 발현 차원 축소만으로 얻는 질환 성능 |
| 기존 LangCell — 보조 참조 | 앞선 LLM 파일럿과의 연결 |

GNN 주비교는 CGCompass 대 scDeepSort다. Baseline은 이 비교를 보조한다.
scDeepSort의 입력 feature와 최종 표현 차이에는 aggregation 외의 학습된 변환도 들어가므로
그 차이를 그래프 연결만의 효과로 해석하지 않는다.
PCA와 평가용 분류기의 fitting은 허용한다. 고정 조건은 사전학습 GNN encoder에 적용한다.

## 3. 분석 순서

1. **공식 자산 고정:** checkpoint, gene 순서, reference feature, 코드 commit, 공식 입력 변환을 기록한다.
2. **표현 추출:** CGCompass는 공식 cell CLS/readout, scDeepSort는 최종 cell-type linear classifier 직전의 cell 표현을 추출한다.
3. **동일 평가:** 같은 donor·cell type·context에서 평균을 만들고 동일한 질환 분류기로 비교한다.
4. **차이 해석:** coverage, node/edge 구성, batch/QC, baseline 차이를 확인한다.
5. **구조 후보 선정:** 좋은 표현을 만든 aggregation·관계 결합·readout을 후속 개발 후보로 기록한다.

scDeepSort의 cell-type softmax나 예측 라벨을 질환 embedding으로 사용하지 않는다.
기존 원 주석으로 분석을 층화하며, 모델이 새로 예측한 cell type으로 평가 세포를 바꾸지 않는다.
해당 코드에서 final linear 이전 표현을 반환하도록 추론 출력을 추가하는 것은 가중치 학습과 다르다.
[GNN 및 classifier 구현](https://github.com/ZJUFanLab/scDeepSort/blob/a12d3dc1eeaef903147aedbdfe6b021ff2dcf153/models/gnn.py)

scDeepSort는 참조 자료에서 만든 gene feature를 유지하고 query를 연결한다.
공식 전처리의 gene PCA는 제공된 support 자료로 계산되므로 그 support 버전·순서·seed도 고정한다.
Velmeshev를 추가해 gene PCA를 다시 fit하거나 query에서 reference feature를 다시 학습하지 않는다.
[공식 feature 생성·query 연결 구현](https://github.com/ZJUFanLab/scDeepSort/blob/a12d3dc1eeaef903147aedbdfe6b021ff2dcf153/utils/preprocess.py)
CGCompass의 HVG·공발현처럼 대상 자료에서 계산하는 입력 통계는 주 donor 평가의 훈련 부분에서만 계산한다.
추론 중 running statistics·dropout·random masking·가중치가 바뀌지 않는지 검사한다.

## 4. 데이터와 평가

첫 데이터는 Velmeshev2019 singlet이다.
기존 공통 cohort인 **PFC의 L2/3·L4·L5/6, 12,608세포·21 donor(ASD 12/control 9)**를 사용한다.
주 seed 20261105의 3-fold와 추가 9개 seed의 분할을 그대로 사용한다.

- **주지표:** 유형별 donor-holdout AUROC, 세 유형의 동일 가중 macro AUROC.
- **보조:** balanced accuracy, kNN 순도(k=30, 보조 10·50), 조건·유형·context 안의 batch ASW.
- **Shift 진단:** donor 균형 Energy·MMD·sliced Wasserstein, donor 라벨 순열, 방향 재현성.
- **교란·실용성:** QC-only/covariate-only 성능, gene/count coverage, 시간·메모리.

HVG·공발현이 fold마다 다르면 표현도 fold별로 저장한다.
전체 cohort에서 별도 고정한 표현의 분포·시각화는 기술 분석으로 구분하고,
서로 다른 fold의 embedding을 이어 붙여 같은 좌표의 shift처럼 해석하지 않는다.
질환 라벨은 encoder·그래프 입력에 넣지 않고 후단 분류기의 훈련 donor 라벨에만 사용한다.

### 평가 계약

기존 공통 평가 규칙과
[분류·집계 구현](../../Common/src/asd_ndd/pilot_protocol_evaluation.py)을 기준으로 다음을 고정한다.
현재 LLM 실행기에 GNN 이름을 추가하는 것만으로 이 분석이 구현되는 것은 아니다.

| 항목 | 고정할 내용 |
|---|---|
| 입력·세포 | counts에서 시작해 모델별 공식 변환 사용. 같은 cell ID·원 주석·cohort 유지, 실패한 유형/세포를 몰래 제외하지 않음 |
| Readout | 공식 추론의 출력·정규화와 차원 기록. CGCompass의 cell L2, scDeepSort의 classifier 직전 표현을 구분하고 결과를 본 뒤 pooling 변경 금지 |
| PCA | 기존 공통 symbol에서 훈련 donor로만 2,000 HVG·최대 50 PC fit |
| 질환 probe | 훈련 그룹 평균의 StandardScaler + balanced L2 logistic regression, C=1, liblinear, max_iter=2,000, threshold=0.5 |
| AUROC 집계 | 각 유형의 fold AUROC 평균 → 세 유형 동일 가중 평균. 다른 fold 확률을 합친 pooled OOF AUROC는 주지표로 사용하지 않음 |
| 반복·불확실성 | 같은 donor·fold의 paired 차이와 추가 seed 변동 보고. 반복 seed를 독립 환자로 세지 않음 |
| kNN | 같은 query/reference panel, 같은 donor의 이웃 제외. 엄격한 holdout 결과는 평가 query 대 훈련 reference로 별도 계산 |
| 거리·방향 | 같은 유형·context에서 donor 균형 추출, label-free RMS scale 보정. 한 고정 표현 안에서 계산하고 서로 다른 fold 좌표를 합치지 않음 |
| 기술 분석 | 전체 cohort로 입력 통계를 만든 분포·그림은 기술 분석으로 표기. Batch ASW는 비교 가능한 조건·유형·context 층에서만 계산 |
| 검정 | 분포 검정에 donor 라벨 순열 1,000회. 주 Energy family는 고정 비교 조건 × 세 유형, MMD·Wasserstein은 별도 탐색 family로 BH 보정 |

모델 간 원래 거리·shift 길이의 크기로 우열을 정하지 않는다.
paired bootstrap을 사용하면 같은 donor를 모든 모델·유형에 함께 재표집하고
고정 예측에 조건부인 구간이라는 한계를 표시한다.
Batch와 질환이 완전히 겹치면 질환 특이 효과를 분리했다고 해석하지 않는다.
Shift 방향이 정의되지 않는 0 벡터는 임의 값으로 채우지 않고 N/A로 보고한다.

## 5. 이 안에서 결론낼 수 있는 것

이 안은 **현재 이용 가능한 사전학습 GNN 중 어떤 표현이 유용한지**를 비교한다.
모델마다 사전학습 규모·목적·입력 정보가 달라,
성능이 높은 모델의 구조만이 우수성의 원인이라고 확정하지 않는다.
사전학습 자료와 평가 donor의 중복 여부도 별도로 확인한다.
두 checkpoint는 이 파일럿의 사전 지정 비교 조건이다.
여기서 우수 모델을 고른 후 같은 donor의 점수를 그 모델의 독립적인 최종 검증으로 재사용하지 않는다.

좋은 모델의 구조는 후속 통제 실험의 후보가 된다.
구조 자체의 효과를 확인하려면 같은 입력·학습 목표에서 해당 모듈을 교체하는 비교가 필요하며,
이는 이 안의 “encoder 추가 학습 없음” 범위를 넘어선다.

이후 같은 checkpoint와 사전 고정한 입력 규칙을 Perez에 적용해 표현의 활용성을 비교한다.
Perez에서 별도 probe를 학습하는 것과 ASD용 분류기를 그대로 이식하는 것을 구분한다.

## 6. 실행 전 통과 조건

같은 cell ID, 유효한 gene 대응, 실제 checkpoint의 완전한 encoder 로딩,
유한하고 세포 간 차이가 있는 표현, 반복 추론 안정성, donor 중복 없는 평가를 확인한다.
scDeepSort의 오래된 DGL API 등은 별도 환경에서 다루며, API 대체 시 원 추론과의 일치를 검증한다.
지원되지 않는 encoder parameter를 새로 학습하거나 무작위로 채워 frozen 결과로 보고하지 않는다.

CGCompass 공식 추론 loader에는 로딩 실패 시 일부 parameter만 가져오는 fallback이 있다.
단순히 “load 성공” 로그만 확인하지 않고 **embedding 출력 경로에서 사용하는 모든 parameter**가
checkpoint와 일치하는지 검사한다. 새 batch용 embedding·DSBN을 무작위로 만들거나
학습해 놓고 frozen 결과라고 부르지 않는다.
공식 zero-shot 설정에서 사용하지 않는 classifier head는 제외할 수 있지만,
제외한 항목과 실제 실행 경로를 기록한다.
[공식 추론 loader](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/test_clus.py)

새 batch를 추가 학습 없이 처리하는 설정, 다른 query의 유무·순서·batch 크기에 대한
출력 안정성까지 통과한 모델만 frozen 비교에 넣는다.
한 모델이 이 조건을 통과하지 못하면 A안의 두 GNN 비교는 미완료로 표시하며
남은 하나를 GNN 간 비교의 우승 모델로 발표하지 않는다.

실행 결과 제안 위치:
/workspace/asd-ndd-model/GNN_pilot/results/benchmarks/frozen_v1/

