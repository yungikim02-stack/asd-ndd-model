# P2 · 전체 데이터 재분석과 후속 검증

서버: **d6** · 설계 고정: **2026-11-12**  
설정: [동결된 JSON](../P2/configs/p2_full_followup_20261112.json) · protocol `p2_full_followup_v1`, revision 1.1

P2의 Velmeshev와 Perez 모두 원본 singlet 전체 범위를 사용한다. 기존 P1과 과거 수치 artifact는 유지한다. 현재 감독 서비스가 새 Velmeshev 학습, 두 자료의 추가 분석, 검정과 최종 보고서 갱신을 이어서 수행한다. 실행 중인 결과를 완료한 결과로 표시하지 않는다.

## 자료와 모델

| 항목 | Velmeshev | Perez |
|---|---|---|
| 원본 세포 | **99,634개 모두** | **97,412개 모두** |
| 원래 주석 | 17개 cell type | 11개 cell type |
| Context | ACC40,510 · PFC59,124세포 | 50 DIV21,037 · 100 DIV45,275 · 150 DIV31,100세포 |
| 분석 그룹 | ASD15 · control16, 31donor | Dup15q3 · control3, 6iPSC line |
| 분할 | 진단을 입력하지 않은 KFold3, shuffle/seed20261105, donor ID 정렬 후 고정 | 기존9개 leave-pair-out 유지 |
| Context와 분할 | 같은 donor의 ACC/PFC를 같은 fold에 둠 | 같은 line의 모든DIV를 같은 fold에 둠 |
| 주 질환 평가 유형 | 최소20세포 기준 적격 donor를 사용한 고정17개 유형 | 6line 모두 최소20세포인 고정10개; AST는 질환 평가만 제외 |
| Context별 평가 | ACC15 · PFC16개 적격 유형 | 50DIV4 · 100DIV8 · 150DIV8개 |
| 새 학습 수 | 6모델×3fold×3seed = **54회** | 기존 전체DIV 실행의 **162회** 계속 진행 |

두 자료 모두 네 GNN **scNET·scGNN2.0·scGAE·CGCompass**, 학습형 baseline **GCN·MLP**, 고정 참조 **PCA50**을 비교한다. 512gene·32차원 표현을 기본으로 하고 CGCompass는 그중128gene+CLS·64차원이다. 모든 원래 세포를 표현에 유지하며, 평가 불가 유형·그룹은 평가 표에 NA와 이유를 남긴다.

신규 Velmeshev 학습은 각 유형·클래스에서 훈련 donor를 균일하게 최대2명씩 뽑고 donor당 최대8세포를 사용한다. 모든 적격 donor가 반복 sampling에 참여할 수 있고, 실제 노출 횟수를 감사한다. 공통 BCE+ranking, AdamW와 **3,000 update×3seed**는 유지한다. 고정 logit에서 donor loss/gradient 추정량의 평균은 전체 donor 목표와 같지만, BatchNorm이 있는 CGCompass 등의 stochastic forward와 학습 궤적이 전체-bag 실행과 동일하다는 주장은 하지 않는다. 실제 minibatch는 모든 비교 모델에서 같은 규칙과 seed를 사용한다.

## 추가 분석 1 · 표적의 실제 발현 방향

- 원본 raw counts를 **donor/line×cell type×영역/DIV**별로 합산한다. 전체 feature의 pseudobulk와 검출 세포 수를 보존한다.
- Velmeshev 표적은 **CHD8·SHANK3·SYNGAP1·ARID1B**, Perez는 **UBE3A·GABRB3·GABRA5·GABRG3**다.
- 주 분석은 condition-only NB Wald 검정과 poscounts size factor를 사용한다. 그룹당20세포, 조건당3개 그룹과 사전 count 기준을 만족해야 한다.
- age·sex·PMI·RIN·batch 보정은 사전 고정한 별도 secondary 모형이다. 표본 부족·결측·설계 rank 부족은 NA로 남기며 유리한 p값을 위해 보정항을 바꾸지 않는다. RIN은 사람의 고정 특성이 아니라 영역/샘플별 값일 수 있으므로 해당 단위에서 확인한다.
- 전체 cohort NB 결과는 관측된 연관 발현을 설명한다. 이후 marker·방향 설정은 **훈련 fold의 pseudobulk profile만** 사용한다.

DESeq2의 counts/설계 원칙은 [공식 vignette](https://www.bioconductor.org/packages/devel/bioc/vignettes/DESeq2/inst/doc/DESeq2.html)를 따른다. 통계 환경은 기존 학습·분석 환경을 바꾸지 않은 `.envs/stats/`다.

## 추가 분석 2 · 질환 marker와 단일 유전자 입력 반응

기존 유형-marker C3는 유지하고 **질환-marker C3′**를 추가한다. 훈련 profile에서 공동 지원128gene 안의 증가·감소 marker를 각각 최대10개 정한다. 사전 단일 표적8개는 signature 선정에서 제외한다. 기본 signature는 증가gene1.5배·감소gene0.5배, 보조는2배·0.25배이며 반대 방향 signature도 검사한다.

단일 유전자 C4의 원래 배수는 유지하고 실제 훈련 발현 방향과의 관계를 함께 기록한다. 각 평가 그룹×유형×context에서 최대2개 query를 고정하고, 같은 실제 RNA 증가·감소량을 맞춘 대조20개와 비교한다. Query·대조의 선택은 모델이나 학습 seed의 성능을 보고 바꾸지 않는다.

출력은 다음을 함께 포함한다.

- **Signed projection delta:** `(z변경−z원본)·u`, u는 훈련 데이터에서 구한 단위 질환 축.
- **대조 대비 투영 차이:** 표적 delta − 실제 count 변경량을 맞춘 대조 delta 평균.
- **Percentile:** 대조 분포에서의 상대 순위. p값이나 성공 확률이 아니다.
- 실제 변경량0·미발현·불충분 대조·축 미정의·CGCompass bin 불변과 실제 control gene ID, RNA 질량.

Raw 투영 단위는 모델마다 달라 절대 크기로 순위화하지 않는다. 원래 library 고정과 재계산을 모두 저장한다. 비무작위 생물학적 표적을 matched gene과 비교한 결과에 검증되지 않은 환자 수준 p값을 붙이지 않는다.

## 추가 분석 3 · 질환 축과 유형 정보 분해

훈련 reference에서만 표준화하고, donor/type 균형을 맞춘 진단 차이의 평균으로 단위 축을 만든다. **원본·질환 축1차원 성분·직교 잔여 성분**에서 같은 heldout 그룹의 유형 BA/macro-F1·kNN과 진단 AUROC를 계산한다.

주 kNN은 세 공간 모두 Euclidean, k30이고 k10·50을 보조로 쓴다. Cosine은 원본·잔여 성분에서만 보조로 계산한다. 1차원 cosine은 두 방향으로 퇴화하므로 NA다. 같은 조건의 reference만 사용하는 결과와 전체 조건 결과도 구분한다.

이 분석은 낮은 순도가 유형 정보 소실과 함께 나타나는지, 유형 분류는 가능하지만 이웃 거리 구조가 달라졌는지 확인한다. 한 선형 축을 제거했다고 모든 질환 정보가 제거된 것으로 해석하지 않는다. 축이 정의되지 않거나 충분한 marker profile이 없으면 해당 분석에 NA를 남긴다.

## 추가 분석 4 · 사전 가설과 FDR

| 검정군 | Velmeshev 계획 수 | Perez 계획 수 |
|---|---:|---:|
| 표적 NB primary · 유형×영역/DIV | 136 | 132 |
| 공변량 보정 NB secondary | 136 | 132 |
| 모델×context의 heldout macro AUROC | 21 | 28 |
| 모델×유형×context의 heldout AUROC secondary | 357 | 308 |

각 데이터셋·검정군 안에서 **BH-FDR**, 임의 의존성에 대한 보수적 **BY**를 함께 계산한다. 미계산 p/q는 NA로 표시하고, 보정 내부에서는 계획된 검정군 크기를 유지하기 위해1을 넣는다. Pooled pseudobulk는 별도 secondary 기술 결과이며 위 primary 검정군에 섞지 않는다.

지도학습한 P2의 전체 embedding을 고정하고 전체 라벨을 섞는 global permutation p값은 만들지 않는다. 그런 전체 CV null은 encoder와 후단을 매 순열에서 다시 학습해야 한다. [Scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html)도 CV permutation에서 estimator를 다시 fit한다.

이번 조건부 검정은 **현재 fold의 학습에 쓰지 않은 평가 donor 라벨만** 바꾼다. 원래 split 생성과 전체 유형 적격성 선택 조건을 재현하는 배정만 남기고, 관측 배정을 포함한 정확한 null을 열거한다. 나머지 훈련 라벨·현재 fold의 모델·probe는 고정한다. Fold p값은 Bonferroni min으로 합치므로 가설은 ‘적어도 한 평가 fold의 예측 연관성’이며 ‘전체 CV 평균의 global null’과 다르다.

실제 metadata를 기준으로 Velmeshev의 합법 배정은 fold별17/330·80/210·48/210이다. Perez는 진단으로 구성한 기존9개 LPO를 고정하면 각 fold의 합법 배정이 하나여서 조건부 p=1이다. 이는 동등성이나 생물학적 신호 부재의 증명이 아니다. 검정 해상도와 선택 조건을 결과에 함께 표시한다.

## 위치와 접속 종료 후 실행

| 용도 | 절대경로 |
|---|---|
| 전체 작업 감독 상태 | `/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/status.json` |
| 감독 로그 | `/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/supervisor.log` |
| Velmeshev 준비 데이터 | `/workspace/asd-ndd-model/Common/data/metadata/gnn_benchmark_velmeshev_full_v1/velmeshev/` |
| Velmeshev 새 실행 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_velmeshev_all_regions/` |
| 두 자료의 추가 분석 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/` |
| 통계용 pseudobulk | `/workspace/asd-ndd-model/Common/data/metadata/p2_full_pseudobulk_v1/` |

Velmeshev 준비 행렬과 통계 환경·추가 분석은 `/inputs/research-storage/`의 해당 task 저장소를 프로젝트에서 심볼릭 링크로 참조한다. Velmeshev 모델 결과는 `/data1`의 새 run 폴더에 둔다. 완료된 임시 forward cache는 SHA 검증한 lossless archive로 저장 공간을 줄이며 가중치·임베딩·효과 표는 바꾸지 않는다.

`asd-ndd-p2-full-followup.service`와 기존 `asd-ndd-p2-perez-full.service`는 사용자 systemd 서비스이며 `Linger=yes`로 접속 종료와 독립적으로 실행한다. 현재 GPU 드라이버 장애가 있어 CPU fallback으로 진행하고, 정상화된 GPU1만 다시 사용할 수 있다. GPU0을 reset하거나 다른 사용자의 작업을 종료하지 않는다.

```bash
systemctl --user status asd-ndd-p2-full-followup.service
cat '/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/status.json'
tail -f '/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/supervisor.log'
```

이전 Perez-only 보고서 갱신기는 전체 P2 보고서의 새 실행 소유자를 존중해 옛 Velmeshev subset을 다시 게시하지 않는다. 두 자료와 추가 분석을 마치고 독립 검증을 통과한 뒤 현재 열려 있는 P2·공통 보고서와 그림을 자동 갱신한다.
