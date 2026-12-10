# P2 전체 자료 후속 분석: pseudobulk와 통계 검정

이 문서는 P2의 실제 발현 방향과 질환 분류 결과를 검정하는 방법을 설명한다. 분석 기준은 결과를 보기 전에 고정한 [공식 설정](../P2/configs/p2_full_followup_20261112.json)의 revision 1.1이다. 이 문서와 함께 둔 JSON은 설정을 읽기 쉽게 복사한 참고 자료이며, 실행에는 공식 설정을 사용한다.

## 1. 어떤 자료를 사용하는가

| 항목 | Velmeshev | Perez |
| --- | --- | --- |
| 전체 singlet 세포 | 99,634 | 97,412 |
| 원래 유전자 feature | 65,217 | 36,601 |
| 독립 비교 그룹 | 31 donor | 6 iPSC line |
| 세포 유형 | 원래 17개 | 원래 11개 |
| 구분하여 분석할 조건 | ACC, PFC | 50, 100, 150 DIV |
| 지정 표적 | CHD8, SHANK3, SYNGAP1, ARID1B | UBE3A, GABRB3, GABRA5, GABRG3 |

원본의 세포나 유전자 열을 제거하지 않는다. 유전자 이름이 중복된 열은 원래 열 정보를 보존한 뒤 같은 이름끼리 count를 합쳐 검정한다. 이름이 없는 열은 원래 feature ID로 구분한다. 원본 H5AD는 읽기만 하고, 준비 전후 해시와 count 총합을 확인한다.

Perez의 6개 line이 서로 다른 6명에서 유래했는지는 확인되지 않았다. 따라서 line 독립성을 가정한 모델 기반 결과라는 표시를 붙인다.

## 2. Pseudobulk: 한 donor의 같은 세포를 합친다

예를 들어, 한 donor의 ACC에 있는 L2/3 뉴런들의 raw count를 유전자별로 합친다. 이렇게 만든 **donor × cell type × region** 한 줄이 비교 표본 하나다. Perez에서는 **line × cell type × DIV**로 합친다. 여러 세포를 별개의 사람처럼 세지 않는다.

준비된 집계 단위는 Velmeshev 690개, Perez 178개다. 존재하는 모든 집계를 저장하고, 실제 검정 단계에서 해당 집계에 세포가 20개 이상인지 확인한다. 전체 context를 합쳐 볼 때는 같은 donor/line의 count를 먼저 합쳐 한 표본으로 만든다.

발현 차이는 PyDESeq2 0.5.2의 negative binomial 모델로 추정한다. Raw count와 `poscounts` size factor를 사용해 library 크기를 조정하고, 질환/대조군의 log2 fold change와 Wald 검정을 계산한다. 입력과 모델의 기본 원리는 [DESeq2 공식 안내](https://bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html)와 [사용 버전의 PyDESeq2 소스](https://github.com/owkin/PyDESeq2/blob/v0.5.2/pydeseq2/dds.py)에 따른다.

검정 조건은 다음과 같다.

- 각 조건에 세포 20개 이상인 독립 그룹이 3개 이상 있어야 한다.
- 유전자 count가 10 이상인 집계 표본이 3개 이상이어야 한다.
- 설계행렬이 식별 가능하고 잔여 자유도가 3 이상이어야 한다.
- 조건을 만족하지 못하면 p-value를 `NA`로 남기고 이유를 기록한다.
- Independent filtering과 LFC shrinkage는 사용하지 않는다. Cook's distance에 따른 p-value 제외는 사용하며, outlier count를 교체하여 재학습하지 않는다.

주 분석은 `~ condition`이다. 보조 분석은 Velmeshev에서 age·sex·PMI·RIN·capture batch·sequencing batch를, Perez에서 sex와 두 batch를 함께 고려한다. 집계에 여러 batch가 섞이면 세포 수로 가중한 batch 비율을 사용한다. 상수인 항만 기록 후 제외하며, 다른 결측·완전 교란·설계행렬의 rank 부족은 `NA`로 처리한다. 유의하게 나오도록 공변량을 선택하지 않는다. 완전히 겹친 batch와 condition의 효과는 통계적으로 나눠 추정할 수 없다. [DESeq2의 설계행렬 설명](https://bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html)

모든 유전자의 추정치를 저장하되, 공식 다중검정의 유전자 대상은 사전에 지정한 표적 4개다. 다른 유전자들의 p-value는 탐색 결과이므로 별도의 확정적 발견 목록으로 해석하지 않는다. 전체 context를 합친 NB 결과는 발현 방향을 설명하는 보조 결과이며 공식 검정군을 추가하지 않는다.

## 3. 평가 donor에서 질환 AUROC를 검정한다

P2는 진단 라벨로 encoder를 학습한다. 학습을 마친 뒤 전체 donor의 라벨만 섞으면, 이미 학습에 사용한 답이 모델 안에 남아 있다. 그 방법으로 얻은 p-value를 새로운 donor의 질환 신호 검정이라고 부르지 않는다. 전체 학습 절차의 permutation 검정에는 분할·학습·예측을 포함한 절차의 재실행이 필요하다. [Ojala와 Garriga, 2010](https://www.jmlr.org/papers/v11/ojala10a.html)

이번에는 **한 fold의 평가 donor 라벨만** 바꾸는 조건부 검정을 사용한다.

1. 현재 fold의 encoder, 학습 donor 라벨, train-only probe, 평가 예측값을 고정한다.
2. 평가 donor 안에서 질환군 수를 유지하는 모든 라벨 배치를 열거한다.
3. 원래 분할 선택과 전체 cell type/context 적격성 선택을 그대로 만족하는 배치만 남긴다.
4. 각 배치에서 현재 fold의 AUROC를 다시 계산한다. 다른 fold의 모델 예측은 이 계산에 넣지 않는다.
5. 관측 AUROC 이상인 합법적 배치의 비율을 정확 p-value로 사용한다. 관측 배치도 분모에 포함한다.
6. fold별 p-value를 `min(1, 예정 fold 수 × 최소 p-value)`로 합친다. 계산할 수 없는 fold는 이 결합 안에서 1로 취급한다.

주 통계량은 seed별 AUROC를 평균하고, 미리 고정한 적격 세포 유형을 같은 가중치로 평균한 값이다. 특정 모델에서 성능이 좋은 유형만 골라 평균하지 않는다. Velmeshev의 적격 유형은 pooled 17개·ACC 15개·PFC 16개, Perez는 pooled 10개·50 DIV 4개·100 DIV 8개·150 DIV 8개다. 원래 17개/11개 유형의 세포와 embedding은 모두 남긴다.

이 검정은 **“고정된 학습 정보와 선택 조건 아래, 적어도 한 평가 fold에서 예측과 진단이 관련 있는가”**를 묻는다. 모든 fold를 합친 평균 CV AUROC의 전역 귀무가설 검정이나, 두 모델의 우열 검정은 아니다. 또한 고정한 count·annotation 패널과 선택 조건 아래 donor/line 라벨이 교환 가능하다는 가정이 필요하다. 교란요인을 제거한 인과 검정은 아니다.

새 Velmeshev 분할은 정렬한 donor ID에 라벨을 사용하지 않는 KFold 3분할을 적용한다. Seed는 20261105로 고정하며 결과에 따라 다른 seed를 찾지 않는다. 전체 유형 적격성 조건을 보존한 합법적 배치는 fold별 17·80·48개다. 이 수는 모델 성능을 보기 전에 donor 지원 구조만으로 확인했다.

기존 Perez의 9개 leave-one-line-per-condition-out 분할은 라벨을 이용해 선택되었다. 전체 분할 선택을 정확히 보존하면 각 fold의 합법적 배치가 관측 배치 하나뿐이므로 p-value는 1이다. 이는 검정력이 없는 조건부 검정이라는 뜻이며, AUROC가 0.5라는 뜻은 아니다. 더 유용한 전역 p-value를 얻으려면 라벨을 섞을 때 encoder 학습부터 다시 수행하는 별도 실험이 필요하다.

## 4. 공식 검정군과 다중검정

| 검정군 | 질문 | Velmeshev | Perez |
| --- | --- | ---: | ---: |
| `target_nb_primary` | 지정 유전자의 발현이 질환/대조군에서 다른가? | 4유전자 × 17유형 × 2영역 = 136 | 4 × 11 × 3 DIV = 132 |
| `target_nb_adjusted_secondary` | 지정 공변량을 함께 고려해도 발현이 다른가? | 136 | 132 |
| `heldout_macro_AUROC_primary` | 각 모델의 고정 유형 평균 질환 예측에 평가 fold 관련성이 있는가? | 7모델 × 3 context = 21 | 7 × 4 = 28 |
| `heldout_type_AUROC_secondary` | 각 모델·유형·context에서 평가 fold 관련성이 있는가? | 7 × 17 × 3 = 357 | 7 × 11 × 4 = 308 |

데이터셋별·검정군별로 BH q-value와 BY q-value를 계산한다. 계산 불가인 가설도 예정 분모에 포함하기 위해 보정 내부에서만 p=1을 사용하고, 결과 표에서는 p/q를 `NA`로 유지한다. BH의 FDR 보장은 독립성 또는 특정 양의 의존성 조건이 필요하며, BY는 임의의 의존성을 허용하는 더 보수적인 보조 결과다. [SciPy 공식 BH/BY 설명](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)

현재 검정은 가능한 배치를 전부 열거한다. 향후 승인된 별도 Monte Carlo 검정에서는 `p=(b+1)/(B+1)`을 사용해 p=0을 보고하지 않는다. [Phipson와 Smyth](https://arxiv.org/abs/1603.05766)

## 5. 발현 방향과 유전자 교란 결과를 연결하는 방법

전체 cohort에서 구한 NB log2FC는 실제 자료에서 RNA가 증가했는지 감소했는지 보여준다. 질환 관련 변이의 인과 효과나 단백질 기능 손실의 방향을 증명하지는 않는다. 지정 표적의 선험적 RNA 방향은 모두 `unknown`으로 둔다.

평가 donor의 C3′ marker 선택과 방향 판단에는 **해당 fold의 학습 donor만** 사용한다. 같은 donor의 context를 먼저 합친 뒤 donor마다 같은 가중치로 CP10K 평균을 내고, `log2((질환 평균 + 0.01)/(대조 평균 + 0.01))`로 방향을 구한다. 이 값은 marker 선정용 기술 통계이며 NB 검정 결과가 아니다. 학습 그룹은 각 조건 2개 이상이어야 하고, 적어도 2개 학습 donor에서 해당 유전자가 검출되어야 한다.

C3′·C4와 질환/세포유형 축 분해는 signed shift·대조 유전자 대비 차이·상대 순위·실제 변경 count·no-op 비율을 기록한다. 대조 유전자는 무작위 배정된 치료가 아니고, fold와 seed도 서로 독립인 사람 표본이 아니다. 따라서 이 결과에 cell 단위 t-test나 전체 fold의 단순 sign-flip p-value를 붙이지 않는다. 유전자 대조군 백분위는 기술적 상대 순위다.

## 6. 코드, 실행 환경, 결과 위치

서버는 **d6**, 프로젝트의 절대경로는 `/workspace/asd-ndd-model`다.

- 공통 통계 코드: [p2_full_stats.py](../../Common/src/asd_ndd/gnn_benchmark/p2_full_stats.py)
- Raw 집계와 NB 실행: [114_p2_full_pseudobulk.py](../scripts/02_evaluation/followup.py)
- 공식 검정 실행: [116_p2_full_formal_tests.py](../scripts/02_evaluation/followup.py)
- NB 전용 격리 환경: `/workspace/asd-ndd-model/.envs/stats` — Python 3.10, PyDESeq2 0.5.2. 기존 analysis/gnn 환경은 수정하지 않는다.
- Pseudobulk 원본 집계: `/workspace/asd-ndd-model/Common/data/metadata/p2_full_pseudobulk_v1/{velmeshev,perez}`
- 데이터셋별 결과: `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/{velmeshev,perez}`

데이터셋 결과 안의 `01_pseudobulk/tables/target_directions.tsv`에서 표적 방향·p/q·계산 불가 사유를 확인한다. `all_gene_results.tsv.gz`에는 모든 NB 유전자 단위의 결과를 저장한다. `04_formal_tests/tables/hypothesis_tests.tsv`에는 네 검정군 전체를, `fold_tests.tsv`에는 조건부 fold 검정과 가능한 라벨 배치 수를 기록한다.

각 계산의 완료 파일에는 설정·소스·입력·출력 해시를 남긴다. 완료한 stratum은 일치하는 해시를 확인하고 재사용한다. 준비 과정, 격리 환경, 합성 자료 검증 기록은 `/workspace/asd-ndd-model/Common/provenance/p2_full_statistics_20261112`에 보관한다.
