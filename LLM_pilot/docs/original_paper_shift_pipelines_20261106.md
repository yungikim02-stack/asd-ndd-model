# 네 모델의 원논문 분석 절차와 Velmeshev 파일럿 비교 설계

조사일: 2026-11-06  
범위: scELMo, GenePT-w, LangCell, biolord의 질환·상태 변화 분석과 사전 통제 조건.  
상태: 문헌·공식 코드 검토 및 설계 제안. 실제 Velmeshev 모델 실행이나 성능 검증 결과는 아님.

## 1. 핵심 판단

네 논문은 같은 의미의 shift와 같은 평가 지표를 사용하지 않는다.
이번 파일럿에서는 **동일 cell type의 ASD–Control 관찰 차이**를 공통 과제로 정하고,
논문별 gene deletion·text matching·counterfactual은 그 목적을 구분해 해석하는 것이 적절하다.

| 모델 | 원논문에서 확인한 질환·상태 분석 | 이번 비교에서 구분할 사항 |
|---|---|---|
| scELMo | 질환 분류 adaptor 학습 후 gene deletion에 따른 control–disease cosine similarity 변화 | 고정 표현의 질환 검출과 label로 학습한 표현의 변화는 별도 결과 |
| GenePT | 고정 gene 표현의 cell embedding, 게재본의 fine-tuned 질환 표현·UMAP | 이번 GenePT-w 고정 표현과 게재본 fine-tuned 결과를 구분 |
| LangCell | NSCLC 두 subtype의 cell–text matching·분류 및 UMAP | 원논문 과제는 정상–질환 변화량 추정과 다름 |
| biolord | 알려진 조건을 교환해 재구성한 발현, 감염 관련 gene program 및 perturbation 예측 | 조건 label이 들어간 latent 분리를 독립 검출 성능으로 평가하지 않음 |

근거 위치는 아래 모델별 원문 링크와 절/그림에 명시한다.

## 2. 모델별 원논문 pipeline

### 2.1 scELMo — 학습된 표현에서의 in silico gene deletion

원문: [Patterns 게재본](https://pmc.ncbi.nlm.nih.gov/articles/PMC12921509/),
Methods의 fine-tuning framework와 Fig. 4, Results의 in silico treatment analysis.

1. 정규화 발현과 gene 기능 설명 embedding을 결합한다. 집계는 `aa` 또는 `wa`이며 cell metadata 표현은 선택 사항이다.
2. 질환 상태 분류용 adaptor를 학습한다. 논문의 학습 framework는 classification과 contrastive loss를 설명한다.
3. 심근병증 및 대동맥 질환에서 DEG 후보를 선택하고, 해당 gene의 발현을 0으로 바꿔 embedding을 다시 계산한다.
4. Control–disease 평균 embedding의 cosine similarity 변화 `CS_after − CS_before`로 후보를 평가한다. Fig. 4는 상위 10 DEG를 다루며 `1e-4` 기준을 사용한다. GOEA·IPA·문헌으로 후보를 해석한다.

**이번 연구에 대한 해석:** 질환 label을 학습한 뒤의 결과이며, 유전자 입력 제거에 대한 민감도 분석이다.
실제 KO 후 세포가 회복되었다는 실측 근거로 바꾸어 해석하지 않는다.
논문의 `1e-4`를 다른 모델·ASD에 그대로 적용할 통계적 근거는 별도로 필요하다.

공식 [노트북](https://github.com/HelloWorldLTY/scELMo/blob/2bdbb6a80e5e184324209db0856e744dd784dcb5/In%20silico%20treatment/in-silico%20treatment.ipynb)의 추가 확인:

- Cell 2: 정규화·log1p·2,000 HVG. Cell 5: 세포 단위 무작위 80/20 분할.
- Cell 8: 제공 예제는 cross-entropy 학습을 사용한다. 논문의 일반 contrastive framework와 동일 구현이라고 단정하지 않는다.
- Cell 13: 전체 `sampled_adata`에서 DEG를 산출한다.
- Cell 15: test AnnData 전체에서 gene을 0으로 만들어 control과 disease 모두 변경된다.

이 예제를 그대로 donor 일반화 검증에 사용하지 않는다. 우리 실험에서는 donor 분할,
학습 자료에서의 gene 선택, control을 고정할지 여부를 먼저 정의한다.

### 2.2 GenePT-w — 고정 text 표현과 학습 후 표현을 구분

원문: [Nature Biomedical Engineering 게재본](https://www.nature.com/articles/s41551-024-01284-6),
[게재본 Fig. 3](https://www.nature.com/articles/s41551-024-01284-6/figures/3),
[공개 보충자료](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41551-024-01284-6/MediaObjects/41551_2024_1284_MOESM1_ESM.pdf).

1. NCBI gene 설명을 text embedding으로 만들고, 발현량으로 가중해 GenePT-w cell 표현을 얻는다.
2. 게재본 Fig. 3은 fine-tuned 표현으로 심근병증 test 환자의 질환별 UMAP을 제시한다.
3. 보충자료 §2.1의 cell-type 평가에서는 cosine 10-NN을 사용하고, 2층 MLP로 256차원에 투영하는 fine-tuning도 비교한다.
4. 보충자료 §3/Fig. 10은 **GenePT-s**의 질환·환자별 UMAP이다. 이를 GenePT-w 결과로 옮겨 쓰지 않는다.

**확인 범위:** 게재본 본문은 구독 제한으로 전체 Methods를 읽지 못했다. 공개 초록·Fig. 3·보충자료와
공식 구현을 확인했다. 질환 fine-tuning의 정확한 loss·환자 split 비율·학습 설정은 미확인으로 남긴다.
Cell-type MLP 세부를 질환 실험의 세부라고 단정하지 않는다.

공식 [aorta 예제](https://github.com/yiqunchen/GenePT/blob/3602699e7425a7be577771f8f07e218db6c79b9f/aorta_data_analysis.ipynb)는
`X @ gene_embedding / n_genes`와 cell-level 무작위 split을 사용한다.
예제와 게재본의 정규화·fine-tuning 차이를 확인하고 사용한 변형을 명시해야 한다.
이번 고정 GenePT-w에 scELMo adaptor를 붙인 결과를 원래의 고정 GenePT-w로 보고하지 않는다.

### 2.3 LangCell — 질환 subtype과 텍스트의 정렬

원문: [ICML 2024 논문](https://proceedings.mlr.press/v235/zhao24u.html),
[공개 논문](https://arxiv.org/pdf/2405.06708), §3.1–3.4, §4.2.2, Fig. 5/Table 2, Appendix D.2.

1. Raw counts를 library size 및 사전학습 gene별 기준값으로 보정하고 발현 순위를 token sequence로 만든다.
2. 사전학습 cell encoder의 CLS 표현을 projection한다.
3. 두 질환의 설명을 text encoder에 넣고 cell–text similarity와 matching score를 결합한다.
4. NSCLC의 LUAD/LUSC malignant cell 2,658개에서 zero-shot subtype 분류를 수행한다.
   UMAP, accuracy, macro-F1을 제시한다. 두 군 모두 암이며 정상–환자 비교가 아니다.

**이번 연구에 대한 해석:** Cell embedding만 추출해 ASD–Control shift를 보는 것은 우리가 정의하는
추가 평가 과제다. 원논문에 동일한 ASD centroid-shift 검증이 있었다고 서술하지 않는다.
공통 embedding 평가에는 cell encoder만 사용한다. 후보군 공통의 진단 설명을 사용하는 zero-shot
분류와, 각 세포의 정답 진단을 input에 넣는 것은 구분한다.

공식 [tokenizer](https://github.com/PharMolix/LangCell/blob/69e41ef2fae485b67703294b50f3150bb1d5bb9b/data_preprocess/utils.py)와
[bundled Geneformer](https://github.com/PharMolix/LangCell/blob/69e41ef2fae485b67703294b50f3150bb1d5bb9b/geneformer_001/geneformer/tokenizer.py)는
지원 Ensembl gene 및 입력 길이 제한을 적용한다. 다른 모델처럼 임의의 2,000 HVG로
제한하는 것을 기본 규칙으로 삼지 않는다.

### 2.4 biolord — 조건 교환에 따른 재구성 발현 변화

원문: [Nature Biotechnology 논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC11554562/),
Fig. 1–2, Counterfactual predictions expose infection gene programs, Methods.

1. 발현과 known attributes로 속성별 latent·cell별 unknown latent·generator를 함께 학습한다.
2. 마우스 간세포 감염 분석에서는 감염 상태·공간 zone·시간을 제공한다.
3. Control cell의 다른 속성은 유지하면서 감염 상태를 교환해 counterfactual 발현을 생성한다.
4. 원래 발현과 예측 발현의 차이를 UMAP 및 gene별 paired t-test/GSEA로 분석한다.
   Drug task는 실측 발현과 counterfactual의 R², gene perturbation은 DEG MSE 등을 사용한다.

**이번 연구에 대한 해석:** 원문의 paired pair는 같은 cell의 관측값과 모델 예측값이다.
실제 ASD donor와 Control donor를 일대일 대응시키는 설계가 아니다.
질환 label이 들어간 full latent의 질환 분리는 독립 검출 지표가 아니며,
질환을 known attribute로 넣었을 때 unknown latent의 질환 신호가 약해지는 것도 모델 목적과 함께 해석한다.

원문과 [공식 코드](https://github.com/nitzanlab/biolord/blob/b7688790e49728d7f8d0906b980a629de484b19b/src/biolord/_module.py)는
unknown code를 cell index별로 최적화한다. 새 donor 세포를 frozen encoder처럼 바로 처리한다고
가정하지 않는다. 기존 cell의 X만 바꾸고 같은 index로 latent를 다시 읽는 것도 gene deletion 추론이 아니다.

## 3. 비교 전에 고정할 조건

아래는 조사에 따른 **설계 제안**이다. 기존 실행 config를 수정하거나 실제 검증한 것은 아니다.

| 항목 | 공통으로 고정할 내용 | 모델마다 유지·기록할 차이 |
|---|---|---|
| Cohort | 동일 Velmeshev ASD/Control donor·sample·cell ID, epilepsy-only 포함 여부와 결측 처리 | 원 연구와 로컬 subset의 범위 차이 |
| 분석 단위 | 동일 cell type, 가능하면 같은 region; neuron은 subtype 구성도 확인 | 각 type에서 평가 가능한 donor·세포 수 |
| QC·원본 | 동일 QC 통과 cell 집합, 원본 counts 보존 | 추론 실패·입력 부족 cell과 제외 이유 |
| Gene | Symbol↔Ensembl mapping·중복 합산·원본 gene universe를 고정 | Vocabulary·gene embedding coverage·token truncation |
| 전처리 | 같은 raw counts에서 시작하고 변환 이력 저장 | 각 모델의 공식 정규화·rank encoding·likelihood 유지 |
| 학습 정보 | 표현 학습에서 diagnosis 사용 여부, 허용 covariate, frozen/학습/추가 적응 구분 | 사전학습 지식·학습 비용과 supervised model의 label 양 |
| 평가 분할 | 모든 sample/region을 donor 단위로 함께 배정; 같은 train/validation/test manifest | Dataset 학습 모델의 test-time 처리 |
| 표현 | 비교할 layer·pooling·차원을 사전에 선택하고 고정 | scELMo aa/wa·GenePT 변형·LangCell CLS projection·biolord latent 성분 |
| Downstream | 같은 classifier·scaling 규칙·튜닝 범위; fit은 train에만 | 학습 seed·추론 비용·원래 차원 |
| Shift | 같은 donor 가중치·대조군·cell type·bootstrap/permutation 규칙 | 각 공간 내부 거리 및 null; raw norm으로 모델 순위 결정 금지 |
| 공변량 | Capture/seq batch·region·age·sex·PMI·RIN 점검; 같은 조정 및 민감도 분석 | 완전 confounding이면 구분 불가로 명시 |
| 해석 | 같은 pseudobulk/DEG/pathway reference 및 version | 같은 자료의 DEG 일치는 탐색적 근거; 외부 검증과 구분 |

같은 데이터셋을 사용한다는 이유로 네 모델에 같은 log-normalized X나 HVG 2,000개를 강제하지 않는다.
대신 기본 분석은 공식 입력을 보존하고, **공통 유전자 교집합 분석을 보조 민감도 분석**으로 수행한다.
공통 gene 비교에서도 LangCell의 cell별 token 제한까지 같아지는 것은 아니다.

scELMo와 GenePT-w에 동일 gene embedding 파일·집계·정규화를 쓰면 계산이 같거나
매우 유사해질 수 있다. scELMo의 LLM 생성 gene 설명과 GenePT의 NCBI 설명 등 **실제 자산과
계산 차이를 확인한 후** 서로 다른 모델 결과로 보고한다.

## 4. 이번 파일럿의 공통 평가안

### 4.1 먼저 볼 것은 관찰 ASD–Control shift

```text
공통 counts + donor/cell-type metadata
    → 모델별 입력 처리
    → 고정된 representation 추출 또는 명시한 학습
    → donor × cell type별 평균 embedding
    → 같은 평가 규칙으로 질환 구분·shift 재현성·공변량 영향 비교
```

Cell type c, donor d에 대해 `m[d,c] = mean(cell embeddings)`를 계산하고,
`Δ[c] = mean_ASD(m[d,c]) − mean_Control(m[d,c])`로 donor를 균형 있게 반영한다.
별도 학습 공간·별도 모델의 Δ 벡터끼리는 직접 cosine을 계산하지 않는다.

평가 우선순위 제안:

1. **질환 구분:** donor centroid에 같은 정규화+regularized logistic regression을 적용하고,
   donor holdout의 balanced accuracy/AUROC와 불확실성을 보고한다. 표본이 부족한 type은 보류한다.
2. **Shift 재현성:** 같은 고정 embedding 공간에서 donor subset 간 방향 일치, donor bootstrap,
   모델 내부 null 대비 거리의 표준화 효과를 본다. 전체 공간을 다시 학습하면 축 정렬 없이 방향을 비교하지 않는다.
3. **특이성:** 공변량만 쓰는 baseline, region/subtype 제한 및 공변량 조정 결과를 비교한다.
   모델이 donor·나이·세포 구성 차이를 포착한 것인지 점검한다.
4. **생물학적 일치:** 독립 donor 단위 pseudobulk DEG/pathway와 연결한다.
   동일 자료에서의 일치는 탐색적 설명으로 표시한다.

Permutation은 세포가 아니라 donor 단위로 하고, region/batch 등으로 인한 교환 가능성도 확인한다.
Bootstrap의 독립 단위도 donor다. UMAP은 공통 색상·seed·이웃 설정으로 시각화하되 순위 지표로 쓰지 않는다.

### 4.2 학습 조건을 숨기지 않고 네 모델을 비교하는 방법

| 분석 | 포함 조건 | 보고할 의미 |
|---|---|---|
| Diagnosis를 표현 학습에 사용하지 않는 비교 | scELMo/GenePT 고정 gene 표현, LangCell 고정 cell encoder; biolord는 disease를 known attribute로 넣지 않는 별도 학습 | 질환을 직접 가르치지 않은 상태에서의 신호; frozen/대상 데이터 학습은 구분 |
| Supervised 비교 | scELMo adaptor·GenePT 추가 학습·LangCell fine-tuning·biolord disease conditioning을 사용할 경우 | 같은 train donor의 label만 허용하고 label·학습 예산·과제 차이를 명시 |
| 모델별 후속 해석 | scELMo gene deletion, biolord attribute swap 등 | 기전 탐색용 모델별 분석; 같은 현상의 동일 score라고 순위화하지 않음 |

특히 **biolord의 holdout 추론을 먼저 검증해야 한다.**

- 전체 cohort를 diagnosis 없이 학습한 뒤 downstream classifier만 donor 분할하면,
  test donor의 발현은 표현 학습에 이미 쓰였다. 이는 transductive 탐색이며 완전히 새로운 donor 추론 성능이 아니다.
- 엄격한 holdout 비교에는 train donor로 모델을 학습하고, test diagnosis를 사용하지 않는
  새 cell latent 추론 절차가 필요하다. 고정 generator에서 입력 발현의 latent를 최적화하는 방식은
  가능한 설계안이지만, 현재 구현·검증하지 않았으며 원논문의 기본 API로 제공된다고 주장하지 않는다.
- 이 절차가 검증되기 전에는 biolord의 transductive 결과와 나머지 모델의 inductive 결과를
  같은 조건의 일반화 점수로 순위화하지 않는다. 표에 조건과 미측정 항목을 남긴다.

### 4.3 Gene deletion을 추가할 경우

이번 공통 1차 평가는 관찰 shift다. 입력 gene 제거까지 비교하려면 별도 실험을 정의한다.

- 모든 모델에 동일한 후보 gene·평가 cell·Control reference를 사용한다. 후보는 train 자료에서 정한다.
- ASD cell만 변경할지 양 군을 변경할지, 원 counts에서 0으로 만들지 변환된 값에서 만들지 정한다.
- Library size 재계산·재정규화·LangCell 재tokenization 규칙을 기록한다.
- 발현량·검출률 등을 맞춘 무작위 gene 대조를 둔다.
- biolord attribute swap은 gene deletion과 다른 개입이다. 네 모델의 같은 intervention으로 취급하지 않는다.
- 원자료의 변화 민감도와 실제 유전자 억제의 생물학적 효과를 구분한다.

## 5. 실행 전에 확정할 최소 결정

1. 최종 donor·cell·region/subtype 목록과 공통 cell ID manifest.
2. Diagnosis를 사용하지 않는 표현 분석을 주 분석으로 할지, supervised 비교도 할지.
3. 네 모델의 자산·학습 방식·출력 성분·metadata 사용 조건.
4. biolord의 새 cell 추론 가능성 및 transductive/inductive 결과 표시 방식.
5. 공통 donor split, primary metric, 정규화/분류기 튜닝 규칙, 불확실성 산출 방식.
6. Gene coverage·원본 gene universe와 공통 gene 보조 분석 규칙.

이 항목이 고정된 후 실제 벤치마크를 실행한다. 네 원논문의 서로 다른 score를 모아
단일 순위표로 만드는 방식은 사용하지 않는다.

## 6. 출처와 확인 한계

- scELMo: Patterns 2026 게재본 DOI `10.1016/j.patter.2025.101431`와 공식 notebook.
- GenePT: 2024-12 온라인 출판/2025 권호의 DOI `10.1038/s41551-024-01284-6`,
  출판사 Fig. 3 및 공개 보충자료. 게재본 유료 본문의 질환 학습 세부는 미확인.
- LangCell: ICML 2024 PMLR 235, pp. 61159–61185의 PDF와 공식 전처리 코드.
  초기 arXiv v1 설명과 함께 최종 학회 PDF의 해당 절·그림을 대조했다.
- biolord: Nature Biotechnology DOI `10.1038/s41587-023-02079-x`의 공개 본문과 공식 source.
- 로컬 code commit은 `LLM_pilot/configs/model_sources.json`에 기록한 버전을 사용했다.
- 확보한 보충 PDF·출판사 figure page·검토 notebook은 `LLM_pilot/reports/sources/`에 보존했다.
  일부 출판사/PMC PDF endpoint는 접근 오류가 있었고, 읽지 못한 보충절의 세부는 추정하지 않았다.

이 보고서의 공통 평가안과 통제 제안은 위 근거를 바탕으로 한 **이번 연구의 설계 판단**이다.
원논문 네 편이 같은 donor-level ASD benchmark를 이미 수행했다는 뜻은 아니다.
