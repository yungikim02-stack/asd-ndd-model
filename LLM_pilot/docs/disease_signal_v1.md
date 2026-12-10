# 질환 신호 평가·입력 민감도 파이프라인 v1

구현일: 2026-11-09. 입력은 기존 Velmeshev·Perez singlet이며 기존 분석 결과와 원본 count를 보존한다.

## 실행 순서와 분석 범위

| 순서 | 실행기 | 내용 |
|---|---|---|
| 0 | `60_prepare_disease_signal.py` | 원본·embedding의 cell ID·metadata 일치, 적격 cohort, 공통 reference와 donor 라벨 배치 |
| 1–2 | `61_evaluate_neighborhoods.py` | 진단군별 cell type 순도와 같은 유형 안의 진단 근접도 |
| 3 | `62_validate_disease_axis.py` | 훈련 donor의 질환 축을 held-out donor에서 평가 |
| 4–5 | `63_run_input_perturbation.py` | 고정 모델 재입력 검증과 소규모 발현 변경·matched 유전자 대조 |
| 6 | `64_run_text_controls.py` | 원문·삭제문 준비 및 동일 embedding 생성 조건의 재현 가능성 점검 |
| 요약 | `65_summarize_disease_signal.py` | 모델별 figure·table·report, 데이터셋별 FDR, 전체 비교 |
| 검증 | `66_validate_disease_signal.py` | 같은 donor 제외·균형 reference·PCA 분할·원본 해시·산출물 확인 |
| 선택 | `LLM_pilot/scripts/04_disease_signal/draw_full_umap.py` | 전체 세포에서 좌표를 한 번 계산하고 색만 변경 |

`LLM_pilot/scripts/04_disease_signal/run_disease_signal.py`는 위 순서로 실행하고 완료된 단계와 그룹별 perturbation chunk를 재사용한다.
LangCell은 공식 모델의 최대 2,048 token과 정규화된 projected CLS를 유지한다. GPU 초기화 실패로 이번 실행은 CPU를 사용한다.
LangCell worker는 서로 다른 query 그룹을 처리하며 모델 학습은 수행하지 않는다.

CPU 추론은 별도의 `.envs/langcell_cpu` 환경(PyTorch 2.5.1+cpu)에서 같은 float32 가중치와
PyTorch의 optimized scaled-dot-product attention을 사용한다. 기존 analysis/models 환경은 변경하지 않는다.
Eager와 optimized attention, 기존 frozen embedding의 수치 일치와 dtype-only 입력의 no-op을
`LLM_pilot/logs/langcell_backend_validation.json`에 기록했다. 라이브러리와 kernel에 따른 작은 부동소수점 차이는 남는다.
설명문·가중치·token 한도를 바꾸거나 새 모델을 학습하는 최적화는 아니다.

## 데이터·분할

- Velmeshev 99,634세포, 31 donor; Perez 97,412세포, 6 iPSC line.
- 독립 단위는 donor/line이다. 같은 그룹의 부위·DIV는 항상 함께 제외한다.
- 그룹×cell type×context당 20세포 이상을 적격으로 둔다. 축은 조건별 뇌 5 donor, Perez 3 line 이상일 때 계산한다.
- 같은 진단의 kNN도 자기 donor 전체를 reference에서 제외한다.
- 모든 모델은 같은 진단 비의존적 reference·query cell ID와 같은 전체 그룹 라벨 배치를 공유한다.
- Velmeshev는 999회 무작위 라벨 배치, Perez는 균형 3대3의 20개 배치를 전수 열거한다.
- 교란요인이 진단 라벨 교환 가능성을 깨뜨리면 p/q값은 질환 특이 효과의 근거가 되지 않는다.
- 이번 단계의 불확실성 자료는 그룹별 점수와 라벨 순열이다. Bootstrap 신뢰구간은 계산하지 않는다.

## 이웃 평가

Reference는 그룹×유형×context당 4세포, query는 1세포다. 전체 세포의 정확한 kNN이라고 표기하지 않는다.
각 query의 그룹을 뺀 뒤 reference cell type별로 두 진단의 donor 수를 맞춘다. 각 donor의 세포 수도 동일하다.

진단군별 순도는 같은 진단의 여러 cell type을 후보로 하고 주 k=30을 사용한다.
진단 근접도는 같은 cell type의 두 진단을 후보로 하고 주 k=10을 사용한다.
후자는 Perez에서 균형 reference가 보통 16세포라 k=30이 성립하지 않으므로 reference 수를 기준으로 결정했다.
k=10/30/50의 계산 가능 결과는 모두 남기며 부족한 후보 수는 NA로 기록한다.

Cosine 거리를 사용한다. donor별 점수를 먼저 계산한 뒤 유형×context를 같은 가중치로 요약한다.
진단별 순도 차이는 양측, 같은 진단 근접도의 0.5 초과는 단측 라벨 순열로 평가한다.
한 라벨 배치라도 필요한 통계가 계산되지 않으면 그 stratum의 p값을 억제하고 계산 가능 배치 수를 기록한다.

## 질환 축

훈련 자료의 `disease 평균 − control 평균`과 두 군의 중간점을 만든다.
Held-out 점수는 `dot(test − 중간점, disease − control) / 축 길이²`다. 훈련 두 군 평균은 각각 -0.5와 +0.5가 된다.

- Velmeshev: 적격 그룹 하나씩 제외. 정규화한 OOF 점수를 모아 AUC와 부호 balanced accuracy를 계산한다.
- Perez: 각 1+1 pair에서 AUC를 계산하고 평균한다. 매 라벨 순열에서 pair도 다시 구성한다.
- 주 anchor는 뇌 PFC의 L2/3·L4·L5/6, Perez 150 DIV의 L2-3·L4·L5-6이다. 서로 같은 성숙도라고 가정하지 않는다.
- PCA는 그룹×type×context당 최대 12세포의 훈련 패널에서 매 제외 그룹마다 HVG·PCA를 fit하고 고정 transform을 저장한다.
- Perez는 순열에서 나타나는 모든 pair를 지원하도록 15개 가능한 제외 pair의 label-free PCA를 준비한다.
- 기존 native PCA 이웃과 새 fold-local PCA 축은 학습 범위가 다른 결과다.
- Biolord의 unknown latent는 세포 ID별 학습 값이다. 기존 전체 학습 표현에 조건부인 축 결과만 참고로 제공한다.

서로 다른 fold의 벡터를 합쳐 거리·이웃을 계산하지 않는다. 각 fold의 축으로 계산한 점수와 scalar를 요약한다.

## 소규모 입력 민감도

주 context와 세 anchor의 control 그룹마다 세포 1개를 사용한다. 이 작은 표본은 donor 내 세포 상태 변이를 충분히 대표하지 못한다.

- Velmeshev: CHD8·SHANK3·SYNGAP1·ARID1B, 발현 배수 0.5/0.25.
- Perez: UBE3A·GABRB3·GABRA5·GABRG3, 배수 1.5/2.0. line별 CNV 경계·RNA 배수를 확인한 실험은 아니다. CYFIP1은 제외한다.
- 표적 묶음과 개별 표적, 훈련 control 자료에서 평균 발현·검출률을 맞춘 100개 대조 묶음과 소수 개별 대조를 사용한다.
- 매칭은 평가 control과 모든 disease 그룹을 제외한다. 같은 control을 평가하는 Perez LPO의 세 pair는 동일 대조 유전자를 공유한다.
- 기본은 원래 cell library size 고정, 민감도는 변경 후 library size 재계산이다. 모델별 후속 입력 방식은 유지한다.
- GenePT/scELMo는 고정 projection, LangCell은 순위 재생성과 고정 encoder, PCA는 고정 HVG·mean·loading을 사용한다.
- Biolord는 expression-to-unknown-latent 경로가 없어 이 실험을 적용하지 않는다.
- 원본 count를 수정하거나 소수 가상 발현을 실제 UMI count로 저장하지 않는다.
- 기준 reference는 바꾸지 않고 query의 donor와 같은 LPO test pair를 모두 제외한다. 이웃 비율 변화의 k는 5다.

지표는 원래 표현 대비 변화량, 질환 축 투영, cosine, 고정 reference의 disease 이웃 비율 변화다.
Matched 묶음의 경험적 p값과 개별 유전자 순위 AUC는 보조 지표다. donor 라벨 순열 p값과 혼동하지 않는다.
Perturbation 효과 자체를 전체 donor-label 순열로 재검정한 확증적 결과는 만들지 않는다.
이는 입력 민감도이며 실제 후속 유전자 반응·perturbation transition·치료 효과를 검증한 것이 아니다.

## 텍스트 대조의 현재 제한

GenePT의 제공된 NCBI 설명에서 autism/autistic/ASD/dup15q 관련 명시적 표현을 삭제한 사본과 변경 기록을 만든다.
같은 embedding 모델로 원문·삭제문을 재생성하는 경로가 없으면 성능 대조는 `unavailable`로 남긴다.
scELMo는 제공된 vector의 원래 생성 설명문과 recipe를 먼저 확인해야 한다.
서로 다른 embedding 모델을 원문/삭제문 조건에 사용하거나 삭제문 준비만으로 모델 대조가 완료됐다고 표시하지 않는다.

## 결과 위치와 재실행

```text
LLM_pilot/results/benchmarks/disease_signal_v1/run_001/
  config.yaml, manifest.json, execution_metadata.json, validation.json
  shared/{velmeshev,perez}/   # cohort, query/reference, 라벨, 훈련 패널, matched 유전자
  {velmeshev,perez}/{genept,scelmo,langcell,pca,biolord}/
    report.md
    figures/, tables/, metrics/, artifacts/, LLM_pilot/logs/
    text_ablation/disease_terms_removed/status.json  # 적용 모델만
  summary/report.md
  summary/figures/, summary/tables/
```

대용량 실제 경로는 `/inputs/research-storage/disease_signal_v1_20261109`이고 프로젝트 경로는 symlink다.
같은 설정의 중단 실행은 같은 output에서 재개하고, 조건 변경은 새 run 폴더에 저장한다.

```bash
cd '/workspace/asd-ndd-model'
.envs/analysis/bin/python LLM_pilot/scripts/04_disease_signal/run_disease_signal.py \
  --config LLM_pilot/configs/disease_signal_v1.yaml \
  --output LLM_pilot/results/benchmarks/disease_signal_v1/run_001
```

설정 파일에서 input·모델·표본 예산을 바꿀 수 있고 모든 실행기는 `--output`을 받는다.
기존 source embedding을 사용하는 단계는 cell ID와 annotation 일치를 검사하므로 input만 다른 데이터로 바꾸고 기존 embedding을 연결할 수는 없다.
