# LLM 파일럿 실행 안내

> 과거 my_* 실행 경로는 이력 설명이다. 현재 없는 산출물은 링크 대신 경로로 표기했다.
> 현재 보존된 분석 결과는 LLM 안내의 결과 링크를 사용한다.

전체 연구 방향은 Research_Master_Handoff.md를 우선 읽는다.
핵심은 expression·text·gene graph·chemical prior에 대한 여러 대조실험을 거쳐
세포 상태 및 perturbation 반응 예측 pipeline과 모델을 개발하는 것이다.

기존 구현은 scELMo, GenePT, LangCell, biolord 초기 ASD/NDD 파일럿의 입력 준비·모델 실행·donor 평가 pipeline이다.
GenePT/scELMo/PCA/LangCell/biolord는 Velmeshev2019와 Dup15q 전체 세포의 실행 기록이 있다.
각 비교의 평가 가능 여부와 제외 사유는 분석 폴더의 보고서를 확인한다.
Text·graph·chemical 전체 조합과 perturbation transition 모델 개발은 후속 작업이다. 이전 인계서는 `Common/handoffs/archive/`에 보존했다.

**현재 코드의 입력 → 전처리 → 모델 → 평가 흐름과 각 스크립트·함수의 역할은
[분석환경·코드 해설](analysis_pipeline_walkthrough.md)에 정리했다.**
`my_genept1`의 실제 실행 조건을 예로 들고, 구현된 기능과 다음 실험 설계안을 구분한다.

현재 파일럿의 원논문별 분석 절차와 사전 통제 조건은
[네 모델 원논문 검토 및 비교 설계](original_paper_shift_pipelines_20261106.md)에 정리했다.

Velmeshev2019·Dup15q의 공통 전처리, 세 가지 pooling/정규화 조건, 주·보조 지표와 채택·보류 기준은
파일럿 전처리·평가 설계 v0.1에 정리했다.
2026-11-10부터 `20/30 --protocol <YAML> --dataset <key>`로 공통 전처리와 주분석 평가를 적용할 수 있다.
설계 전체의 보조 검정·판정 규칙은 아직 구현하지 않았다. 기존 native 실행에는 `--protocol`을 넣지 않는다.
기존 원본용 명세는 `Common/data/metadata/pilot_protocol_v01/`, 현재 singlet용 명세는
`Common/data/metadata/pilot_protocol_singlets_v01/`에 있다.

## 공통 전처리로 새 분석 실행

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis

# 실제 적용할 cohort·유전자·분할을 확인한다. 모델은 실행하지 않는다.
python LLM_pilot/scripts/02_embedding/run_analysis.py --model genept \
  --protocol Common/configs/pilot_protocol_singlets_v01.yaml \
  --dataset velmeshev --plan-only

# 공통 조건 PP1을 적용해 새 분석 폴더에 embedding·주분석 평가·그림을 저장한다.
python LLM_pilot/scripts/02_embedding/run_analysis.py --model genept \
  --protocol Common/configs/pilot_protocol_singlets_v01.yaml \
  --dataset velmeshev --preprocessing-condition PP1 \
  --output LLM_pilot/results/analyses/velmeshev_common_genept_PP1
```

입력은 YAML에서 읽는다. 다른 입력을 쓰려면 YAML 사본의 `datasets.<key>.input`과
`metadata_directory`를 새 경로로 지정한다. 메타데이터가 없으면 `07`을 자동 실행해 고정한다.
기존 명세의 입력·설정·유전자·분할이 바뀌면 중단한다.

- 현재 singlet 주분석: 공통 symbol 22,838개, Velmeshev PFC 12,608세포·21 donor(ASD 12/control 9),
  Perez 150 DIV 10,148세포·6 line. 세 anchor를 모두 충족하는 그룹과 해당 anchor 세포를 선택한다.
- Perez는 `--dataset dup15q`, 모델은 `--model scelmo/langcell/pca/biolord`로 바꾼다.
- GenePT/scELMo는 PP0=`aa`, PP1=`wa`, PP2=`wa` 후 세포별 L2를 지원한다. PP1이 기본이다.
  모두 중복 raw count 합산 후 원래 전체 library size로 CP10K·log1p를 계산한다.
- LangCell/PCA/biolord에는 `--preprocessing-condition`을 지정하지 않는다.
  LangCell은 같은 cohort에서 공식 tokenizer와 native gene vocabulary를 유지한다.
- `30 --protocol --model pca`는 split별 훈련 그룹에서 HVG·PCA를 fit한다.
  단일 전역 PCA H5AD 대신 `artifacts/<split>/`에 transform과 분할 기록을 저장한다.
  `20 --protocol --model pca`로 embedding만 만들면 전체 선택 cohort에서 학습한 descriptive PCA다.
- Biolord는 같은 cohort의 transductive 참고 분석이다. 모든 모델의 후단 평가는 YAML의 명시적 분할을 사용한다.
- 이 경로는 **공통 전처리 + split 안의 AUROC/BA 주평가**다. Bootstrap CI·shift 순열·QC-only 대조 등은
  아직 계산하지 않으며 전체 프로토콜 완료로 표시하지 않는다.

기존 `LLM_pilot/results/analyses/*_singlets_*`와 `disease_signal_v1/run_001`은 native 경로의 기존 결과다.
새 공통 조건으로 재계산한 결과와 구분한다. 자세한 적용 범위는
공통 전처리 실행 안내에 있다.

**2026-11-10 공통 조건 PP1 재실행 완료:** 두 데이터셋×5모델의 주 AUROC/BA를 새 결과 폴더에 저장했다.
통합 결과·해석·결론,
모델 비교표,
검증 기록 133/133을 참고한다.
실제 저장소는 `/inputs/research-storage/common_protocol_20261110/run_001`이다.
GenePT/scELMo는 공통 gene PP1을 새로 계산했고, PCA는 39개 훈련 split에서 다시 fit했으며 biolord는
각 cohort에서 50 epoch 학습했다. LangCell은 count/checkpoint 해시가 일치하는 고정 embedding을 재사용하고 평가를 새로 수행했다.
주 seed의 관찰값은 LangCell이 가장 높았지만, Velmeshev는 seed별 순위 변화가 커 최종 우위로 해석하지 않는다.
질환 축·입력 perturbation·Milo·CI/순열 검정은 이번 재실행 범위에 포함하지 않았다.

같은 설정을 새로운 batch 폴더에서 실행할 때는 아래 명령을 사용한다.

```bash
python LLM_pilot/scripts/02_embedding/run_protocol_batch.py --output /path/to/new_batch --workers 3
python LLM_pilot/scripts/02_embedding/summarize_protocol_batch.py --input /path/to/new_batch
```

## Singlet 5개 모델 비교 평가

**2026-11-09 두 데이터셋 × 5개 모델의 비교 지표·Milo·그림·결과 검증을 완료했다.**
두 데이터셋의 기존 singlet embedding에 동일한 평가 설정을 적용한다.
네 모델과 PCA 기준선의 비교 결과는 데이터셋별로 저장한다.

| 데이터셋 | 비교 보고서 | 지표 표 |
|---|---|---|
| Velmeshev singlets | 보고서 | 비교 지표 |
| Perez singlets | 보고서 | 비교 지표 |

전체 분석 흐름, 지표별 계산·집계 단위와 **8개 figure의 결과·해석 범위**는
Singlet 모델 비교 평가: 분석 절차와 Figure별 해설에 정리했다.
기존 AUC 수치를 읽기 쉽게 재시각화하고, 저장된 Milo 표에서 영역/DIV별 보조 figure를 추가했다.
보고서 6~7절에는 최종 결론과 마스터 핸드오프에 따른 추가 논의 사항·단기 실행 순서를 정리했다.
학습 서버의 실행 환경과 모든 파일 위치를 절대경로로 적은 노션 게시용 본문도 준비했다.
본문·Figure 8개 ZIP에는 게시할 PNG가 Figure 번호별로 들어 있다.

산출물 검증은 Velmeshev 82/82,
Perez 87/87를 통과했다.
각 보고서에 지표 설명, donor 단위 AUC 구간, 공통 PFC/150 DIV cohort 분류,
context·cell type별 거리 검정 및 Milo 표가 연결되어 있다.
Milo 거리 계산의 벡터 구현은 원 구현과 logFC·p값·Spatial FDR가 동일함을 검증했다
(검증 기록).

평가 설정은 [evaluation_metrics_v1.yaml](../configs/evaluation_metrics_v1.yaml)에 있다.
기존 분석 폴더를 보존하고 별도 비교 폴더에 kNN 순도, batch ASW, native donor AUROC,
LODO/LPO, group 균형 E-distance·MMD·sliced Wasserstein 및 group 순열 검정, Milo 결과를 저장한다.
거리·batch 지표는 영역/DIV 안에서 계산하며 3대3 line 검정은 20개 배정을 전수 평가한다.
PCA/biolord의 transductive 성격과 모델별 native 전처리를 유지한 비교다.

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/03_comparison/compare_models.py --dataset velmeshev --output /path/to/new_comparison
python LLM_pilot/scripts/03_comparison/summarize_comparison.py --input /path/to/new_comparison
python LLM_pilot/scripts/03_comparison/validate_comparison.py --input /path/to/new_comparison
```

Perez는 `--dataset perez`로 실행한다. `24`는 5개 모델의 지표와 Milo를 계산하고,
`25`는 같은 donor 재표집을 공유한 native macro AUC 구간·PCA 대비 차이,
공통 주유형·동일 그룹의 PFC/150 DIV 분류 및 비교 그림을 추가한다.
`26`은 모델 간 추출 세포·순열·BH 보정·기존 AUC 재현·Milo 결과를 검사해 `validation.json`에 기록한다.
기록된 설정 그대로 중단된 계산을 재개할 때만 `24 --resume`을 사용한다.
MiloR/edgeR는 `Common/envs/milo.yml`의 별도 R 환경을 사용하며 정확한 설치 버전은
`Common/envs/milo.conda-explicit.txt`에 있다. Rscript 경로는 평가 YAML에 명시한다.
비교 산출물은 여유 공간이 있는 `/inputs/research-storage/metrics_20261109/benchmarks/`에 저장하고
위 프로젝트 경로는 해당 폴더로 연결한다.

## Singlet 전체 분석 — 2026-11-09

Dropbox의 singlet 버전으로 두 데이터 × 다섯 모델, 총 10개 분석을 완료했다.
Velmeshev는 **99,634세포·31 donor·17개 cell type**, Perez는
**97,412세포·6 iPSC line·10개 평가 가능 cell type**을 사용했다.

| 모델 | Velmeshev singlets | Perez singlets |
|---|---|---|
| biolord | 보고서 | 보고서 |
| GenePT | 보고서 | 보고서 |
| LangCell | 보고서 | 보고서 |
| PCA | 보고서 | 보고서 |
| scELMo | 보고서 | 보고서 |

모든 singlet의 모든 count와 유전자 정의가 기존 원본과 같음을 검증했다.
GenePT/scELMo/LangCell은 고정된 세포별 embedding을 재사용했으며, 모든 분류·shift·UMAP은 새로 계산했다.
PCA/biolord는 singlet에서 HVG와 표현을 새로 학습했고 biolord는 50 epoch를 완료했다.
재사용 분석의 소요 시간은 최초 encoder 계산 비용과 구분한다(`original_extraction_runtime_seconds` 참고).

전체 singlet·원래 주석을 사용하고 `a retained iPSC line`를 포함했다. 기존 donor/line fold를 고정했으며,
깊이 점검을 위해 `log1p_total_counts`를 공변량에 추가했다. 점 면적은 2다.
뇌 조직은 모델당 그림 12개, 오가노이드는 모델당 11개로 **총 115개 그림**을 검증했다.
입력·저장 위치는 데이터 안내, 실제 명령과 검증 기록은
batch 계획,
완료 요약,
파일 검증에 있다.
모델별 원래 지표를 모은 분류 표와
shift 표도 저장했다.
표의 AUROC는 현재 실행기의 pooled OOF 방식이며, CI는 고정 OOF 예측의 bootstrap 구간이다.

## 모델 파일 준비 상태 — 2026-11-06

**공식 코드·패키지뿐 아니라 gene embedding과 LangCell 사전학습 가중치도 다운로드했다.**

| 모델 | 다운로드·학습 준비 | 실제 데이터 동작 검증 |
|---|---|---|
| scELMo | GPT-3.5 gene 설명 embedding 준비 | 32세포 → 1,536차원 embedding |
| GenePT-w | NCBI gene embedding 준비, 공식 archive MD5 일치 | 32세포 → 1,536차원 embedding |
| LangCell | Cell/text encoder·projection·matching head·tokenizer 준비 | 4세포 → 256차원 embedding, text/matching 추론 |
| biolord | 데이터별 학습 환경 준비; 재사용할 범용 pretrained 파일을 가정하지 않음 | 32세포 CPU 1 epoch 학습·latent 추출·가중치 저장/재로딩 |

파일 위치·공식 출처·검사 결과는 모델 파일 안내를 참고한다.
이 검증은 동작 확인용이며 전체 cohort의 성능 평가가 아니다.
특히 `LLM_pilot/results/readiness/biolord_execution_only/`의 가중치는 본 분석에 재사용하지 않는다.

## 전체 데이터 실행 결과 — 2026-11-08

아래 요청 분석은 embedding 생성·평가·figure 저장과 파일 검증까지 완료했다.

| 분석 폴더 | 입력 데이터 | 세포 수 | 분류 완료 cell type | 그림 수 |
|---|---|---:|---:|---:|
| `../results/analyses/my_langcell/report.md` | Velmeshev2019 | 104,559 | 17 | 12 |
| `../results/analyses/my_biolord/report.md` | Velmeshev2019 | 104,559 | 17 | 12 |
| `../results/analyses/my_langcell1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |
| `../results/analyses/my_pca1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |
| `../results/analyses/my_biolord1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |

각 데이터셋에서 기존 GenePT 결과와 동일한 전체 세포·분할을 사용했다.
biolord는 질환 label을 넣지 않고 전체 제공 세포에서 50 epoch 학습한 unknown latent다.
Dup15q 세 분석은 `my_genept1`과 같은 세포주 단위 fold·공변량·최소 조건당 3세포주 기준을 사용했다.
기존 `my_scelmo1`의 최소 5그룹 설정과 평가 제외 결과는 그대로 보존했다.
실행 명령·상태·무결성 검사는 batch 실행 기록,
완료 요약,
파일 검증에 있다.

## 시작: 터미널에서 입력 데이터 검증

`Common/scripts/02_data/dataset_validation.py`는 **H5AD의 필수 metadata·count 값이 분석 입력 조건에 맞는지,
donor 단위 교차검증 분할을 만들 수 있는지** 확인한다. 실제 검사 항목은 다음과 같다.

| 검사 대상 | 통과 조건 |
|---|---|
| 파일·count 위치 | H5AD를 읽을 수 있고, 지정한 count layer가 존재해야 한다. `--counts-layer X`이면 `.X`를 검사한다. |
| 필수 metadata | `.obs`에 donor·condition·cell type 열이 서로 다른 이름으로 존재하고, 세 열 모두 결측값·빈 문자열이 없어야 한다. |
| 세포·유전자 ID | `.obs_names`(cell ID)와 `.var_names`(gene ID)가 각각 고유해야 한다. 별도의 `gene_symbol` 열 중복 여부는 검사하지 않는다. |
| 조건 label | condition이 최소 2개여야 하며, 같은 donor ID에 서로 다른 condition이 지정되어 있으면 안 된다. |
| Count 값 | 선택한 행렬 **전체**를 1,024세포씩 검사한다. NaN·무한대·음수가 없어야 하고, 모든 값이 정수와 절대 오차 `1e-6` 이내여야 한다. |
| Donor 분할 가능 여부 | `--folds`는 2 이상이고, 각 condition의 고유 donor ID 수가 fold 수 이상이어야 한다. 조건 비율을 고려해 donor마다 하나의 fold를 배정한다. |

통과하면 JSON에 세포·유전자·donor 수, 조건별 세포·donor 수, cell type별 세포 수와 검사 설정을 기록하고,
TSV에 donor별 fold를 저장한다. `batch`·`brain_region`·`age`·`sex`는 **열 존재 여부만** 기록한다.
검사에서 오류가 발견되면 중단하며, 입력 데이터를 수정하거나 세포·유전자를 제거하지 않는다.

**검증 통과가 데이터 품질이나 질환 비교의 타당성을 보장하지는 않는다.**
정수 형태만으로 raw counts의 출처를 증명할 수 없으므로 원자료 문서를 별도로 확인해야 한다.
Donor ID가 실제 독립적인 사람인지, cell type annotation이 정확한지, batch·성별 등이 질환과 교란되는지는 검사하지 않는다.
저품질 세포·doublet 제거, mitochondrial 비율 등의 QC, 모델별 유전자 매칭도 수행하지 않는다.
또한 **donor×cell type당 최소 세포 수와 cell type별 조건당 최소 donor 수는 이후 평가 단계에서 확인**하며,
이 스크립트는 전체 metadata의 donor 수만 확인한다.

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/02_data/dataset_validation.py \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad \
  --output Common/reports/data/my_validation.json
```

**`--input`에는 사용할 H5AD 경로, `--output`에는 원하는 결과 파일 경로·이름을 입력한다.**
위 예에서는 `Common/reports/data/my_validation.json`과 `Common/reports/data/my_validation.donor_folds.tsv`가 생성된다.
상대 경로는 명령을 실행한 현재 폴더 기준이고, 출력 폴더는 자동으로 만든다.

경로를 명령에 넣지 않고 실행하면 터미널에서 차례로 입력받는다.

```bash
python Common/scripts/02_data/dataset_validation.py
```

```text
입력 H5AD 파일 경로: Common/data/processed/velmeshev2019_original_counts.h5ad
출력 JSON 파일 경로/이름: LLM_pilot/reports/내가정한이름.json
```

출력 이름에 확장자가 없으면 `.json`을 붙인다. 조건명은 `ASD/control`로 고정하지 않는다.
기본 metadata 열은 `donor_id`, `condition`, `cell_type`이며, 다른 열 이름은
`--donor-key`, `--condition-key`, `--cell-type-key`로 지정한다.
Raw counts가 `.X`에만 있으면 `--counts-layer X`를 사용한다.
각 condition의 고유 donor ID 수는 `--folds` 값(기본 3) 이상이어야 한다.

이 스크립트는 `LLM_pilot/configs/benchmark.yaml`을 자동으로 읽지 않는다.
환경 진단이 필요할 때는 `python Common/scripts/01_environment/check_environment.py`를 별도로 실행한다.

## 모델 실행부터 평가까지

**`LLM_pilot/scripts/02_embedding/run_analysis.py` 한 번으로 embedding 생성 → donor 평가 → 그림·표·보고서 저장까지 실행한다.**
`--input`은 원 count H5AD, `--output`은 **분석 폴더 이름**이다. 생략하면 터미널에서 입력받는다.
한 분석에 한 폴더를 사용하며, 기존 결과가 있는 폴더는 덮어쓰지 않는다.

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/02_embedding/run_analysis.py \
  --model genept \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad \
  --output LLM_pilot/results/analyses/my_genept
```

처음 실행하는 소규모 파일럿은 `--max-cells 8192`를 추가한다. 생략하면 전체 세포를 사용한다.
256세포처럼 작은 표본에서는 donor×cell type별 세포 수가 부족하여 평가가 대부분 제외될 수 있다.
동일 입력·seed·max-cells 값이면 같은 세포를 사용한다. 전체 입력의 donor 분할을 추출 전에 고정한다.

모델만 바꿔 같은 분석을 실행할 수 있다. 모두 `analysis` 환경에서 시작하며, LangCell/biolord 추출은
실행기가 `models` 환경의 Python으로 실행하고, 평가는 `analysis` 환경에서 수행한다.

```bash
python LLM_pilot/scripts/02_embedding/run_analysis.py --model pca \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_pca
python LLM_pilot/scripts/02_embedding/run_analysis.py --model scelmo \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_scelmo
python LLM_pilot/scripts/02_embedding/run_analysis.py --model langcell \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_langcell \
  --batch-size 8 --device cpu
python LLM_pilot/scripts/02_embedding/run_analysis.py --model biolord \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_biolord \
  --epochs 50
```

LangCell/biolord의 GPU 사용은 `--device cuda:0` 등으로 명시한다. 기본값은 CPU다.
자산이 없는 환경에서는 먼저 `python LLM_pilot/scripts/01_assets/download_model_assets.py`를 실행한다.

### 분석 폴더 구성

```text
LLM_pilot/results/analyses/my_genept/
├── report.md                       # 실행 결과·제외 사유·해석 범위: 먼저 읽을 파일
├── analysis_config.json             # 모델/평가 입력 설정
├── evaluation_config.json           # 실제 평가 설정
├── run_manifest.json                # 완료/실패 상태 및 실행 명령
├── embeddings/                      # 세포 embedding, donor centroid, shift 방향
│   ├── genept.h5ad
│   ├── genept.run.json              # 자산 SHA-256·전처리·fit scope·계산 비용
│   ├── genept.genes.tsv
│   ├── donor_centroids.h5ad
│   └── disease_directions.npz       # 평가 가능한 cell type이 있을 때
├── figures/                         # UMAP, 세포 구성, donor ROC, shift 재현성
├── tables/                          # 지표·OOF 예측·fold·공변량·permutation·민감도
├── metrics/evaluation.json          # 지표와 한계를 포함한 구조화 결과
└── LLM_pilot/logs/                            # 모델/평가 실행 로그와 명령
```

biolord 학습 가중치는 같은 분석 폴더의 `embeddings/biolord.biolord_model/`에 저장한다.
결과 H5AD는 embedding 전용이며 gene expression 파일이 아니다. 원 count는 입력 파일에 보존한다.

### 어떤 평가를 하는가

- **Cell type별 donor holdout 분류:** donor 평균 embedding으로 L2 logistic regression을 평가한다.
  Balanced accuracy·AUROC와 donor bootstrap 95% 구간, donor별 OOF 예측을 저장한다.
- **공변량 민감도:** age·sex·region·batch·PMI·RIN 중 제공된 항목의 기준선과
  train fold에서 공변량을 선형 보정한 embedding을 같은 fold로 비교한다. Scaling·imputation·보정·분류는 train donor에서만 fit한다.
  Region/batch가 donor 안에서 여러 값이면 세포 비율, 숫자 항목은 donor 평균으로 집계한다.
- **Disease shift:** donor 균형 centroid 차이, 모델 내부 donor-label permutation null,
  donor bootstrap, 겹치지 않는 donor 절반의 방향 재현성, leave-one-donor-out 민감도를 계산한다.
  Cell type 간 permutation p값에는 BH 보정값도 제공한다.
- **그림과 기록:** condition·cell type·donor·batch·region·age·sex UMAP, 세포 구성·ROC·shift 그림,
  공변량 overlap과 실행 비용을 저장한다. 그림의 PCA/UMAP은 분류 입력에 사용하지 않는다.

기본 기준은 **donor×cell type당 20세포 이상, 조건별 5 donor 이상**, 3-fold, bootstrap/permutation 각 1,000회다.
기준에 못 미치거나 필터 후 고정 fold에 양 조건이 없으면 해당 항목을 제외하고 `tables/cell_type_status.tsv`에 사유를 남긴다.
`--min-cells`, `--min-donors`, `--folds`, `--bootstrap`, `--permutations`, `--seed`로 실행 전에 지정한다.
`LLM_pilot/configs/benchmark.yaml`은 자동으로 읽지 않으며 실제 설정은 각 분석 폴더에 저장한다.

`--region PFC` / `--region ACC`로 한 뇌 영역 안에서 분석할 수 있다. 기본은 제공된 영역 전체를 사용하고
영역 구성 차이를 공변량에 포함한다. 사용자 metadata는 `--donor-key`, `--condition-key`, `--cell-type-key`,
`--region-key`, `--control-label`, `--disease-label`로 지정한다. `--covariates`와 `--numeric-covariates`로 공변량도 바꿀 수 있다.
새 모델과 같은 donor 분할을 강제하려면 `--folds-file LLM_pilot/results/analyses/my_genept/tables/donor_folds.tsv`를 사용한다.

Permutation은 **공변량으로 층화하지 않은 탐색 분석**으로 donor label 교환 가능성을 전제한다.
완전한 범주형 교란이 감지되면 해당 cell type의 p값을 생략한다. 선형 보정 결과도 질환 특이성의 증명은 아니다.
Norm bootstrap 구간은 유의성 검정이 아니며, 예측 구간은 고정 OOF 예측의 재표집으로 학습 변동 전체를 반영하지 않는다.
Raw shift norm이나 UMAP 분리만으로 모델 순위를 만들지 않는다. DEG/pathway·외부 데이터 재현성·integration 평가는 후속 단계다.

현재 GenePT-w 기본은 `aa`, scELMo는 `wa` pooling이며 동일 ID count를 합친 뒤 CP10K·log1p를 적용한다.
공식 gene prior를 고정한 표현이며 질환 adaptor·fine-tuning까지 재현한 결과는 아니다.
`--pooling`, `--normalization`, `--gene-column`, `--asset`으로 조건을 지정한다.
LangCell은 원 count와 공식 rank tokenizer를 사용하고, PCA/biolord는 CP10K·log1p와 기본 2,000 HVG를 사용한다.

**PCA/biolord는 제공된 세포 전체에 fit하는 transductive 경로**이므로 downstream donor CV가
encoder의 미관측 donor 일반화를 검증한 결과는 아니다. biolord의 기본 known attribute는 없으며
필요하면 `--known-attributes cell_type` 등으로 지정한다. 질환 label을 representation에 넣은 결과는 독립 질환 검출 근거로 해석하지 않는다.

### 이미 만든 embedding만 평가하기

```bash
python Common/scripts/03_evaluation/evaluate_embeddings.py \
  --input /path/to/existing_embedding.h5ad \
  --output LLM_pilot/results/analyses/my_existing_embedding
```

기존 embedding은 보존하고 새 분석 폴더에 복사한다. 다른 encoder/integration 결과는
`--embedding-key X_scVI` 등 `.obsm` key를 지정하여 같은 평가에 연결할 수 있다.
외부 embedding에 fit scope 기록이 없으면 `unknown`으로 보고하며 encoder 일반화 근거로 해석하지 않는다.
UMAP 계산을 생략하려면 `--no-umap`으로 PCA 그림을 사용한다.

UMAP/PCA의 점 면적 기본값은 `2 pt²`이며 테두리 없이 그린다. `30`과 `21`에서
`--point-size 0.25`처럼 지정할 수 있다. 범례 크기는 유지하고 점의 그리기 순서는 seed로 섞는다.
기존 결과는 저장된 좌표로 그림만 교체할 수 있다. 이전 PNG는 덮어쓰며 별도 사본을 남기지 않는다.

```bash
python LLM_pilot/scripts/03_comparison/redraw_figures.py --all
# 한 분석만 바꿀 때
python LLM_pilot/scripts/03_comparison/redraw_figures.py --input LLM_pilot/results/analyses/my_langcell --point-size 0.25
```

Embedding만 따로 추출해야 할 때는 기존 `LLM_pilot/scripts/02_embedding/run_model.py --model ... --input ... --output 파일.h5ad`도 사용할 수 있다.
이 개별 추출 명령의 `--output`은 **H5AD 파일명**, 위의 분석/평가 명령에서는 **분석 폴더명**이다.
`Common/scripts/01_environment/smoke_analysis.py`·`LLM_pilot/scripts/01_assets/smoke_models.py`는 합성 데이터 설치 검사다.
이전 모델 동작 검증 이력은 `LLM_pilot/reports/readiness/model_execution_status.json`에 보존했으며, 당시 검증용 embedding/checkpoint는 정리했다.

## Jupyter 사용 시에만 실행 (선택)

```bash
jupyter lab --no-browser --ip=127.0.0.1
```

이 명령은 노트북 작업용 Jupyter 서버를 시작한다. 터미널에서 데이터 검증 스크립트를 실행할 때는 필요하지 않다.

VS Code에서 이 폴더를 열면 기본 interpreter는 `.envs/analysis/bin/python`이다.
노트북 커널은 `ASD+NDD (analysis, Python 3.10)`과 `ASD+NDD (models, Python 3.10)`을
사용한다. Jupyter는 localhost에서 실행하며 원격 IDE의 포트 전달을 이용한다.

## 환경

| 환경 | 목적 | 핵심 패키지 |
|---|---|---|
| `.envs/analysis` | 공통 QC·메타데이터·통계·시각화, scELMo/GenePT의 행렬 연산 경로 | Python 3.10, NumPy 1.26.4, Scanpy 1.10.4, AnnData 0.10.9, sklearn 1.5.2, JupyterLab |
| `.envs/models` | LangCell와 biolord의 호환되는 구버전 의존성 | torch 2.0.1 CUDA 11.7, Scanpy 1.9.3, NumPy 1.23.4, Transformers 4.39.1, scvi-tools 1.1.6 |

기존 conda 환경과 shell 초기화 파일은 변경하지 않았다. 두 모델이 공유하는 의존성을
하나의 별도 환경에 설치하여 중복 CUDA 저장 공간을 줄였다. `source Common/scripts/01_environment/activate.sh models`로
전환한다. PyTorch만 GPU를 사용하며 보조 JAX 의존성은 CPU로 설정한다. 실제 GPU 학습을
시작하기 전에 `nvidia-smi`로 여유 메모리를 확인한다. 기본 설정은 CPU다.

프롬프트에 `.venv`와 analysis 환경이 함께 표시되면서 `No module named 'anndata'`가 나오면
`source Common/scripts/01_environment/activate.sh analysis`를 다시 실행한다. 전환 스크립트는 editor에서 상속된
가상환경 경로도 정리한다. 환경 선택을 확실히 하려면 `python` 대신
`.envs/analysis/bin/python`으로 실행한다. 해당 환경에는 `anndata`가 설치되어 있다.

재설치:

```bash
python3 LLM_pilot/scripts/01_assets/fetch_model_sources.py
bash Common/scripts/01_environment/bootstrap.sh analysis
bash Common/scripts/01_environment/bootstrap.sh models
bash Common/scripts/01_environment/register_kernels.sh
```

직접 의존성은 `Common/envs/*.in`, 검증 당시 전체 패키지는 `Common/envs/*.lock.txt`, conda 기본 패키지는
`Common/envs/analysis.conda-explicit.txt`에 기록한다. 공식 소스 커밋은 `LLM_pilot/configs/model_sources.json`에 고정했다.
모델 환경의 로컬 geneformer와 biolord는 해당 소스에서 editable 설치한다.

## 실행 검증

### 다운로드된 파일 및 사전학습 가중치 확인

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/01_assets/download_model_assets.py

source Common/scripts/01_environment/activate.sh models
python LLM_pilot/scripts/01_assets/verify_model_assets.py
```

다운로드 스크립트는 기존 파일을 확인하고 누락 파일을 받는다.
실행 검사 스크립트는 원 논문 입력에서 소수 세포만 읽어 동작을 확인한다. 원본은 수정하지 않는다.
한 모델만 검사하려면 `--only scelmo`, `--only genept`, `--only langcell`, `--only biolord`를 붙인다.
`LLM_pilot/reports/ready_*.json`과 `LLM_pilot/results/readiness/`에 결과를 저장하며 CPU가 기본값이다.

### 합성 데이터 기반 환경 검사

```bash
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/01_environment/smoke_analysis.py
python Common/scripts/02_data/dataset_validation.py \
  --input Common/results/smoke/synthetic_analysis.h5ad \
  --output Common/reports/data/smoke_validation.json

source Common/scripts/01_environment/activate.sh models
python LLM_pilot/scripts/01_assets/smoke_models.py
```

모든 smoke 산출물은 합성 데이터다. 설치·입출력·최소 학습 경로를 검증하며 실제 ASD 성능을
나타내지 않는다. 합성 검사 결과는 `Common/reports/environment/environment_check.json`, `LLM_pilot/reports/smoke_*.json`과
`LLM_pilot/logs/`에서 확인한다. 실제 데이터 소규모 동작 검사인 `LLM_pilot/reports/ready_*.json`과 구분한다.

## 데이터 준비 상태

2026-11-06 사용자 요청에 따라 원 논문이 연결한 [저자 공개 데이터](https://cells.ucsc.edu/autism/downloads.html)의
`rawMatrix.zip`을 사용한다. **104,559세포 × 65,217유전자**, 조직 샘플 41개,
ASD 15명·대조군 16명, 원 연구 cell type 17개를 보존한다.

원본은 `Common/data/raw/Velmeshev2019/`, 추가 필터링·정규화 없이 형식만 변환하는 입력은
`Common/data/processed/velmeshev2019_original_counts.h5ad`다. 기본 입력은 `LLM_pilot/configs/benchmark.yaml`에 지정했다.
준비 결과와 전체 count의 저장 전후 검증은 `Common/reports/data/original_velmeshev_preparation.json`에 기록한다.

기존 BrainAtlas QC 후 파일 43개는 `Common/data/reference/Velmeshev2019_BrainAtlas_QC/`로 옮겨 보존했다.
이전 로컬 subset의 donor/진단 구성과 매칭 결과는 참고 기록이며, 현재 입력 cohort를 결정하는 데 사용하지 않는다.
입력 규격과 원본 보호 규칙은 data/README.md를 따른다.

추가 입력으로 Dup15q 대뇌 오가노이드를 준비했다.
UCSC의 `Organoids` 하위 데이터만 포함하며, 106,302세포 × 36,601유전자,
control 3개·Dup15q 3개 iPSC 세포주, 배양일 50·100·150일의 자료다.
입력은 `Common/data/processed/dup15q_cortical_organoids_counts.h5ad`, 데이터 기록은
`LLM_pilot/configs/dup15q_organoids.yaml`이다. `condition`은 `control`/`Dup15q`이므로 실행 시
`--disease-label Dup15q`를 지정한다. 독립 그룹은 세포주이며 기존 5 donor/condition 기준을
충족하지 않으므로, 별도 안내의 탐색적 평가 조건과 세포주 단위 fold를 사용한다.

## 현재 ASD/NDD 파일럿의 다음 작업

1. 원 연구 입력의 QC 분포와 cell type별 donor·batch·region 구성을 점검한다.
   원본을 그대로 유지하고, 분석별 세포/유전자 선택이 필요하면 별도 사본과 명시적 규칙을 사용한다.
2. 중복 gene symbol을 임의로 제거하지 않고, 모델별 gene mapping과 입력 coverage를 기록한다.
3. 준비된 scELMo/GenePT embedding과 LangCell checkpoint를 이용해 본 분석의 입력 처리·평가할 표현을 확정한다.
4. 구현된 공통 평가로 사전 고정한 donor 분할·공변량 규칙을 전체 cohort에 적용하고,
   동일 세포·seed·평가 조건으로 모델 간 대조실험을 수행한다. 소규모 실행 결과만으로 모델을 선택하지 않는다.
5. biolord는 세포별 학습 latent를 사용하므로 새로운 donor의 세포를 처리하는 절차를 먼저 설계한다.
   질환 label을 사용한 학습 결과는 pretrained 비교와 분리한다.

초기 환경 연결 검사는 GenePT 8,192세포·31 donor를 사용한 소규모 실행이었다.
20 cells/donor×cell type·5 donors/condition 기준, bootstrap/permutation 각 200회의 실행 확인 기록과
최신 전체 cohort 평가는 구분한다. 현재 GenePT 전체 singlet 결과는
최신 보고서, 모델 간 평가는 이 문서 상단의 비교 보고서를 참고한다. 환경 준비 기록은
reports/setup_status.md에서 이어간다.

## 질환 신호 평가·입력 민감도 v1

2026-11-09 요청으로 진단군별 kNN 순도, 같은 cell type 안의 진단 근접도,
held-out 질환 축과 소규모 가상 발현 변경을 별도 파이프라인으로 구현했다.
설정은 [configs/disease_signal_v1.yaml](../configs/disease_signal_v1.yaml),
단계별 방법·입력·재실행은 [docs/disease_signal_v1.md](disease_signal_v1.md)에 있다.

이번 실행은 `LLM_pilot/results/benchmarks/disease_signal_v1/run_001/`에 완료했다.
데이터셋×모델 폴더마다 `figures/`, `tables/`, `metrics/`, `artifacts/`, `LLM_pilot/logs/`, `report.md`를 둔다.
실제 저장소는 `/inputs/research-storage/disease_signal_v1_20261109`이며 기존 결과와 원본은 보존한다.
두 데이터셋×5모델의 기본 평가와, 재입력 가능한 4모델의 소규모 perturbation을 수행했다.
통합 보고서와
검증 기록을 확인한다.

가상 발현 변경은 생물학적 반응 예측의 검증이 아니다. Biolord의 unknown latent는 재입력 실험에서 제외하고,
원문과 동일 embedding 생성 조건이 없는 텍스트 대조는 `unavailable`로 기록한다. 전체 UMAP은 선택 단계다.
