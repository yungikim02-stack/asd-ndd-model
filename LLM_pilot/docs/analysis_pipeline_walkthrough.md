# 현재 분석환경과 코드 실행 흐름

> 과거 my_* 실행 경로는 이력 설명이다. 현재 없는 산출물은 링크 대신 경로로 표기했다.
> 현재 보존된 분석 결과는 LLM 안내의 결과 링크를 사용한다.

확인일: 2026-11-07. 현재 저장된 코드와 `LLM_pilot/results/analyses/`의 실행 기록을 기준으로 작성했다.
이 문서는 **이미 구현된 동작**의 해설이다. 앞으로 적용할 공통 전처리·평가 규칙은
설계안 v0.1, 전체 연구 질문은
Master handoff를 참고한다.

## 1. 전체 흐름과 코드 읽는 순서

현재 환경은 **원 count를 H5AD로 보존 → 모델별 세포 embedding 생성 → 같은 cell type 안에서
donor/세포주별 평균 → 질환 분류와 disease shift 평가**를 수행한다.

```mermaid
flowchart TD
    V[Velmeshev 원 matrix와 annotation] --> P4[04 원자료 변환]
    D[Dup15q Organoids 원 matrix와 annotation] --> P6[06 원자료 변환]
    P4 --> H[raw-count H5AD]
    P6 --> H
    H --> Q[01 입력 검증과 fold TSV: 별도 실행]
    H --> R[30 분석 실행기: 전체 cohort의 fold 고정]
    Q -. fold TSV를 지정할 수 있음 .-> R
    A[assets: 공개 gene 벡터와 checkpoint] --> M[20 모델별 전처리와 embedding 생성]
    R --> M
    M --> E[embedding H5AD]
    E --> S[21 donor 집계와 분류·shift 평가]
    S --> O[한 분석 폴더: embeddings / figures / tables / metrics / logs]
    H -. metadata만 읽음 .-> P7[07 설계안의 공통 유전자·cohort·split 명세 생성]
```

`30`이 자동 호출하는 것은 `20 → 21`이다. `00 → 01 → 02 → … → 30`을 전부 순서대로
실행하는 구조가 아니다. `04/06`은 원자료 준비, `05`는 모델 자산 준비, `10/11/12`는 설치·동작 점검이다.

코드는 다음 순서로 읽으면 연결된다.

1. [30_run_analysis.py](../scripts/02_embedding/run_analysis.py): 무엇을 어떤 순서로 실행하는가.
2. [20_run_model.py](../scripts/02_embedding/run_model.py): 옵션을 어느 모델 함수에 넘기는가.
3. [model_io.py](../../Common/src/asd_ndd/model_io.py): 어떤 count를 읽고 정규화하는가.
4. [representations.py](../src/asd_ndd/representations.py): 실제 모델별 계산은 무엇인가.
5. [21_evaluate_embeddings.py](../../Common/scripts/03_evaluation/evaluate_embeddings.py): 평가 옵션과 출력 경로.
6. [evaluation.py](../../Common/src/asd_ndd/evaluation.py): 집계·분류·shift·그림 계산의 본체.
7. 입력 출처를 확인할 때 `04/06`, 입력 조건을 확인할 때 `01`과 `validation.py`를 읽는다.

## 2. 환경과 폴더의 역할

| 위치 | 역할 |
|---|---|
| `.envs/analysis/` | 데이터·통계·그림, PCA, GenePT/scELMo 실행 환경. Python 3.10.22, NumPy 1.26.4, Scanpy 1.10.4, AnnData 0.10.9, scikit-learn 1.5.2. |
| `.envs/models/` | LangCell/biolord 환경. Python 3.10.22, PyTorch 2.0.1, Transformers 4.39.1, biolord 0.0.3, scvi-tools 1.1.6. |
| `LLM_pilot/models/` | 고정 commit의 공식 모델 소스. Python 환경 디렉터리와 다르다. |
| `LLM_pilot/assets/` | 이미 학습된 gene embedding, LangCell checkpoint와 tokenizer. 입력 실험 데이터와 다르다. |
| `Common/data/raw/` | 저자 공개 matrix·barcode·gene·metadata 원파일. |
| `Common/data/processed/` | 모델에 넣는 raw-count H5AD. 여기서 processed는 포맷·metadata를 정리했다는 뜻이다. |
| `Common/src/asd_ndd/` | 프로젝트 공통 로직. `LLM_pilot/scripts/`의 CLI가 이 함수들을 호출한다. |
| `LLM_pilot/results/analyses/<분석명>/` | 한 번의 모델 추출·평가 결과 전체. |
| `LLM_pilot/reports/` | 입력 검증, 자료 출처, 설치·동작 검사 기록. 분석별 최종 지표는 해당 분석 폴더에 있다. |

`source Common/scripts/01_environment/activate.sh analysis`는 Python과 `PYTHONPATH=src`, cache, plotting,
thread 설정을 맞춘다. 데이터를 읽거나 모델을 실행하지 않는다. 모델 추출의 기본 device는 CPU이며,
LangCell/biolord에 GPU를 쓰려면 `--device cuda:0` 등을 지정한다.

`30`은 PCA/GenePT/scELMo를 analysis Python, LangCell/biolord를 models Python으로 실행한다.
이후 평가는 모두 analysis Python에서 한다. 따라서 통합 실행은 analysis 환경에서 시작한다.
VS Code interpreter 설정은 이 프로젝트 폴더를 workspace root로 열었을 때 적용된다.
Jupyter는 선택적인 작업 화면이며 터미널 파이프라인에는 필요하지 않다.

## 3. 실제로 넣는 두 데이터

| 항목 | Velmeshev2019 | Perez Dup15q Organoids |
|---|---|---|
| 측정 대상 | 사람 사후 뇌 조직 snRNA-seq | iPSC 유래 cortical organoid scRNA-seq |
| 원파일 위치 | `Common/data/raw/Velmeshev2019/rawMatrix/` | `Common/data/raw/Perez_Dup15q_Organoids/` |
| 입력 H5AD | `Common/data/processed/velmeshev2019_original_counts.h5ad` | `Common/data/processed/dup15q_cortical_organoids_counts.h5ad` |
| 크기 | 104,559 cells × 65,217 원 feature 행 | 106,302 cells × 36,601 원 feature 행 |
| 조건 | control 16명 / ASD 15명 | control 3세포주 / Dup15q 3세포주 |
| 반복 측정 | 41 조직 sample, PFC/ACC | 18 line×DIV sample, DIV 50/100/150 |
| 저자 cell type | 17개 | 11개 |
| `donor_id` 의미 | 원자료의 individual | `cell_line_id`의 호환용 별칭. 6명의 독립 사람임을 검증한 ID가 아니다. |

두 입력의 기본 구조는 같다.

```text
adata.X                    cells × genes, 원 정수 counts
adata.layers["counts"]     같은 원 counts
adata.obs                  세포마다 donor_id, condition, cell_type, batch 등
adata.var                  feature_id, gene_symbol, ensembl_id 등
```

`Common/scripts/02_data/prepare_original_velmeshev.py`는 원 gene×cell matrix를 cell×gene CSR로 옮기고,
barcode 순서에 metadata를 맞춘다. `individual → donor_id`, `cluster → cell_type`,
`region → brain_region` 등의 열을 추가한다. 원 세포·feature 행·annotation을 보존하고 저장 전후
count를 검증한다. 예전 BrainAtlas 재가공 파일은 `Common/data/reference/Velmeshev2019_BrainAtlas_QC/`의 참고 자료다.

`Common/scripts/02_data/prepare_dup15q_organoids.py`도 같은 방식으로 저자 공개 **Organoids 부분집합**을 보존한다.
`line → cell_line_id/donor_id`, `DIV → days_in_vitro`를 추가한다. 원 feature가 gene symbol이므로
공식 LangCell/Geneformer 사전의 exact symbol lookup으로 Ensembl 열을 추가한다.
매핑되지 않은 13,138개 행도 제거하지 않는다. DIV는 donor 나이가 아닌 배양 기간이다.
같은 세포주의 모든 DIV는 같은 fold에 속해야 한다.

**이 준비 단계에서는 추가 mitochondrial/doublet/저발현 QC, normalization, HVG 선택,
batch correction, integration을 하지 않는다.** 저자가 공개한 세포 집합을 그대로 유지한다.
따라서 “원 count”와 “저자 연구에서 아무 QC도 거치지 않은 모든 barcode”는 다른 개념이다.

## 4. 전체 스크립트 목록

| 파일 | 입력 → 역할 → 출력 | 언제 실행하는가 |
|---|---|---|
| [fetch_model_sources.py](../scripts/01_assets/fetch_model_sources.py) | `model_sources.json` → 공식 repository를 지정 commit으로 준비 → `LLM_pilot/models/` | 초기 설치. |
| [bootstrap.sh](../../Common/scripts/01_environment/bootstrap.sh) | `Common/envs/*.in` 또는 lock → analysis/models 의존성 설치와 pip check → `.envs/` | 초기 설치. models 설치 전 공식 소스 필요. |
| [register_kernels.sh](../../Common/scripts/01_environment/register_kernels.sh) | 두 환경 Python → Jupyter kernel 등록 | 노트북을 사용할 때. |
| [activate.sh](../../Common/scripts/01_environment/activate.sh) | 환경 이름 → interpreter·PATH·공통 환경 변수 설정 | 터미널 작업 시작 때. |
| [00_check_environment.py](../../Common/scripts/01_environment/check_environment.py) | 패키지·시스템 조회 → import/version·pip·메모리·GPU 점검 → JSON | 설치 진단. 학습하지 않는다. |
| [01_dataset_validation.py](../../Common/scripts/02_data/dataset_validation.py) | count H5AD → 필수 metadata·ID·전체 count·분할 가능성 검사 → JSON + donor fold TSV | 새 입력 검증. 데이터를 고치지 않는다. |
| [02_inventory_local_data.py](../../Common/scripts/02_data/inventory_local_data.py) | 기존 BrainAtlas 자료 → 파일·metadata 목록과 reference symlink 준비 | 초기 로컬 자료 조사. 현재 원자료 변환의 선행 단계가 아니다. |
| [03_reconcile_candidate_metadata.py](../../Common/scripts/02_data/reconcile_candidate_metadata.py) | 기존 atlas와 원자료 metadata → label·cohort 차이 조사 → 보고서·표 | 초기 출처 대조. 질환 label을 자동 수정하지 않는다. |
| [04_prepare_original_velmeshev.py](../../Common/scripts/02_data/prepare_original_velmeshev.py) | 원 archive → count/annotation 보존 변환·검증 → Velmeshev count H5AD | 해당 데이터 최초 준비. 기존 파일이 이미 있다. |
| [05_download_model_assets.py](../scripts/01_assets/download_model_assets.py) | 자산 registry/공식 출처 → 다운로드·무결성 기록 → `LLM_pilot/assets/` | 모델 자산 최초 준비. 분석 중 LLM API를 호출하지 않는다. |
| [06_prepare_dup15q_organoids.py](../../Common/scripts/02_data/prepare_dup15q_organoids.py) | 원 Organoids matrix/meta → 보존 변환·line fold·검증 → Dup15q count H5AD | 해당 데이터 최초 준비. 기존 파일이 이미 있다. |
| [07_prepare_pilot_protocol.py](../../Common/scripts/02_data/prepare_pilot_protocol.py) | 설계 YAML + 두 H5AD의 metadata → 공통 gene·cohort·split 명세 → `Common/data/metadata/pilot_protocol_v01/` | 다음 실험 설계 준비. count 변환·모델 실행은 하지 않는다. |
| [10_smoke_analysis.py](../../Common/scripts/01_environment/smoke_analysis.py) | 합성 count → 기본 Scanpy/PCA/UMAP/분할 동작 검사 → smoke 결과 | 설치 확인. 실제 질환 분석이 아니다. |
| [11_smoke_models.py](../scripts/01_assets/smoke_models.py) | 합성/임의 입력 → tokenizer·모델 패키지 설치 검사 → smoke 결과 | 설치 확인. pretrained 성능 평가가 아니다. |
| [12_verify_model_assets.py](../scripts/01_assets/verify_model_assets.py) | 소량의 실제 count + 공식 자산 → gene projection·LangCell·biolord 짧은 동작 확인 → readiness 보고서 | 자산과 추론·학습 경로 확인. 전체 benchmark와 별개. |
| [20_run_model.py](../scripts/02_embedding/run_model.py) | raw-count H5AD + 모델 자산 → 모델별 전처리·embedding 추출/학습 → embedding H5AD + run JSON + gene TSV | embedding만 만들 때 직접 호출하거나 `30`이 호출. |
| [21_evaluate_embeddings.py](../../Common/scripts/03_evaluation/evaluate_embeddings.py) | cell embedding H5AD + metadata → donor 집계·분류·shift·그림 → 분석 폴더 | 기존 embedding 평가 또는 `30`이 호출. |
| [22_redraw_figures.py](../scripts/03_comparison/redraw_figures.py) | 기존 분석의 plot 좌표·metadata·shift 표 → 작은 점으로 그림 교체 | `--all` 또는 `--input 분석폴더`; 원 그림 사본 없이 교체. 2026-11-08 추가. |
| [30_run_analysis.py](../scripts/02_embedding/run_analysis.py) | raw-count H5AD + CLI 설정 → fold 고정 후 `20 → 21` 호출 → 한 분석 폴더 | 보통 사용자가 실행하는 진입점. |

`10/11/12`를 다시 실행하면 smoke/readiness 하위 폴더가 생길 수 있다.
이들은 본 분석에서 매번 수행할 필수 단계가 아니다.

`01`이 사용하는 [validation.py](../../Common/src/asd_ndd/validation.py)의 함수는 다음과 같다.

- `validate_obs()`: donor·condition·cell type 열과 cell ID, 결측값, donor 내 condition 일관성을 검사한다.
- `validate_count_block()`: count의 유한값·비음수·정수성을 검사한다. 수치 검사만으로 원 count의 출처까지 증명하지는 않는다.
- `make_donor_folds()`: condition 비율을 고려한 StratifiedKFold를 **donor 목록에** 적용한다. 세포를 무작위로 나누지 않는다.

자산 점검용 [model_assets.py](../src/asd_ndd/model_assets.py)는 `12`가 사용하는 별도 helper다.
`digest_file()`은 hash, `NumpyDictionaryReader`/`read_gene_dictionary()`는 gene 사전 로딩,
`sample_counts()`는 소량의 조건 균형 표본, `gene_coverage()`는 매칭·count coverage,
`weighted_gene_probe()`와 `langcell_probe_input()`은 작은 실행 검사용 입력·출력을 만든다.
특히 `weighted_gene_probe()`의 GenePT 검사는 L2 정규화를 사용하지만, 본 분석 `20`의 기본값은 aa다.
점검 코드의 전처리를 그대로 전체 분석의 전처리라고 해석하지 않는다.

## 5. `LLM_pilot/scripts/02_embedding/run_analysis.py`의 블록별 역할

실제 순서는 `main()`의 다음 블록에 있다.

| 코드 위치 | 수행 내용 |
|---|---|
| 29–48행 | 모델·input/output·모델 옵션을 정의하고, `21`의 평가 옵션도 함께 등록한다. 한 번에 모델 하나를 고른다. |
| 49–62행 | 옵션·입력 파일을 확인하고 비어 있는 새 출력 폴더인지 검사한다. |
| 65–70행 | `CountReader`로 metadata를 읽고 `resolve_donor_folds()`로 전체 입력 cohort의 fold를 고정한다. |
| 71–81행 | 하위 폴더, `planned_donor_folds.tsv`, `analysis_config.json`, 실행 manifest를 만든다. |
| 82–93행 | 모델별 Python을 선택하고 `20` 호출 명령을 만든다. |
| 94–102행 | 같은 폴더와 고정 fold를 사용하는 `21` 명령을 만든다. |
| 103–120행 | `20`을 실행하고 성공하면 `21`을 실행한다. stdout/stderr와 실제 명령을 `LLM_pilot/logs/`에 저장한다. |

여기서 fold를 먼저 정하는 것은 **후단 분류기의 donor 분할을 고정한다는 뜻**이다.
`20`은 fold를 전달받지 않으며 PCA/biolord를 fold마다 다시 학습하지 않는다.

`--region PFC` 같은 조건은 **`21` 평가에서만** 적용된다. 모델 추출에 앞서 cohort를 자르는 옵션이 아니다.
예를 들어 PCA/biolord에 전체 입력을 주고 `--region PFC`를 지정해도 표현 학습에는 전체 입력이 사용된다.

`30`은 `01`, 자료 다운로드, 모델 자산 다운로드, `07`을 자동으로 실행하지 않는다.
`--max-cells`는 `20`에서 seed 기반 균일 추출을 하며, 정규 QC나 donor별 균형 추출이 아니다.

## 6. `LLM_pilot/scripts/02_embedding/run_model.py`와 공통 I/O

### `20`의 블록

| 코드 위치 | 수행 내용 |
|---|---|
| `named_path()`, 21행 | 지정 경로 또는 터미널 입력을 Path로 만든다. |
| `main()`, 31–85행 | 모델별 옵션·출력 H5AD 이름·입력 덮어쓰기 방지를 검사한다. |
| 86–98행 | batch 기본값을 정하고 count 파일을 열어 사용할 cell row를 고른다. 기본은 모든 세포. |
| 99–113행 | `run_gene_projection`, `run_pca`, `run_biolord`, `run_langcell` 중 하나를 호출한다. |
| 116–145행 | embedding shape/유한값을 검사하고 실제 전처리·자산 hash·fit scope·버전·시간을 기록한다. |
| 146–163행 | embedding H5AD, `.run.json`, `.genes.tsv`를 저장한다. |

`--batch-size`는 계산을 나눠 처리하는 세포 수다. metadata의 실험 batch와 다르다.
`--n-top-genes`는 PCA/biolord에만, `--epochs`는 biolord에만 의미가 있다.
GenePT 설정 JSON에 `n_top_genes=2000`, `epochs=50`이 있어도 그 분석이 2,000 HVG·50 epoch를 썼다는 뜻은 아니다.
`normalization/pooling=null`은 사용자가 생략했다는 뜻이며 실제 기본값은 `<model>.run.json`에서 확인한다.

### `model_io.py`

| 함수/메서드 | 역할 |
|---|---|
| `CountReader.__init__()` | H5AD의 obs/var와 지정 count 위치를 연다. 기본은 `layers/counts`, `--counts-layer X`이면 X. 차원·고유 ID를 검사한다. |
| `CountReader.block()` | 지정 cell row의 count를 읽고 정수·비음수·유한값을 검사한 뒤 float32로 계산에 넘긴다. CSR 입력은 행 블록으로 읽고, 일부 다른 형식은 전체 CSR cache를 만든다. |
| `CountReader.close()` | 원파일 핸들을 닫는다. |
| `normalize_counts()` | count 복사본을 raw 유지 / CP10K / log1p(CP10K)로 변환한다. 합계 0인 세포는 자동 삭제하지 않고 중단한다. |

기본 logCP10K는 세포 i, 유전자 g에 대해 다음과 같다.

```text
U_i = 해당 세포 전체 입력 유전자의 count 합
Y_ig = log(1 + 10,000 × C_ig / U_i)
```

원 H5AD의 count를 정규화된 값으로 덮어쓰지 않는다. `01`은 파일 전체를 검사하고,
모델의 `CountReader.block()`은 실제로 읽는 row를 검사한다.

## 7. 모델마다 실제로 들어가는 입력과 계산

### 7.1 GenePT와 scELMo: 공개 gene 벡터의 발현 가중합

본체는 [representations.py](../src/asd_ndd/representations.py)의 `run_gene_projection()`이다.
두 모델은 **같은 projection 함수에 서로 다른 공개 gene dictionary와 기본 pooling**을 사용한다.

```text
raw counts
  → gene ID 열 선택
  → 같은 ID의 count 합산
  → 전체 count로 CP10K → log1p
  → 공개 gene vector가 있는 유전자의 발현 가중합
  → aa 또는 wa로 나눔
  → 세포당 1,536차원 벡터
```

함수별 역할:

| 함수 | 역할 |
|---|---|
| `canonical_gene()` | 앞뒤 공백 제거, Ensembl version suffix 제거. gene alias를 추측해 바꾸지는 않는다. |
| `load_gene_embeddings()` | 로컬 공식 pickle/NPZ의 gene→vector dictionary를 읽고 차원·유한값·중복 모호성을 검사한다. |
| `gene_values()` | 선택한 `.var` 열 또는 `var_names`에서 ID를 꺼낸다. |
| `aggregation()` | 동일 ID의 원 count를 합치는 sparse 변환을 만든다. 빈 ID는 개별 placeholder로 남긴다. |
| `run_gene_projection()` | ID 매칭, 합산, 정규화, projection, pooling, gene/count coverage 기록을 수행한다. |
| `file_sha256()` | 사용한 자산을 hash로 식별한다. |

`--gene-column auto`는 gene_symbol/ensembl_id/feature_id/var_names 중 공식 사전과 매칭되는
**원 feature 행 수**가 가장 많은 열을 고른다. count coverage가 가장 높은 열을 고르는 것은 아니다.

합산 후 전체 gene 집합을 G, 사전에 있는 집합을 S, 공개 gene 벡터를 E_g라고 하면 실제 식은 다음과 같다.

```text
numerator_i = Σ(g∈S) Y_ig × E_g
GenePT 기본 aa: z_i = numerator_i / |G|
scELMo 기본 wa: z_i = numerator_i / Σ(g∈G) Y_ig
```

사전에 없는 유전자는 분자에 벡터를 더하지 않지만, library normalization과 pooling 분모에는 남는다.
현재는 데이터셋별 전체 G를 사용한다. 공통 22,838 gene으로 제한하지 않는다.
GenePT/scELMo에는 기본 HVG 선택·세포 벡터 L2 정규화가 없다.

**현재 실행에서 LLM은 매 세포의 count를 읽고 추론하지 않는다.** 저자가 이미 만든 text 기반 gene 벡터를
로컬에서 불러와 발현값으로 조합한다. target 데이터 학습, 질환 label 입력, scELMo adaptor 학습도 없다.
따라서 현재 결과는 frozen prior projection이고 원논문의 모든 downstream 학습을 재현한 것은 아니다.

### 7.2 PCA: 발현 기준선

`expression_data() → run_pca()` 순서다.

```text
raw counts → CP10K → log1p → Seurat 방식 HVG 기본 2,000개
           → PCA 기본 최대 50차원
```

PCA 차원은 세포·feature 수에 맞게 줄어든다. `--n-top-genes 0`이면 전체 feature를 남긴다.
이 경로에는 GenePT의 symbol 중복 합산이 적용되지 않으며 원 feature를 기준으로 계산한다.
HVG와 PCA는 제공된 세포 전체에서 fit한다. 이후 donor 분류 CV가 있어도 전체 encoder의
미관측 donor 검증은 아니다.

### 7.3 LangCell: rank token → pretrained cell encoder

`run_langcell()`이 공식 `LangCellTranscriptomeTokenizer.tokenize_anndata()`를 호출한다.

```text
raw counts → Ensembl ID 정렬·동일 ID 합산
           → 공식 coding/miRNA vocabulary 선택
           → 전체 UMI로 CP10K / 사전학습 gene median
           → 발현된 gene의 상대 순위를 token ID 순서로 변환
           → CLS + 최대 2,047 gene token, padding·attention mask
           → pretrained cell BERT → CLS hidden → pretrained projection
           → L2 정규화한 256차원 cell embedding
```

logCP10K·HVG를 공통으로 먼저 적용해 넣는 경로가 아니다. 원 count와 공식 rank tokenizer를 쓴다.
checkpoint의 `cell_bert/`와 `cell_proj.bin`을 eval/no-grad로 사용하고 질환 label을 넣지 않는다.
`20`의 실제 추출에는 text encoder와 cell-text matching head를 사용하지 않는다.
`12`의 자산 점검에서 text/matching 추론을 확인한 것과 본 분석 경로를 구분해야 한다.

### 7.4 biolord: 제공된 데이터에서 직접 표현 학습

`expression_data() → run_biolord()` 순서다.

```text
raw counts → CP10K → log1p → 기본 2,000 HVG
           → biolord, Gaussian 발현 likelihood
           → 전체 제공 세포로 기본 50 epoch 학습
           → unknown latent 기본 32차원 + checkpoint 저장
```

현재는 `train_size=1`, validation=0, early stopping 없음이다.
`--known-attributes` 기본값은 빈 목록이며 지정하면 categorical 속성으로 모델에 넣는다.
질환을 known attribute로 넣었다면 분리 결과를 독립적인 질환 검출 증거로 해석할 수 없다.

biolord의 unknown latent는 세포별 학습 parameter이며, 현재 adapter는 새 donor 세포를 고정 encoder에
넣는 추론 프로토콜을 구현하지 않았다. 이 실행은 전체 제공 데이터에서의 탐색적 표현 학습이다.

### 7.5 모델 출력 H5AD의 의미

```text
입력:  X = cells × genes 원 count
출력:  X = cells × embedding dimensions
       obsm["X_genept" 등] = 같은 cell embedding
       obs = 선택한 입력 세포의 metadata
       var_names = embedding_0, embedding_1, ...
       uns["model_run_json"] = 전처리·자산·fit scope 기록
```

출력은 expression H5AD가 아니다. 이를 다시 raw-count 모델 입력으로 넣으면 안 된다.
`<model>.genes.tsv`는 gene 지원 여부 또는 PCA/biolord에 남은 feature 목록이며 DEG·유전자 중요도 표가 아니다.

## 8. `21`과 `evaluation.py`: embedding 다음에 하는 일

`Common/scripts/03_evaluation/evaluate_embeddings.py`의 `add_evaluation_arguments()`는 `30`에서도 사용하는 공통 옵션을 정의한다.
`validate_arguments()`는 label·최소 수·seed와 부적절한 nuisance 변수 입력 등을 검사한다.
`main()`은 출력 폴더를 준비하고 `evaluate_embedding()`을 호출한다.

### 평가 함수 순서

| 함수 | 입력 → 계산 → 결과 |
|---|---|
| `load_embedding()` | H5AD의 지정 `.obsm` + obs → 유한값·차원 검사 → cell embedding Z. provenance 또는 `--embedding-key` 필요. |
| `resolve_donor_folds()` | metadata + 선택적 fold TSV → 정확한 두 condition·donor label·분할 검사 → 공통 fold. |
| `evaluate_embedding()`의 region 블록 | `--region` 지정 시 **이미 만들어진 Z와 obs**만 해당 값으로 제한한다. |
| `donor_centroids()` | Z + obs → donor×cell type 안의 산술평균 → 그룹별 벡터와 세포 수. |
| `aggregate_covariates()` | 같은 그룹의 숫자 항목은 평균·결측 비율, 범주 항목은 각 범주의 세포 비율로 집계한다. |
| 최소 수 검사 | 기본 그룹당 20세포, cell type 내 조건당 5그룹 미만은 해당 비교를 제외한다. 원 count를 삭제하는 QC가 아니다. |
| `confounding_table()` | 범주×condition의 donor 존재 수를 점검한다. 완전한 범주형 교란이면 해당 cell type의 permutation p를 생략한다. |
| `shift_statistics()` | 조건별 donor centroid → 차이 벡터·norm·재표집·방향 재현성·민감도 계산. |
| `classify_donors()` | 고정 fold → train에서 scaler·공변량 처리·분류기 fit → test donor OOF 확률. |
| `prediction_metrics()` | 모은 OOF 예측 → AUROC·balanced accuracy·bootstrap 구간. |
| `bh_adjust()` | 이번 분석 안에서 유효한 cell type별 shift p → BH q. |
| `create_figures()` | cell embedding·평가 표 → UMAP/PCA·세포 구성·ROC·shift 그림. |
| `write_json()`, `stable_seed()`, `cosine()` | JSON 기록, cell type별 재현 가능한 난수, 방향 유사도 계산에 쓰는 보조 함수. |

### 8.1 세포를 그대로 독립 표본으로 분류하지 않는다

예를 들어 한 donor의 L4 세포가 1,000개면 그 1,000개의 embedding을 평균해 **L4 donor 벡터 하나**로 만든다.
같은 cell type 안에서 donor 벡터들을 비교한다. 질환·대조군의 평균을 낼 때 donor마다 같은 비중을 갖는다.

현재 region 필터가 없으면 같은 donor의 PFC/ACC를 함께 평균한다. Dup15q는 같은 line의 여러 DIV를
함께 평균한다. 그룹 내부 평균은 세포 수에 비례하므로 시점·영역별 세포 수 구성의 영향을 받을 수 있다.
현재 결과를 PFC 전용 또는 150 DIV 전용 분석이라고 부르면 안 된다.

### 8.2 학습되는 것은 후단 분류기와 보정기다

각 fold에서 test donor를 빼고 다음 세 가지를 비교한다.

1. `embedding`: train embedding으로 StandardScaler → balanced L2 logistic regression(C=1) 학습.
2. `covariates_only`: 공변량을 train median imputation·scaling 후 같은 분류기로 예측.
3. `embedding_residualized`: train 공변량으로 embedding을 예측하는 Ridge(alpha=1)를 fit하고,
   train/test에서 그 예측값을 뺀 잔차로 분류. 공변량이 있을 때만 2·3을 계산한다.

보정기는 train donor만으로 fit한다. 이 보정은 count integration이나 GenePT encoder의 재학습이 아니다.
필터 후 train/test에 두 condition이 모두 없는 fold가 있으면 cell type의 분류는 skip한다.

현재 AUROC는 **여러 fold의 OOF 확률을 이어 붙여** 계산한다. 새 설계안의 fold별 AUROC 평균과 다르다.
Balanced accuracy는 확률 0.5를 threshold로 계산한다. CI는 고정된 OOF 예측을 조건별 donor 단위로
재표집한 구간이며 encoder·분류기 전체를 반복 재학습한 불확실성이 아니다.

### 8.3 Disease shift 계산

cell type k에서 donor 평균을 먼저 구한 뒤 다음을 계산한다.

```text
delta_k = mean(질환 donor 벡터) − mean(대조 donor 벡터)
shift_norm = ||delta_k||₂
```

추가 출력은 조건별 donor bootstrap norm 구간, donor label을 섞은 norm null,
null 대비 표준화 shift, 겹치지 않는 donor 절반끼리 구한 방향 cosine,
donor 하나씩 빼서 본 norm·방향 민감도다. 기본 bootstrap/permutation은 각각 1,000회다.
Permutation은 공변량 층화 없이 수행한다. `permutation_null.tsv`는 **분류 AUROC의 null이 아닌 shift norm의 null**이다.

이 shift는 평가 가능한 전체 donor를 사용한 기술적 비교이며 held-out donor의 transition 예측이 아니다.
Raw norm은 latent scale에 의존하므로 다른 모델의 norm 크기로 순위를 정하지 않는다.
관찰 자료에서 얻은 질환 방향이며 유전자 KO·약물 투여의 인과적 변화량이 아니다.

### 8.4 그림은 어느 공간인가

`create_figures()`는 cell embedding에서 최대 20,000세포를 그림용으로만 뽑아
PCA 최대 50차원 → UMAP 2차원으로 그린다. `--no-umap`이면 PCA 그림을 만든다.
2026-11-08부터 `plot_cell_coordinates()`가 기본 점 면적 2 pt²·테두리 없음·seed 기반 그리기 순서를 적용한다.
`--point-size`로 바꿀 수 있으며 `LLM_pilot/scripts/03_comparison/redraw_figures.py`는 같은 함수와 저장된 좌표를 사용해 기존 그림을 교체한다.
`plot_shift_summary()`는 저장된 shift 통계로 요약 그림을 그리고 점 면적은 12 pt²다.
여기서 PCA는 그림용 변환이며 `--model pca`의 발현 기준선과 별개다.
분류·shift 계산은 이 2차원 좌표가 아닌 원 embedding에서 수행한다.

`umap_condition.png`, `umap_cell_type.png`, `umap_donor_id.png` 등은 같은 좌표의 색만 바꾼 그림이다.
그림에는 donor 최소 수로 비교에서 제외된 세포도 포함될 수 있다.
`disease_shift.png`는 표준화 shift와 방향 재현성의 요약 그림이다.
현재 **UMAP에 normal→disease 화살표를 그리는 기능은 없다.**
실제 방향은 `embeddings/disease_directions.npz`에 원 embedding 차원 그대로 있다.
UMAP은 비선형이므로 1,536차원 delta의 앞 두 성분을 UMAP 화살표로 읽을 수 없다.

## 9. 실제 `my_genept1` 실행을 따라가기

근거는 `../results/analyses/my_genept1/analysis_config.json`,
`../results/analyses/my_genept1/embeddings/genept.run.json`,
`../results/analyses/my_genept1/evaluation_config.json`,
`../results/analyses/my_genept1/tables/cell_type_status.tsv`다.

```text
Dup15q organoid count H5AD: 106,302 × 36,601
  → counts layer, 전체 세포·전체 DIV 50/100/150 사용
  → gene_symbol, 합산 후 gene universe도 36,601개
  → GenePT 공개 사전과 매칭 22,499개
  → 전체 UMI 기준 CP10K → log1p
  → matched gene vector 가중합 / 전체 36,601개(aa)
  → 106,302 × 1,536 cell embedding
  → cell type마다 같은 line의 모든 DIV 세포 평균
  → control 3 / Dup15q 3 line, 지정한 3-fold map
  → 그룹당 ≥20세포, 조건당 ≥3 line
  → 11 cell type 중 10개 분류·shift 완료, AST 제외
```

Gene 매칭 비율은 약 61.5%지만, 매칭 유전자가 커버한 원 count의 세포별 평균 비율은 약 95.2%다.
이는 자산 coverage 기록이며 질환 검출 성능 점수가 아니다.
이 실행의 공변량은 days_in_vitro, sex, capture/sequencing batch, source, reprograming이다.
`source`는 iPSC 유래 조직 정보이며 측정한 세포가 fibroblast라는 뜻은 아니다.

현재 저장된 전체 네 분석의 실행 조건은 다음과 같다.

| 분석 | 입력 / pooling | cell 수 / 지원 gene 수 | 조건당 최소 그룹 | 분류 완료 cell type |
|---|---|---|---:|---:|
| `my_genept` | Velmeshev / aa | 104,559 / 30,430 | 5 | 17 |
| `my_scelmo` | Velmeshev / wa | 104,559 / 33,117 | 5 | 17 |
| `my_genept1` | Dup15q / aa | 106,302 / 22,499 | 3 | 10 |
| `my_scelmo1` | Dup15q / wa | 106,302 / 23,489 | 5 | 0 |

`my_scelmo1`은 조건당 세포주가 3개인데 최소 5를 요구해서 모든 cell type이 제외됐다.
Embedding 생성은 완료했지만 질환 분류 성능을 비교할 지표는 없다. scELMo 성능이 낮았다는 결과가 아니다.
Velmeshev의 GenePT/scELMo는 65,217 원 feature를 symbol로 합산한 뒤 59,074개 universe를 사용한다.
네 실행 모두 region 제한은 없다.

## 10. 결과 파일을 어떤 순서로 읽는가

```text
LLM_pilot/results/analyses/<분석명>/
├── analysis_config.json          사용자가 준 옵션과 CLI 기본값
├── evaluation_config.json        실제 평가 옵션
├── run_manifest.json             완료·실패 상태
├── report.md                     평가 요약과 제외 사유
├── embeddings/
│   ├── <model>.h5ad              세포별 latent; 원 count 아님
│   ├── <model>.run.json          실제 정규화·pooling·coverage·자산 hash·fit scope
│   ├── <model>.genes.tsv         지원 여부 / 선택 feature 목록
│   ├── donor_centroids.h5ad      donor×cell type 벡터; 최소 수 미달 그룹도 저장
│   └── disease_directions.npz    cell type별 질환−대조 방향
├── tables/
│   ├── planned_donor_folds.tsv   30이 모델 실행 전에 고정한 map
│   ├── donor_folds.tsv           평가에서 사용한 map
│   ├── donor_cell_type_counts.tsv  그룹별 세포 수·적격 여부
│   ├── cell_type_status.tsv      비교 완료/제외와 사유
│   ├── donor_covariates.tsv      그룹별 집계 공변량
│   ├── donor_oof_predictions.tsv  그룹별 test 예측 확률
│   ├── donor_classification.tsv  세 predictor의 AUROC·BA·CI
│   ├── disease_shift.tsv         방향 크기·null·p/q·재현성
│   ├── permutation_null.tsv      donor label shuffle의 shift norm
│   ├── split_half_*.tsv          donor 절반씩의 방향 cosine
│   ├── leave_one_donor_out.tsv   한 donor 제거 민감도
│   ├── confounder_overlap*.tsv   범주형 공변량과 질환의 겹침
│   └── plot_coordinates.tsv      그림에 사용한 cell ID와 2D 좌표
├── figures/                     UMAP/PCA, 세포 수, ROC, shift 요약
├── metrics/evaluation.json      평가 조건·모든 지표·한계의 구조화 결과
└── LLM_pilot/logs/                        model/evaluation 로그와 실제 호출 명령
```

`report.md → cell_type_status.tsv → <model>.run.json → donor_classification.tsv /
disease_shift.tsv → figures/` 순서로 읽으면 제외된 비교를 성능 결과로 착각하지 않는다.
Shift 관련 파일은 평가 가능한 cell type이 있을 때 생성된다.
`<model>.run.json`의 `held_out_donor_evaluation_performed=false`는 `20` 단계가 평가하지 않는다는 뜻이다.
뒤이어 `21`까지 완료했는지는 `run_manifest.json`과 `metrics/evaluation.json`으로 확인한다.

## 11. 입력·전처리·평가를 바꾸려면 어디를 바꾸는가

일반 실행은 Python 코드를 수정하지 않고 CLI로 바꾼다.

| 바꾸려는 것 | 옵션 / 실제 구현 |
|---|---|
| 입력 파일과 분석 이름 | `30 --input ... --output LLM_pilot/results/analyses/<새 이름>` |
| raw count 위치 | `--counts-layer counts` 또는 `X` / `model_io.py` |
| donor·condition·cell type 열과 label | `--donor-key`, `--condition-key`, `--cell-type-key`, `--control-label`, `--disease-label` / `21` 공통 옵션 |
| 모델 | `--model pca/genept/scelmo/langcell/biolord` / `20` 분기 |
| GenePT/scELMo gene ID·사전 | `--gene-column`, `--asset` / `run_gene_projection()` |
| GenePT/scELMo 정규화·pooling | `--normalization`, `--target-sum`, `--pooling` / `normalize_counts()`와 `run_gene_projection()` |
| LangCell checkpoint | `--checkpoint` / `run_langcell()` |
| PCA/biolord HVG·차원 | `--n-top-genes`, `--n-components` / `expression_data()` 및 모델 함수 |
| biolord 학습 설정 | `--epochs`, `--known-attributes` / `run_biolord()` |
| 최소 그룹 수·세포 수·반복 수 | `--min-donors`, `--min-cells`, `--bootstrap`, `--permutations` / `EvaluationConfig`·`evaluate_embedding()` |
| 고정 분할·seed | `--folds-file` 또는 `--folds`, `--seed` / `resolve_donor_folds()` |
| 평가할 영역/시점 | `--region-key`, `--region` / 평가 단계만 필터. 모델 이전 cohort 제한은 별도로 입력을 준비해야 한다. |
| 공변량 | `--covariates`, `--numeric-covariates` / `aggregate_covariates()`·`classify_donors()` |
| 다른 encoder/integration latent 평가 | `21 --embedding-key X_scVI` 등 / `load_embedding()` |
| 공통 gene·primary cohort·명시적 그룹 분할 | `20/30 --protocol <YAML> --dataset <key>`; `--plan-only`로 적용 범위를 먼저 확인한다. |
| 새 QC·새 모델·추가 평가 알고리즘 | 해당 모듈 구현이 필요하다. |

Native 실행은 CLI를 사용하며 `benchmark.yaml`과 `dup15q_organoids.yaml`을 자동으로 읽지 않는다.
2026-11-10부터 `20/30 --protocol`을 지정하면 해당 설계 YAML의 공통 전처리·cohort를 읽는다.
`30`의 protocol 모드는 `21`의 기존 pooled OOF 평가 대신 명시적 split 안의 주 AUROC/BA를 계산하고,
PCA의 HVG·loading도 훈련 그룹에서 fit한다. 전체 설계의 보조 추론까지 구현한 것은 아니다.
설계에 속하는 CLI override는 오류로 막으며 적용한 설정·세포·유전자·분할을 결과 폴더에 복사한다.
현재 singlet 설정은 `Common/configs/pilot_protocol_singlets_v01.yaml`이다.
`model_sources.json`과 `model_assets.json`은 소스·자산 준비용 registry다.

현재 준비된 입력에서 새 분석을 시작하는 예시는 다음과 같다. 기존 분석을 덮어쓰지 않도록 새 이름을 쓴다.

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis

# 새 파일이면 먼저 입력 검사. 기존 count 파일을 수정하지 않는다.
python Common/scripts/02_data/dataset_validation.py \
  --input Common/data/processed/dup15q_cortical_organoids_counts.h5ad \
  --output LLM_pilot/reports/dup15q_walkthrough_validation.json

# 현재 구현의 전체 DIV 탐색 분석 예시. v0.1 주분석 구현이 아니다.
python LLM_pilot/scripts/02_embedding/run_analysis.py \
  --model genept \
  --input Common/data/processed/dup15q_cortical_organoids_counts.h5ad \
  --output LLM_pilot/results/analyses/dup15q_genept_walkthrough \
  --disease-label Dup15q \
  --min-donors 3 \
  --folds-file LLM_pilot/reports/dup15q_walkthrough_validation.donor_folds.tsv \
  --covariates days_in_vitro sex batch_capture batch_sequencing source reprograming \
  --numeric-covariates days_in_vitro
```

이 예시는 실행 흐름 설명용이다. 문서 작성 중 새 학습·추출·평가는 실행하지 않았다.
다른 데이터를 쓰려면 H5AD schema와 실제 독립 그룹 ID를 맞추고 input·label·공변량을 지정한다.
원자료가 H5AD가 아니라 matrix/meta라면 데이터별 변환 단계가 먼저 필요하다.

## 12. 구현된 범위와 아직 남은 부분

| 항목 | 현재 상태 |
|---|---|
| 원자료 보존, 개별 데이터 모델 추출, cell type 내 donor 분류·shift | 구현됨. GenePT/scELMo 전체 데이터 실행 기록 있음. |
| LangCell/biolord 전체 cohort 벤치마크 | 실행 경로와 소규모 동작 확인 있음. 현재 네 분석 폴더에는 전체 평가 결과 없음. |
| 공통 22,838 symbol, brain PFC cohort, organoid 150 DIV, PP0/PP1/PP2 | v0.1 설계와 metadata 명세만 준비됨. 기존 네 분석에 적용되지 않음. |
| fold별 HVG/PCA/encoder 재학습, organoid leave-one-case/one-control 9분할 | v0.1 제안. 현재 `20 → 21`의 기본 3-fold 실행과 다름. |
| text shuffle·random prior 등 의미 기여 대조실험 | Master handoff의 연구 계획. 현재 자동 실행 기능 없음. |
| scVI/mrVI/scPoli integration 실행 | `30`에 미구현. 외부에서 만든 `.obsm` latent는 `21`로 평가 가능. |
| GEARS, TxPert, cgCompass, scNet, scPriorgraph 비교 | 현재 CLI/모델 registry에 없음. 별도 비교 설계·adapter가 필요함. |
| perturbation encoder·transition, gene graph·chemical prior fusion | Master handoff의 후속 개발 목표. 현재 파일럿은 상태 표현과 관찰된 질환 차이 평가까지. |
| DEG/pathway, 뇌↔오가노이드 고정 모델 외부 검증 | 현재 평가기에서 수행하지 않음. |

현재 서로 다른 두 데이터셋의 결과가 있다는 사실만으로 뇌에서 학습·고정한 평가 모델의 외부 검증을
수행한 것은 아니다. 공개 gene prior는 같아도 각 데이터에서 별도로 집계하고 후단 분류기를 학습했다.
공통 전처리와 비교 지표를 고정하는 다음 작업은 이 실제 실행 경로에 v0.1을 연결하는 것이다.
