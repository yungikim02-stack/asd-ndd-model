# 모델 실행 코드 · 단계별 입구

실제 버전 코드의 파일명은 `01_01_...py`, `02_01_...py`처럼 번호로 정리했다. [v0 목록](../v0/scripts/README.md) · [v1 목록](../v1/scripts/README.md) · [v2 목록](../v2/scripts/README.md) · [v3 목록](../v3/scripts/README.md) · v4 모델 · v5 모델 · [이전 이름 대응표](numbering_map.json)

여러 버전의 준비·학습·평가·보고서를 [00_model.py](00_model.py) 한 곳에서 선택한다. 실행 경로 목록은 [stages.json](stages.json)에 모았다. 상태 조회도 같은 CLI로 통합했다.

## 단계 번호

| 번호 | 명령·단계 이름 | 하는 일 |
|---|---|---|
| 00 | `status` / `00_status` | 기존 상태·완료 manifest·PID·최근 로그를 읽어서 표시 |
| 01 | `prepare` / `01_prepare` | 입력·유전자 prior·고정 세포 표현 준비 |
| 02 | `train` / `02_train` | 모델 학습; 기존 통합 파이프라인이면 내부 준비·평가도 포함 |
| 03 | `evaluate` / `03_evaluate` | 저장 표현·예측의 통계·생물학 평가 |
| 04 | `report` / `04_report` | 결과 표·그림·보고서 생성 |
| 05 | `run` / `05_run` | 해당 workflow의 기존 통합 실행기 호출 |

`--stage 01`, `--stage prepare`, `--stage 01_prepare`는 같은 선택이다. **05는 준비 다음에 추가로 수행할 단계가 아니라, 기존 통합 실행기를 선택하는 별도 입구**다. 각 모델에 모든 독립 단계가 있는 것은 아니며 `list`가 실제 지원 범위를 보여 준다.

## 00 · 상태 확인

아래 명령은 모델·데이터를 변경하지 않고 학습을 시작하거나 재시작하지 않는다. `python3`만 있으면 된다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py status
python3 Model_development/scripts/00_model.py status --version v2 --workflow disease_transformer --watch
python3 Model_development/scripts/00_model.py status --version v4 --workflow disease_text_views --watch
python3 Model_development/scripts/00_model.py status --version v5 --workflow attribute_repair --watch
python3 Model_development/scripts/00_model.py status --version v5 --workflow v4_subset_comparison --watch
python3 Model_development/scripts/00_model.py 00_status --version v0 --workflow additional
```

기본은 한 번 조회하고 종료한다. `--watch`는 기본 5초 간격이며 `--interval 10`처럼 바꿀 수 있다. Ctrl+C는 확인 화면만 종료한다. `--json`은 같은 정보를 JSON으로 출력한다.

상태 파일이 없거나 읽는 도중 갱신되어 JSON이 불완전하면 `missing` 또는 `unreadable`로 표시한다. 완료는 기록된 `complete`를 확인하며, PID는 현재 command line과 버전 경로까지 대조한다. 과거 상태의 PID가 사라졌다는 이유만으로 실패로 판정하지 않는다. 대용량 RNA·embedding·checkpoint를 열지 않고, 필요한 JSON과 로그 마지막 64 KiB 이내만 읽는다.

## 01–05 · 목록과 실행 경로 확인

```bash
python3 Model_development/scripts/00_model.py list
python3 Model_development/scripts/00_model.py list --version v0 --workflow text_controls
python3 Model_development/scripts/00_model.py show --version v2 --workflow disease_transformer --stage 02
python3 Model_development/scripts/00_model.py run --version v0 --workflow master --stage 01 --task prior --dry-run
```

`list`는 실행하지 않고 단계별 작업을 나열한다. `show`와 `run --dry-run`은 **실제 Python 경로·원래 스크립트·인자·작업 디렉터리만 출력**한다. 인자 없이 호출해도 도움말만 표시한다.

| 버전 | `--workflow` | 범위 |
|---|---|---|
| v0 | `master` | 전체 통합 singlet의 원래 v0 분석 |
| v0 | `additional` | 표현·생물학·외부 atlas 검증과 모듈 대조실험 |
| v0 | `text_encoders` | text encoder 3종 비교의 기존 기록 |
| v0 | `text_controls` | text encoder 3종과 textless 대조군 2종 |
| v0 | `atlases` | 다섯 RNA atlas의 QC·학습·보고서 |
| v0 | `jubao` | 임상 metadata를 기다리는 Jubao SCZ/control 경로 |
| v1 | `disease_prior` | 질환 설명·실제 관계·섞은 관계 비교 |
| v2 | `disease_transformer` | MLP·Transformer·무작위 memory 비교 |
| v3 | `no_gnn_prior` | v1에서 2층 GNN 제거·기존 v1과 비교 |
| v4 | `disease_text_views` | GNN 없는 v3 기반·질환 설명 4종류·8조건×3seed·v3 참고 비교 |
| v4 | `coexpression` | 학습 donor RNA 기반 유전자 공발현 그래프만 생성; 기존 분류 결과 보존 |
| v4 | `edge_screen` | GPU0가 비면 R0–R4×3seed 초기 15회만 실행; 동일 연결 수·일반 관계 설명·단위 가중치 |
| v4 | `graph_comparison_gpu1` | GPU1에서 같은 R2·R3를 각 3 seed로 새로 학습하는 그래프 비교 |
| v4 | `projector_comparison` | GPU1에서 주 projector 3구조×3seed 비교; R2 입력·BioBERT·SysVI·출력128 고정 |
| v5 | `attribute_repair` | 원래 전체 통합본 v3의 E1을 실제 이름–속성 대조학습으로 수정·같은 E2에서 v3와 비교 |
| v5 | `v4_subset_comparison` | v4 축소자료에서 v3·v5 각각 새 E1/E2 세 seed 비교, GPU0 |

하나의 단계에 작업이 여러 개 있으면 `--task`를 지정한다. 예를 들어 `v0/master/01_prepare`는 `prior`와 `readouts`가 별도 작업이다. **단계 실행은 선택한 작업 하나만 호출하며, 선행 작업 완료를 자동으로 만들어 주지 않는다.** 기존 입력 검사·잠금·재개 정책은 원래 구현이 수행한다.

`text_encoders`는 5조건으로 확장되기 전의 기록이다. 새 text 비교의 기본 선택은 `text_controls`이며, 3조건 workflow의 상태가 `superseded_by_expanded_scope`이면 실패나 미완료 학습으로 혼동하지 않는다.

## 명시적으로 실행하기

`run`에서 `--dry-run`을 뺀 경우에만 선택한 실제 명령을 실행한다. 아래 예시는 먼저 실행 명령을 확인하는 형태다.

```bash
# 02: text 대조실험의 학습 단계
python3 Model_development/scripts/00_model.py run --version v0 --workflow text_controls --stage 02 --dry-run

# 03: 표현 평가의 추가 인자를 원래 스크립트로 전달
python3 Model_development/scripts/00_model.py run --version v0 --workflow additional --stage 03 --task representation --dry-run -- --permutations 1999

# 04: 저장된 v1 결과의 평가·보고서 재생성 명령 확인
python3 Model_development/scripts/00_model.py run --version v1 --workflow disease_prior --stage 04 --dry-run -- --skip-umap

# 05: v2의 독립 세션 supervisor 시작 명령만 확인
python3 Model_development/scripts/00_model.py run --version v2 --workflow disease_transformer --stage 05 --dry-run -- --detach

# 05: v4의 독립 세션 실행 명령만 확인 (--detach가 기본 인자에 포함됨)
python3 Model_development/scripts/00_model.py run --version v4 --workflow disease_text_views --stage 05 --dry-run

# 03: 완료된 v4 결과의 지표·그림·보고서 재생성 명령만 확인
python3 Model_development/scripts/00_model.py run --version v4 --workflow disease_text_views --stage 03 --dry-run
```

`--` 뒤의 인자는 shell을 거치지 않고 원래 스크립트로 그대로 전달된다. 원래 스크립트가 지원하는 인자만 쓴다. atlas의 개별 학습은 `--dataset`, `--fold`, `--seed`를 모두 전달해야 하며, 실행 전 wrapper도 누락을 확인한다. 알려진 현재 실행을 보려면 먼저 `status`를 사용한다.

실제 실행은 프로젝트의 **`.envs/gnn/bin/python`**을 사용한다. atlas·Jubao의 개별 counts/QC 준비만 기존 **`.envs/data_qc/bin/python`**을 사용한다. CPU 평가·보고서도 `gnn` 환경을 사용하므로 system Python의 패키지 누락을 피한다. 이 CLI는 패키지 설치·환경 생성·GPU 선택 변경·자체 detach/재시작을 수행하지 않는다. 기존 workflow의 `--detach`·GPU0 잠금·복구 기능은 원래 구현으로 전달한다.

**v1/v2/v3/v4의 02_train은 통합 실행기다.** E1·표현 준비·E2·평가·보고서를 함께 수행하며 독립 E2-only 명령이 아니다. **v2/v3의 01_prepare는 독립 CLI가 없으므로 실행할 수 없다.** `v2/scripts/01_01_prepare_expression_evidence.py`는 다른 모듈이 호출하는 함수이며, 파일을 단독 실행해 준비가 끝난 것처럼 표시하지 않는다. v2/v3는 05_run 또는 02_train의 통합 경로를 사용한다. Jubao는 필요한 임상 metadata가 없으면 기존 준비 검사를 통과할 수 없다.

v4 `disease_text_views`의 `01_prepare/audit_texts`는 **이미 만든 질환 설명 자산의 해시·형식만 확인**한다. BioBERT 인코딩·E1 학습·RNA readout 준비는 `02_train`/`05_run` 내부에서 수행한다. 이 workflow의 두 실행 단계는 원래 스크립트의 `--detach`로 연결되어 서버에서 독립 실행되며, GPU0 잠금을 사용한다. `03_evaluate`와 `04_report`는 같은 평가·보고서 스크립트를 호출하며 8조건×3seed가 모두 완료되어야 한다.

v4 `coexpression`은 별도의 **그래프 준비 전용 workflow**다. `01_prepare`와 `05_run` 모두 `01_02_prepare_coexpression.py --detach`로 연결되고 `02_train`은 제공하지 않는다. 설정은 `v4/configs/coexpression_20261202.json`이며, 기존 24개 분류 실행·노드 특징·질환–유전자 prior를 보존하고 학습 donor의 raw RNA에서 공발현 연결만 별도로 만든다. 상태는 `v4/reports/coexpression_20261202/`의 `status.json`, `launch.json`, `failure.json`, `final_verification.json`에서 읽는다.

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow coexpression --stage 01 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow coexpression
```

v4 `edge_screen`은 **초기 R0–R4 × 3 seed = 15회만** 실행한다. `01_prepare`는 `02_02_run_edge_screen.py --prepare-only`로 CPU 준비·검증을 수행한다. `02_train`·`05_run`은 같은 스크립트의 `--detach`로 서버 worker를 시작하며, GPU0의 계산 프로세스·메모리·사용률과 공통 잠금을 확인하고 5초 뒤 재확인한 다음 학습한다. 사용 중이거나 조회 오류가 있으면 계속 대기한다. `03_evaluate`·`04_report`는 `03_02_evaluate_edge_screen.py`로 완료된 15개 실행을 평가한다. 설정은 `v4/configs/edge_screen_20261202.json`, 결과·보고서·로그는 각각 `v4/results/edge_screen_20261202/`, `v4/reports/edge_screen_20261202/`, `v4/logs/edge_screen_20261202/`다. 후속 ablation은 자동으로 실행하지 않는다.

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow edge_screen --stage 02 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow edge_screen --watch
```

v4 `projector_comparison`은 **주 E1 projector만 바꾸는 3조건×3seed, 총 9회** 비교다. `simple`은 현재 단일 Linear 블록, `mlp`는 C와 파라미터 수를 맞춘 두 층 MLP, `gated_residual`은 출력128로 조정한 MAP-KG projector 구조다. R2의 MAP-KG GG 50,000쌍·DG 918쌍과 기존 BioBERT/mean pooling/SysVI·93-donor 분할·E1 손실·E2를 유지한다. 모든 조건·seed에서 E1 1,000 update, 새 readout·train 표준화, E2 2,580 update를 수행한다.

이 workflow의 `01_prepare`는 `02_04_run_projector_comparison.py --prepare-only`로 CPU 입력을 점검한다. `02_train`·`05_run`은 같은 스크립트의 `--detach`로 GPU1 유휴·UUID·전용 잠금을 확인한 뒤 독립 worker를 실행한다. `03_evaluate`·`04_report`는 `03_04_evaluate_projector_comparison.py`로 완료된 9회 결과를 평가한다. 설정·결과·보고서는 각각 `v4/configs/projector_comparison_20261202.json`, `v4/results/projector_comparison_20261202/`, `v4/reports/projector_comparison_20261202/`다. **2026-12-02에 9회 실행과 최종 검증을 완료했다.** 결과·그림·대응 비교 보고서

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow projector_comparison --stage 02 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow projector_comparison --watch
```

v4는 3자료 통합본의 **기존 96-donor SysVI를 재학습 없이 사용**하고, 진단이 섞인 3 donor의 행만 제외해 **69,740세포·93 donor**를 분석한다. 원래 split에서 제외자만 제거해 train55·validation19·test19를 유지한다. 통합 표현은 원래 96명 전체로 학습되었으므로 제외자의 영향이 남는 transductive 분석이다. 과거 96-donor v3-prior/SysVI는 공통 test19명의 참고 비교이고, 현재 93명으로 새로 학습하는 `legacy_v3` 조건과 구분한다.

v4 상태 조회는 `v4/reports/disease_text_views_20261202/`의 `status.json`, `launch.json`, `failure.json`, 보고서·검증 manifest와 `v4/results/disease_text_views_20261202/training_runs.json`을 읽는다. `launch.json`에 기록된 `v4/logs/disease_text_views_20261202/workflow.log`의 최근 JSON 로그도 함께 표시한다. `failure.json`은 과거 실패 기록일 수 있으므로 현재 worker 상태·갱신 시각을 같이 확인한다.

## 실제 파일 번호와 호환 경로

각 버전의 `scripts/` 파일명에 **단계_파일번호**를 붙였다. v0의 `02_01_train_model.py`처럼 앞 두 자리는 학습 단계, 다음 두 자리는 그 단계 안의 파일 번호다. 통합 실행기는 [stages.json](stages.json)에 기록된 현재 번호 경로를 호출한다.

기존 이름도 import·실행 중 작업·과거 명령이 사용하므로 호환 경로로 남겼다. 대부분은 **번호 이름의 실제 파일 → 기존 이름의 호환 링크** 구조다. 경로 자체가 결과 식별자에 포함되는 비교 파일 5개는 **원래 실제 파일 → 번호 이름의 링크**로 유지했다. 두 경로가 같은 코드 하나를 가리키며, 코드 내용·config·checkpoint·최종 결과는 다시 쓰지 않았다.

번호 **06**은 지원 모듈이며 공통 CLI의 `--stage` 선택 대상은 아니다. 공유 모듈 5개는 `02_02_atlas_training.py`, `04_07_text_encoder_ablation_report.py`, `04_11_publish_validation_in_existing_report.py`, `06_01_gpu0_lease.py`, v2의 `01_01_prepare_expression_evidence.py`다. 이 파일들은 다른 코드가 함수를 호출하므로 단독 실행하지 않는다.

## CLI 검증

```bash
python3 -B -m unittest discover -s Model_development/scripts/tests -v
python3 Model_development/scripts/00_model.py --help
python3 Model_development/scripts/00_model.py run --help
```

테스트는 임시 fixture에서 경로·환경·버전 제한·인자 전달·번호 alias·읽기 전용 상태 표시를 검증한다. 연구 모델을 학습하거나 현재 실행을 수정하지 않는다.
