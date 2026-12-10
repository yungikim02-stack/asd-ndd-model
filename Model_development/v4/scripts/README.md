# v4 스크립트 · 단계별 실행

기준 폴더는 `/workspace/asd-ndd-model/Model_development/v4`다. Python은 `/workspace/asd-ndd-model/.envs/gnn/bin/python`을 사용한다. 설계·데이터·조건

| 단계 | 스크립트 | 역할 |
|---|---|---|
| **01** | `01_01_prepare_disease_texts.py` | 출처를 확인한 질환 설명·v3 원문·원문 해시 준비 및 검증 |
| **01** | `01_02_prepare_coexpression.py` | 학습 donor RNA로 유전자 공발현 그래프·근거·보고서 생성; 모델 학습 없음 |
| **02** | `02_01_run_disease_views.py` | 공통 입력 검증 → BioBERT 특징 → 8조건 × 3 seed 학습 → 평가·보고서 |
| **02** | `02_02_run_edge_screen.py` | GPU0가 비면 R0–R4 × 3 seed, 초기 15회만 E1/E2 학습·평가·보고서 |
| **02** | `02_03_run_gpu1_graph_comparison.py` | 물리 GPU1에서 R2·R3 × 3 seed, 총 6회 E1/E2를 새로 학습·평가·보고서 |
| **02** | `02_04_run_projector_comparison.py` | 물리 GPU1에서 주 projector 3구조 × 3 seed, 총 9회 E1/E2·평가·보고서 |
| **03** | `03_01_evaluate_disease_views.py` | 완료된 예측·embedding에서 지표·그림·보고서 재생성 |
| **03** | `03_02_evaluate_edge_screen.py` | 완료된 초기 15회 엣지 대조 결과의 평가·보고서 재생성 |
| **03** | `03_03_evaluate_gpu1_graph_comparison.py` | 완료된 GPU1 6회 결과의 평가·보고서 재생성; 학습 없음 |
| **03** | `03_04_evaluate_projector_comparison.py` | 완료된 projector 9회 결과의 대응 비교·그림·보고서 재생성; 학습 없음 |

## 01 · 질환 설명 준비

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_01_prepare_disease_texts.py'
```

ASD·Dup15q의 네 종류 설명을 각각 네 문장씩 준비한다. 내려받은 원문이 있으면 해시를 확인해 재사용하고, 없으면 출처에서 가져온다. 환자 데이터와 GPU는 사용하지 않는다. 이미 준비된 자료를 읽기 전용으로 검증하려면 다음 명령을 쓴다.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_01_prepare_disease_texts.py' \
  --verify-only
```

설명을 바꾸면 별도 실험으로 다뤄야 한다. 실행 중인 실험은 설정·코드·자산의 해시가 달라지면 같은 결과 폴더에서 이어서 학습하지 않는다.

## 01_02 · 유전자 공발현 그래프만 준비

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_02_prepare_coexpression.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/coexpression_20261202.json' \
  --detach
```

이 별도 workflow는 train donor 55명·41,638세포의 raw counts만 사용한다. donor×연구×세포 유형×영역으로 집계하고, 관측 공변량을 보정한 donor 표현에서 유형별 공발현을 추정한다. 진단·validation/test 발현·SysVI embedding을 연결 구성에 사용하지 않는다. 유전자 노드 30,031개와 기존 BioBERT 특징·질환–유전자 연결을 유지하며, 기존 24회 질환 분류 결과를 다시 학습하거나 덮어쓰지 않는다.

설정은 `configs/coexpression_20261202.json`이다. 새 연결은 `assets/coexpression_20261202/`, 유형별 계산·연결 근거는 `results/coexpression_20261202/`, 새 그림·표·보고서는 `reports/coexpression_20261202/`에 저장한다. 공발현의 의미에 맞는 유전자–유전자 관계 설명도 별도 자산으로 준비한다.

상태 확인:

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_02_prepare_coexpression.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/coexpression_20261202.json' \
  --status
```

실시간 로그:

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/coexpression_20261202/workflow.log'
```

공통 CLI에서는 `--workflow coexpression`의 `01_prepare` 또는 `05_run`을 선택한다. **이 workflow에는 `02_train` 단계가 없다.** `reports/coexpression_20261202/final_verification.json`과 `status.json`으로 그래프 준비 완료를 확인한다. 같은 폴더의 `launch.json`·`failure.json`은 실행·오류 기록이다.

## 02_01 · 질환 설명 비교 전체 실행

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_01_run_disease_views.py' \
  --detach
```

물리 GPU0을 사용한다. 기존 GPU0 작업이 있으면 공통 사용 잠금이 풀릴 때까지 기다린다. 서버의 독립 세션에서 실행하므로 SSH·VS Code·와이파이 연결이 끊겨도 계속된다. 같은 명령을 다시 입력하면 활성 worker를 먼저 확인하며, 중단된 실행은 확인된 checkpoint와 입력 대응에서 재개한다.

입력은 기존 SysVI 통합본의 73,340세포·96 donor다. 혼합 진단 donor 세 명만 제외해 **69,740세포·93 donor**, 기존 train/validation/test **55/19/19**, 유전자 **30,031개**를 유지한다. SysVI는 원래 96 donor의 표현을 고정해 사용한다. 각 조건·seed마다 E1 1,000 update와 E2 2,580 update를 새로 수행하며, 24회 완료 후 자동으로 보고서를 작성한다.

현재 단계·조건·seed·학습량·ETA 확인:

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_01_run_disease_views.py' \
  --status
```

로그 확인:

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/disease_text_views_20261202/workflow.log'
```

실패 시 `reports/disease_text_views_20261202/failure.json`과 전체 로그를 확인한다. `status.json`의 `complete: true`는 전체 학습·평가·보고서 처리가 끝났다는 뜻이다. 첫 실행이 끝나기 전에는 ETA가 보정 중으로 표시된다.

## 02_02 · R0–R4 초기 15회만 GPU0 대기 실행

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_02_run_edge_screen.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/edge_screen_20261202.json' \
  --detach
```

이 workflow는 **R0–R4 × seed 20261126·20261127·20261128 = 15회만** 실행한다. R0는 GG·DG 없음, R1은 DG만, R2는 MAP-KG GG 50,000개, R3는 공발현 GG 50,000개, R4는 MAP-KG·공발현 GG 각 25,000개를 사용한다. R1–R4의 DG는 같은 918개다. 모든 가중치는 1, GG 관계 문장은 공통 일반 문장, 노드 텍스트 조건은 `name_only`로 고정한다. 그래프 seed도 고정해 학습 seed가 달라도 같은 연결을 사용한다.

각 실행에서 E1 1,000 update·E2 2,580 update를 새로 수행하고 전체 완료 후 비교 보고서를 만든다. 연결량 sweep·유형별 설명·재배선 등 후속 실험을 자동으로 추가하지 않는다. 기존 24개 질환 설명 비교 결과와 공발현 자산은 보존한다.

CPU 입력·그래프 준비 후 GPU0가 빌 때까지 기다린다. 다른 GPU0 계산 프로세스 없음·메모리 ≤256 MiB·사용률 ≤5%를 확인하고 공통 잠금을 얻은 뒤 5초 후 다시 확인한다. GPU가 사용 중이거나 상태를 조회하지 못하면 30초 간격으로 대기한다. 기존 프로세스를 종료하지 않으며 GPU1이나 CPU 학습으로 전환하지 않는다. worker는 서버의 독립 세션이어서 연결이 끊겨도 유지된다.

상태 확인:

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_02_run_edge_screen.py' \
  --status
```

실시간 로그:

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/edge_screen_20261202/workflow.log'
```

GPU 대기 시간은 기존 작업에 달려 있어 확정할 수 없다. 첫 학습 실행을 마친 뒤 관측 시간으로 남은 학습 ETA를 계산하며, 보고서 생성 시간은 별도다. `reports/edge_screen_20261202/status.json`의 단계·완료 횟수·GPU 대기 이유를 함께 본다. 같은 폴더의 `launch.json`은 worker PID·로그 위치, `failure.json`은 실패 기록이다.

| 경로 | 내용 |
|---|---|
| `configs/edge_screen_20261202.json` | 초기 15회 조건·GPU 대기·공통 예산 설정 |
| `assets/edge_screen_20261202/` | 고정한 R0–R4 그래프·같은 관계 특징·근거·해시 |
| `results/edge_screen_20261202/<조건>/seed_<번호>/` | 새 E1·E2 checkpoint·학습 로그·예측 |
| `reports/edge_screen_20261202/report.md` | 초기 15회 비교 보고서 |
| `reports/edge_screen_20261202/final_verification.json` | 전체 완료 검증 |
| `logs/edge_screen_20261202/workflow.log` | 준비·GPU 대기·학습·평가 로그 |

학습 없이 CPU 준비만 점검하려면 같은 스크립트에 `--prepare-only`를 사용한다. 공통 CLI는 `--workflow edge_screen`이며 `01_prepare`는 CPU 점검, `02_train`·`05_run`은 GPU0 대기 후 전체 실행, `03_evaluate`·`04_report`는 완료된 15회 결과 평가다.

## 02_03 · GPU1에서 두 그래프를 새로 학습해 비교

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_03_run_gpu1_graph_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/graph_comparison_gpu1_20261202.json' \
  --detach
```

**물리 GPU1에서 R2(MAP-KG)·R3(공발현) × 3 seed, 총 6회만 새로 학습**한다. 기존 GPU0의 R0–R4 15회 결과는 보존하며, 새로운 결과 폴더에서 E1과 E2를 처음부터 학습한다. 동일 cohort를 다른 장치에서 다시 실행하는 비교이며 독립적인 외부 검증이 아니다.

두 조건 모두 기존에 고정한 GG 50,000쌍과 DG 918쌍을 사용한다. 가중치는 모두 1, GG 관계 문장은 같은 일반 문장, 질환 텍스트는 `name_only`다. E1 1,000 update·E2 2,580 update와 donor 추출 순서도 맞춘다. 기존 RNA 전처리·SysVI·유전자 특징·그래프 자산은 읽기 전용으로 재사용한다.

실행 전에 GPU1의 물리 UUID와 유휴 상태를 확인하고 GPU1 전용 잠금을 얻는다. GPU1 UUID 하나만 보이도록 실행하므로 **프로세스 내부 `cuda:0`은 물리 GPU1**이다. GPU0 작업을 종료하거나 GPU0·CPU 학습으로 자동 전환하지 않는다.

상태·완료 횟수·ETA:

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_03_run_gpu1_graph_comparison.py' \
  --status
```

실시간 로그:

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/graph_comparison_gpu1_20261202/workflow.log'
```

| 경로 | 내용 |
|---|---|
| `configs/graph_comparison_gpu1_20261202.json` | GPU1·고정 6회 비교 설정 |
| `results/graph_comparison_gpu1_20261202/<조건>/seed_<번호>/` | 새 E1·E2 checkpoint·예측·학습 로그 |
| `reports/graph_comparison_gpu1_20261202/report.md` | 완료 후 비교 보고서 |
| `reports/graph_comparison_gpu1_20261202/gpu_identity.json` | 물리 GPU1과 논리 장치 대응 |
| `reports/graph_comparison_gpu1_20261202/final_verification.json` | 최종 완료 검증 |
| `logs/graph_comparison_gpu1_20261202/workflow.log` | 준비·학습·평가 로그 |

CPU 입력 점검만 수행하려면 같은 스크립트에 `--prepare-only`를 사용한다. 공통 CLI의 workflow는 `graph_comparison_gpu1`이며 `01_prepare`는 CPU 점검, `02_train`·`05_run`은 GPU1 전체 실행, `03_evaluate`·`04_report`는 완료된 6회 결과 평가다. 독립 worker는 연결이 끊겨도 계속되며 서버 재부팅 후 자동 시작하는 서비스는 아니다.

## 02_04 · Projector 3구조 비교

**2026-12-02 17:27:55 KST에 9회 학습·평가·최종 검증을 완료했다.** 같은 R2 MAP-KG 입력에서 `simple`·파라미터 수를 맞춘 `mlp`·`gated_residual`을 각 세 seed로 비교했다. 입력은 69,740세포·93 donor·30,031유전자, 분할은 train55/validation19/test19다. 세 조건의 출력은 모두 128차원이며 기존 E1 손실·관계 모듈·고정 BioBERT/mean pooling/SysVI·E2를 유지했다. 완료 보고서

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_04_run_projector_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/projector_comparison_20261202.json' \
  --detach
```

각 조건·seed마다 E1 1,000 update를 새로 학습하고 H/P를 고정한 뒤 RNA readout·train 표준화를 다시 계산한다. E2도 2,580 update를 새로 수행한다. 같은 seed의 관계·donor bag 추출을 맞추며 이전 R2 checkpoint를 새 조건의 학습 결과로 대신 넣지 않는다.

GPU1 UUID·유휴 상태·전용 잠금을 확인하고 독립 서버 worker에서 실행한다. 프로세스 내부의 `cuda:0`은 물리 GPU1이다. 연결 종료 후에도 계속되며 동일 설정·입력의 중단 실행은 checkpoint로 재개한다. 서버 재부팅 후 자동 시작하는 서비스는 아니다.

상태와 ETA는 공통 CLI로 읽는다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py status --version v4 --workflow projector_comparison --watch
```

로그 확인:

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/projector_comparison_20261202/workflow.log'
```

| 경로 | 내용 |
|---|---|
| `configs/projector_comparison_20261202.json` | 3조건·3 seed·고정 입력·학습량·GPU 설정 |
| `results/projector_comparison_20261202/<조건>/seed_<번호>/` | 새 E1·E2 checkpoint·readout·예측·학습 로그 |
| `reports/projector_comparison_20261202/report.md` | 완료된 지표·그림·대응 비교 보고서 |
| `reports/projector_comparison_20261202/final_verification.json` | 9회 학습·산출물의 최종 검증 |
| `logs/projector_comparison_20261202/workflow.log` | 준비·GPU 대기·학습·평가 로그 |

CPU에서 입력만 검증할 때는 같은 스크립트에 `--prepare-only`를 사용한다. 공통 CLI의 workflow는 `projector_comparison`이다. `01_prepare`는 CPU 점검, `02_train`·`05_run`은 독립 전체 실행, `03_evaluate`·`04_report`는 완료된 결과 평가다.

## 03_01 · 질환 설명 비교 평가·보고서 재생성

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_01_evaluate_disease_views.py'
```

이 단계는 **완료된 24개 실행을 읽어 평가만 수행**한다. 학습을 새로 시작하지 않는다. donor 단위 분류 지표·대응 불확실성·사전 정의한 검정군의 다중검정 보정, 같은 세포의 kNN·UMAP, 기존 v3 비교를 정리한다.

최종 산출물:

- `/workspace/asd-ndd-model/Model_development/v4/reports/disease_text_views_20261202/report.md`
- 같은 폴더의 `figures/`, `tables/`, `report_manifest.json`, `final_verification.json`

02 단계에서 자동으로 평가·보고서를 만들었으면 03은 보고서를 다시 계산할 때만 사용한다.

## 03_02 · 초기 15회 엣지 대조 평가·보고서 재생성

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_02_evaluate_edge_screen.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/edge_screen_20261202.json'
```

완료된 R0–R4의 15개 실행을 읽어 donor 단위 분류·ASD/Control 비교·kNN·UMAP·학습 곡선과 대응 비교를 다시 계산한다. GPU 학습을 새로 시작하지 않는다. 전체 실행이 이미 만든 보고서를 재계산할 때만 사용한다. 원래 96명으로 학습한 SysVI와 이전에 확인한 test 19명을 재사용한 탐색 결과라는 해석 범위를 유지한다.

## 03_03 · GPU1 비교 평가·보고서 재생성

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_03_evaluate_gpu1_graph_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/graph_comparison_gpu1_20261202.json'
```

완료된 R2·R3의 6개 GPU1 실행을 읽어 지표·그림·보고서를 다시 만든다. 새 학습을 시작하지 않으며, 원래 GPU0 결과도 수정하지 않는다. `02_03`이 보고서를 이미 생성했다면 다시 계산할 때만 실행한다.

## 03_04 · Projector 비교 평가·보고서 재생성

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_04_evaluate_projector_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/projector_comparison_20261202.json'
```

완료된 `simple`·`mlp`·`gated_residual`의 9회 실행을 읽어 donor 단위 분류·ASD/Control 비교·kNN·학습 곡선과 대응 구간을 다시 계산한다. 주 비교 C−B는 비슷한 파라미터 수에서 구조의 효과를, 보조 비교 C−A는 현재 구조 대비 실용적인 차이를 확인한다. 새로운 학습을 시작하지 않는다.
