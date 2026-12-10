# v1 스크립트 · 번호별 안내

위치: `/workspace/asd-ndd-model/Model_development/v1/scripts`

파일명은 **단계 번호_단계 안의 번호_기존 이름.py**다. 예를 들어 `02_01_...py`는 학습 단계의 첫 파일이다. 번호는 기능별 분류이며 서로 다른 데이터·대조실험의 모든 파일을 차례대로 실행한다는 뜻은 아니다.

| 단계 | 역할 |
|---|---|
| **01** | 입력·prior·표현 준비 |
| **02** | 학습 |
| **03** | 성능·표현·생물학 평가 |
| **04** | 기존 보고서에 추가 검증 게시 |

## 실제 코드 목록

`실행 코드`는 자체 진입점이 있다. `공유 모듈`은 다른 코드가 함수를 호출하므로 단독으로 실행하지 않는다.

| 번호 파일 | 역할 | 사용 방식 |
|---|---|---|
| [01_01_prepare_disease_assets.py](01_01_prepare_disease_assets.py) | 외부 질환 정의·질환–유전자 관계 확보 | 실행 코드 |
| [01_02_encode_disease_text.py](01_02_encode_disease_text.py) | 질환·관계 설명의 BioBERT embedding | 실행 코드 |
| [02_01_run_disease_prior.py](02_01_run_disease_prior.py) | v1 E1·readout·E2·평가·보고서 통합 실행 | 실행 코드 |
| [02_02_repeat_disease_prior.py](02_02_repeat_disease_prior.py) | E1 seed·셔플 그래프 교차 반복; 기존 9회 검증 후 새 36회 | 실행 코드 |
| [03_01_compare_disease_prior.py](03_01_compare_disease_prior.py) | 저장 v1 예측·paired 검정·kNN·UMAP·보고서 | 실행 코드 |
| [03_02_validate_auroc_significance.py](03_02_validate_auroc_significance.py) | 3 seed 평균 AUROC 차이·donor bootstrap·다중비교 보정 | 실행 코드 |
| [03_03_summarize_graph_reproducibility.py](03_03_summarize_graph_reproducibility.py) | 45회 예측의 E1·그래프별 집계·그림·donor 구간 | 실행 코드 |
| [04_01_publish_additional_validation.py](04_01_publish_additional_validation.py) | 같은 v1 보고서의 추가 검증 절만 갱신 | 실행 코드 |
## 실행 명령 확인

프로젝트 최상위에서 실행한다. 아래 명령은 목록·상태·실제 실행 명령을 확인하며 학습을 시작하지 않는다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v1
python3 Model_development/scripts/00_model.py 00_status --version v1
python3 Model_development/scripts/00_model.py run --version v1 --workflow disease_prior --stage 02 --dry-run
```

실제 실행은 선택한 `run` 명령의 `--dry-run`을 제거했을 때 수행한다. 필요한 인자는 `--` 뒤로 전달한다. 상세 옵션은 [공통 실행 안내](../../scripts/README.md)에서 확인한다.

**`02_01_...py`는 v1의 통합 실행기다.** E1·표현 준비·E2 학습·평가·보고서를 포함한다. `03_01_...py`는 저장된 결과를 평가하고 보고서도 갱신하므로 별도의 04번 파일을 복제하지 않았다.

기존 번호 없는 이름은 실행 중인 작업·Python import·과거 명령을 위한 호환 경로다. 새 작업은 위 번호 이름을 사용한다. 코드 내용과 기존 학습 결과는 유지한다. [전체 번호 대응표](../../scripts/numbering_map.json) · 모델 설명·결과

## 추가 검증 실행과 상태

추가 검증은 `prior_validation` workflow다. 원래 v1 9회 결과와 동일 보고서를 사용하며 독립 데이터 검증은 포함하지 않는다.

```bash
python3 Model_development/scripts/00_model.py list --version v1 --workflow prior_validation
python3 Model_development/scripts/00_model.py 00_status --version v1 --workflow prior_validation
python3 Model_development/v1/scripts/02_02_repeat_disease_prior.py --plan
```

02번 추가 반복 실행기는 GPU0 공유 예약을 기다리고 체크포인트로 재개한다. `--detach`는 SSH 종료와 무관한 세션을 만든다. 새 전체 세포 E2 embedding 파일을 반복 저장하지 않으며 전체 세포 E1 readout·원래 sampler·185 test donor 평가 범위는 유지한다. 추가 검증의 최종 표·그림은 기존 보고서 9·10절에 갱신한다.


## SysVI 3코호트 · GNN 유무 후속 실행

[02_03_run_sysvi_prior.py](02_03_run_sysvi_prior.py)는 기존 v3 GNN 제거 실험과 이미 대기 중인 v1 추가 반복의 학습·평가·보고서 완료를 확인한 뒤 실행한다. 대기 중에는 GPU를 예약하지 않는다. [06_02_sysvi_prior_workflow.py](06_02_sysvi_prior_workflow.py)는 새 데이터 준비·두 조건×3 seed 학습·평가를 담당하는 공유 모듈이다.

```bash
python3 Model_development/scripts/00_model.py status --version v1 --workflow sysvi_prior
python3 Model_development/scripts/00_model.py run --version v1 --workflow sysvi_prior --stage 05 --dry-run
```

사용자 지정 SysVI 73,340세포·96 donor를 보존한다. SysVI30을 학습 가능한 projector로128에 맞춰 v1 발현 요약128과 합산/√2한 뒤, 기존 E2입력128을 유지한다. 기존 외부 지식 E1 두 개를 읽기 전용으로 재사용하고 새 E2만 각각3seed×2,580update 학습한다. 새 파일은 `sysvi_prior_gnn_ablation_20261201` 전용 폴더에 저장한다. 기존 실행 코드·설정·checkpoint는 변경하지 않는다.
