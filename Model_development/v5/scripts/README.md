# v5 스크립트

기준 경로: `/workspace/asd-ndd-model/Model_development/v5`

| 순서 | 스크립트 | 역할 |
|---|---|---|
| 01 | `01_01_prepare_attributes.py` | 이름·실제 속성 분리, 유효성·정보 복구·관계 coverage audit, 고정 BioBERT 특징 준비 |
| 02 | `02_01_run_attribute_repair.py` | GPU1 독립 실행, E1·전체 RNA readout·세 seed E2·체크포인트·복구 |
| 03 | `03_01_compare_attribute_repair.py` | 완료된 v3·v5 예측 비교, coverage·분류·kNN·UMAP 그림, 한국어 보고서와 최종 검증 |

학습 실행은 v5 README를 따른다. 결과를 다시 평가할 때는 다음을 실행한다.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python Model_development/v5/scripts/03_01_compare_attribute_repair.py \
  --root Model_development/v5 \
  --config Model_development/v5/configs/attribute_repair_20261202.json
```

보고서는 세 v5 학습 완료, 원래 테스트 donor·라벨 정합성, 입력 크기와 E1 수정 의미를 확인한 뒤 생성한다. 기존 v3는 읽기만 하고, 표·그림·중간 패널은 v5 아래에 저장한다. `--skip-umap`은 진단용이며 최종 완료 보고서를 만들지 않는다.

E1만 완료된 시점에는 같은 스크립트에 `--e1-alignment-only`를 붙여 CPU에서 이름–속성 정렬을 진단할 수 있다. 실제 속성이 있는 고정 유전자 1,000개와 질환 13개에서 학습 전후 같은 쌍 cosine과 다른 노드 속성 참조를 비교한다. 결과는 `e1_alignment_diagnostic.json`·`.tsv`에 저장한다. 이는 E1 학습 대상의 기전 점검이며, 별도 검증 자료나 생물학적 기능 검증이 아니다.

## v4 축소자료의 v3–v5 비교

`02_02_run_v4_subset_comparison.py`는 v4에서 사용한 같은 입력으로 v3·v5 각각 세 seed를 새로 학습한다. `03_02_compare_v4_subset.py`는 저장된 결과의 지표·그림·보고서만 생성한다. 두 모델의 분할·GG/DG·공통 E2·학습량은 동일하다.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python Model_development/v5/scripts/02_02_run_v4_subset_comparison.py \
  --config Model_development/v5/configs/v4_subset_comparison_20261202.json --detach
```

실행 중인 worker가 있으면 중복 시작하지 않는다. `--prepare-only`는 입력 정합성만 준비·확인한다. 이 비교는 물리 GPU0에서 실행하며 기존 SysVI 프로세스와 분리한 메모리 한도·상태 기록을 사용한다. 데이터·결과 위치
