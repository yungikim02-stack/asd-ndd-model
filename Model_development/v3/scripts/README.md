# v3 실행 코드

| 번호 | 파일 | 역할 |
|---|---|---|
| 02 | `02_01_run_no_gnn_prior.py` | GNN 없는 E1·전체 세포 표현·E2 세 seed·평가·비교 보고서를 독립 세션으로 실행 |
| 03 | `03_01_compare_no_gnn_prior.py` | 저장된 v1–v3 예측·embedding의 지표·kNN·UMAP·그림·보고서 생성 |

E1과 표현 준비는 통합 실행기에 포함한다. 이 버전은 원 v1의 E1 loss와 E2 구현을 가져와 사용한다. 기존 버전 소스를 복사해 수정하거나 기존 결과를 덮어쓰지 않는다.

프로젝트 루트에서 명령을 확인한다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v3
python3 Model_development/scripts/00_model.py status --version v3 --workflow no_gnn_prior
python3 Model_development/scripts/00_model.py run --version v3 --workflow no_gnn_prior --stage 05 --dry-run -- --detach
```

`--dry-run`은 학습을 실행하지 않는다. 동작 중인 supervisor의 중복 실행을 피하고, 현재 상태와 완료 manifest를 먼저 확인한다. 모델·경로 안내
