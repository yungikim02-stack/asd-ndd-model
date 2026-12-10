# GNN 실행 순서

| 단계 | 폴더 | 하는 일 |
| --- | --- | --- |
| 01 | `01_prepare/` | 데이터 준비·입력 감사 |
| 02 | `02_evaluation/` | embedding 지표·추가 실험·pseudobulk·검정·분해 |
| 03 | `03_reporting/` | UMAP·요약·보고서·독립 검증 |
| 04 | `04_orchestration/` | CPU/GPU 실행 큐·전체 데이터 실행 감독·진행 추적 |
| 05 | `05_maintenance/` | 과거 복구·완료 cache 정리·문서 연결 정비 |

학습 구현은 각 파이프라인의 `GNN_pilot/P1/scripts/`와 `GNN_pilot/P2/scripts/`에 유지합니다. 이곳의 공통 실행 코드는 P1/P2 학습기를 호출하거나 결과를 평가합니다.

```bash
python GNN_pilot/scripts/01_prepare/prepare_full.py --dataset velmeshev --help
python GNN_pilot/scripts/02_evaluation/evaluate_full.py --dataset perez --help
python GNN_pilot/scripts/02_evaluation/followup.py --list
python GNN_pilot/scripts/02_evaluation/followup.py pseudobulk fit --help
python GNN_pilot/scripts/03_reporting/verify_p2_full_followup.py --help
python GNN_pilot/scripts/04_orchestration/run_p2_full_followup.py --help
```

`prepare_full.py`, `evaluate_full.py`, `followup.py`는 `--list`, `--help`, `--dry-run`을 지원합니다. Dry-run은 입력 검증·학습·결과 기록 없이 호출 경로와 인자만 보여 줍니다. Perez·Velmeshev 준비/평가 CLI를 각각 통합했고, 통계·교란·정보 분해는 `followup.py` 하위 단계로 묶었습니다. 데이터별 기본값과 실제 분석 구현은 유지했습니다.

전체 감독 실행기는 결과를 재개하므로 도움말을 확인한 뒤 실행합니다. `05_maintenance/`는 통상적인 학습·평가에 필요하지 않으며 목적이 맞을 때만 사용합니다. 보고서 생성과 최종 검증은 서로 독립 단계입니다. 기존 결과와 source hash는 그대로 보존했습니다.
