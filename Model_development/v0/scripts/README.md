# v0 스크립트 · 번호별 안내

위치: `/workspace/asd-ndd-model/Model_development/v0/scripts`

파일명은 **단계 번호_단계 안의 번호_기존 이름.py**다. 예를 들어 `02_01_...py`는 학습 단계의 첫 파일이다. 번호는 기능별 분류이며 서로 다른 데이터·대조실험의 모든 파일을 차례대로 실행한다는 뜻은 아니다.

| 단계 | 역할 |
|---|---|
| **00** | 상태 확인 |
| **01** | 입력·prior·표현 준비 |
| **02** | 학습 |
| **03** | 성능·표현·생물학 평가 |
| **04** | 그림·표·보고서 |
| **05** | 여러 단계의 통합 실행 |
| **06** | 공통 지원 모듈 |

## 실제 코드 목록

`실행 코드`는 자체 진입점이 있다. `공유 모듈`은 다른 코드가 함수를 호출하므로 단독으로 실행하지 않는다.

| 번호 파일 | 역할 | 사용 방식 |
|---|---|---|
| [00_01_watch_progress.py](00_01_watch_progress.py) | 전체 통합본 진행 조회 | 실행 코드 |
| [00_02_watch_additional_validation.py](00_02_watch_additional_validation.py) | 추가 검증 진행 조회 | 실행 코드 |
| [01_01_prepare_prior.py](01_01_prepare_prior.py) | BioBERT·MAP-KG prior와 E1 준비 | 실행 코드 |
| [01_02_data_preparation.py](01_02_data_preparation.py) | 최종 입력 검사·donor 분할·세포 readout | 실행 코드 |
| [01_03_atlas_inputs.py](01_03_atlas_inputs.py) | 5개 atlas의 RNA QC·입력 준비 | 실행 코드 |
| [01_04_atlas_prior.py](01_04_atlas_prior.py) | atlas gene universe의 prior·E1 준비 | 실행 코드 |
| [01_05_audit_jubao_rna_recovery_inputs.py](01_05_audit_jubao_rna_recovery_inputs.py) | Jubao donor 복원용 공개 입력 감사 | 실행 코드 |
| [01_06_jubao_preparation.py](01_06_jubao_preparation.py) | Jubao counts·metadata·readout 준비 | 실행 코드 |
| [02_01_train_model.py](02_01_train_model.py) | 전체 master의 E2·분류기 학습·held-out 평가 | 실행 코드 |
| [02_02_atlas_training.py](02_02_atlas_training.py) | atlas fold별 학습 함수 | 공유 모듈 |
| [02_03_jubao_diagnosis.py](02_03_jubao_diagnosis.py) | Jubao 진단 학습·시간별 보조 평가 | 실행 코드 |
| [02_04_jubao_activation.py](02_04_jubao_activation.py) | Jubao KCl 활성화 목표 학습 | 실행 코드 |
| [03_01_validate_full_master_representation.py](03_01_validate_full_master_representation.py) | kNN·ASW·분포 거리·shift 재현성 | 실행 코드 |
| [03_02_validate_full_master_biology.py](03_02_validate_full_master_biology.py) | C3/C4·pseudobulk·DEG/pathway | 실행 코드 |
| [03_03_validate_full_master_external.py](03_03_validate_full_master_external.py) | 고정 v0의 외부 SCZ atlas 평가 | 실행 코드 |
| [03_04_compare_text_encoder_scores.py](03_04_compare_text_encoder_scores.py) | text encoder 3종 donor 예측 비교 | 실행 코드 |
| [03_05_compare_text_encoder_embeddings.py](03_05_compare_text_encoder_embeddings.py) | text encoder 3종 E1/E2 kNN·UMAP | 실행 코드 |
| [03_06_compare_text_encoder_controls_scores.py](03_06_compare_text_encoder_controls_scores.py) | text encoder·textless 5조건 donor 예측 비교 | 실행 코드 |
| [03_07_compare_text_encoder_controls_embeddings.py](03_07_compare_text_encoder_controls_embeddings.py) | text encoder·textless 5조건 E1/E2 kNN·UMAP | 실행 코드 |
| [04_01_write_report.py](04_01_write_report.py) | 완료된 master 학습의 기본 보고서 | 실행 코드 |
| [04_02_summarize_full_master_results.py](04_02_summarize_full_master_results.py) | 상세 지표·표·그림 집계 | 실행 코드 |
| [04_03_plot_full_master_embeddings.py](04_03_plot_full_master_embeddings.py) | 고정 세포 panel의 E1/E2 UMAP | 실행 코드 |
| [04_04_extend_full_master_report.py](04_04_extend_full_master_report.py) | 기존 master 보고서의 상세 결과 갱신 | 실행 코드 |
| [04_05_report_full_master_ablations.py](04_05_report_full_master_ablations.py) | 완료된 모듈 대조실험의 결과 렌더링 | 실행 코드 |
| [04_06_atlas_report.py](04_06_atlas_report.py) | 5개 atlas 48회 학습 결과 감사·보고서 | 실행 코드 |
| [04_07_text_encoder_ablation_report.py](04_07_text_encoder_ablation_report.py) | text encoder 3종 지표 렌더링 함수 | 공유 모듈 |
| [04_08_finish_text_encoder_ablation.py](04_08_finish_text_encoder_ablation.py) | 3조건의 지표·geometry 완료 확인·최종 보고서 | 실행 코드 |
| [04_09_finish_text_encoder_controls.py](04_09_finish_text_encoder_controls.py) | 5조건의 지표·geometry 완료 확인·최종 보고서 | 실행 코드 |
| [04_10_precompute_text_control_E1_umaps.py](04_10_precompute_text_control_E1_umaps.py) | 선택적 E1 UMAP cache 사전 생성 | 실행 코드 |
| [04_11_publish_validation_in_existing_report.py](04_11_publish_validation_in_existing_report.py) | 기존 master 보고서에 추가 검증을 게시하는 함수 | 공유 모듈 |
| [05_01_run_workflow.py](05_01_run_workflow.py) | 전체 master 입력 대기→prior→readout→학습→보고서 | 실행 코드 |
| [05_02_atlas_workflow.py](05_02_atlas_workflow.py) | 5개 atlas의 gene·QC·readout·학습 실행기 | 실행 코드 |
| [05_03_run_jubao_workflow.py](05_03_run_jubao_workflow.py) | 임상 metadata 대기→Jubao 준비·학습 | 실행 코드 |
| [05_04_run_full_master_ablations.py](05_04_run_full_master_ablations.py) | text·graph·SupCon 6조건 대조실험 | 실행 코드 |
| [05_05_run_text_encoder_ablation.py](05_05_run_text_encoder_ablation.py) | text encoder 3종 준비·학습·보고서 | 실행 코드 |
| [05_06_run_text_encoder_controls.py](05_06_run_text_encoder_controls.py) | text encoder·textless 5조건 준비·학습·보고서 | 실행 코드 |
| [05_07_track_additional_validation.py](05_07_track_additional_validation.py) | 추가 검증 완료 추적·기존 보고서 게시 | 실행 코드 |
| [06_01_gpu0_lease.py](06_01_gpu0_lease.py) | 여러 workflow가 공유하는 GPU0 잠금 | 공유 모듈 |

## 실행 명령 확인

프로젝트 최상위에서 실행한다. 아래 명령은 목록·상태·실제 실행 명령을 확인하며 학습을 시작하지 않는다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v0
python3 Model_development/scripts/00_model.py 00_status --version v0
python3 Model_development/scripts/00_model.py run --version v0 --workflow text_controls --stage 02 --dry-run
```

실제 실행은 선택한 `run` 명령의 `--dry-run`을 제거했을 때 수행한다. 필요한 인자는 `--` 뒤로 전달한다. 상세 옵션은 [공통 실행 안내](../../scripts/README.md)에서 확인한다.

**05번 파일은 workflow별 통합 실행기다.** 전체 master, 다섯 atlas, Jubao 임상 경로, text 대조실험은 서로 다른 입력·설정을 사용한다. 원하는 workflow 하나를 선택하며 05번 파일 전체를 연속 실행하지 않는다.

기존 번호 없는 이름은 실행 중인 작업·Python import·과거 명령을 위한 호환 경로다. 새 작업은 위 번호 이름을 사용한다. 코드 내용과 기존 학습 결과는 유지한다. [전체 번호 대응표](../../scripts/numbering_map.json) · [모델 설명·결과](../README.md)
