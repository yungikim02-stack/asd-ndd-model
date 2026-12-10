# LLM 실행 순서

| 단계 | 폴더 | 대표 실행 코드 |
| --- | --- | --- |
| 01 | `01_assets/` | `assets.py download`, `assets.py verify`, `assets.py sources` |
| 02 | `02_embedding/` | `run_model.py`, `run_analysis.py`, `run_protocol_batch.py` |
| 03 | `03_comparison/` | `compare_models.py`, `summarize_comparison.py`, `validate_comparison.py` |
| 04 | `04_disease_signal/` | `disease_signal.py <stage>` |

모든 명령은 프로젝트 루트에서 실행합니다. `assets.py`와 `disease_signal.py`는 `--list`로 단계, `--help`로 사용법을 봅니다. `--dry-run`은 입력 검증이나 파일 생성 없이 호출 경로와 인자만 보여 줍니다.

```bash
python LLM_pilot/scripts/01_assets/assets.py --list
python LLM_pilot/scripts/02_embedding/run_analysis.py --help
python LLM_pilot/scripts/03_comparison/compare_models.py --help
python LLM_pilot/scripts/04_disease_signal/disease_signal.py --list
python LLM_pilot/scripts/04_disease_signal/disease_signal.py perturb --help
```

질환 신호 세부 순서는 `prepare → neighbors → axis → perturb → text-controls → report → verify`입니다. `run`은 기존 재시작 가능한 감독 실행이며 `umap`은 선택적 시각화, `status`는 진행 상태 저장입니다. 최상위 `20_run_model.py`는 보호된 기존 실행 모듈, `05_download_model_assets.py`는 기존 자산 오류 안내를 위한 호환 경로입니다. 실제 구현은 각각 `02_embedding/run_model.py`와 `01_assets/download_model_assets.py`에만 있습니다.
