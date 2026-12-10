# 공통 실행 코드

| 단계 | 폴더 | 하는 일 |
| --- | --- | --- |
| 01 | `01_environment/` | 실행 환경 설치·활성화·진단·합성 데이터 점검 |
| 02 | `02_data/` | 입력 검증·기존 자료 준비·공통 평가 프로토콜 준비 |
| 03 | `03_evaluation/` | 공통 embedding 평가·Milo·LLM/GNN 공통 지표 그림 |

프로젝트 루트에서 실행합니다.

```bash
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/02_data/dataset_validation.py --help
python Common/scripts/02_data/inspect_100line_h5ad.py --help
python Common/scripts/03_evaluation/evaluate_embeddings.py --help
```

`inspect_100line_h5ad.py`는 h5py로 큰 H5AD의 metadata·행렬 구조·QC 표를 점검한다. 기본 실행에서는 발현값을 읽지 않는다. `--sample-count-values`를 지정하면 `layers/counts`의 제한된 표본만 검사하며 donor fold를 생성하지 않는다. iPSC 100 line 실제 점검 결과.

최상위에 남은 번호 파일은 보호된 공통 코드·과거 보고서·설치된 P2 서비스가 호출하는 호환 경로입니다. 실제 구현은 위 단계 폴더에 하나만 있습니다. 새 작업에서는 단계 폴더 경로를 사용합니다. 원본 코드와 이동표는 `Common/provenance/reorganization_20261201_sources.tar.gz`와 `reorganization_20261201_pilot_script_mapping.json`에 보존했습니다. 과거 결과의 source hash·manifest는 수정하지 않았습니다.
