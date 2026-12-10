# 데이터 코드 실행 순서

사용자 실행 명령은 `data.py`로 통합한다. 작업 목록·명령 확인·상태 조회는 시스템 Python만 사용하며, 실제 worker는 자동으로 `.envs/data_qc/bin/python`에서 실행한다.

```bash
cd '/workspace/asd-ndd-model'
python3 Data/scripts/data.py list
python3 Data/scripts/data.py 00_status
python3 Data/scripts/data.py --dry-run 03_qc h5ad -- --max-libraries 1
```

`--dry-run`을 제거하면 선택한 작업을 실행한다. `--` 뒤의 인자는 기존 worker에 그대로 전달한다. 인자 없이 실행하면 도움말만 출력한다. 단계 전체를 자동으로 재실행하지 않으므로, 완료한 통합 자료를 확인할 때는 `00_status`를 사용한다. 단계는 `03_qc`, 번호 `03`, 이름 `qc` 중 어느 표기로도 선택할 수 있다.

| 순서 | 단계 | 작업 | 담당 코드 |
|---|---|---|---|
| 00 | `00_status` | 조회 | 기존 상태 JSON 요약 (읽기 전용) |
| 01 | `01_acquisition` | `download`, `monitor` | 공개 atlas 다운로드·무결성 검증·상태 기록 |
| 02 | `02_metadata` | `audit-captures`, `audit-overlap` | 실제 capture 확인·donor/barcode 중복 근거 |
| 03 | `03_qc` | `h5ad`, `parallel-h5ad`, `geo`, `non-geo`, `prepare-non-geo`, `validate-counts` | 형식 변환·공통 QC·doublet·count 검증 |
| 04 | `04_integration` | `finalize`, `supervise` | 완료 조건 확인·union gene raw count 병합 |
| 05 | `05_maintenance` | `geo-retries`, `resolve-geo`, `recover-mathys`, `recover-metadata` | 실패 재시도·완료 상태 대조·과거 복구 도구 |

`status`는 기존 JSON 상태 파일만 읽는다. `acquisition monitor`는 진행 기록을 **갱신**하는 기존 작업이므로 읽기 전용 조회와 구분한다. 과거 복구 작업은 해당 장애가 있을 때만 명시적으로 선택한다.

기존 worker·공유 모듈은 실행 중인 작업과 재현용 해시가 참조하므로 현재 파일명·경로를 유지한다. 공통 로직을 중복해 새로 구현하지 않고 위 진입점으로 묶었다.

| 구현 묶음 | 모듈 |
|---|---|
| 공통 QC·gene 정렬 | `common_qc.py`, `gene_harmonization.py`, `frozen_gene_reference.py` |
| source·capture metadata | `geo_sources.py`, `h5ad_sources.py`, `geo_capture_metadata.py`, `geo_h5ad_metadata.py`, `hwang_author_metadata.py`, `gse222494_reference.py` |
| 대용량 판독 | `source_readers.py`, `source_read_mirrors.py`, `stream_10x_h5.py`, `stream_gene_csv.py`, `stream_mtx_prescreen.py` |
| count 병합 | `merge_shards.py` (`integration finalize`에서 호출) |
| 과거 I/O 복구 | `accelerate_h5ad_reads.py` (실행 중 coordinator를 바꾸는 관리 도구이므로 통합 실행기에서 자동 호출하지 않음) |

원래 worker의 인자 도움말이 필요한 경우 `-- --help`로 전달할 수 있다. `audit-captures`, `audit-overlap`, `validate-counts`, `resolve-geo`는 원래 argparse 도움말이 없는 고정 작업이므로 추가 인자를 받지 않는다. 실행기는 이런 작업에 `--help` 등을 전달하면 실행 전에 오류로 알린다.
