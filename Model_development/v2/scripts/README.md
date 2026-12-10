# v2 스크립트 · 번호별 안내

위치: `/workspace/asd-ndd-model/Model_development/v2/scripts`

파일명은 **단계 번호_단계 안의 번호_기존 이름.py**다. 예를 들어 `02_01_...py`는 학습 단계의 첫 파일이다. 번호는 기능별 분류이며 서로 다른 데이터·대조실험의 모든 파일을 차례대로 실행한다는 뜻은 아니다.

| 단계 | 역할 |
|---|---|
| **01** | 입력·prior·표현 준비 |
| **02** | 학습 |
| **03** | 성능·표현·생물학 평가 |

## 실제 코드 목록

`실행 코드`는 자체 진입점이 있다. `공유 모듈`은 다른 코드가 함수를 호출하므로 단독으로 실행하지 않는다.

| 번호 파일 | 역할 | 사용 방식 |
|---|---|---|
| [01_01_prepare_expression_evidence.py](01_01_prepare_expression_evidence.py) | 전체 유전자 기반 발현 근거 cache 생성·복구 | 공유 모듈 |
| [02_01_run_disease_transformer.py](02_01_run_disease_transformer.py) | v2 E1·발현 근거·E2·평가·보고서 통합 실행 | 실행 코드 |
| [03_01_compare_disease_transformer.py](03_01_compare_disease_transformer.py) | 저장 v2 예측·paired 검정·kNN·UMAP·보고서 | 실행 코드 |

## 실행 명령 확인

프로젝트 최상위에서 실행한다. 아래 명령은 목록·상태·실제 실행 명령을 확인하며 학습을 시작하지 않는다.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v2
python3 Model_development/scripts/00_model.py 00_status --version v2
python3 Model_development/scripts/00_model.py run --version v2 --workflow disease_transformer --stage 02 --dry-run
```

실제 실행은 선택한 `run` 명령의 `--dry-run`을 제거했을 때 수행한다. 필요한 인자는 `--` 뒤로 전달한다. 상세 옵션은 [공통 실행 안내](../../scripts/README.md)에서 확인한다.

**`02_01_...py`는 v2의 통합 실행기다.** E1·표현 준비·E2 학습·평가·보고서를 포함한다. `03_01_...py`는 저장된 결과를 평가하고 보고서도 갱신하므로 별도의 04번 파일을 복제하지 않았다.

**`01_01_prepare_expression_evidence.py`는 독립 CLI가 없는 공유 모듈이다.** 발현 근거 준비는 02번 통합 실행기 안에서 이 함수를 호출해 수행한다. 해당 파일을 단독 실행해 준비 완료로 판단하지 않는다.

기존 번호 없는 이름은 실행 중인 작업·Python import·과거 명령을 위한 호환 경로다. 새 작업은 위 번호 이름을 사용한다. 코드 내용과 기존 학습 결과는 유지한다. [전체 번호 대응표](../../scripts/numbering_map.json) · 모델 설명·결과
