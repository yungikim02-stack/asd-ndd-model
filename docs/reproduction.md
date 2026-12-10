# 코드와 실행 환경

이 저장소는 공개 표현 모델 및 GNN 벤치마크, 지식 prior 기반 v0–v5, 독립 ablation, 협업 구조 확장에 사용한 구현과 실험 설정을 제공한다. [집계 결과](../results_summary)는 README의 수치와 그림을 읽는 데 사용한다.

## 실행 경로

| 작업 | 진입점 |
|---|---|
| 공통 입력·도너 분할·평가 | [Common](../Common) |
| RNA QC·통합 및 SysVI 준비 | [Data/scripts](../Data/scripts) |
| LLM 표현·질환 축 평가 | [LLM_pilot/scripts](../LLM_pilot/scripts) |
| GNN P1 native loss 및 P2 공통 진단 손실 | [GNN_pilot/P1](../GNN_pilot/P1) · [GNN_pilot/P2](../GNN_pilot/P2) |
| v0–v5 워크플로와 인자 확인 | [00_model.py](../Model_development/scripts/00_model.py) |
| 공통 scVI 입력에 맞춘 E2 비교 | [scvi3000_20261203](../Model_development/comparisons/scvi3000_20261203) |
| v3 E1 손실 제거 비교 | [model_v3_edit](../Model_development/model_v3_edit) |
| 동결 v3 prior로 iPSC SCZ 분류 | [Duan iPSC 실험](../Model_development/v3/experiments/duan100line_20261203) |
| 협업 모델 DG 손실 확장 및 iPSC 단독 학습 | [HJL_edit](../Model_development/HJL_edit) |
| 지식·세포 구조 결합 모델 | [Model_murged/v0](../Model_murged/v0) |

## 데이터 없이 확인하기

저장소 루트에서 Python 3.10 환경을 사용한다. 과거 학습 환경의 주요 버전은 PyTorch 2.0.1, NumPy 1.26.4, SciPy 1.10.1, pandas 2.2.1, scikit-learn 1.3.0, AnnData 0.9.2다. 기존 인코더별 의존성은 [파일럿 환경과 외부 자산](pilot-dependencies.md)에 기록했다.

```bash
python3 Model_development/scripts/00_model.py list
python3 Model_development/scripts/00_model.py show --version v3 --workflow no_gnn_prior --stage 02
python3 -m unittest discover -s Model_development/scripts/tests -v

# 이미 PyTorch·pytest를 사용할 수 있는 환경에서 핵심 E2 및 손실 확인
(
  cd Model_development/comparisons/scvi3000_20261203
  python -m pytest -q tests/test_models.py tests/test_workflow.py
)
```

공통 scVI 워크플로 테스트는 합성 입력으로 실제 v0–v4 모델을 짧게 학습하고 체크포인트 로딩을 확인한다. 결합 모델은 `Model_murged/v0/tests/test_workflow.py`의 합성 워크플로 테스트로 데이터 준비부터 평가까지 확인할 수 있다. 원 연구의 split·그래프를 직접 점검하는 통합 테스트에는 해당 입력과 산출물이 필요하다.

## 실제 RNA 입력으로 재실행하기

- 공개 설정은 저장소 경로에 `/workspace/asd-ndd-model`, 외부 입력에 `/inputs`를 예시로 사용한다. 아래 도구를 실행하면 현재 checkout의 절대 경로와 로컬 입력 위치를 코드와 설정에 반영한다. 로컬 GPU UUID가 필요한 경우 실행 설정과 코드의 예시 UUID도 지정한다. `--gpu-map`은 반복할 수 있다.
- 코호트별 원시 count H5AD, 세포 annotation과 도너 split, scVI/SysVI 표현, 텍스트 특징 및 지식 그래프 파일을 각 설정 위치에 준비한다. 도너 제외 값의 `D_EXAMPLE` 항목은 코드 예시다. 실제 코호트에서 동일한 자격 기준을 재현하려면 해당 자료의 검증된 목록으로 교체한다.
- 일부 실험은 기존 E1 산출물을 고정해 읽는다. 예를 들어 공통 scVI 비교는 버전별 기존 E1과 정렬된 3,000유전자 입력을 필요로 한다. 지식·세포 구조 결합 모델의 실제 코호트 설정에는 동결 v3 prior와 scVI 보정 발현이 필요하다.
- 협업 모델 브랜치 전체 학습에는 연구자가 별도로 확보한 LangCell 기반 원형 모델과 입력이 필요하다. 각 브랜치의 `vendor/collaborator_v2/scripts/model` 및 `scripts/prior` 위치에는 사용 권한이 있는 소스를 준비한다. 공개본에는 DG 목적함수, projection 모듈, 학습·평가 adapter와 단위 테스트가 있다.
- iPSC 전처리는 `source_host`, `source_h5ad`와 전처리 위치를 지정한다. 협업 iPSC 전처리의 원격 실행은 `ASD_NDD_IPSC_INPUT_HOST`, `ASD_NDD_IPSC_PYTHON`, `ASD_NDD_IPSC_REMOTE_WORKDIR`에 사용 가능한 환경을 설정한 뒤 실행한다.
- 원본 환자 발현, 세포 또는 도너별 메타데이터, 체크포인트, 기관 운영 기록은 별도로 관리한다. **공개 집계값**과 코드는 참고 자료이며, 실제 데이터에서의 재실행에는 위 입력과 기관별 사용 권한이 필요하다.

```bash
python3 tools/configure_workspace.py --inputs-root /path/to/local/inputs
nvidia-smi --query-gpu=index,uuid --format=csv,noheader
```

`configure_workspace.py`는 추적 중인 연구 코드·설정 파일의 위치 템플릿을 수정한다. 환경에 맞춘 변경은 로컬 checkout에서 관리한다.

## 외부 구현

GenePT, scELMo, LangCell, biolord, scNET, scGNN 2.0, scGAE, CGCompass의 공식 저장소와 버전은 [파일럿 의존성](pilot-dependencies.md)에 기록했다. 원본 코드와 가중치는 각 제공자의 배포 경로와 조건을 따른다. 자체 모델은 MAP-KG의 관계 학습을 참고했고, 직접 차용한 구현에 남은 upstream 저작권 고지를 유지했다.
