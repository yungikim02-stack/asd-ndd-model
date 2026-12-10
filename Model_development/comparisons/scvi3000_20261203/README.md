# scVI 보정 발현 3,000유전자에서 v0–v4 비교

**2026-12-03 11:50:30 KST에 15회 E2 학습·평가·보고서 검증을 완료했다.** 협업 모델 원본의 scVI 보정 발현을 공통 입력으로 사용해, v0–v4의 대표 조건을 같은 세포·유전자·donor 분할에서 다시 평가했다. 기존 E1 지식벡터는 고정하고 **버전별 E2를 세 seed, 각각 2,580 update 새로 학습했다.** 이전 학습 결과와 원본 보정 파일은 유지했다. 그림 10개·전체 비교 보고서 · 최종 검증

서버 **d6** · 위치 **`/workspace/asd-ndd-model/Model_development/comparisons/scvi3000_20261203`** · 모델 환경 **`/workspace/asd-ndd-model/.envs/gnn/bin/python`**

## 완료 결과

Validation의 dataset 내부 ASD–Control AUROC 평균은 **v0 0.6911**이 가장 높았다. 아래는 test 결과의 세 E2 seed 평균이며, 세포 유형 kNN도 같은 세 seed의 평균이다.

| 버전 | Dataset 내부 ASD–Control AUROC | 3분류 Macro OVR AUROC | 세포 유형 kNN 순도 |
|---|---:|---:|---:|
| v0 | 0.5333 | 0.5868 | 0.8400 |
| v1 | 0.4759 | 0.6236 | 0.8679 |
| v2 | 0.6167 | 0.6127 | 0.8584 |
| v3 | 0.6278 | 0.7320 | 0.9010 |
| v4 | 0.5944 | 0.6300 | 0.8946 |

Test의 ASD–Control AUROC 점추정은 v3가 가장 높지만, 대표 seed의 v0 대비 네 대응 구간은 모두 0을 포함한다. **현재 결과로 v3의 우위를 확정하거나 test를 보고 선택 모델을 바꾸지 않는다.** Validation 기준 점추정 상위 모델은 v0이며, 주 지표·정상군 recall·균형 정확도와 작은 평가 집단의 불확실성을 함께 해석한다.

## 입력과 비교 범위

| 항목 | 이번 비교 |
|---|---|
| 세포·donor | 69,740세포 · 93 donor |
| 분할 | train 55 / validation 19 / test 19 donor |
| 진단 | Control · ASD · Dup15q |
| RNA 입력 | 협업 모델 원본의 scVI 보정 발현 3,000유전자 |
| 값의 단위 | 이미 계산된 log1p CP10k · 추가 library 정규화·log 변환 없음 |
| 유전자 순서 | 원본 `genes.txt`의 3,000개 ID·열 순서 유지 · 새 HVG 선택 없음 |
| 공통 보정 입력 | `Model_murged/v0/results/prepared_scvi_20261203/x.npy`를 읽기 전용으로 사용 |
| E1 | 완료된 외부 지식 사전학습 결과를 읽기 전용으로 재사용 · 재학습 없음 |
| E2 | 버전·seed마다 2,580 update · 같은 donor bag 추출 순서 |
| Seed | 20261203 · 20261204 · 20261205 |
| SysVI 좌표·dataset 입력 분기 | 사용하지 않음 |

여기서 scVI는 **유전자별 보정 발현**이다. 예전 v4에서 사용한 SysVI 30차원 좌표를 붙이는 분석과 구분한다. 원본 scVI는 기존 96 donor 전체를 사용해 적합했으므로, 이번 비교도 보정 단계부터 분리된 새 donor 검증은 아니다. 혼합 진단 donor 세 명을 제외한 기존 93명과 55/19/19 분할을 유지한다.

## 버전별로 사용하는 부분

| 버전 | 고정 E1·질환 학습 구조 | 원래 E1 유전자 범위 |
|---|---|---:|
| v0 | 원래 유전자 GG 그래프 prior + MLP 진단 head | 78,414 |
| v1 | 실제 질환–유전자 관계를 사용한 GNN prior + prototype 분류 | 78,414 |
| v2 | 실제 질환 memory Transformer · 공통/ASD/Dup15q 발현 근거 · 기존 질환 NCE | 78,414 |
| v3 | GNN 메시지 전달을 제거한 원래 prior + prototype 분류 | 78,414 |
| v4 | 네 질환 설명을 함께 학습한 `ALL`, seed 20261126의 고정 prior + prototype 분류 | 30,031 |

매번 같은 3,000유전자로 RNA를 집계하지만, **고정된 E1이 사전학습에서 사용한 그래프·유전자 범위는 버전마다 다르다.** v4는 이번 비교에서 SysVI 좌표를 추가하지 않는다. 따라서 동일 입력에서 대표 버전의 유용성을 비교하는 실험이며, 그래프 문맥까지 일치시켜 구조 하나의 효과만 분리한 ablation은 아니다. 버전별 여러 대조조건을 모두 다시 실행하는 sweep도 아니다.

## 학습 흐름

```text
[1] 공통 입력 확인
    원본 corrected expression · genes.txt · cell ID · donor 분할 대조
                        ↓
[2] 버전별 고정 지식 연결
    E1 gene prior를 같은 3,000유전자 순서에 맞춤
    질환 prior는 ASD/Dup15q에 맞춰 선택
                        ↓
[3] 발현 집계·표준화 다시 계산
    corrected 값의 행별 가중 평균 → 각 버전의 새 RNA 표현
    train donor에서만 scaler 적합
                        ↓
[4] E2 새로 학습
    v0–v4 × 3 seed · 각각 2,580 update
    validation donor/class macro CE가 가장 낮은 checkpoint 선택
                        ↓
[5] 저장된 모델 평가
    donor 질환 분류 · dataset 내부 ASD/Control · 동일 패널 kNN · UMAP
```

`Model_murged/v0`의 기존 `readout.npy`는 v3 prior로 이미 표준화한 표현이므로 공통 입력으로 재사용하지 않는다. 같은 보정 발현에서 **각 버전의 새 readout과 train scaler를 계산**한다. BioBERT·E1·기존 scVI는 이번 E2 학습에서 업데이트하지 않는다.

## 실행·상태 확인

아래 명령은 프로젝트 루트에서 입력한다. `01_prepare.py`는 입력·고정 prior·버전별 readout을 CPU에서 확인하고 모델 학습을 시작하지 않는다.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/01_prepare.py
```

전체 학습·평가·보고서는 다음 독립 worker로 실행한다.

```bash
.envs/gnn/bin/python -u \
  Model_development/comparisons/scvi3000_20261203/scripts/02_run.py \
  --detach
```

설정은 [config.json](config.json)이다. Worker는 물리 GPU0 UUID와 기존 장기 작업의 PID·시작 시각·명령 해시를 확인하고, 허용한 기존 작업만 메모리 조건 안에서 공존하도록 한다. 새 worker의 GPU 메모리는 20%로 제한한다. GPU1에서 진행 중인 다른 작업은 유지한다.

`--detach`는 SSH·VS Code 연결과 독립된 세션으로 실행한다. 중단 후 같은 설정·입력으로 재실행하면 완료 결과와 checkpoint를 확인해 재개한다. 서버 재부팅·전원 종료 이후에는 worker를 다시 실행해야 한다.

```bash
# 현재 단계·완료 실행 수 확인
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/02_run.py \
  --status

# 실시간 로그: Ctrl+C는 로그 보기만 종료
tail -n 30 -F \
  Model_development/comparisons/scvi3000_20261203/logs/workflow.log

# 학습 완료 결과에서 평가·그림·보고서만 다시 생성
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/03_evaluate.py
```

## 평가와 해석

주 지표는 **dataset 내부 donor ASD–Control AUROC**이며, 두 진단이 모두 있는 Velmeshev와 Wamsley에서 각각 계산한 값을 동일 가중한다. Control recall·3분류 balanced accuracy·Macro F1과 전체 3분류 Macro AUROC를 함께 보고한다. 같은 donor가 여러 dataset에 있더라도 전체 독립 donor 수로 중복해 세지 않는다.

세포 embedding은 donor×세포 유형×영역별로 평균한 뒤 진단 head에 넣고, 그룹 확률을 donor 안에서 동일 가중한다. Dataset 내부 지표도 실제 donor×dataset 그룹의 head 예측을 사용한다. 주 비교는 **v1·v2·v3·v4 각각 대 v0**이며, 같은 donor를 재추출한 대응 구간을 제시한다. 조건 선택에 test 점수를 사용하지 않는다.

kNN은 고정한 test query 최대 3,000세포와 train reference 최대 12,000세포에서 `k=30`으로 평가한다. 같은 query/reference cell ID 패널을 모든 버전·seed에 사용한다. UMAP도 같은 세포 패널에서 만들지만 각 버전의 좌표를 독립 적합하므로 축이나 좌표값을 직접 비교하지 않는다.

현재 test는 이전 분석에서도 사용한 19 donor이며 Dup15q는 2명이다. 이 비교는 제공된 보정 입력에서의 탐색적 재평가다. 과거 전체 통합본 2,061만 세포·14진단 결과 또는 협업 모델의 세포 유형 분류 점수와 직접 순위를 매기지 않는다.

## 저장 위치

```text
scvi3000_20261203/
├── config.json
├── scripts/              # 01_prepare · 02_run · 03_evaluate
├── src/scvi3000_comparison/
├── tests/
├── prepared/             # 공통 metadata·genes·matched prior·버전별 새 readout/scaler
├── results/
│   ├── protocol_identity.json
│   ├── training_runs.json
│   └── <v0-v4>/seed_<번호>/  # E2 checkpoint·예측·전체 세포 embedding
├── reports/              # report.md · figures · tables · 최종 검증
└── logs/workflow.log
```

보고서는 reports/report.md, 최종 검증은 reports/final_verification.json에 기록했다. 15회 학습과 저장 산출물의 해시·donor/source 대응·보고서 링크를 검증했으며 끊어진 링크는 없다. 기존 버전의 원래 코드·설정·prior·학습 결과는 이 비교에서 수정하지 않았다.

모델을 다시 학습하지 않고 저장 결과의 CPU 평가만 재실행해 최종 보고서를 확인했다. 평가 복구·동일 지표 검산 기록
