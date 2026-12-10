# v3 iPSC 100 line 질환 분류

사용자가 지정한 **v3 한 모델**을 새 100 line 데이터에서 학습한다. 목표는 모든 자극 시간의 RNA로 **SCZ와 Control을 분류**하는 것이다. 기존 E1을 고정하고 E2·질환 prototype 투영층·Control 대표 벡터를 새로 학습한다.

**2026-12-03 14:13:32 KST에 전처리·세 seed 학습·평가·보고서 생성을 완료했다.** 실행은 13:58:37 KST에 시작해 약 15분 걸렸다. 결과 보고서와 그림 · 완료 상태 · 독립 학습 점검 · 실행 로그.

| Test 지표 | 세 seed 평균 ± 표준편차 |
|---|---:|
| SCZ/Control AUROC | 0.651 ± 0.055 |
| Balanced accuracy | 0.619 ± 0.000 |
| Macro F1 | 0.583 ± 0.000 |
| Control recall | 0.571 ± 0.000 |
| SCZ recall | 0.667 ± 0.000 |
| 세포 유형 kNN 순도 k=30 | 0.520 ± 0.004 |

배치 정보만 사용한 기준선의 test AUROC는 **0.667**이다. 이번 v3의 평균 AUROC가 이 기준선을 넘지 않아, 배치와 구분되는 질환 정보의 추가 이득을 확인하지 못했다. Test는 10 donor·공동배양 성분 3개인 탐색적 평가다.

모든 seed에서 실제 2,580회 업데이트와 651,012 × 128 세포 embedding 저장을 확인했다. 전체 2,004,116,979개 저장 count가 유한·비음수·정수 조건을 통과했고 모든 세포의 RNA 합계가 원래 `nCount_RNA`와 정확히 같았다. 매핑된 유전자의 raw RNA mass 비율은 **94.67%**였다.

## 입력과 분할

| 항목 | 조건 |
|---|---|
| 원본 서버 | t2, SSH 별칭 `input-server` |
| 원본 | `/inputs/ipsc/LiangDuan_100line_RNA_integrated_labeled.h5ad` |
| 원래 범위 | 651,012세포 × 36,601유전자 · donor/line ID 100개 |
| 진단 | Control 72 · SCZ 28 |
| 시간 | 0·1·6시간 모두 사용; 같은 donor의 모든 시간은 같은 분할 |
| 분할 단위 | donor와 공동배양의 연결 성분 28개 |
| Train | 19개 공동배양 성분 · 69 donor: Control 50, SCZ 19 |
| Validation | 6개 성분 · 21 donor: Control 15, SCZ 6 |
| Test | 3개 성분 · 10 donor: Control 7, SCZ 3 |
| 분할 선택 | seed 20261203; 진단별 인원과 공동배양 구성만 사용 |
| 감독학습 유형 | 저자 주석 GABA · NEFM+ glut · NEFM- glut |
| 그 외 세포 | `glut?`, `unidentified` 등은 모든 세포 embedding에 보존 |

입력은 제공된 저자 처리본이다. Doublet 제거 여부는 미확인이며, 추가 singlet 선별은 이번 실행에 포함하지 않는다. 배치 `018`·`029`는 Control만 포함하므로 배치만 이용한 예측과 배치별 질환 지표를 함께 확인한다. 원본 점검 보고서.

## 발현과 고정 지식의 연결

```text
t2: 전체 RNA raw counts 36,601유전자
    → 세포 전체 RNA 양으로 CP10K · log1p
    → 고정 v3 유전자 지식의 발현 가중 평균 128차원
    → 전체 651,012세포 readout을 d6로 복사

d6: Train 자료로만 표준화
    → v3 E2 MLP → 세포 embedding 128차원
    → donor×시간×세포 유형 평균
    → SCZ/Control prototype 분류 CE + 0.1 donor SupCon
```

HVG 선택 없이 전체 원본 유전자의 count를 정규화와 readout 분모에 사용한다. 기존 v3 prior에 명확히 연결되는 유전자는 **34,142개(93.28%)**, 모호한 유전자는 **2,459개**다. 모호한 유전자는 임의 연결 없이 정렬된 지식 벡터를 0으로 두고 대응 상태를 genes.tsv에 기록한다. 실제 유전자 지식의 발현 기여와 모든 RNA를 고려하는 정규화 범위를 구분한다.

E1의 원래 **78,414개 유전자 벡터**와 SCZ 지식 벡터는 그대로 고정한다. SCZ 벡터는 원래 13개 질환 축에서 이름을 확인해 선택한 12번 행이다. 새 RNA로 E1을 학습하지 않는다. 현재 입력은 scVI 보정 발현이 아니며, SysVI·Harmony 좌표를 E2에 추가하지 않는다.

전처리는 CSC 행렬을 나눠 읽는다. 전체 raw count의 유한·비음수·정수 조건을 검사하고, 계산한 세포별 count 합이 원래 `nCount_RNA`와 정확히 일치해야 readout을 확정한다. 원본 H5AD는 읽기 전용으로 유지한다.

## 학습과 평가

| 항목 | 조건 |
|---|---|
| E2 seed | 20261203 · 20261204 · 20261205 |
| 업데이트 | 각 2,580회; 조기 종료 없이 같은 예산 |
| 최적화 | AdamW, learning rate 1e-4 |
| 분류 batch | 진단별 donor 2개씩, donor×시간×유형당 최대 32세포 |
| 대조학습 | 같은 시간·같은 유형의 서로 다른 donor, 같은 진단은 양성 쌍 |
| Loss | CE + 0.1 donor SupCon |
| 표준화 | 적격 train 세포만, 진단·donor·시간·유형의 균형 반영 |
| Checkpoint | 전체 validation의 macro donor/class CE가 가장 낮은 상태 |
| 질환 평가 | Donor AUROC · balanced accuracy · macro F1 · 진단별 recall |
| 추가 평가 | 시간별·배치별 AUROC, 배치 baseline, kNN 순도, UMAP |
| 불확실성 | 같은 공동배양 성분을 함께 재추출하는 bootstrap |

Test는 10 donor·공동배양 성분 3개다. Seed 표준편차는 같은 test 집단에서의 학습 변동이며 독립 외부 cohort의 재현성을 뜻하지 않는다. 모델·seed 선택에 test 지표를 사용하지 않는다.

## 서버와 실행

전처리는 입력 서버의 `/usr/bin/python3`, 학습은 학습 서버의 `/workspace/asd-ndd-model/.envs/gnn/bin/python`을 사용한다. 학습 GPU는 **물리 GPU0 RTX 3090**, UUID `GPU-00000000-0000-4000-8000-000000000001`로 고정한다. GPU1에서 실행 중인 작업은 사용하지 않는다.

```bash
cd /workspace/asd-ndd-model
.envs/gnn/bin/python \
  Model_development/v3/experiments/duan100line_20261203/scripts/02_run.py --status
```

같은 실행을 재개할 때는 `--detach`를 사용한다. 실행 중인 프로세스가 있으면 중복 시작을 거부한다. 기존 준비 결과·완료된 seed는 입력과 산출물 해시를 검증한 뒤 재사용하고, 중단된 학습은 마지막 상태에서 이어간다. SSH·VSCode 연결이 끊겨도 d6의 독립 프로세스가 작업을 계속한다.

| 경로 | 내용 |
|---|---|
| [config.json](config.json) | 고정 설정 |
| `src/duan_v3/` | 전처리·학습 어댑터·평가·감독 코드 |
| `assets/` | 고정 E1 사본, SCZ 벡터, 원본 유전자 대응 |
| `prepared/` | 전체 세포 readout, metadata, 고정 분할 |
| `results/seed_<seed>/` | Checkpoint, 학습 이력, donor 예측, 전체 세포 embedding |
| `reports/` | 평가 표·그림·보고서 |
| `logs/` | 서버 실행 기록 |

기존 v3·협업 모델 모델·scVI 3,000유전자 비교의 입력과 결과는 별도 실험으로 유지한다. 이 실험은 SCZ/Control이며 이전 ASD/Control AUROC와 직접 같은 성능 비교로 해석하지 않는다.
