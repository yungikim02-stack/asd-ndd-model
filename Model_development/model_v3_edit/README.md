# model_v3_edit

v3를 독립적으로 수정하고 E1 손실의 효과를 비교하는 작업 폴더다. 원래 v0/v1/v3의 실행 코드는 `vendor/`에 실제 파일로 복사했다. 기존 모델 폴더의 Python 코드를 실행 시 가져오지 않는다. 원본 모델·결과·데이터는 수정하지 않는다.

## 수정할 파일

- `src/v3_edit/model.py`: v3 E1과 손실 선택. 주 투영은 `Linear768→128 → LayerNorm → GELU`, GNN 메시지 전달은 0층이다.
- `vendor/v1/src/disease_prior/model.py`: 복사된 E1 기본 구현과 v3 E2 분류기. 이 복사본은 이 폴더에서만 사용한다.
- `src/v3_edit/data.py`: 협업 모델 scVI의 보정 발현·유전자·세포·donor 분할 검증.
- `src/v3_edit/workflow.py`: E1 학습, 고정 유전자 발현 집계, E2 학습과 체크포인트 선택.
- `configs/loss_ablation_20261203.json`: 데이터 경로, 비교 조건, seed, 학습량.
- `src/v3_edit/reporting.py`: 지표 재계산, 짝지은 비교와 보고서.

## 현재 비교

| 조건 | GG + DG | Feature 복원 | Attribute CL |
|---|---:|---:|---:|
| `full` | 1 | 1 | 0.1 |
| `no_attribute` | 1 | 1 | 0 |
| `no_feature` | 1 | 0 | 0.1 |
| `relation_only` | 1 | 0 | 0 |

조건마다 E1과 E2를 새로 학습하며, 세 seed(20261126/27/28)를 사용한다. 같은 seed의 네 조건은 E1·E2 초기 학습 파라미터와 GG/DG 관계 샘플, E2 donor·세포 샘플 순서를 맞춘다. 비활성 보조 head는 초기화와 state dict에 남겨 RNG를 보존하고 forward/gradient 계산은 생략한다.

E1은 기존의 외부 BioBERT 특징과 GG/DG 연결만 사용한다. 환자 발현·개인별 진단은 E1에 넣지 않는다. E1은 1,000 update, AdamW lr=0.001로 학습하고 고정한다. E2는 기존 RNA readout 전용 MLP·질환 prototype head·CE+0.1 donor SupCon을 2,580 update, lr=0.0001로 학습한다.

## 입력: 협업 모델 원본 scVI 보정 발현

사용자가 선택한 입력은 다음 원본의 `corrected_expr.npy`이며, SysVI·scANVI나 scVI 30차원 latent를 사용하지 않는다.

`/inputs/collaborator-model/model/v0/results/run_20261124/integration/scvi/corrected_expr.npy`

원본은 73,340세포 × 3,000유전자, `log1p CP10k` 단위다. 원본 scVI checkpoint의 `var_names`와 `genes.txt` 순서를 대조한다. 원본 세포 라벨을 유지하며, 서로 다른 진단을 함께 가진 사전 지정 donor 세 명(D_EXAMPLE001/D_EXAMPLE002/D_EXAMPLE003)을 제외한다. 남는 자료는 69,740세포·93 donor이고 train/val/test는 원래 fold를 유지한 55/19/19 donor다.

이미 로그 변환한 보정 발현에 log1p나 CP10k를 다시 적용하지 않는다. 각 세포의 저장된 보정 발현을 행 합으로 나눈 가중치로 사용한다.

```
scVI 보정 발현 x: 3,000
  → w_g = x_g / sum_g(x_g)
  → readout = sum_g(w_g × 고정 H_g): 128
  → 훈련 donor만으로 계산한 표준화
  → 기존 v3 E2
```

E1도 같은 3,000개 유전자와 ASD/Dup15q 두 질환 노드로 제한한다. GG 7,334개, DG 445개(ASD 442/Dup15q 3)의 외부 연결을 유전자 순서에 맞춰 재인덱싱한다. 이 자료에서 Attribute 샘플은 유전자 254개와 질환 두 개다. `full`은 이 자료에서 모든 손실을 켠 기준 조건이며, 기존 78,414유전자·14진단 전체 자료의 저장 결과와 직접 비교하는 조건은 아니다.

## 실행

작업 폴더에서 다음 환경을 사용한다.

```bash
V3_PYTHON=/workspace/asd-ndd-model/.envs/gnn/bin/python
$V3_PYTHON scripts/02_run_comparison.py --prepare-only
$V3_PYTHON scripts/02_run_comparison.py --detach
$V3_PYTHON scripts/02_run_comparison.py --status
$V3_PYTHON scripts/03_compare.py
$V3_PYTHON scripts/04_verify.py
$V3_PYTHON -m pytest tests -q
```

GPU0을 UUID로 선택하고 GPU1의 기존 작업은 건드리지 않는다. `--detach` 실행은 연결이 끊겨도 이어진다. 중단된 실험은 같은 명령으로 E1/E2 체크포인트에서 재개한다. 코드·입력·설정이 달라지면 기존 출력으로 재개하지 않으므로 새 실험 이름과 출력 경로를 지정한다.

결과는 `results/loss_ablation_20261203`, 보고서는 `reports/loss_ablation_20261203/report.md`, 로그는 `logs/loss_ablation_20261203/workflow.log`에 저장한다.

## 비교 해석

체크포인트는 validation donor/class CE만으로 선택한다. 네 조건은 모두 같은 test donor에서 평가하고, 세 seed 평균±표준편차와 짝지은 donor 재표집 구간을 구분한다. 비교 결과는 이 scVI 자료에 대한 탐색적 결과다. 원본 scVI는 downstream train/val/test를 나누기 전에 전체 자료로 적합되었으므로, 이 비교는 새로운 donor에 통합 모델까지 다시 적용한 외부 일반화 검증은 아니다.

현재 DG 연결은 ASD에 크게 치우쳐 있다. 일부 DG 샘플에서 모든 후보가 known positive이면 기존 loss 정책에 따라 그 배치의 DG 손실은 0이다. 샘플러를 바꾸지 않고, 실제 유효 DG anchor가 있던 update 수를 각 `prior_manifest.json`에 기록한다.
