# HJL_edit v0

협업 v2의 LangCell·R-GCN prior와 Transformer 세포 인코더를 유지하면서, ASD·Dup15q 질환 노드를 공동 그래프에 추가하고 외부 질환–유전자 연결로 관계 대조학습을 수행한다. 기존 risk/control 유전자 anchor 손실은 이 DG 손실로 대체한다. 첫 실행은 `Transformer / both / raw RNA / seed 0` 한 조건이다.

설정은 [configs/v0_transformer_raw.json](configs/v0_transformer_raw.json), 수정 모델은 [src/hjl_edit/model.py](src/hjl_edit/model.py)에 있다. 협업 v2의 원본 구현은 `vendor/collaborator_v2/`의 실제 파일 복사본으로 보관한다.

## 입력과 분할

| 입력 | 경로 또는 설정 |
|---|---|
| 원본 h5ad | `/inputs/collaborator-model/data/processed/integrated/v0_neurons.h5ad` |
| 원래 donor 분할 | `/inputs/collaborator-model/data/processed/integrated/v0_split.tsv` |
| 고정 유전자 순서 | `/inputs/collaborator-model/model/v0/inputs/genes.txt` |
| 세포·도너 | 원본 73,340세포·96 donor |
| 발현 입력 | 원시 count를 전체 library total 기준 CP10k로 정규화한 뒤 `log1p`, 해당 순서의 유전자 3,000개 사용 |
| 조건 정보 | 원래 `age`, `sex`, `region`, `species`, `dataset` 5개 유지 |

`expr_npy=null`이므로 이 실행은 scVI 보정 발현이나 latent를 입력으로 대체하지 않는다. 도너를 새로 제외하거나 train/validation/test를 다시 나누지 않는다. 나이 표준화도 원래 협업 모델 전처리를 따라 전체 입력 세포를 기준으로 계산한다. 진단 라벨은 데이터와 평가에 보존하지만 모델 조건 토큰이나 진단 분류 손실에는 사용하지 않는다.

## 고정 외부 지식 준비

[scripts/01_prepare.py](scripts/01_prepare.py)는 원본의 유전자 LangCell 특징과 GG 그래프를 읽고, 기존 Open Targets 스냅샷에서 ASD·Dup15q 연결을 정확한 Ensembl ID로 정렬한다. 질환 설명문과 새 관계 설명문은 원래 협업 v2의 고정 LangCell 텍스트 인코더로 CPU에서 계산한다. 텍스트 출력은 원본과 같은 `CLS → pretrained text projection → L2 normalization`의 256차원 특징이다.

준비 결과는 다음과 같다.

| 항목 | 크기·정책 |
|---|---|
| 노드 순서 | 유전자 3,000개, ASD, Dup15q: 총 3,002개 |
| 고정 노드 텍스트 특징 | `3,002 × 256` |
| 기존 GG | 엣지 항목 28,772개, 관계 유형 7개 유지 |
| 외부 DG 연관 쌍 | 445개: ASD 442개, Dup15q 3개 |
| 추가 메시지 엣지 | DG 445개 + GD 445개, 총 890개 |
| 전체 메시지 엣지 | 29,662개 |
| 전체 관계 유형 | 기존 7개 + `disease_gene_association` + `gene_disease_association`: 9개 |

DG와 GD는 같은 연관 근거를 각각 반대 방향의 메시지 전달에 사용하는 별도 관계 유형이다. 이 방향은 인과 효과를 뜻하지 않는다. 원래 양수 association score를 가중치로 유지하고 같은 질환–유전자 쌍의 중복 근거만 최대 가중치로 합친다. 원본 GG 엣지는 그대로 보존한다. Control은 개인별 진단 범주로 남으며, 외부 질환 노드로 만들지 않는다.

산출물은 `assets/knowledge.npz`, `assets/disease_nodes.tsv`, `assets/disease_gene_edges.tsv`, `assets/knowledge_manifest.json`이다. Manifest는 입력·코드·산출물의 식별 정보와 노드·엣지·관계 수를 기록한다. 준비 캐시는 입력과 산출물을 검증한 뒤 재사용한다.

## 모델 계산

유전자와 질환은 같은 prior 안에서 함께 계산한다.

1. 고정 LangCell 특징을 원래 텍스트 MLP `Linear(256→128) → GELU → Linear(128→128)`에 통과시킨다. 설명이 없는 유전자는 원래 구현의 공통 학습 벡터를 사용한다.
2. 원래 R-GCN 2개 층을 공동 노드 3,002개에 적용한다. 층마다 관계별 이웃 메시지에 관계 텍스트 투영을 더하고 관계별 가중 평균을 계산한다. self Linear, GELU, dropout, residual, LayerNorm 계산은 원래 구현을 따른다. 최종 prior도 LayerNorm을 적용한다.
3. 공동 결과 `H: 3,002 × 128` 가운데 유전자 3,000개 행은 세포 인코더에, 질환 두 행과 유전자 행은 DG 대조 손실에 사용한다. prior는 세포 모델과 함께 학습된다.

세포 인코더의 유전자 토큰은 `유전자 prior + 발현값 임베딩`이다. 발현값 임베딩은 `Linear(1→128) → GELU → Linear(128→128)`이며, mask 위치에는 학습 가능한 mask 벡터를 넣는다. 값이 0인 유전자도 포함해 3,000개 토큰 전체를 사용한다.

조건 토큰은 원래와 같이 나이의 Linear 투영과 성별·영역·종·데이터셋의 Embedding으로 만든다. Transformer 입력은 다음과 같이 총 3,006개 토큰이다.

```text
[CLS 1개] + [조건 토큰 5개] + [유전자 토큰 3,000개]
```

원래 Transformer는 128차원·4개 층·4개 attention head·256차원 feed-forward와 GELU를 사용한다. 마지막 LayerNorm 뒤 CLS 출력에 `Linear(128→64)`를 적용해 세포 임베딩을 만든다. 유전자 토큰 출력에는 `Linear(128→128) → GELU → Linear(128→1)` 복원 헤드를 적용한다. 세포 유형 분류는 64차원 세포 임베딩의 Linear 헤드를 사용한다.

## 손실

총 손실은 다음과 같다.

```text
L = L_masked_RNA_MSE + 1.0 × L_celltype_CE + 1.0 × L_DG
```

복원 손실과 세포 유형 분류 손실은 원래 협업 v2의 정의를 유지한다. 원래 ASD risk 113개·control 267개를 사용하던 anchor 손실은 사용하지 않는다. 개인별 진단 분류 손실도 사용하지 않는다.

새 DG 손실은 아래 순서로 계산한다.

1. DG 관계의 고정 256차원 LangCell 특징을 별도 `Linear(256→128)`로 투영한다.
2. 각 질환의 공동 prior 128차원과 관계 표현 128차원을 concatenate한다. `Linear(256→128) → GELU → Linear(128→128)`로 질환 query를 만든다.
3. 유전자 prior 3,000개 전부를 key로 사용한다. 정규화한 query·key의 코사인 유사도를 temperature `0.1`로 나눠 `2 × 3,000` 점수를 만든다.
4. 각 질환의 3,000개 후보에 softmax를 적용한다. 전체 외부 DG 연결표에 있는 유전자는 모두 positive이고, 나머지는 연결이 관측되지 않은 비교 후보다. 미관측 연결을 생물학적으로 확인된 negative라고 해석하지 않는다.
5. 질환마다 positive들의 `−log probability`를 원래 엣지 가중치로 가중평균한다. 이렇게 얻은 질환별 손실을 같은 비중으로 평균한다. positive와 미관측 후보가 모두 있는 질환만 유효하다.

이를 식으로 쓰면, `P_d`는 질환 d의 알려진 연결 유전자 집합, `w_dg`는 원래 연결 가중치다.

```text
p_dg = softmax_g(cosine(Query_d, H_gene_g) / 0.1)
L_d  = sum[g in P_d](w_dg × -log(p_dg)) / sumg in P_d
L_DG = mean[L_d over valid diseases]
```

따라서 positive가 442개인 ASD가 positive 3개인 Dup15q보다 질환별 평균에서 더 큰 비중을 갖지는 않는다. 분모에는 positive를 포함한 3,000개 후보가 모두 들어간다. 그래프 메시지 전달은 DG·GD 양방향이고, 이 대조 손실의 query 방향은 질환→유전자 한 방향이다.

## 학습과 체크포인트

| 항목 | 첫 실행 설정 |
|---|---|
| backbone / prior | `transformer` / `both` |
| seed / epoch / batch size | `0` / `8` / `16` |
| optimizer | AdamW, OneCycleLR 최대 learning rate `0.0003`, weight decay `0.01` |
| 유전자 mask 비율 | `0.15` |
| dropout | `0.1` |
| gradient clipping | 전체 파라미터 norm `1.0` |
| CPU threads | `4` |
| 중간 checkpoint | 100 step마다 |
| 학습 로그 | 25 step마다 |
| 최종 checkpoint 선택 | epoch마다 전체 validation의 masked RNA 복원 MSE를 계산하고 최소값 선택 |

설정한 GPU UUID는 `GPU-00000000-0000-4000-8000-000000000001`이며, 해당 GPU를 프로세스의 CUDA 장치로 선택한다. 이 프로세스의 PyTorch 메모리 비율 설정은 `0.3`이다. 기존 GPU 작업은 유지하며 GPU1은 사용하지 않는다. AMP는 GPU가 지원하면 BF16, 그렇지 않으면 FP16을 사용하며 실제 dtype과 시작 시 GPU 상태는 `gpu_runtime.json`에 기록한다.

## 준비·실행·상태·재개

프로젝트 v0 폴더에서 실행한다. 준비는 LangCell CPU 환경, 학습은 CUDA를 사용할 수 있는 sysvi 환경을 사용한다.

```bash
cd /workspace/asd-ndd-model/Model_development/HJL_edit/v0

HJL_V0_PREP_PYTHON=/workspace/asd-ndd-model/.envs/langcell_cpu/bin/python
HJL_V0_TRAIN_PYTHON=/workspace/asd-ndd-model/.envs/sysvi/bin/python

# 고정 외부 지식 준비. 기본 root는 이 v0 폴더다.
"$HJL_V0_PREP_PYTHON" scripts/01_prepare.py
```

실제 데이터로 2 step과 작은 validation을 먼저 확인하려면 다음 smoke 명령을 사용한다. 결과·보고서·로그 디렉터리에는 별도 `_smoke` 접미사가 붙는다. smoke와 전체 학습은 동시에 실행하지 않고, smoke 상태가 `smoke_complete`가 된 뒤 전체 실행을 시작한다.

```bash
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --smoke-steps 2 --detach

# smoke 상태 확인
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --smoke-steps 2 --status
```

전체 학습과 상태 확인은 다음 명령을 사용한다.

```bash
# 학습을 독립 프로세스로 실행
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --detach

# 실행 상태 확인
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --status
```

중단 후에는 같은 설정과 `--detach` 명령으로 다시 실행해 저장된 checkpoint에서 재개한다. 지식 준비 입력이나 코드가 바뀐 경우 캐시 검증에 따라 새 산출물 경로 또는 `scripts/01_prepare.py --force`로 명시적인 재준비가 필요하다. 학습 도중의 입력·설정 변경은 동일 실행의 재개로 취급하지 않는다.

## 출력과 해석 범위

첫 실행의 출력 디렉터리는 설정 파일에 고정되어 있다.

| 종류 | 상대 경로 |
|---|---|
| 모델·checkpoint·임베딩 | `results/v0_transformer_both_raw_s0/` |
| 실행 상태·보고서 | `reports/v0_transformer_both_raw_s0/` |
| 프로세스·학습 로그 | `logs/v0_transformer_both_raw_s0/` |

`last.pt`는 optimizer·scheduler·학습 위치·RNG 상태를 포함한 재개용 checkpoint이고, `best.pt`는 validation 복원 MSE로 선택한 모델이다. 두 파일은 결과 디렉터리에 저장한다. 전체 학습을 마치면 선택한 모델의 `gene_embeddings.npy`, `disease_embeddings.npy`, `embeddings.npy`, `obs.tsv`, `metrics.json`을 내보낸다. 실행 상태는 보고서 디렉터리의 `status.json`, 독립 프로세스 stdout·stderr는 로그 디렉터리의 `train.log`에서 확인한다. smoke 실행은 소규모 실행 확인 후 종료하며 전체 임베딩을 내보내지 않는다.

원본 코드의 파일별 출처와 SHA-256은 vendor_manifest.json에 기록되어 있다. 준비 manifest와 실행 설정을 함께 보관해 외부 지식과 학습 입력을 추적한다.

이 실행은 원래 donor 분할에서의 세포 표현 학습 실험이다. checkpoint 선택 기준은 validation RNA 복원이며 개인별 진단 예측 성능으로 모델을 선택하지 않는다. 외부 DG 지식은 고정된 공통 prior로 사용하므로, 여기에 포함된 유전자를 보지 않은 유전자라고 간주하는 held-out gene 검증이나 새로운 코호트에 대한 외부 일반화 검증 결과로 해석하지 않는다.
