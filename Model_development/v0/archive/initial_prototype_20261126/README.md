# 초기 구현·실험 기록 · 2026-11-26

현재 모델은 **[v0](../../README.md)**다. 이 폴더는 제한된 HJL 자료로 수행한 초기 구현·실험을 보존한다. 아래의 당시 버전 표기와 수치·그림은 과거 기록이며, 전체 통합본 실행은 v0의 `configs/`, `results/`, `reports/`에서 관리한다.

사용자와 선택한 구조를 구현한 신규 모델이다. 기존 P1/P2 결과와 소스는 유지한다. **공식 BioBERT로 전체 30,031개 유전자의 설명을 인코딩하고, GPU0에서 첫 GNN 1,000회·두 번째 인코더와 질환 분류기 2,000회 학습을 완료했다. 검증 loss가 가장 낮은 1,700회 모델을 최종 저장했다. 현재 test donor 9명을 모두 ASD로 분류해, 질환 구분 성능은 충분하지 않다.** 합성 체크포인트를 생물학적 사전학습 모델로 사용하지 않는다.

## 확정한 설계

1. 유전자 설명을 **고정 BioBERT**로 인코딩하고, 외부 유전자 관계로 그래프를 만든다. BioBERT는 설명문을 생성하지 않는다.
2. 첫 번째 GNN을 **숨긴 관계 복원 + 설명 정보 보존**으로 사전학습한다. 질환 라벨은 사용하지 않는다.
3. 사전학습한 GNN을 고정한다. 각 세포의 발현량으로 유전자 표현을 가중 결합한다.
4. 두 번째 인코더가 세포별 표현을 만든다. 같은 donor·세포 유형·영역의 표현을 평균해 donor 대표 embedding을 만든다.
5. donor 대표 표현으로 **질환 supervised contrastive loss와 3분류 loss를 함께 학습**한다. 분류기는 Control·ASD·Dup15q를 구분한다.

모델 구조

PDF · SVG · [확정·보류 설정](configs/design_decisions.yaml)

## 어느 loss가 어디를 업데이트하는가

| 모듈 | 관계 복원 loss | 설명 보존 loss | 질환 SupCon | 질환 분류 CE |
|---|---|---|---|---|
| BioBERT·입력 설명 벡터·그래프 연결 | 고정 | 고정 | 고정 | 고정 |
| 첫 번째 GNN 인코더 | 업데이트 | 업데이트 | **고정** | **고정** |
| 사전학습용 관계 예측 모듈 | 업데이트 | — | 사용 안 함 | 사용 안 함 |
| 사전학습용 설명 복원 모듈 | — | 업데이트 | 사용 안 함 | 사용 안 함 |
| 두 번째 질환 인코더 | — | — | 업데이트 | 업데이트 |
| 대조학습 projection head | — | — | 업데이트 | — |
| 마지막 질환 분류 decoder | — | — | — | 업데이트 |

첫 단계는 `L_prior = L_relation + L_description`이다. 관계 일부를 **양방향 모두** message graph에서 숨기고 예측한다. 그래프에 없는 임의 쌍은 대조 예시이며, 생물학적으로 상호작용이 없다고 검증된 음성을 뜻하지 않는다. 설명 보존은 GNN 출력에서 원래 고정 BioBERT 벡터를 복원하는 cosine loss다. 유전자별 설명을 새로 생성하는 loss가 아니다.

두 번째 단계는 초기 구현값으로 `L_disease = L_CE + 0.1 × L_SupCon`을 쓴다. 이 가중치·학습률·차원·update 수는 검증된 최적값이 아니며 설정으로 바꿀 수 있다. 첫 GNN을 고정하는 것은 gradient뿐 아니라 dropout도 evaluation 모드로 유지하는 것을 포함한다.

질환 대조학습에서 positive는 **같은 유형·같은 영역·같은 진단·다른 donor**다. negative는 같은 유형·영역 안의 **다른 진단·다른 donor**다. 같은 donor의 다른 세포·영역을 독립 반복으로 세지 않는다. 각 층에서 충분한 donor가 있는 진단을 균형 추출하며, 두 개 이상 진단에 각각 최소 두 train donor가 있어야 한다. 부족한 진단과 층은 manifest에 남긴다. Positive와 negative가 모두 없는 배치를 조용히 학습하지 않는다.

분류기는 projection 출력이 아니라 **두 번째 인코더의 donor 대표 표현**을 입력받는다. SupCon과 분류기는 이 표현을 함께 학습시키되, 각 head는 자신의 loss만 받는다.

분류용 donor×유형×영역 그룹은 **최소 3세포**, 대조학습 그룹은 **최소 20세포**로 확정했다. 두 loss에 별도 배치를 사용한다. 분류에는 train donor **65명 모두**, 현재 조건의 대조학습에는 **64명**이 참여할 수 있다. 패딩한 자리는 평균에서 제외한다. 최소 세포 수 검증

## 실제 자료 선택

입력은 `/inputs/collaborator-rna/data/processed/integrated/v0a_neurons.h5ad`다. **Velmeshev 2019·Wamsley 2024·Perez 2025 뇌 조직**을 합친 자료다. 기존 Perez 오가노이드와 다른 자료이며, 합치기 전에 이미 **L2/3 IT·L4-5 IT·Pvalb 3종, donor×유형당 최대 400세포**로 제한했다. 원래 세 연구의 전체 세포 결과로 표기하지 않는다.

| 항목 | 확정한 범위 |
|---|---|
| 원본 통합 파일 | 73,340세포 × 30,031유전자·96 donor |
| 제외 | 진단 표기가 겹친 도너 3명의 모든 세포 |
| 남은 자료 | **69,740세포·93 donor** |
| 진단별 donor | Control 44 · ASD 41 · Dup15q 8 |
| 분할 | 새 donor 단위 **7:2:1**: train 65 · validation 19 · test 9 |
| Dup15q 분할 | train 5 · validation 2 · test 1 |
| 발현 입력 | `.X`의 raw counts; 보정 latent를 발현처럼 사용하지 않음 |
| donor ID | 연구 간 동일인을 묶은 `obs.donor`; `donor_orig`로 새 사람을 만들지 않음 |

[입력 설정](configs/hjl_input_20261126.json) · 새 donor 분할 · 자료 확인 기록

3분류는 source dataset과 진단이 연관되어 있다. 예를 들어 Dup15q는 Perez에 집중된다. 향후 분류 점수는 데이터 출처의 영향을 함께 평가해야 하며, 학습한 진단 공간의 분리를 독립적인 질환 shift 발견으로 간주하지 않는다. Test Dup15q donor가 1명이므로 확증적인 성능 추정에는 제한이 있다.

## 실행

환경은 기존 `/workspace/asd-ndd-model/.envs/gnn/bin/python`을 사용한다. CLI 기본 장치는 CPU이며, 이번 실제 실행 장치는 사용자 지정 **물리 GPU0**이다. 실제 학습 명령은 **사용자와 학습 예산을 확정한 뒤 별도 실행**한다. 기존 데이터나 결과를 자동으로 덮어쓰지 않는다.

```bash
cd '/workspace/asd-ndd-model/Model_development/v0/archive/initial_prototype_20261126'
/workspace/asd-ndd-model/.envs/gnn/bin/python scripts/run_model.py --help
```

실행 단계는 `encode → pretrain → prepare → train`이다.

- `encode`: TSV의 `gene_id, description`을 고정 BioBERT로 인코딩한다. 지정하지 않은 곳에서 유전자 설명을 지어내거나 gene 이름만으로 기능이 있다고 표시하지 않는다.
- `pretrain`: 캐시와 `source, target, weight` 유전자 관계 TSV로 첫 GNN을 학습한다. 관계의 출처·근거 열도 감사 기록에 보존한다. 현재 구현은 무방향 단일 관계 그래프다.
- `prepare`: raw-count CSR을 나눠 읽고 고정된 첫 인코더의 세포별 표현을 만든다. 입력 H5AD의 전체 feature에서 구한 library size를 사용하며, 전체 cohort×gene dense 행렬을 만들지 않는다. 같은 gene ID의 중복 원본 feature는 raw count 단계에서 합친다.
- `train`: train donor만으로 두 번째 인코더·projection·분류기를 학습한다. 이번 실제 실행은 2,000회 학습하며 **100회마다 validation donor 19명으로 분류 loss를 계산해 최저 모델을 선택**한다. Test donor 9명은 선택에 사용하지 않는다. 선택한 모델을 복원한 뒤 전체 cell embedding과 최종 예측을 저장한다. CLI의 호환 기본값은 `--checkpoint-selection last`이며, 이번 실행은 `--checkpoint-selection best_validation_loss --validation-every 100`을 명시한다.

노드 ID 순서는 feature cache·관계·발현 사이에 정확히 일치해야 한다. 관계는 **공식 MAP-KG의 gene–gene 자료**, 노드는 **입력의 30,031개 유전자 전체**를 사용하기로 확정했다. 기능 설명이 없는 경우 이름/ID만 인코딩하고, 관계가 없는 유전자는 고립 노드로 보존한다. 그래프 계산용 self-loop를 추가하지만, 이를 생물학적으로 검증된 자기 상호작용이라고 해석하지 않는다. 설명 유사도로 연결을 자동 발명하지 않는다.

## 결과와 검증

2026-11-26 GPU0에서 고정 BioBERT 추론을 완료했다. 캐시는 `assets/biobert_gene_features_30031.npz`이며 **30,031 × 768, float32**다. 공식 cased 모델에 맞춰 `do_lower_case=False`, batch 16, 최대 길이 256을 사용했다. 기능 설명 18,081개와 이름/ID만 있는 11,950개 노드를 모두 인코딩했다. 환자 발현·진단 라벨이나 optimizer update는 사용하지 않았다. 실행 기록 · 캐시 메타데이터

첫 GNN은 1,000회 full-graph 업데이트를 약 128초에 완료했다. 매번 관계 20%를 숨기고 같은 수의 미관측 유전자 쌍과 구분하며 설명 벡터도 복원한다. 출력 폴더는 `results/first_encoder_1000_20261126/`다. SSH 연결과 독립된 프로세스로 실행하며, 프로세스 자체가 종료되면 중간 optimizer 상태로 재개하는 기능은 없다. 완료 상태 · 실시간 loss · 로그

| 학습 loss | 첫 업데이트 | 1,000번째 업데이트 |
|---|---:|---:|
| 전체 | 1.6823 | 0.2053 |
| 숨긴 관계 복원 | 0.6955 | 0.1914 |
| 설명 벡터 보존 | 0.9868 | 0.0140 |

첫 GNN 학습 loss

963번째 업데이트에서 전체 loss가 0.9822로 일시 상승한 뒤 낮아졌다. 따라서 감소한 학습 loss만으로 안정적인 수렴이나 새로운 관계의 예측 성능을 확정하지 않는다. 모든 값은 유한하며 최종 1,000회 체크포인트를 그대로 사용한다. 별도 held-out 관계 검정이나 질환 분류 평가는 아직 없다.

유전자 출력은 **30,031×128, float32**다. BioBERT 입력 벡터 보존, 정확한 gene 순서, 저장·재로딩 표현 일치, 전체 1,000회 기록, 고정 GNN의 eval/no-grad 상태 검증을 통과했다. 검증 기록 · 학습 설정·출처 · loss PDF

고정 GNN의 유전자 표현을 발현량으로 결합한 **69,740×128 세포별 readout**도 `results/hjl_frozen_readouts_20261126/`에 준비했다. 제외 donor 3명의 3,600세포를 제거한 뒤 원본 세포 순서를 보존했다. 이는 두 번째 인코더에 넣을 고정 입력이며, 질환 loss로 학습한 embedding은 아니다. 준비 단계에서 optimizer update나 cohort 단위 발현 fitting은 하지 않았다. Readout manifest

두 번째 단계는 `results/disease_joint_2000_valbest_20261126/`에 저장한다. 검증 지표는 **donor×유형×영역의 CE → donor 내 평균 → 진단 내 donor 평균 → 세 진단 평균**이다. 세포나 영역이 많은 donor에 더 큰 비중을 주지 않는다. 검증은 전체 적격 그룹의 모든 세포를 사용하고 `eval()`·`no_grad()`로 수행한다. 동률이면 먼저 선택된 모델을 유지한다. 실행 상태 · 실시간 loss · 로그

`validation_history.tsv`에 100회 간격 검증 기록, `best_trainable_state.pt`에 최저 검증 loss의 E2·projection·분류기 상태, `last_trainable_state.pt`에 2,000번째 상태를 따로 남긴다. 최종 `disease_model.pt`는 **선택된 상태**를 담는다. 체크포인트의 `updates`·`selected_update`는 선택된 시점이고 `total_training_updates`는 실제 수행한 2,000회다. Manifest의 `updates`도 총 수행량을 뜻한다. GPU 작업은 SSH 연결과 독립되며, 프로세스 종료 후 optimizer 상태로 재개하는 기능은 없다.

실제 실행 전 전체 CPU 테스트 **150개**를 통과했다. 여기에는 donor 균형 검증 loss, 조기 최적 상태 복원, test 조기 평가 방지, 최종 표현·예측과 선택 상태 일치, 첫 인코더 동결 검증이 포함된다. 테스트 결과

두 번째 단계는 GPU0에서 총 2,000회를 완료했고, 20번의 검증 중 **1,700회·검증 CE 0.855579**가 선택됐다. 2,000회 시점의 검증 CE는 1.028659다. 첫 GNN의 전체 상태가 그대로 유지됐으며, 분류 loss에는65 donor, SupCon에는64 donor가 참여했다. 최종 cell embedding은 **69,740×128**, projection head 출력은 donor×유형×영역당64차원이다.

학습 loss

검증 모델 선택

최종 평가는 donor×유형×영역별 예측 확률을 donor 안에서 동일 비중으로 평균한 뒤, **독립 donor마다 한 번** 계산했다. 다음 AUROC는 Control 대 나머지 두 진단, ASD 대 나머지 두 진단, Dup15q 대 나머지 두 진단의 AUROC를 평균한 **3분류 macro one-vs-rest AUROC**다. ASD/control 이진 AUROC와 다르다. Validation은 모델 선택에 썼으므로 독립적인 최종 성능 추정이 아니다.

| 분할 | 독립 donor | Accuracy | Balanced accuracy | Macro F1 | Macro OVR AUROC |
|---|---:|---:|---:|---:|---:|
| Train | 65 | 0.3385 | 0.5258 | 0.3184 | 0.6739 |
| Validation | 19 | 0.4211 | 0.5833 | 0.3810 | 0.6818 |
| Test | 9 | 0.4444 | **0.3333** | 0.2051 | 0.6750 |

Test donor 혼동행렬

Test의 Control4명·ASD4명·Dup15q1명을 **모두 ASD로 분류**했다. Accuracy 4/9와 macro AUROC 0.675만으로 성공으로 해석하지 않는다. AUROC는 확률의 순위를 보지만 최종 분류는 세 확률 중 최댓값을 사용하므로 두 결과가 다를 수 있다. 실제 test 클래스별 AUROC는 Control0.750·ASD0.400·Dup15q0.875다. 특히 Dup15q는 한 명뿐이고 이 진단이 Perez 출처에만 있어, 확증적 질환 일반화나 인과적 shift 발견의 근거로 사용할 수 없다.

이번 실행은 구조 구현·학습·검증 선택·동결·저장 경로를 확인한 초기 모델이다. 기존 P1/P2나 다른 모델보다 우수하다는 비교 결과가 아니다. Test 결과를 보고 학습 설정을 바꾸거나 추가 학습한 결과는 포함하지 않았다.

실제 산출물의 독립 CPU 검증도 28항목을 통과했다. 최종 가중치가 1,700회 best 상태와 정확히 일치하고, 첫 GNN의 모든 가중치·버퍼가 보존됨을 확인했다. 저장된366개 donor×유형×영역 표현에서 예측을 다시 계산했을 때 확률 최대 오차는 1.79×10⁻⁷이었다. 실제 결과 무결성 검증

성능·무결성 기록 · Donor별 예측 · 그룹별 예측과 표현 행 순서 · 검증 이력 · 최종 체크포인트

첫 단계는 `first_encoder.pt`, `gene_embeddings.npy`, `genes.tsv`를 저장한다. 두 번째 단계는 `disease_model.pt`, `cell_embeddings.npy`, `donor_embeddings.npy`, `contrastive_donor_embeddings.npy`, 세 진단의 확률과 donor/type/context가 있는 `donor_predictions.tsv`를 저장한다. 각 embedding의 행 순서는 함께 저장한 metadata 또는 예측 표를 따른다.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -m pytest -q tests
/workspace/asd-ndd-model/.envs/gnn/bin/python scripts/run_model.py smoke \
  --num-classes 3 --output reports/새로운_합성검증_폴더
```

합성 검증은 실제 BioBERT·환자·유전자 관계 데이터를 사용하지 않는다. 수치 안정성, gradient 경로, donor 분리와 checkpoint·CSR 처리의 동작만 확인한다. 생물학적 성능이 좋다는 증거로 쓰지 않는다.

참고 구조: [MAP 논문](https://www.nature.com/articles/s42256-026-01286-w), [SupCon 원논문](https://arxiv.org/abs/2004.11362), [BioBERT 공식 코드](https://github.com/dmis-lab/biobert). 새 모델은 MAP 전체의 재현이 아니라 사용자가 선택한 text·GNN·질환 대조학습 구조다.
