# v0 설계와 코드 대응

## 목적

고정 지식 readout에 발현 토큰을 처리하는 구조 경로를 결합하고, 구조 보존 손실의 추가 효과를 같은 입력에서 확인한다. 기존 모델의 점수에 새 모델 이름을 붙이지 않고 네 조건을 같은 protocol로 학습한다.

## 코드

| 파일 | 역할 |
|---|---|
| `src/merged_v0/data.py` | 원본/보정 입력 대응, prior ID 정렬, train 통계, immutable 준비 cache |
| `src/merged_v0/model.py` | 구조 경로, 192→128 결합 head, 전체 후보 prototype, bag 집계 |
| `src/merged_v0/losses.py` | masked MSE, cell/donor CE, 다른 donor SupCon |
| `src/merged_v0/workflow.py` | GPU 정책, 단계별 학습, checkpoint/난수 재개, validation 선택, 정확한 예측 export |
| `src/merged_v0/evaluate.py` | donor/source 평가, 고정 kNN panel, source-only 기준, 대응 CI, 보고서 |

## 수식

입력 `x_ig`는 협업 모델의 기존 scVI 결과인 log1p CP10k다. 이를 다시 CP10k 정규화하거나 log1p하지 않는다. 원본 구현과 같이 음수만0에서 자른다. H_g는 local v3의 고정128차원 지식벡터다.

```
w_ig = x_ig / sum_g(x_ig)
r_i = sum_g(w_ig H_g)
r_scaled = (r_i - mean_train) / std_train
t_ig = LayerNorm(Adapter(H_g)) + ValueMLP(x_ig)
z_struct_i = Rho(mean_g(Phi(t_ig)))           # 64
h_i = E2(concat(r_scaled_i, z_struct_i))       # 128
h_bag = mean_i(h_i), within donor/type/region
logit_bag,k = scale * cosine(h_bag, projected_prototype_k)
```

구조 mask는 유전자 ID를 유지하고 발현 임베딩만 mask vector로 바꾼다. 복원은 `[z_struct,p_g]`만 사용한다. 세포 유형 정답은 CE target이며 입력이 아니다. prior는 buffer로 고정하고 신규 표현을 detach하지 않아 선택한 공동학습 단계에서 진단 gradient가 구조 경로에 도달한다.

## 결과를 읽는 기준

- 서로 다른 데이터셋을 합친 AUROC만으로 결합 성공을 판단하지 않는다.
- 동일 source에서 ASD·Control을 구분할 수 있는가와 정상군 recall을 먼저 확인한다.
- 동일한 kNN panel·동일한 정의로 조건을 비교한다. 과거 협업 모델의3뉴런 분류 정확도와 전체자료의이웃 순도를 같은 수치로 취급하지 않는다.
- 구조 사전학습은 B/C/D가 공유한다. C와D의 차이는 마지막 공동학습의 구조 보조 손실이다. D 결과 전체를 복원 손실 하나의 독립 효과로 단정하지 않는다.
- E1 seed는 기존 외부 지식 모델 하나를 재사용하고 E2/구조 seed 세 개를 비교한다. 세 독립 cohort나 세 E1 사전학습의 재현성은 아니다.
- scVI를새로train-only로학습한평가가아니다. 제공받은보정행렬과기존test를재사용한모델비교다.

## 출처

- 협업 모델 공유 코드: `collaborator-provided model source`의 연속 발현 임베딩·공유 MLP·복원·세포 유형 학습 설계.
- Local v3: `Model_development/v3/results/no_gnn_prior_20261201/no_gnn/`의 external-only gene/disease prior.
- 실제 모듈은 별도 경로에 구현하며 이전 프로젝트의 모델·보고서를 수정하지 않는다. GPU 상호 배제를 위한 공용 lock만 공유한다.
