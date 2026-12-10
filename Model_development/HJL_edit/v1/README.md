# HJL v1 그래프 대조 모델

HJL v0의 R-GCN을 제거하고, 고정된 유전자·질환 관계를 대조학습 표본으로 사용하는 모델이다. 원래 LangCell 텍스트 특징과 세포 Transformer를 유지한다. 그래프 이웃의 표현을 모으거나 메시지를 전달하는 연산은 없다.

## 노드 표현과 세포 인코더

유전자 3,000개와 ASD·Dup15q의 고정 LangCell 특징을 연결한 3,002×256 행렬에 행별 L2 정규화, `Linear(256,128) → GELU → Linear(128,128)`를 적용한다. 설명이 없는 유전자는 원래의 공통 학습 벡터를 사용하고, 마지막에 `LayerNorm(128)`을 적용한다. 각 노드의 출력은 다른 노드 입력에 의존하지 않으며 투영 가중치는 공유한다.

유전자 행 3,000×128을 발현값 임베딩과 더해 원래 4층 Transformer에 넣는다. 나이·성별·영역·종·데이터셋 조건 토큰, 64차원 세포 임베딩, RNA 복원과 세포 유형 분류 헤드는 v0와 같다. 진단을 입력 토큰이나 세포 분류 손실에 넣지 않는다.

## 그래프를 사용하는 대조 손실

원래 고정 그래프 파일을 유지한다. 학습 표본은 PPI 쌍을 한 번씩, TF의 생물학적 정방향 연결을 한 번씩 선택한 GG 14,386개와 질환→유전자 DG 445개다. 메시지 전달을 위해 만들었던 역방향 행은 원래 연결의 정확한 역인지 검증한 뒤 표본 목록에서 제외한다. PPI는 표본을 뽑을 때 방향을 무작위로 고르고, TF와 DG는 원래 방향을 유지한다.

각 RNA 학습 step에서 GG와 DG를 각각 최대 128개씩 뽑는다. 각 엣지는 50% 확률로 `fuse(source, relation) ↔ target`, 나머지는 `source ↔ fuse(relation, target)`로 계산한다. Fuse는 MAP 원본의 gate MLP와 fusion MLP를 사용한다. 관계의 고정 256차원 텍스트 특징을 128차원으로 옮기는 Linear는 HJL 입력 차원에 맞춘 부분이다.

배치 안에서 대응 endpoint의 노드 ID가 같은 예제들이 positive다. 그래프 전체 이웃을 모두 positive로 놓는 목적함수는 아니다. 원본 MAP의 양방향 soft cross-entropy, 열 방향 L2 label 정규화, 직접 곱하는 학습 logit scale을 유지한다. 원래 confidence 가중치는 파일에 보존하지만 이 손실에는 사용하지 않는다.

`전체 손실 = masked RNA 복원 MSE + 세포 유형 CE + GG 대조 손실 + DG 대조 손실`

이는 MAP의 관계 대조학습을 질환–유전자와 HJL에 적용한 모델이며, MAP의 원래 drug–gene 데이터와 전체 멀티모달 구조를 재현하는 실험은 아니다. 손실의 후보 집합과 label 정규화가 v0와 달라 총손실 절대값을 모델 우열로 비교하지 않는다.

## 학습과 평가 기록

원래 RNA 73,340세포·3,000유전자와 도너 분할, seed 0, 8 epoch·22,024 step을 사용한다. 데이터 캐시의 내용 SHA256과 원본 파일 identity를 검증한다. 두 모델의 checkpoint 선택 정책은 최소 validation 복원 MSE로 맞춘다. AUROC는 주 평가, AP는 주 보조 평가로 사용하며, 매칭 정의와 비교 결과는 `reports/v0_vs_v1`에 기록한다.

```bash
/workspace/asd-ndd-model/.envs/sysvi/bin/python scripts/02_train.py --detach
/workspace/asd-ndd-model/.envs/sysvi/bin/python scripts/02_train.py --status
```

- [학습 설정](configs/v1_transformer_raw.json)
- [노드 투영](src/hjl_v1/model.py), [그래프 대조 손실](src/hjl_v1/graph_objective.py), [학습 코드](src/hjl_v1/workflow.py)
- [MAP 원본](https://github.com/MAGIC-AI4Med/MAP/blob/335cb2de3e6b3be41a5cabe07fdd8a9f81ae3f1f/MAP-KG/model/model.py)

투영 수치와 노드 독립성, 원본 MAP loop와 fusion·logits·손실의 일치, 정방향 관계 보존과 고정 특징 gradient를 단위 검증한다. 전체 입력으로 4 step GPU 학습과 유한한 손실·gradient를 확인한 후 본학습을 시작했다.
