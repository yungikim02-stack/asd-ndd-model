# 기존 v2와 HJL v0의 동일 조건 비교

2026년 12월 3일, 수정 v0의 validation 결과를 확인한 뒤 기존 v2와의 대조를 진행한다. 기준 v2의 최종 결과가 나오기 전에 아래 학습·선택·평가 절차를 고정한다.

기존 저장 결과에는 현재와 같은 원본 RNA·Transformer·텍스트와 그래프 prior·ASD anchor 조합이 없다. scVI 입력 또는 MLP의 저장 성능을 직접 대조군으로 사용하지 않고 원본 v2를 재학습한다.

## 비교하는 두 구조

- 기준 v2는 원본 GenePriorEncoder, CellModel, AnchorLoss를 사용한다. 유전자 3,000개·GG 28,772 메시지 엣지·관계 7종, ASD anchor 학습 positive113·negative267이다. 원본 constructor 순서와 seed 초기화를 유지한다.
- 수정 v0는 이미 완료한 `v0_transformer_both_raw_s0`이다. ASD·Dup15q 노드와 DG/GD 메시지를 추가하고 원래 ASD anchor를 외부 DG 445쌍 기반 대조 손실로 대체했다.
- 변경은 질환 노드·메시지·대조 감독을 함께 포함한다. 이 비교는 각 요소 하나의 독립 효과를 분리하지 않는다.

## 공통 학습 조건

입력은 원본 73,340세포·3,000유전자, 같은 세포 행과 원래 donor split이다. Train/validation/test는 44,038/13,126/16,176세포와 57/19/20도너다. 전체 유전자 기준 CP10k·log1p 후 3,000열을 선택한다. 원본 loader 출력을 한 번 저장한 로컬 캐시를 기준 모델에 사용하고, 파일 identity·유전자 순서·메타데이터 배열·도너 분할을 검증한다.

Transformer 4층, prior128차원·cell64차원, metadata 조건 토큰 5개, seed0, 8 epoch, batch16, 22,024update, AdamW lr0.0003·wd0.01, OneCycleLR, mask0.15, clip1, 세포 인코더 BF16을 공통으로 사용한다. 원본 v2 anchor와 손실은 원래 코드처럼 FP32에서 계산한다. 원래 모델을 재현하는 초기화를 사용하므로 구조가 다른 두 모델의 모든 가중치와 dropout 난수가 일치하는 실험은 아니다.

최선 checkpoint는 두 모델 모두 validation의 가린 RNA 복원 MSE가 가장 작은 epoch로 선택한다. 도너 AUROC나 test 결과로 checkpoint를 고르지 않는다. 원래 v2의 파라미터·ASD 설명·risk/control gene split은 모델 생성 및 수치 검증으로 확인한다.

## 공통 평가

주 비교는 validation ASD–Control 도너 AUROC다. 각 모델의 공간에서 같은 train 도너로 세포 유형별 ASD−Control 축을 따로 만든다. 도너별 세포 평균을 먼저 계산하고 도너 중심을 균등하게 반영한다. 같은 validation 도너를 같은 유형과 최소10세포 조건으로 평가한다. 진단이 섞인 도너와 Dup15q를 두 모델에서 동일하게 제외한다. 축의 방향은 train에서 고정하며 평가 AUROC가 낮아도 뒤집지 않는다.

Test 진단 AUROC는 두 모델을 고정한 후 같은 방법으로 산출하되, 수정 모델의 validation 결과를 이미 본 뒤 계획한 비교이므로 탐색적으로 구분한다. 전체 분할의 RNA 복원 MSE와 세포 유형 정확도도 함께 비교하며, 진단 AUROC와 평가 표본의 범위를 구분한다.

변화량은 모두 `수정 v0 − 기존 v2`다. 학습 연결 AUROC나 총손실 절대값을 두 구조의 우열 지표로 사용하지 않는다.

## 도너 불확실성

진단군별 도너 bootstrap 1,999회, seed20261203을 사용한다. 하나의 도너 표집을 두 모델과 모든 세포 유형에 공동으로 적용한다. 95% percentile 구간은 고정된 두 모델·train 질환축에 조건부인 평가 표본의 불확실성이며, seed별 학습 변동이나 다중비교 보정을 포함하지 않는다.

각 구조는 seed0 한 번이다. 관측한 성능 차이를 여러 seed에서 재현된 차이 또는 질환–유전자 연결만의 인과 효과라고 표현하지 않는다.

## 기록

`configs/baseline_v2_raw_s0.json`, `inputs/source_manifest.json`, `reports/comparison_preflight.json`에 실제 설정·원본 anchor 복사본 해시·73,340개 행의 일치 검증을 기록한다. 기준 모델의 설정·초기화·재개 상태는 해당 실행의 `protocol.json`과 checkpoint에 저장한다.
