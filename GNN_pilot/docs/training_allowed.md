# GNN 파일럿 B — 데이터별 학습을 허용한 모델·구조 비교

최종 정리: 2026-11-12  
서버: d6  
프로젝트: /workspace/asd-ndd-model  
상태: **P1·P2 양 singlet 자료의 252/252개 실행에서 학습·평가·C3/C4 완료.** [실제 설정·검증 기록](execution_20261111.md)과 최종 결과를 참고한다.

**두 파이프라인 각각에서 네 GNN을 비교하고, 좋은 구조를 새 모델에 차용한다.**
P1·P2는 별도의 설정·학습·결과를 갖는 독립 실험이다.
전용 설정·구현·결과는 각각 `GNN_pilot/P1/`, `GNN_pilot/P2/`에 모으고,
두 실험이 공유할 입력·분할·평가 기능은 `Common/`에 둔다.

| 독립 설계도 | 비교 대상 | 학습 기준 | 주결과 |
|---|---|---|---|
| **[P1 · 기존 loss](p1_native_loss.md)** | scNET·scGNN 2.0·scGAE·CGCompass | 공식 native loss를 보존한 예산 제한 학습 | P1 안의 네 모델 비교표 |
| **[P2 · 진단 공통 loss](p2_diagnosis_loss.md)** | 같은 네 모델에서 차용한 encoder | Donor-balanced 진단 BCE + logit ranking | P2 안의 네 encoder 비교표 |

각 설계도에 데이터·학습·평가·C3/C4·실행 순서를 모두 적었다.
[두 안의 범위와 비교 원칙](two_pipeline_comparison.md)은 짧은 안내 문서다.
공개 checkpoint 고정 조건은 별도의 [A안](checkpoint_required.md)이다.

## B안에서 고정한 범위

- 첫 입력은 Velmeshev singlet의 PFC L2/3·L4·L5/6, 12,608세포·21 donor다.
- Perez singlet의 150 DIV L2-3·L4·L5-6, 10,148세포·6 line도 별도로 학습·평가했다. Velmeshev는 3-fold, Perez는 9개 LPO를 사용한다.
- 각 파이프라인에서 네 조건을 비교한다. 같은 모델의 P1–P2 차이는 보조 해석이다.
- 총 optimizer update 3,000회·3개 학습 seed를 실제 공통 예산으로 적용했다. 512 gene(CGCompass128)·256-cell context 등 실행 크기는 자원 점검 후 고정한 compact 조건이다.
- 첫 비교는 전체 cohort 발현에 조건부인 진단 라벨 holdout이며 새 donor 일반화와 구분한다.
- 질환 AUROC·세포 유형 정보·교란·C3 marker·C4 유전자 입력 교란을 함께 평가한다.
- 주결과는 유형별 공통 frozen probe로 평가한다. 학습 head 점수는 저장했으나 별도 head AUROC 보고는 미구현이다.
- 모델의 prior·입력·native 일정·계산량 차이를 구조만의 효과로 해석하지 않는다.

## 재검토에서 구체화한 부분

P1은 CGCompass의 기존 목표를 MVG·MVC·ECS·DAB 조합으로 명시했다.
scGNN 2.0은 GAT flag와 stage별 예산을 적고, 공식 일정 그대로의 재현과 예산 제한 변형을 구분한다.
P2는 native loss·EM controller 대신 Tensor encoder부터 공통 loss까지 이어지는 경로를 정의했다.
특히 scGNN의 NumPy handler와 모델 재생성을 end-to-end 학습에 그대로 사용할 수 없다.

평가 표현은 완료 checkpoint의 eval 재추출값이다.
C3/C4의 centroid·축 계산 행은 훈련 donor로 제한하되, 첫 실험의 context graph는 전체 cohort에 조건부임을 명시했다.
P2의 formal label permutation은 encoder 재학습을 포함하며, 기존 고정-embedding p값을 재사용하지 않는다.

## 모델 선정 이후

첫 순위는 방법·encoder 후보를 좁히는 근거다.
진단을 이용해 선택한 설정의 최종 점수는 별도 평가 없이 독립 검증으로 부르지 않는다.
선정 절차 검증은 outer 훈련 donor 안의 inner 비교 또는 별도 독립 뇌 cohort에서 수행한다.

차용할 구조는 하나의 공통 모델에서 입력·prior·loss·readout·학습 예산을 맞추고 해당 모듈만 바꿔 확인한다.
Cell graph의 좋은 연결 방식을 gene graph에 그대로 옮길 수 있다고 가정하지 않는다.
새 donor 검증은 평가 donor의 발현까지 encoder·graph fitting에서 제외한다.
현재 Perez의 150 DIV에서도 별도 재학습 비교를 완료했으며, 두 자료 모두 구조 탐색에 사용한 개발 자료다. 후속 검증은 독립 뇌 cohort 또는 평가 발현을 제외한 새 donor 설계로 수행한다. 구조 재학습과 Velmeshev 가중치의 고정 전이를 구분한다.
Perez의 6개 line·모든 DIV의 그룹 분할과 이미 관찰한 개발 자료라는 한계를 유지한다.

공유 기반: 데이터 ·
공통 평가 규칙 ·
마스터 인계서.
