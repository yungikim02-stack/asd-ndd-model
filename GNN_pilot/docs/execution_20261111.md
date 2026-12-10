# P1·P2 양쪽 singlet 실행 기록

실행일: 2026-11-11~12(KST). 서버: d6. **P1 36/36·P2 216/216, 총252개 main-qualified 실행의 학습·공통 평가·C3/C4를 완료했다.** PCA50 두 참조는 별도다. 최종 집계는 1,000회 조건부 bootstrap을 사용했고 감독 프로세스는 exit0으로 종료했다.

최종 종합 보고서 · P1 결과 · P2 결과 · 완료 검증 기록

## 분석 범위

| 자료 | 주분석 세포 | 독립 그룹 | 평가 |
|---|---:|---|---|
| Velmeshev singlet | PFC L2/3·L4·L5/6, 12,608 | ASD 12·control 9 donor | 기존 주 3-fold |
| Perez singlet | 150 DIV L2-3·L4·L5-6, 10,148 | Dup15q 3·control 3 line | 9개 LPO |

원본 전체 singlet 파일은 보존한다. 이번 주분석이 원래 99,634/97,412세포 전체를 분석했다는 뜻은 아니다.
전체 주분석 cohort 발현에 조건부인 transductive 평가이며 평가 진단만 donor/line 단위로 가린다.
두 자료에서 모델은 따로 학습한다. Perez 점수는 Velmeshev 가중치의 고정 전이 성능이 아니다.

## 자원 점검 후 고정한 compact 조건

- 주분석 세포를 모두 유지하고, 자료별 label-free HVG variance와 사전 C4 표적 8개로 정한 512개 gene을 사용한다.
- Graph 계산은 고정 256-cell context로 나눈다. 마지막 context의 filler는 loss·출력에서 제외한다.
- CGCompass는 128 gene(+CLS), hidden 64, GNN 3층·Transformer 2층이다.
- 기타 hidden·latent는 설정에 기록한다. Latent 출발값 32, scGNN GAT hidden 32·2 heads다.
- P2는 donor×유형당 8-cell bag, C3/C4는 그룹×유형당 최대 2 query·대조 20개다.
- 두 파이프라인 모두 3,000 optimizer update·3 seed를 유지한다.

이는 공식 구조·기존 loss를 바탕으로 한 **크기·context 제한 실험**이다.
원논문 전체 모델·대규모 사전학습 성능·완전한 전역 graph 재현으로 부르지 않는다.
이전 LLM 결과와도 입력·분할·교란 recipe를 맞추지 않은 절대 수치를 직접 비교하지 않는다.
ScGNN의 LTMG는 공식 기본 경로의 TRS=0이며 실제 R LTMG를 fit했다고 표시하지 않는다.

## 자산·환경·점검

공식 저장소는 `GNN_pilot/assets/source/`에 있다.
CGCompass의 gene text 벡터·TF/염색체 관계와 scNET의 PPI는 공식 파일에서 가져왔다.
PPI cutoff는 원 코드의 0.5이며 gene/edge/token 선택과 source hash를 보존한다.
전용 환경은 `.envs/gnn/`이고 추가 의존성은 이 환경에만 설치했다.
[정확한 패키지 freeze](../envs/runtime_freeze_20261111.txt)에 재현 정보를 남긴다.

모델별 사전 점검은 실제 짧은 학습·전체 cohort 출력·checkpoint 저장/재로드·cache를 우회한 원본 count 재입력을 포함한다.
Torch/TF 진단 loss와 logit gradient의 수치 일치도 확인했다.
Native scNET은 checkpoint의 frozen PPI를 복원하며 첫 본실험의 Velmeshev 780/Perez 416 edge·3,000 update·no-op 일치를 재확인했다.

## 평가 수정 이력

초기 `shared_supported512_v1`은 CGCompass 입력 밖의 marker/control이 포함될 수 있어 비교용으로 철회했다.
현재는 모든 모델의 marker/control 후보를 공동 지원 128 gene으로 맞춘 **shared_supported128_v2**다.
이미 학습한 가중치는 유지하고 기존 평가 산출물을 archive한 뒤 v2로 다시 평가했다.
Donor ID의 숫자/문자열 불일치로 잘못된 C3 구간이 생길 가능성도 수정했다.
주요 결과 집계는 v2·3,000 updates·평가/C3/C4 표·완료 marker를 모두 확인한다.

## 실행 추적·최종 결과

- 감독 상태
- 초기 실행 계약·source commit: 초기 preflight 상태를 보존한 이력이다. 최종 완료는 위 완료 검증 기록을 기준으로 한다.
- 전체 최종 보고서
- P1 결과: `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/`
- P2 결과: `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261111/`
- PCA50 참조: `Common/reports/gnn_benchmark/pca50/run_20261111/`

주 GNN fit은 P1 24개+P2 144개=168개다. GCN/MLP baseline 84개를 더하면 252개 neural fit이다.
P1의 같은 label-free encoder는 fold 간 공유하고 P2는 각 fold에서 다시 학습한다.
학습 종료만으로 완료를 세지 않고 frozen 평가·C3/C4까지 확인한다.
실패는 로그와 상태를 보존해 수정·재시작한다.

현재 집계 갱신은 프로젝트 루트에서 다음 명령을 사용한다.

```bash
.envs/analysis/bin/python GNN_pilot/scripts/03_reporting/summarize_gnn_benchmarks.py --run-id run_20261111
```

이는 진행 중 학습을 중복 실행하지 않는다.
정식 지도학습 재학습 순열은 미실행이므로 p/q를 만들지 않는다.
Perez의 6개 line·9개 LPO를 독립 환자 반복으로 세지 않으며 형식적인 LPO bootstrap CI를 만들지 않는다.
C3/C4는 입력 민감도이며 실제 perturbation 후 전사체·인과 기전의 정답 검증이 아니다.

## 실행 중 보완·계산 장치

GPU 0·1에 기존 사용자의 프로세스가 있어, 본 작업은 장치별 1개 worker·allocator 5%·자체 사용량 2 GiB 제한으로 실행한다. 다른 프로세스는 변경하지 않는다. CPU native 학습도 병행한다. GPU 학습 뒤 주 평가와 C3/C4는 checkpoint를 CPU로 다시 읽어 얻은 canonical embedding으로 수행한다. GPU↔CPU 수치 차이를 유전자 교란 반응으로 해석하지 않기 위해 GPU embedding 원본·재추출 hash·강제 no-op 오차를 함께 보존한다. 장치가 다른 실행의 벽시계 시간은 구조 자체의 속도 순위로 해석하지 않는다.

P2 scGAE는 Spektral 0.6 GraphAttention 식을 그대로 옮긴 별도 Torch backend를 사용한다. 실제 TF 층의 초기 가중치를 복사하며 출력·공통 loss·입력/가중치 gradient를 양 자료에서 수치 검증했다. P2의 다른 Torch encoder와 같은 AdamW(eps=1e-8)를 쓴다. TF와 dropout 난수·optimizer 궤적이 동일하다고 주장하지 않는다. P1 scGAE는 기존 TF native loss 경로를 유지한다.

2026-11-11 임시 gradient guard wrapper의 출력 경로 오류로 P2 trainer source가 생성 함수로 덮였다. 신규 launch를 일시 중단하고 원본을 기존 SHA `04992b9525d134a0e4eb542385ab25ad33ff4229a92b7b39be7e6670d6b6fafc`로 복원했다. wrapper 출력은 각 run의 `generated_train.py`로 수정하고 원본 덮어쓰기를 거부하는 guard를 추가했다. 실행 중이던 모듈은 메모리에 이미 적재되어 있었다. Perez/P2/CGC/pair_0/seed_20261111 한 실행의 trainer hash에는 생성 함수 SHA가 기록되어 있으며, 원본 함수와 finite-gradient 검사 외 AST가 동일하다는 보충 감사기록을 보존한다. 기존 manifest를 바꿔 이력을 숨기지 않는다. 복구·영향 범위는 감사 기록과 영향 실행 확인을 참고한다.

P2 scGAE 첫 본학습의 attention initializer에서 Python 난수가 빠져 있음을 독립 프로세스 재현 점검으로 발견했다. 진단 평가 전에 해당 부분 실행을 `P2/results/archive/superseded/archived_unseeded_scgae_20261111/`로 옮기고 비교에서 제외했다. 수정 버전은 `tf.keras.utils.set_random_seed`로 Python·NumPy·TF 초기화를 고정하고 실제 시작 encoder 가중치를 `initial_encoder_state.pt`로 보존한다. 양 자료의 독립 프로세스에서 2-update loss·전체 gradient·AdamW state·출력·RNG가 일치함을 확인했다. P1은 이미 이 초기화 설정을 사용했으므로 영향이 없다. 수정·검증 이력을 남겼다.

## scGAE native 전처리 정정

첫 배치의 Velmeshev/P1/scGAE는 12,608개 세포가 정확히 같은 비영 벡터로 출력됐다. 첫 GAT의 ReLU 출력이 모두 0이었고 최종 embedding이 두 번째 GAT의 학습된 bias와 일치했다. 저장·재추출 오류는 아니지만 질환 축은 정의되지 않아 C4는 N/A다. 공식 `normalize(..., scale=True)`의 gene별 중심화·표준화가 초기 구현에 누락된 점을 확인했다.

성능에 맞춘 학습률·update 변경 없이, 공식 기본 전처리 누락을 수정했다. 전체 label-free 주 cohort의 logCP10K512에서 평균·표본 표준편차(ddof=1)를 구하고, 0분산 gene은 scale=1로 처리한다. 이 통계를 저장·고정해 원본과 C3/C4 변경 입력 모두 같은 좌표로 변환한다. 두 파이프라인의 scGAE는 수정 버전으로 다시 학습·평가를 완료했다. 원본 데이터·prepared matrix·다른 모델의 학습은 유지했다.

기존 P1/P2×두 자료의 scGAE 완료 실행 4개는 `GNN_pilot/{P1|P2}/results/archive/superseded/archived_unscaled_scgae_20261111/`에 원파일 hash와 함께 보존하고 주 비교에서 제외한다. 이전 경로·보존 위치·hash 원장을 참고한다. 초기 24-run 독립 감사는 당시 원본의 입력·평가 일치에 관한 역사적 기록이며 수정된 scGAE 주결과의 감사로 대신 쓰지 않는다.

수정된 scGAE는 P1 `scgae_global_zscore_v1`, P2 `spektral_equations_torch_scaled_v2`로 구분한다. 두 파이프라인의 512-gene mean/std는 양 자료에서 완전히 동일하다. 공식 Scanpy 1.9.3 scale 대비 최대 차이는 4.77e-7이며 통계는 안정적인 float64로 계산한다. P1 검증·P2 검증을 보존한다. 수정된 Velmeshev/P1의 첫 실제 3,000-update 출력은 비상수(12,608행 중 서로 다른 벡터12,498개)임을 확인했다. 주평가는 이 수정된 실행의 최종 checkpoint를 사용한다.

## Native optimizer·구현 의미 감사

네 모델 source 감사에서 scNET의 native loss·readout·optimizer와 CGCompass의 네 loss 항을 수치 대조했다. scGNN은 공통 logCP10K 입력·의도한 희소 row-normalization·compact clustering cap/controller를 명시적으로 유지한다. 원 코드의 NumPy matrix 곱 동작이나 EWMA controller를 정확히 복제한 수치 재현으로 부르지 않는다. 이 차이는 원본 source와 수치 fixture에 남겼다.

P1 CGCompass의 초기 범용 optimizer는 공식 preset과 달랐다. 이전 완료 실행 두 개는 `P1/results/archive/superseded/archived_generic_optimizer_cgc_20261111/`에 보존하고 주결과에서 제외한다. 보존 원장과 정정 검증을 참고한다.

수정된 `cgc_official_optimizer_v1`은 Uni-Core 0.0.1 Adam 수식·기본 lr1e-4·warmup500·총 update를 사용하는 .95/300 staircase decay·global norm clip1.0을 따른다. source oracle의 3,000-step parameter·moment·clipping·LR 차이는0이었다. 공식 첫 optimizer step은 lr0이므로 총3,000 step에는 2,999개의 nonzero-LR step이 포함된다. 예산을3,001로 늘리지 않는다. 입력·mask·loss·readout·다른 모델은 변경하지 않는다.

공개 `P1/scripts/train_native.py`, `P2/scripts/train_diagnosis.py`도 수정 backend로 자동 연결해 수동 실행에서 구 버전이 선택되지 않게 했다. 이전 CLI·설정 원본과 검증은 각 correction provenance에 보존한다. 최종 집계는 수정된 scGAE/CGC tag를 확인하며 driver 완료 수와 주결과 채택 수를 구분한다.

## 독립 검증과 불확실성

- P1 36개 완료 실행 독립 검증: main qualification·checkpoint·평가·입력 계약 34,559개 검사 통과.
- P2 최종 독립 검증: 216/216개 실행의 source·sampler·공통 loss·평가 계약 검증을 완료했다. 모델별 증거도 보존한다.

AUROC의 seed SD는 고정된 평가 자료와 분할에서 학습 seed에 따른 변동이다. C3/C4의 seed는 query 추출과 대조 bundle에도 사용하므로 교란 지표의 seed 변동에는 학습과 입력 추출의 변동이 함께 들어 있다. 같은 seed·fold에서는 모델 사이의 query·marker·대조 recipe를 일치시켰다. C3의 실제 대조 bundle 전체 목록을 저장한 것은 아니며, 독립 검증은 저장된 query·marker·결정적 생성 코드와 C4 실제 대조 표를 대조했다. 이 한계와 조건부 bootstrap의 해석은 독립 검증 보고서에 남겼다.

Energy·MMD·Wasserstein은 전체 주 cohort에서 계산한 기술통계다. P2에서는 진단 학습에 사용한 donor도 이 분포에 포함되므로, 학습 후 커진 거리를 heldout 일반화의 증거로 쓰지 않는다. 주 질환 분류 판단에는 donor/line 진단을 가린 fold의 공통 probe 결과를 사용한다. 공통 loss를 맞춰도 유전자 수·prior·context·readout은 다르므로 순위는 이번 구현 조건에서의 후보 선정 근거다.
