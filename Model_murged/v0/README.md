# 결합 모델 v0

로컬 v3의 고정 유전자·질환 지식과 협업 모델 모델의 세포 구조 학습을 결합한다. **2026-12-03 사용자 선택에 따라 협업 모델 원본과 같은 scVI 보정 발현을 사용한다.** SysVI 30차원 좌표를 결합하는 실험과 구분한다.

**첫 비교 완료:** 네 조건 × 세 seed, 총 12회. 데이터셋 내부 ASD–Control AUROC는 knowledge 0.593, fusion/fusion_aux 0.524로 이번 v0에서 결합의 이득을 확인하지 못했다. 결과 해석과 선택 checkpoint, 자동 비교 보고서를 참조한다.

검증은 전체 테스트 **58개 통과**, checkpoint·export **12/12 통과**다. 보고서 표기 수정 후 CPU 재평가에서도 원래 성능 수치와 모델 해시가 유지됨을 확인했다. 수정·재검증 기록에 원본과 현재 코드 해시를 함께 기록했다.

## 입력

- 원본: 협업 모델 `corrected_expr.npy`의 **73,340세포 × 3,000유전자**, log1p CP10k 단위, 원본 `genes.txt` 순서.
- 원본 scVI: batch=`dataset`, latent30, ZINB, 109 epoch, 세 데이터셋의 `transform_batch` 결과 평균. 이 모델이 직접 입력받는 값은 latent30이 아니라 3,000유전자 보정 발현이다.
- 분석: 혼합 진단 donor `D_EXAMPLE001`, `D_EXAMPLE002`, `D_EXAMPLE003`를 기존 정책대로 제외한 **69,740세포·93 donor**.
- 분할: **train55 / validation19 / test19 donor**, 각각 **41,638 / 13,126 / 14,976세포**.
- 진단: Control=0, ASD=1, Dup15q=2. 세포 유형: L2/3 IT, L4-5 IT, Pvalb.
- 두 경로 모두 같은 3,000유전자 보정 발현을 사용한다. 이 설정의 knowledge readout은 30,031개 raw 유전자 평균이 아니다.
- 원본 h5ad의 cell ID와 gene ID 순서를 로컬 metadata와 대조한다. 보정 행렬 열 순서는 원본 genes.txt와 graph genes 및 생성 코드로 확인한다.
- 기존 scVI는 원래 96 donor 전체를 본 결과다. 현재 test donor도 upstream 보정에 포함돼 있으며, 새 독립 외부 일반화 검증은 아니다.

실제 경로와 학습량은 [설정](configs/v0_scvi_20261203.json), 데이터 대응·해시는 준비 manifest에 기록한다. 원래의 raw 입력 파일럿은 별도 이름으로 보존하고 공식 scVI 비교에 합치지 않는다.

## 구조

```text
고정 v3 E1의 gene H128 / disease P128
             │
scVI 보정 발현 3,000개 ── 가중 평균(H) ── train 통계 표준화 ── r128 ──┐
             │                                                       │
             └─ H adapter + 연속 발현 MLP                            │
                → 유전자 공유 MLP → mean pooling → z64 ──────────────┤
                                        │                            │
                                복원 / 세포 유형 CE           concat192 → E2 128
                                                                     │
                                                donor×유형×영역 평균 → 모든 질환/Control prototype
```

- E1은 환자 발현·개인 진단을 사용하지 않은 기존 v3 결과를 고정해 재사용한다.
- 구조 경로는 유전자별 `H128 → Linear128 → LayerNorm`, 발현 `1→128→128`, 공유 MLP `128→128→128`, 평균, `128→256→64`다.
- 복원은 `[z64, gene128]→256→1`; 세포 유형 head는 `64→3`이다. 전체 readout이 복원에 들어가지 않도록 했다.
- 결합 head는 `192→128→128`, LayerNorm/GELU/dropout0.1을 사용한다. ASD·Dup15q 고정 지식에는 공통 투영을 학습하고 Control은 별도 prototype을 학습한다.
- 진단·donor·데이터셋 ID·세포 유형 정답을 forward 입력으로 제공하지 않는다. donor/type/region은 bag 집계·표본 추출·평가에 사용한다.
- LangCell과 BioBERT를 동시에 바꾸지 않는다. 첫 v0는 v3 prior를 유지하고 협업 모델의 세포 학습 구조를 가져오는 비교다.

## 네 조건과 학습

| 조건 | 공통 192차원 head 입력 | 구조 보조 손실 |
|---|---|---|
| knowledge | `[r128, 0]` | 진단 단계에서 사용하지 않음 |
| structure | `[0, z64]` | 공통 사전학습만 |
| fusion | `[r128, z64]` | 공통 사전학습만 |
| fusion_aux | `[r128, z64]` | 공동학습에서 복원·세포 유형 CE 추가 |

1. 각 seed마다 구조 경로를 train 세포에서 **1,000 update**, batch32, 15% mask, 복원 MSE+세포 유형 CE로 학습한다. 네 조건이 이 구조 초기값을 공유한다.
2. 구조를 고정하고 각 조건의 분류 head를 **1,000 update** 학습한다.
3. 이어 **300 update**를 수행한다. knowledge는 head만, 나머지는 구조를 작은 학습률로 함께 학습한다. fusion_aux에만 복원0.1+세포 유형 CE0.1을 추가한다.
4. 최종 checkpoint는 전체 적격 validation의 donor/class macro CE가 가장 낮은 상태로 선택한다. Test로 선택하지 않는다.

진단 CE는 클래스별 두 donor를 고르고 bag당 최대8세포를 사용한다. 모든 train donor가 CE 표본 후보에 남는다. SupCon은 같은 유형·영역의 다른 donor로 별도 쌍을 뽑아 가중치0.1로 학습한다. fusion과 fusion_aux는 동일 초기값·진단 표본·진단 dropout 순서를 유지하고, 보조 손실의 난수는 분리한다. 학습은 FP32로 수행한다.

세 seed는 `20261203, 20261204, 20261205`, 총 **12회**다. 첫 v0의 학습 예산이며 과거 2,580-update/SysVI 모델의 점수와 직접 순위를 매기는 실험은 아니다.

## 실행

프로젝트 루트 `/workspace/asd-ndd-model`에서 실행한다.

```bash
# CPU 합성 데이터: 네 조건의 학습·평가·보고서까지 짧게 확인
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --synthetic

# 입력 준비만: 기존 준비본은 identity/hash를 검증해 재사용
.envs/gnn/bin/python Model_murged/v0/scripts/01_prepare.py

# 실제 네 조건 × 세 seed. SSH와 독립된 프로세스, 중복 worker 방지
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --detach

# 현재 단계와 완료 수
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --status

# 완료된 예측과 embedding만 재평가, 추가 학습 없음
.envs/gnn/bin/python Model_murged/v0/scripts/03_evaluate.py

# 검증
.envs/gnn/bin/python -m pytest Model_murged/v0/tests -q -c Model_murged/v0/pytest.ini
```

실제 worker는 GPU0 UUID를 확인하고, 기존의 지정된 SysVI 프로세스와 제한된 메모리로 공존한다. GPU1의 작업을 사용하지 않는다. 메모리 상한은 장치의20%, 외부 점유2GiB 이하·여유16GiB 이상·초기 사용률30% 이하일 때만 시작한다. 지정 PID의 시작 시각·명령 해시도 확인한다. 기존 공용 GPU lock의 내용은 쓰지 않고 flock을 공유하며 파일이 없으면 빈 lock 파일을 만든다. 모델 코드·config·입력이 바뀌면 기존 결과에 이어 학습하지 않고 중단한다.

첫 학습 이후 보고서의 모델 seed/추출 난수 seed 표기와 재평가 완료 상태를 수정했다. 학습 당시 코드와 설정은 `results/hybrid_scvi_20261203/training_source/`에 원본 해시로 보관한다. 이 수정은 모델 가중치나 성능 계산을 바꾸지 않는다. 기존 결과는 `03_evaluate.py`로 다시 평가할 수 있다. 변경된 코드로 새 학습을 할 때에는 config의 name과 output/report/logs 경로에 새 실험 이름을 사용한다.

## 평가·출력

주 비교는 **fusion_aux − knowledge**, 주 지표는 동일 데이터셋 내부 donor ASD–Control AUROC다. Control recall·ASD recall·BA·F1을 함께 확인한다. 3분류 Macro OVR AUROC와 고정 패널의 test→train kNN 순도·정확도는 보조 지표다.

평가는 **그룹 평균 cell embedding → prototype logits → softmax → donor 안 그룹 확률 동일 가중 평균**이다. 단순 세포 확률 평균과 구분한다. 데이터셋 내부 평가는 donor×dataset별 같은 절차를 사용한다. 주 seed의 대응 donor bootstrap에서 같은 donor의 여러 dataset 행을 함께 재추출한다. 세 seed 평균에 대한 CI와 혼합하지 않는다.

| 위치 | 내용 |
|---|---|
| `results/prepared_scvi_20261203/` | 동일 scVI 입력, 표준화 readout, prior, metadata, 대응·해시 manifest |
| `results/hybrid_scvi_20261203/shared_structure/` | seed별 공통 구조 사전학습과 임베딩 cache |
| `results/hybrid_scvi_20261203/<arm>/seed_<seed>/` | 최종/재개 checkpoint, 학습 기록, 세포 표현, 정확한 donor 예측 |
| `reports/hybrid_scvi_20261203/` | 조건별 지표·CI·그림·비교 보고서·완료 검증 |
| `logs/hybrid_scvi_20261203/workflow.log` | 독립 worker의 실행 로그 |

기존 test cohort를 재사용한 탐색적 비교다. 낮은 정상군 recall, 출처–진단 연관, 적은 Dup15q test donor와 upstream scVI의 transductive 범위를 함께 해석한다.
