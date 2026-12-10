<!-- p2-full-followup-20261112-current -->
> **P2 전체 자료 재분석과 후속 검증 완료.** Velmeshev는 ACC·PFC 전체 99,634세포·31 donor·17유형, Perez는 50·100·150 DIV 전체 97,412세포·6 line·11유형을 표현에 보존했다. 표적 발현 방향·질환 marker와 signed perturbation·표현 분해·사전 검정/BH-FDR 결과와 그림을 갱신했다. Velmeshev 보고서 · Perez 보고서 · 독립 검증.

# P2 · Perez 전체 DIV 설계·실행 기록

이 문서는 **2026-11-12의 첫 Perez 전체 DIV 확장 단계**를 기록한다. 이후 Velmeshev 전체 ACC/PFC와 네 후속 분석까지 범위가 확장되었다. 아래 Perez의 데이터·학습 계약은 유지하며, 전체 작업 범위와 최종 게시 조건은 [전체 P2 고정 설계](p2_full_followup_20261112.md)와 현재 P2 안내를 따른다.

서버: **d6** · 실행: **`run_20261112_perez_all_div`**  
목적: 기존 LLM 분석과 동일한 Perez 원본 세포 범위를 사용해 GNN 구조를 비교한다.

당초 요청은 Perez 전체 DIV 확장이었다. 현재는 **Perez 97,412세포와 Velmeshev 99,634세포를 모두 사용하는 전체 P2**로 확대되었다. P1과 이전 subset 수치·가중치·임베딩은 보존한다. 두 자료의 필수 평가·후속 분석·독립 검증을 마친 뒤 공통 감독기가 주보고서와 UMAP을 갱신한다.

## 데이터와 평가 단위

| 항목 | 이번 실행 |
|---|---|
| 입력 | `/workspace/asd-ndd-model/Common/data/processed/perez2025_organoid_singlets.h5ad` |
| 세포 | **원본 singlet 97,412개 모두**, 원래 cell ID와 annotation 유지 |
| 배양 시점 | **50 DIV 21,037개 · 100 DIV 45,275개 · 150 DIV 31,100개** |
| 세포 유형 | 원래 11개를 임베딩·시각화에 유지 |
| 질환 평가 유형 | 6개 line 모두에서 유형별 최소 20세포를 만족하는 **10개**; AST는 질환 평가에서 제외하고 이유·세포 수를 표에 기록 |
| 독립 그룹 | control 3개·Dup15q 3개 iPSC line; 서로 다른 사람 6명인지는 확인되지 않음 |
| 분할 | control·Dup15q line을 하나씩 제외하는 **9개 leave-pair-out** |
| DIV와 분할 | 같은 line의 50·100·150 DIV는 항상 같은 학습·평가 그룹에 둠 |

주 AUROC는 전체 DIV의 세포를 line×cell type별로 평균한 표현에서 계산한다. 이는 이전 LLM의 native pooled-DIV 평가와 같은 세포 집계 범위다. 유형별 fold 평균 → 적격 10개 유형 동일 가중 평균 → 학습 seed 평균 순서로 집계한다. 별도로 DIV별 적격 유형의 점수를 표시하고, 지원되지 않는 유형·시점은 NA와 이유를 남긴다. 배양 시점별 분석은 전체 DIV로 학습한 같은 encoder에 대한 층별 평가이며, DIV마다 별도 학습한 모델로 부르지 않는다.

입력 범위를 맞춰도 LLM과 GNN의 모델별 유전자 지원·입력 변환·학습 목표까지 동일해지는 것은 아니다. 전체 label-free 발현을 전처리·그래프에 사용하는 transductive diagnosis-label holdout이라는 해석 범위도 유지한다.

## 모델과 학습

| 조건 | 사용 구조 |
|---|---|
| scNET | 세포 그래프와 유전자 PPI의 상호 메시지 전달, cell encoder |
| scGNN 2.0 | Feature encoder → 다중 head GAT; 반복 EM·graph 갱신 제외 |
| scGAE | 표준화 발현 → 공식 attention 수식의 검증된 Torch encoder |
| CGCompass | 유전자 ID·발현 bin·고정 text 특징 → gene GNN → Transformer → CLS |
| GCN baseline | 단순 2층 cell-graph GCN |
| MLP baseline | 그래프 없이 발현을 학습하는 MLP |
| PCA50 reference | 전체 cohort의 같은 512-gene 입력으로 만든 고정 50차원 참조 |

학습형 6개 조건은 fold마다 무작위 초기화하고 **BCE + logit margin ranking**으로 encoder와 진단 head를 함께 학습한다. 모든 훈련 line×적격 10개 유형에서 update마다 최대 8개 세포를 뽑고 donor·조건·유형 가중치를 고정한다. AdamW lr=1e-4·weight decay=1e-4·eps=1e-8, ranking λ=1·margin=1, **3,000 update × 3개 seed × 9개 분할 × 6개 모델 = 162회 학습**이다. PCA50은 별도 고정 참조다.

유전자 입력은 기존 GNN 크기를 유지하되 전체 cohort에서 label-free로 다시 준비한다. scNET·scGNN·scGAE·GCN·MLP는 512 gene·32차원, CGCompass는 128 gene+CLS·64차원이다. Cell graph는 PCA15·k25의 고정 256-cell context를 사용한다. 메모리를 줄이기 위해 loss에 필요한 context를 나눠 처리하고, 해당 context 안의 이웃·연결은 유지한다. 평가·C3/C4에는 최종 가중치의 CPU canonical embedding을 사용한다.

## 생성할 결과

- 진단 AUROC·balanced accuracy, QC-only·batch-only 대조, pooled/DIV별 유형 결과.
- Cross-line kNN 순도(k=10·30·50), batch ASW, 분포 거리·질환 축 안정성.
- C3 marker 양성 대조와 C4 단일 유전자 입력 교란: 공동 지원 128 gene, query 최대 2개·RNA 변경량을 맞춘 대조 20개, 고정 library와 재계산 정규화.
- 같은 97,412개 세포를 사용한 7개 모델 UMAP: cell type·진단·DIV 색상, 평가 line만 표시한 보조 패널.
- 추가 분석 1: 조건 내 세포 유형 보존. 추가 분석 2: 공변량에 임베딩을 추가한 질환 예측 변화.

PCA·모델별 완료 기록과 출력 hash를 확인하고, 전체 P2 감독기의 두 자료·후속 분석 완료 및 독립 검증 조건을 통과한 뒤 주보고서에 반영한다. 실행 중인 결과를 완료한 것처럼 표시하지 않는다. Perez의 6개 line과 반복되는 9개 LPO를 독립 표본 18명 또는 독립 9쌍으로 세지 않는다. C3/C4는 입력 민감도 실험이며 실제 교란의 생물학적 정답 검증이 아니다.

## 경로

| 용도 | 절대경로 |
|---|---|
| 설정 | `/workspace/asd-ndd-model/GNN_pilot/P2/configs/p2_perez_full_all_div_v1.yaml` |
| 준비 데이터 | `/workspace/asd-ndd-model/Common/data/metadata/gnn_benchmark_perez_full_v1/perez/` |
| 새 모델 결과 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_perez_all_div/` |
| Perez 보조 평가 1·2 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/perez_all_div_20261112/` |
| 네 후속 분석 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/perez/` |
| 진행 상태 | `/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/status.json` |
| 감독 로그 | `/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/supervisor.log` |
| 변경·검증 이력 | `/workspace/asd-ndd-model/Common/provenance/p2_perez_full_20261112/` |

로컬 `/data1`의 저장 공간이 부족해 새 준비 데이터·결과의 실제 저장소는 **`/inputs/research-storage/p2_perez_all_div_20261112/`**를 사용한다. 위 프로젝트 경로는 해당 저장소를 가리키는 심볼릭 링크다. 원본 H5AD와 이전 결과는 이동하거나 삭제하지 않는다.

## 접속 종료와 재개

`asd-ndd-p2-perez-full.service`라는 systemd 사용자 서비스가 준비 완료·사전 검증을 확인한 뒤 학습 → 평가 → 보고서·그림 갱신을 수행한다. `Linger=yes`를 설정했으므로 SSH·VS Code 접속이 종료되어도 사용자 서비스가 유지된다. 현재 GPU 초기화 장애에는 **CPU fallback·2 threads**를 사용하고 GPU1의 실제 초기화를 주기적으로 점검한다. GPU0과 다른 사용자 작업은 변경하지 않는다. 장치·CPU 병렬 수·메모리 제한은 진행 폴더의 `resources.json`에 기록한다. 두 자료의 후속 분석과 최종 게시는 `asd-ndd-p2-full-followup.service`가 맡으며, 새 Velmeshev 학습은 4 threads·보조 작업은 기본 2 threads다.

학습은 주기적으로 가중치·optimizer·샘플러와 난수 상태를 원자적으로 저장한다. 감독 프로세스가 재시작하면 이미 완료된 작업을 건너뛰고, 이 실행의 정확한 출력 경로에 연결된 살아 있는 자식만 인계받는다. 장애 후 재개 시 메모리·로그·완료 기록을 점검한다. 서버 재부팅 시에도 서비스를 다시 시작하도록 등록했다.

상태 확인:

```bash
systemctl --user status asd-ndd-p2-perez-full.service
cat '/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/status.json'
tail -f '/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/supervisor.log'
```

수동 재개:

```bash
systemctl --user restart asd-ndd-p2-perez-full.service
```

체크포인트 재개와 감독 서비스의 실행은 수치·입력 검증을 통과한 코드에 한해서 진행한다. 저장 장치 고장이나 파일 변경은 별도 복구가 필요하며, `status.json`의 완료 상태로 최종 성공을 확인한다.
