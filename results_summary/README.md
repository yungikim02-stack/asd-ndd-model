# 집계 지표

공개 결과표의 단위는 실험 조건·seed·분할이다. 그림의 scVI 비교는 동일한 발현·도너 분할에서 버전별 E1을 동결한 E2 평가를 사용한다.

| 파일 | 평가 |
|---|---|
| [v0 전체 뇌 학습](v0-full-master-seeds.tsv) | 14범주 test · 185 도너 그룹 |
| [v1 질환 prior](v1-disease-prior.tsv) | 텍스트, 실제 연결, 셔플 비교 |
| [v2 질환 memory](v2-disease-memory.tsv) | MLP와 Transformer 비교 |
| [v0–v4 공통 scVI](scvi-v0-v4-seed-summary.tsv) | 93 도너 · validation/test 평균과 표준편차 |
| [공통 scVI 대응 차이](scvi-v0-v4-paired-auroc.tsv) | 대표 seed · v0 대비 test bootstrap 구간 |
| [v3 E1 손실 ablation](v3-e1-loss-ablation.tsv) | 동일 scVI 입력에서 E1 손실 4조건 비교 |
