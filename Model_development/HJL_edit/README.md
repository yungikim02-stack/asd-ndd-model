# HJL_edit

협업 모델의 `wordvec-disease` v2 세포 모델을 기반으로, 질환–유전자 연결을 유전자 prior와 관계 대조학습에 사용하는 독립 실험 프로젝트다. 원본 코드는 각 버전의 `vendor/`에 복사하고 수정 구현은 `src/`에 둔다. 원본 모델·입력·결과 파일은 변경하지 않는다.

현재 버전은 [v0](v0/README.md)이며, 실행 설정은 [v0_transformer_raw.json](v0/configs/v0_transformer_raw.json)에 있다. 여기서 `v0`는 이 프로젝트의 첫 실험 버전 이름이다.

| 항목 | 현재 v0 설정 |
|---|---|
| 세포 모델 | 협업 v2의 Transformer, `prior=both` |
| 입력 | 원본 73,340세포·96 donor, 고정 유전자 3,000개, 원래 donor 분할 |
| 조건 토큰 | 나이·성별·영역·종·데이터셋 5개 유지 |
| 공동 prior | 고정 LangCell 특징으로 시작하는 유전자 3,000개 + ASD·Dup15q 질환 노드 2개 |
| 그래프 | 기존 GG 관계 + 별도 관계 유형의 질환→유전자·유전자→질환 연결 |
| 학습 손실 | masked RNA 복원 + 세포 유형 분류 + 외부 DG 연결 대조학습 |
| 첫 실행 | Transformer 한 조건, seed 0, 8 epoch, batch size 16 |

새 DG 손실은 실제 외부 연결을 positive로 지정하고 유전자 3,000개 전체를 비교한다. 기존 ASD risk/control 유전자 anchor 손실은 사용하지 않는다. 개인별 진단은 모델 입력 토큰이나 진단 분류 손실로 넣지 않는다.

준비·실행·재개 명령, 연결 수, 손실 정의와 해석 범위는 [v0 README](v0/README.md)에 기록한다. 원본 복사본의 파일별 출처와 SHA-256은 vendor manifest에서 확인할 수 있다.
