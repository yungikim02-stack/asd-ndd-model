#!/usr/bin/env python3
"""Finish the saved-prediction and geometry comparison after all fifteen fits.

This CPU-only follower is deliberately separate from the frozen training code.
It can survive an SSH disconnect and never changes original data or models.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME = 'text_encoder_controls_20261130'
ARMS = ('biobert', 'langcell', 'word2vec', 'no_text_random', 'no_text_constant')
LABELS = {'biobert': 'BioBERT', 'langcell': 'LangCell text', 'word2vec': 'Word2Vec', 'no_text_random': 'No text random', 'no_text_constant': 'No text constant'}


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(frame, columns=None, limit=None):
    if columns is not None:
        frame = frame.loc[:, columns]
    if limit is not None:
        frame = frame.head(limit)
    def cell(value):
        if pd.isna(value):
            return 'NA'
        if isinstance(value, (float, np.floating)):
            return f'{value:.4f}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    header = '| ' + ' | '.join(map(str, frame.columns)) + ' |'
    rule = '| ' + ' | '.join('---' for _ in frame.columns) + ' |'
    return '\n'.join([header, rule, *['| ' + ' | '.join(cell(v) for v in row) + ' |'
                                     for row in frame.itertuples(index=False, name=None)]])


def render_report(root=ROOT):
    root = Path(root).resolve()
    output = root / 'results' / NAME
    report = root / 'reports' / NAME
    settings = read(root / 'configs' / f'{NAME}.json')
    training = read(output / 'training_manifest.json')
    if training.get('complete') is not True or training.get('runs_completed') != 15:
        raise ValueError('all fifteen training runs are required before reporting')
    metrics_manifest = read(report / 'metrics_manifest.json')
    scores = read(report / 'score_comparison_manifest.json')
    geometry = read(output / 'comparison/geometry_manifest.json')
    if not metrics_manifest.get('complete') or not geometry.get('complete') or not scores.get('complete'):
        raise ValueError('complete metrics and geometry manifests are required')
    if (scores.get('execution_binding') != training.get('execution_binding')
            or metrics_manifest.get('execution_binding') != training.get('execution_binding')
            or scores.get('runs_completed') != 15 or scores.get('arms') != list(ARMS)):
        raise ValueError('saved score comparisons are not bound to the completed five-condition training')
    for name, expected in scores.get('output_files_sha256', {}).items():
        if sha(report / name) != expected:
            raise ValueError(f'score comparison output changed: {name}')
    rows = pd.read_csv(report / 'text_encoder_metrics.tsv', sep='\t')
    if set(rows.variant) != set(ARMS) or len(rows) != 15 or not rows.updates.eq(2580).all():
        raise ValueError('unexpected encoder coverage, seed count or learning budget')
    knn = pd.read_csv(output / 'comparison/knn_summary.tsv', sep='\t')
    strict = knn.loc[(knn.representation == 'E2') & (knn.scope == 'test_query_train_reference') & (knn.k == 30)]
    if len(strict) != 5:
        raise ValueError('strict held-out kNN result required for every arm')
    mean = rows.groupby('variant')[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].mean()
    std = rows.groupby('variant')[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].std()
    table = []
    for arm in ARMS:
        record = {'Encoder': LABELS[arm]}
        for key, label in [('balanced_accuracy', 'BA'), ('macro_f1', 'Macro F1'), ('macro_OVR_AUROC', 'Macro OVR AUROC'), ('control_recall', 'Control recall')]:
            record[label] = f'{mean.loc[arm, key]:.3f} ± {std.loc[arm, key]:.3f}'
        record['kNN purity k=30'] = float(strict.set_index('arm').loc[arm, 'cell_type_donor_macro_cell_type_purity'])
        table.append(record)
    auc_winner = str(mean.macro_OVR_AUROC.idxmax())
    ba_winner = str(mean.balanced_accuracy.idxmax())
    knn_winner = str(strict.set_index('arm').cell_type_donor_macro_cell_type_purity.idxmax())
    headline = (f'평균 macro OVR AUROC는 **{LABELS[auc_winner]}**, balanced accuracy는 **{LABELS[ba_winner]}**, '
                f'held-out kNN 순도는 **{LABELS[knn_winner]}**가 가장 높았다.')
    control_sentence = ('15회 학습 모두 대조군 recall이 0이었다. Encoder 교체만으로 정상 대조군 분류 문제는 해결되지 않았다.'
                        if rows.control_recall.eq(0).all() else
                        '다섯 조건 모두 대조군 recall이 낮아, encoder 교체만으로 정상 대조군 분류 문제가 해결됐다고 볼 수 없다.'
                        if mean.control_recall.max() < .2 else
                        '대조군 recall은 전체 AUROC와 함께 확인한다. 높은 OVR AUROC가 모든 진단을 안정적으로 맞힌다는 뜻은 아니다.')
    coverage = read(root / 'assets/text_encoder_ablation_20261130/word2vec/native_cache/feature_metadata.json').get('coverage', {})
    word_diagnostic = read(output / 'comparison/word2vec_coverage_diagnostic.json')
    if word_diagnostic.get('complete') is not True or word_diagnostic.get('native_shape') != [78414, 200]:
        raise ValueError('complete actual Word2Vec vocabulary/feature audit is required')
    coverage_rows = []
    for key, label in [('all_genes', '전체 유전자'), ('functional_description', '기능 설명 있음'), ('identifier_only', '이름·ID만 있음')]:
        value = coverage.get(key, {})
        coverage_rows.append({'입력 구분': label, '유전자 수': value.get('gene_count'),
            '단어 출현 매칭 비율': value.get('token_coverage'),
            '고유 단어 매칭 비율': value.get('unique_token_coverage'),
            '전체 OOV 유전자': value.get('all_oov_gene_count')})
    provenance = {}
    for arm in ARMS:
        provenance[arm] = read(root / 'assets' / NAME / arm / 'harmonized_features_manifest.json')
        if provenance[arm].get('genes') != 78414 or not provenance[arm].get('row_L2_normalization'):
            raise ValueError('all-gene harmonized features were not validated')
    environment = read(report / 'environment.json')
    primary = rows.loc[rows.seed == settings['primary_seed']].copy()
    primary['variant'] = primary.variant.map(LABELS)
    primary = primary.rename(columns={'variant': 'Encoder', 'selected_update': '선택 update',
        'balanced_accuracy': 'BA', 'macro_f1': 'Macro F1', 'macro_OVR_AUROC': 'Macro OVR AUROC', 'control_recall': 'Control recall'})
    strict_table = strict[['arm', 'query_cells', 'evaluated_query_cells', 'evaluated_donors',
        'cell_mean_cell_type_purity', 'donor_macro_cell_type_purity', 'cell_type_donor_macro_cell_type_purity']].copy()
    strict_table.arm = strict_table.arm.map(LABELS)
    strict_table = strict_table.rename(columns={'arm': 'Encoder', 'query_cells': 'Query 세포',
        'evaluated_query_cells': '평가 세포', 'evaluated_donors': '평가 donor', 'cell_mean_cell_type_purity': 'Cell mean',
        'donor_macro_cell_type_purity': 'Donor macro', 'cell_type_donor_macro_cell_type_purity': 'Type/donor macro'})
    paired_path = report / 'paired_correctness_tests.tsv'
    paired = pd.read_csv(paired_path, sep='\t')
    paired_table = paired[['variant', 'baseline_only_correct', 'candidate_only_correct',
        'candidate_minus_baseline_accuracy', 'p_exact_McNemar', 'q_BH_four_BioBERT_contrasts']].copy()
    paired_table.variant = paired_table.variant.map(LABELS)
    paired_table.columns = ['비교 조건', 'BioBERT만 정답', '비교 조건만 정답', '정답률 차이', 'Exact p', 'BH q']
    bootstrap = pd.read_csv(report / 'paired_donor_bootstrap.tsv', sep='\t')
    auc_intervals = bootstrap.loc[(bootstrap.endpoint == 'overall') & (bootstrap.metric == 'macro_OVR_AUROC')]
    auc_table = pd.DataFrame([{'비교 조건': LABELS[row.variant], 'AUROC 차이': row.difference,
        '개별 95% bootstrap 구간': f'[{row.ci_lower_95:+.4f}, {row.ci_upper_95:+.4f}]'}
        for row in auc_intervals.itertuples(index=False)])
    constant_q = float(paired.set_index('variant').loc['no_text_constant', 'q_BH_four_BioBERT_contrasts'])
    conclusions = ['- ' + headline + ' 지표에 따라 순위가 달라, 모든 목적에서 우세한 encoder 하나를 고를 근거는 부족하다.',
        '- LangCell·Word2Vec의 primary AUROC 차이 구간은 0을 포함한다. BioBERT보다 AUROC가 개선됐다는 근거는 확인하지 못했다.',
        '- Random 조건의 BA·Macro F1도 텍스트 encoder와 비슷한 범위였다. 분류 지표만으로 문헌 의미 정보가 반드시 필요하다고 결론내릴 수 없다.',
        f'- Constant 조건은 BioBERT보다 정답률이 낮았다(BH q={constant_q:.4f}). 유전자별 특징을 제거했을 때의 저하를 보여주지만, random 특징도 경쟁력 있었으므로 기능 설명 자체의 필수성을 입증하지는 않는다.',
        '- 최종 E2의 held-out cell type 순도는 텍스트 encoder 3종이 0.502–0.522, 텍스트 없는 조건이 0.256–0.260이었다. 이번 패널에서는 텍스트 특징이 세포 유형의 이웃 구조를 더 잘 보존했지만, kNN 차이의 정식 검정은 수행하지 않았다.',
        '- ' + control_sentence,
        '- 3개 seed는 같은 donor 분할을 공유하는 초기값 반복이다. 표의 ±는 seed 표준편차이며 donor 신뢰구간이 아니다.',
        '- 이번 결과는 기존 test를 확인한 뒤 수행한 encoder 교체 실험이다. 새로운 독립 cohort에서 확인한 결과로 해석하지 않는다.']
    report_text = f'''# 질환분류 모델의 text encoder 교체와 텍스트 제거 비교

완료: {now()} · 학습 서버 · 학습 물리 GPU0 NVIDIA RTX 3090 · 후속 비교 CPU

실행 환경은 Python {environment['python'].split()[0]}, PyTorch {environment['packages']['torch']}, transformers {environment['packages']['transformers']}, NumPy {environment['packages']['numpy']}다. 전체 버전은 [환경 기록](environment.json)에 있다.

{headline} {control_sentence}

## 1. 비교 범위와 공통 조건

BioBERT 대신 LangCell의 **text encoder**와 PubMed 사전학습 **classic Word2Vec**을 사용했다. 유전자 설명을 벡터로 바꾸는 부분을 교체하고, MAP-KG 그래프·E1 GNN·E2 MLP·분류기·donor 분할·학습 횟수는 유지했다. 기존 LLM 파일럿의 LangCell cell encoder 결과와는 별도 실험이다. 추가한 random 조건은 유전자별 구분은 가능하지만 문헌 의미가 없고, constant 조건은 입력 특징에 유전자별 구분도 없다. 두 조건 모두 그래프와 세포 발현 정보는 유지하므로 모델 전체가 무정보인 조건은 아니다.

| 항목 | 공통 조건 |
|---|---|
| 입력 | 최종 통합 singlet 20,610,023세포 × 78,414유전자 |
| 진단 감독학습 적격 | 12,856,748세포; train·validation·test 포함 |
| Donor 분할 | Train 1,271 / validation 364 / test 185 canonical/source donor 그룹 |
| Gene graph | 기존 MAP-KG 183,441개 무방향 고유 edge; 고립 유전자도 유지 |
| Gene text | 같은 nodes.tsv의 같은 순서와 설명; 기능 설명 20,044개, 이름·ID 입력 58,370개 |
| Text encoder | 고정; 환자 데이터로 추가 학습하지 않음 |
| E1 | 2층 128차원 GNN, seed 20261126, 각 조건 1,000 update |
| 세포 표현 | 전체 유전자의 logCP10K 가중 평균; 각 조건 전체 세포의 128차원 readout 저장 |
| 표준화 | Train donor만 사용, donor·type·region을 균등 가중 |
| E2 학습 | 같은 128차원 MLP, CE + 0.1 × donor SupCon |
| 반복 | 5조건 × 3 seed = 15회; 각각 2,580 update |
| Checkpoint | 258 update마다 validation; validation macro donor/class CE 최저값 선택 |
| 평가 단위 | 원래 분할의 test donor 그룹; donor 내 type×region별 확률을 동등 평균 |

BioBERT·LangCell·Word2Vec의 E1은 범위 확장 전에 같은 조건으로 완료한 1,000 update checkpoint를 검증해 그대로 채택했다. 입력 특징·유전자 순서·그래프·가중치·학습 설정과 원 파일 해시를 확인했으며 추가로 1,000회를 중복 학습하지 않았다. 두 text 없는 조건은 같은 1,000 update를 새로 수행했다. 전체 세포를 readout과 primary E2 embedding으로 저장했다. E2 학습은 기존과 같이 train donor bag당 최대 32세포를 반복 추출한다. 모든 train 세포가 학습에 한 번 이상 사용됐다는 뜻은 아니다.

## 2. Encoder별 입력과 표현

| Encoder | 사용 자산·방법 | 고유 차원 | 공통 입력 처리 |
|---|---|---:|---|
| BioBERT | dmis-lab/biobert-base-cased-v1.2; 기존 attention-mask mean pooling | 768 | Row L2 |
| LangCell text | 공식 text BERT의 CLS → 사전학습 text projection → L2 | 256 | 뒤에 0을 붙여 768차원, Row L2 |
| Word2Vec | Pyysalo PubMed skip-gram; 매칭된 단어 벡터의 출현 횟수 가중 평균 | 200 | 뒤에 0을 붙여 768차원, Row L2 |
| No text random | 고정 seed의 유전자별 무작위 특징; 문헌·단어 벡터 미사용 | 768 | Row L2 |
| No text constant | 모든 유전자에 같은 상수 단위 벡터; 문헌·유전자별 특징 구분 미사용 | 768 | Row L2 |

Zero-padding은 원 벡터의 거리·내적을 보존하며 정보를 추가하지 않는다. 입력 tensor 폭과 후속 구현을 맞춘 것이며, 세 encoder의 정보량·유효 차원·사전학습 자료가 같아지는 것은 아니다. 모든 조건에 L2 정규화를 적용했으므로 **BioBERT도 E1·E2를 새로 학습**했다. 원래 v0 수치를 이 실험의 BioBERT 값으로 대체하지 않는다.

설명 원문은 같지만 tokenizer와 pooling은 각 모델의 표현 방식을 사용했다. BioBERT·LangCell은 최대 256 subword token, Word2Vec은 설명 전체의 매칭 단어를 사용한다. LangCell의 text encoder는 원래 세포 의미와 정렬하도록 학습된 encoder를 유전자 기능 설명에 적용한 것이다. 이 비교는 encoder 패키지의 교체 효과이며 사전학습 corpus나 pooling 하나의 효과를 분리한 실험은 아니다.

Word2Vec은 FastText BioWordVec을 사용하지 않았다. 전체 2,351,706 단어의 원래 PubMed checkpoint를 확인하고 필요한 단어를 읽었다. 모든 단어가 OOV인 설명은 동일한 사전학습 단어 `gene` 벡터를 사용하며, 유전자를 삭제하거나 임의의 gene별 random 벡터를 추가하지 않았다. 이름·ID만 있는 유전자의 설명 차별성은 아래 coverage와 함께 해석한다.

{markdown_table(pd.DataFrame(coverage_rows))}

매칭 단어에는 `Gene`, `Symbol` 같은 공통 단어도 포함된다. 단어 매칭 비율이 높다는 것이 각 유전자 이름·ID의 의미가 구별된다는 뜻은 아니다. 유전자별 매칭·OOV 원표는 `word2vec/native_cache`에 보존했다.

실제 Word2Vec 입력에서 이름·ID만 있는 {word_diagnostic['identifier_only_genes']:,}개 유전자는 서로 다른 벡터가 {word_diagnostic['identifier_only_distinct_native_vectors']:,}개뿐이었다. 가장 큰 동일 벡터 그룹에는 {word_diagnostic['identifier_only_largest_identical_vector_group']:,}개 유전자가 포함됐다. 따라서 이 조건은 단어 사전이 유전자 ID를 구분하지 못한 영향도 포함한다. 이후 GNN에서 이웃 정보로 일부 표현이 달라질 수 있으므로, 이 수치는 GNN 이전의 native text 특징에 대한 값이다.

원출처: [BioBERT](https://huggingface.co/dmis-lab/biobert-base-cased-v1.2), [LangCell 공식 코드](https://github.com/PharMolix/LangCell), [Word2Vec 원저자 자료](https://bio.nlplab.org/), [동일 Word2Vec checkpoint 배포](https://zenodo.org/records/5139998).

## 3. 질환 분류 결과

{markdown_table(pd.DataFrame(table))}

분류 지표는 3 seed 평균 ± 표준편차다. kNN은 primary seed 20261126의 test query·train reference 결과이며, 유형별 donor 평균을 구한 뒤 유형을 동등 가중했다.

![세 text encoder와 텍스트 제거 대조군의 분류 성능](figures/text_encoder_metric_comparison.png)

막대는 사전에 지정한 primary seed 20261126의 값이고, 점은 세 seed 각각의 값이다. 위 표는 세 seed의 평균 ± 표준편차이므로 막대 높이·순위가 표와 다를 수 있다. Macro OVR AUROC는 각 진단과 나머지 13개 진단의 순위 구분을 평균한 값이다. BA는 진단별 recall의 평균으로, 전체 donor 정답률과 다르다.

Primary seed는 test 성능으로 선택하지 않고 사전에 지정했다.

{markdown_table(primary, ['Encoder', '선택 update', 'BA', 'Macro F1', 'Macro OVR AUROC', 'Control recall'])}

![Primary seed 진단별 confusion matrix](figures/primary_confusion_matrices.png)

진단별 오분류와 Control recall을 함께 읽는다. 높은 AUROC만으로 정상 대조군을 안정적으로 분류한다고 판단하지 않는다.

## 4. 질환별 대조군 구분

![질환별 대조군 AUROC](figures/disease_control_seed_mean_auc.png)

원래 14분류 모델의 test 확률에서 질환군과 Control만 남겨 `P(질환)/(P(질환)+P(Control))`의 AUROC를 계산했다. 각 질환별로 새 2분류 모델을 학습하거나 test threshold를 조정하지 않았다. 희소 진단의 test donor는 2–4개이므로 지표 변동이 크다. 전체 seed별 값은 [원표](disease_vs_control_auc.tsv)에 있다.

## 5. 세포 유형 보존과 embedding

동일한 **16,000개 고유 세포 패널**에서 4,000개의 query를 사용했다. Query는 reference의 부분집합이며 같은 donor의 모든 후보를 제외해 자기 자신도 이웃으로 선택되지 않는다. 주 held-out 비교는 test query {geometry['test_query_cells']:,}개와 train reference {geometry['train_reference_cells']:,}개다. 전체 세포쌍의 평가값은 아니다.

{markdown_table(strict_table)}

![세포 유형 kNN 순도](figures/knn_cell_type_purity.png)

k=30 cosine 이웃 중 같은 broad cell type의 비율이다. k=10·50과 전체 query·전체 reference 조건도 원표에 보존했다. 높은 순도는 세포 유형 보존을 의미하며, 질환 구분 성능은 위 분류 지표로 별도 확인한다. 표현이 한 점이나 같은 cosine 방향으로 붕괴한 경우에는 임의의 동률 이웃을 순도로 보고하지 않고 NA로 남겼다.

그림의 실선은 donor를 동등 가중한 값, 점선은 유형 안에서 donor 평균을 낸 뒤 유형을 동등 가중한 값이다. 본문의 주 비교는 오른쪽 아래 E2 패널의 k=30 점선이다. E1에서 E2로의 변화에는 train 표준화와 학습된 MLP가 함께 포함되므로, 특정 loss만의 효과로 해석하지 않는다.

![E1 embedding 비교](figures/umap_E1_five_conditions.png)

![E2 embedding 비교](figures/umap_E2_five_conditions.png)

UMAP은 같은 16,000개 세포에 대해 조건별로 독립 적합했다. 위 행은 cell type, 아래 행은 진단이다. 서로 다른 패널의 좌표·회전·군집 간 거리 숫자를 직접 비교하지 않는다. Train·validation·test를 포함한 기술적 시각화이며 held-out 성능의 근거로 사용하지 않는다.

## 6. 같은 donor에서의 차이와 불확실성

![BioBERT 대비 paired donor bootstrap 차이](figures/paired_bootstrap_differences.png)

Primary seed에서 같은 test donor의 예측을 맞춰 비교했다. 진단별 donor 수를 유지한 1,999회 재추출에서 두 조건에 같은 donor 가중치를 사용했다. 구간은 고정된 모델과 현재 test cohort에 조건부인 bootstrap 구간이며, 새로운 연구에서의 재현성을 보장하지 않는다. 통합 자료의 donor ID가 다른 연구의 실제 동일인을 완전히 구분한다는 외부 검증도 없다.

AUROC 차이는 비교 조건에서 BioBERT를 뺀 값이며, 아래 구간은 primary seed의 결과다.

{markdown_table(auc_table)}

LangCell·Word2Vec의 구간은 0을 포함했다. Random·constant 조건의 구간은 음수였지만, 개별 구간에 대한 다중비교 보정이나 별도 독립 cohort 검증은 하지 않았다.

{markdown_table(paired_table)}

정답/오답의 paired 검정은 exact McNemar/binomial이고, BioBERT 대비 4개 대조에 BH 보정을 적용했다. 이 p값은 AUROC 차이의 검정이 아니다. AUROC 차이는 paired bootstrap 구간으로 보고한다.

각 bootstrap 구간은 개별 95% 구간이며 여러 지표에 대한 동시 신뢰구간 보정은 적용하지 않았다.

## 7. 결론과 해석 범위

{chr(10).join(conclusions)}
- 그래프·loss·donor 분할을 유지했지만 tokenizer·pooling·사전학습 corpus와 고유 차원은 encoder별로 다르다. 성능 차이를 특정 요소 하나의 효과로 확정하지 않는다.
- 기존 통합 자료는 출처와 진단의 연관성이 크다. Encoder 선택 후에는 같은 연구 내 질환/대조군 비교와 연구 단위 외부 검증으로 개선이 유지되는지 확인해야 한다.

## 8. 실행 위치와 재현

- 설정: `{root / 'configs' / (NAME + '.json')}`
- 원래 데이터·split: `{root / 'results/prepared_20261126'}`
- Encoder 자산·coverage: `{root / 'assets' / NAME}`
- E1·readout·15개 학습 결과: `{output}`
- kNN·UMAP 원표: `{output / 'comparison'}`
- 보고서·비교 표·PNG/PDF: `{report}`
- 로그: `{root / 'logs' / NAME}`

```bash
cd '{root}'
{root.parents[1] / '.envs/gnn/bin/python'} scripts/run_text_encoder_controls.py --config configs/{NAME}.json --stage all --detach
{root.parents[1] / '.envs/gnn/bin/python'} scripts/finish_text_encoder_controls.py --watch --detach
```

완료된 단계는 입력·checkpoint·계산 구간의 검증 후 재사용한다. 원래 v0 모델, 원 count, donor split은 덮어쓰지 않았다. 전체 셀 수와 count 합 일치는 readout manifest에, 학습 횟수·선택 checkpoint·예측 파일의 검증은 각 run manifest에 기록했다.
'''
    report.mkdir(parents=True, exist_ok=True)
    path = report / 'report.md'
    temporary = path.with_suffix('.partial.md'); temporary.write_text(report_text); temporary.replace(path)
    required = ['text_encoder_metric_comparison', 'primary_confusion_matrices', 'disease_control_seed_mean_auc',
                'paired_bootstrap_differences', 'knn_cell_type_purity', 'umap_E1_five_conditions', 'umap_E2_five_conditions']
    for stem in required:
        for suffix in ('.png', '.pdf'):
            artifact = report / 'figures' / (stem + suffix)
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise ValueError(f'missing comparison figure: {artifact}')
    result = {'complete': True, 'completed_KST': now(), 'report': str(path), 'report_sha256': sha(path),
        'arms': list(ARMS), 'training_runs': 15, 'all_genes': 78414, 'all_cells': 20610023,
        'mean_macro_AUROC_winner': auc_winner, 'mean_BA_winner': ba_winner, 'primary_strict_knn_winner': knn_winner,
        'training_manifest_sha256': sha(output / 'training_manifest.json'), 'geometry_manifest_sha256': sha(output / 'comparison/geometry_manifest.json'),
        'metrics_manifest_sha256': sha(report / 'metrics_manifest.json'), 'code_sha256': sha(__file__)}
    result['score_comparison_manifest_sha256'] = sha(report / 'score_comparison_manifest.json')
    save(report / 'final_verification.json', result)
    readme = root / 'README.md'
    start = '<!-- text_encoder_ablation_20261130:start -->'
    end = '<!-- text_encoder_ablation_20261130:end -->'
    text = readme.read_text()
    if start in text and end in text:
        left, tail = text.split(start, 1)
        _, right = tail.split(end, 1)
        block = (f'\n**{now()} Text encoder 3종·텍스트 제거 대조군 2종 비교 완료:** '
                 '전체 78,414유전자·20,610,023세포와 기존 그래프·donor 분할을 유지하고, '
                 '각 조건 E1 1,000회·E2 3 seed × 2,580회로 총 15회 질환 학습을 마쳤다. '
                 + headline + ' '
                 '[결과·그림 보고서](reports/text_encoder_controls_20261130/report.md) · '
                 '[검증 완료](reports/text_encoder_controls_20261130/final_verification.json) · '
                 '[설정](configs/text_encoder_controls_20261130.json). '
                 '기존 v0와 별도로 다섯 조건을 L2 정규화해 비교 학습했으며, '
                 'LangCell text encoder와 classic PubMed Word2Vec을 사용했다.\n')
        readme.write_text(left + start + block + end + right)
    return result


def run(root=ROOT, *, watch=False, render_only=False):
    root = Path(root).resolve(); report = root / 'reports' / NAME; report.mkdir(parents=True, exist_ok=True)
    lock = (report / 'comparison_follower.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = report / 'comparison_status.json'
    def emit(stage, **facts):
        value = {'stage': stage, 'updated_KST': now(), 'pid': os.getpid(), 'complete': stage == 'complete', **facts}
        save(status, value); print(json.dumps(value, ensure_ascii=False), flush=True)
    try:
        if not render_only:
            while True:
                training_status = read(report / 'status.json') if (report / 'status.json').exists() else {}
                marker = root / 'results' / NAME / 'training_manifest.json'
                if training_status.get('complete') and marker.exists() and read(marker).get('runs_completed') == 15:
                    break
                if training_status.get('status') == 'failed':
                    emit('training_failed_waiting_for_resume', training=training_status)
                else:
                    emit('waiting_for_training', training_stage=training_status.get('stage'), detail=training_status.get('detail'))
                if not watch:
                    raise RuntimeError('training is not complete; use --watch to follow')
                time.sleep(30)
            env = {**os.environ, **{name: '2' for name in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']}}
            for script in ['compare_text_encoder_controls_scores.py', 'compare_text_encoder_controls_embeddings.py']:
                if script == 'compare_text_encoder_controls_embeddings.py':
                    precompute = root / 'results' / NAME / 'comparison/precompute_E1_status.json'
                    while precompute.exists():
                        state = read(precompute)
                        if state.get('complete') or state.get('stage') == 'failed':
                            break
                        try:
                            os.kill(int(state['pid']), 0)
                        except (KeyError, ProcessLookupError, ValueError):
                            break
                        emit('waiting_for_E1_precompute', precompute_stage=state.get('stage'))
                        time.sleep(15)
                emit('running_comparison', script=script)
                subprocess.run([sys.executable, '-u', str(root / 'scripts' / script), '--root', str(root)], cwd=root, env=env, check=True)
        emit('writing_report')
        result = render_report(root)
        emit('complete', report=result['report'])
        return result
    except BaseException as error:
        emit('failed', error=repr(error)); raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.detach:
        logs = args.root / 'logs' / NAME; logs.mkdir(parents=True, exist_ok=True)
        log = logs / f'comparison_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve())]
        if args.watch: command.append('--watch')
        if args.render_only: command.append('--render-only')
        with log.open('ab', buffering=0) as stream:
            child = subprocess.Popen(command, cwd=args.root, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        record = {'pid': child.pid, 'log': str(log), 'session_detached': True, 'started_KST': now()}
        save(logs / 'comparison_launch.json', record); print(json.dumps(record)); return
    run(args.root, watch=args.watch, render_only=args.render_only)


if __name__ == '__main__':
    main()
