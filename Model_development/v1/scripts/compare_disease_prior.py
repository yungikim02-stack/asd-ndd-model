#!/usr/bin/env python3
"""Audit and report the completed disease-prior experiment, using saved outputs."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_key, '2')

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT.parent / 'v0'
sys.path.insert(0, str(V0 / 'scripts'))
import train_model as training
import compare_text_encoder_embeddings as geometry
from compare_text_encoder_scores import (
    sha, atomic_json, atomic_tsv, aligned_probabilities, bootstrap_score_metrics,
    stratified_donor_weights, paired_correctness, benjamini_hochberg,
    conditional_disease_scores, save_figure,
)

NAME = 'disease_prior_20261201'
NEW_ARMS = ('disease_text', 'disease_gene', 'shuffled_disease_gene')
ARMS = ('v0_reference',) + NEW_ARMS
LABELS = {'v0_reference': 'v0 reference', 'disease_text': 'Disease text',
          'disease_gene': 'Disease + gene KG', 'shuffled_disease_gene': 'Shuffled disease KG'}
KOREAN = {'v0_reference': '기존 v0', 'disease_text': '질환 설명만',
          'disease_gene': '실제 질환–유전자 연결', 'shuffled_disease_gene': '연결 섞음'}
COLORS = dict(zip(ARMS, ('#858d98', '#d08c3b', '#078995', '#8161a6')))
SEEDS = (20261126, 20261127, 20261128)
CONTRASTS = (('disease_gene', 'disease_text'), ('disease_gene', 'shuffled_disease_gene'))


def read(path):
    return json.loads(Path(path).read_text())


def markdown(frame):
    def cell(value):
        if pd.isna(value): return 'NA'
        if isinstance(value, (float, np.floating)): return f'{value:.4f}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
        '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |',
        *['| ' + ' | '.join(map(cell, row)) + ' |' for row in frame.itertuples(index=False, name=None)]])


def verify_runs(root):
    output = root / 'results' / NAME
    manifest = read(output / 'training_manifest.json')
    if (not manifest.get('complete') or manifest.get('runs_completed') != 9
            or tuple(manifest.get('arms', ())) != NEW_ARMS
            or tuple(manifest.get('seeds', ())) != SEEDS):
        raise ValueError('all nine fixed-protocol disease-prior fits must complete first')
    inputs = {str(output / 'training_manifest.json'): sha(output / 'training_manifest.json')}
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            run = read(folder / 'run_manifest.json')
            if (not run.get('complete') or run.get('seed') != seed
                    or run.get('updates_completed') != 2580
                    or run.get('all_master_cells_in_readout') != 20610023):
                raise ValueError(f'completed full-cohort run required: {arm}/{seed}')
            if arm in NEW_ARMS and run.get('execution_binding') != manifest['execution_binding']:
                raise ValueError('disease-prior run binding differs from the frozen protocol')
            for filename in ('run_manifest.json', 'test_donor_predictions.tsv', 'best_model.pt', 'evaluation.json'):
                path = folder / filename
                inputs[str(path)] = sha(path)
    return manifest, inputs


def score_tables(root):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    report.mkdir(parents=True, exist_ok=True)
    manifest, inputs = verify_runs(root)
    preparation = read(V0 / 'results/prepared_20261126/preparation_manifest.json')
    classes = preparation['class_to_index']
    class_names = [name for name, _ in sorted(classes.items(), key=lambda pair: pair[1])]
    reference = pd.read_csv(output / 'v0_reference/seed_20261126/test_donor_predictions.tsv', sep='\t')
    donor_ids, truth = reference.donor_id.tolist(), reference.class_index.to_numpy(dtype=int)
    if len(donor_ids) != 185 or len(set(donor_ids)) != 185 or set(truth) != set(range(14)):
        raise ValueError('original 185-donor / 14-class test cohort is required')
    rows, disease_rows, per_class, matrices, probabilities = [], [], [], [], {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            frame = pd.read_csv(folder / 'test_donor_predictions.tsv', sep='\t')
            values = aligned_probabilities(frame, donor_ids, truth)
            probabilities[(arm, seed)] = values
            aligned = frame.set_index('donor_id').reindex(donor_ids).reset_index()
            actual = training.classification_metrics(aligned, 14)
            saved = read(folder / 'run_manifest.json')
            evaluation = read(folder / 'evaluation.json')['splits']['test']
            for key in ('balanced_accuracy', 'macro_f1', 'auroc_ovr_macro'):
                if not np.isclose(evaluation[key], actual[key], rtol=1e-9, atol=1e-12):
                    raise ValueError('saved donor probabilities disagree with recorded test scores')
            matrix = np.asarray(actual['confusion_matrix'])
            rows.append({'variant': arm, 'seed': seed, 'updates': 2580,
                'selected_update': saved['best_update'], 'balanced_accuracy': actual['balanced_accuracy'],
                'macro_f1': actual['macro_f1'], 'macro_OVR_AUROC': actual['auroc_ovr_macro'],
                'control_recall': float(matrix[0, 0] / matrix[0].sum()),
                'accuracy': float(np.mean(values.argmax(1) == truth)), 'test_donors': 185,
                'legacy_reference_head_differs': arm == 'v0_reference'})
            for label in range(1, 14):
                selected = np.isin(truth, [0, label])
                scores = conditional_disease_scores(values[selected], label)
                disease_rows.append({'variant': arm, 'seed': seed, 'disease': class_names[label],
                    'disease_class_index': label, 'control_donors': int(np.sum(truth == 0)),
                    'disease_donors': int(np.sum(truth == label)),
                    'AUROC_conditional': float(roc_auc_score(truth[selected] == label, scores))})
            if seed == SEEDS[0]:
                precision, recall, f1, support = precision_recall_fscore_support(
                    truth, values.argmax(1), labels=range(14), zero_division=0)
                per_class.extend({'variant': arm, 'diagnosis': class_names[c], 'class_index': c,
                    'precision': precision[c], 'recall': recall[c], 'f1': f1[c], 'test_donors': support[c]}
                    for c in range(14))
                matrices.extend({'variant': arm, 'true_diagnosis': class_names[a],
                    'predicted_diagnosis': class_names[b], 'count': int(matrix[a, b])}
                    for a in range(14) for b in range(14))
    metrics, disease_auc = pd.DataFrame(rows), pd.DataFrame(disease_rows)
    atomic_tsv(report / 'metrics.tsv', metrics)
    atomic_tsv(report / 'disease_vs_control_auc.tsv', disease_auc)
    atomic_tsv(report / 'primary_per_class_metrics.tsv', pd.DataFrame(per_class))
    atomic_tsv(report / 'primary_confusion_matrices.tsv', pd.DataFrame(matrices))
    endpoints = ['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall', 'accuracy']
    summary = metrics.groupby('variant', sort=False)[endpoints].agg(['mean', 'std'])
    summary.columns = [f'{metric}_seed_{stat}' for metric, stat in summary.columns]
    atomic_tsv(report / 'seed_summary.tsv', summary.reset_index())
    weights = stratified_donor_weights(truth, repeats=1999, seed=20261201)
    bootstrap = {arm: bootstrap_score_metrics(truth, probabilities[(arm, SEEDS[0])], weights)
                 for arm in NEW_ARMS}
    bootstrap_rows, correctness = [], []
    for candidate, baseline in CONTRASTS:
        common = {'candidate': candidate, 'baseline': baseline, 'primary_seed': SEEDS[0],
                  'test_donors': 185}
        for metric in bootstrap[candidate]:
            differences = bootstrap[candidate][metric] - bootstrap[baseline][metric]
            lo, hi = np.quantile(differences, [.025, .975])
            original = bootstrap_score_metrics(truth, probabilities[(candidate, SEEDS[0])], np.ones((1, 185)))[metric][0]
            baseline_value = bootstrap_score_metrics(truth, probabilities[(baseline, SEEDS[0])], np.ones((1, 185)))[metric][0]
            bootstrap_rows.append({**common, 'metric': metric, 'difference': original - baseline_value,
                'ci_lower_95': lo, 'ci_upper_95': hi, 'bootstrap_repeats': 1999,
                'multiple_interval_adjustment': False})
        correctness.append({**common, **paired_correctness(truth,
            probabilities[(baseline, SEEDS[0])], probabilities[(candidate, SEEDS[0])])})
    qvalues = benjamini_hochberg([row['p_exact_McNemar'] for row in correctness])
    for row, qvalue in zip(correctness, qvalues): row['q_BH_two_predefined_contrasts'] = float(qvalue)
    atomic_tsv(report / 'paired_donor_bootstrap.tsv', pd.DataFrame(bootstrap_rows))
    atomic_tsv(report / 'paired_correctness_tests.tsv', pd.DataFrame(correctness))
    figures(report, metrics, disease_auc, matrices, class_names)
    score_manifest = {'complete': True, 'execution_binding': manifest['execution_binding'],
        'runs_completed': 9, 'legacy_reference_runs_reused': 3, 'arms': list(ARMS),
        'seeds': list(SEEDS), 'test_donors': 185, 'all_donor_ids_and_labels_aligned': True,
        'primary_contrasts': [list(pair) for pair in CONTRASTS],
        'bootstrap_repeats': 1999, 'bootstrap_seed': 20261201,
        'bootstrap_scope': 'fixed selected primary models; diagnosis-stratified paired donor samples',
        'BH_family': 'two predefined exact McNemar correctness tests, not AUROC tests',
        'legacy_v0_is_architecture_reference_not_matched_causal_control': True,
        'inputs_sha256': inputs, 'code_sha256': sha(__file__),
        'outputs_sha256': {path.name: sha(path) for path in report.glob('*.tsv')}}
    atomic_json(report / 'score_comparison_manifest.json', score_manifest)
    return metrics, disease_auc, pd.DataFrame(bootstrap_rows), pd.DataFrame(correctness)


def figures(report, metrics, disease_auc, matrices, class_names):
    directory = report / 'figures'
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    for ax, key, title in zip(axes,
            ('macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall'),
            ('Macro OVR AUROC', 'Balanced accuracy', 'Macro F1', 'Control recall')):
        for index, arm in enumerate(ARMS):
            values = metrics.loc[metrics.variant.eq(arm), key].to_numpy()
            ax.bar(index, values.mean(), color=COLORS[arm], alpha=.75)
            ax.scatter(index + np.linspace(-.1, .1, 3), values, s=22, color='black', zorder=3)
        ax.set(ylim=(0, 1.03), title=title, xticks=range(4),
               xticklabels=['v0\nreference', 'Disease\ntext', 'Real\nDG', 'Shuffled\nDG'])
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Bars: three-seed mean; points: individual seeds. v0 uses a different head / E1 objective.')
    save_figure(fig, directory, 'metric_comparison')
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), constrained_layout=True)
    values = pd.DataFrame(matrices)
    for ax, arm in zip(axes, ARMS):
        matrix = values.loc[values.variant.eq(arm), 'count'].to_numpy().reshape(14, 14)
        norm = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
        ax.set(title=LABELS[arm], xticks=range(14), yticks=range(14),
               xticklabels=class_names, yticklabels=class_names, xlabel='Predicted', ylabel='True')
        ax.tick_params(axis='x', rotation=90, labelsize=7); ax.tick_params(axis='y', labelsize=7)
        for a in range(14):
            for b in range(14):
                if matrix[a, b]: ax.text(b, a, str(matrix[a, b]), ha='center', va='center', fontsize=6,
                    color='white' if norm[a, b] > .5 else 'black')
    fig.suptitle('Primary seed 20261126; row-normalized colors, raw donor counts')
    save_figure(fig, directory, 'primary_confusion_matrices')
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    diseases = class_names[1:]
    for index, arm in enumerate(ARMS):
        means = disease_auc[disease_auc.variant.eq(arm)].groupby('disease').AUROC_conditional.mean().reindex(diseases)
        ax.plot(range(13), means, '-o', color=COLORS[arm], label=LABELS[arm], alpha=.85)
    ax.axhline(.5, color='grey', linestyle='--', linewidth=1)
    ax.set(xticks=range(13), xticklabels=diseases, ylim=(0, 1.05), ylabel='Disease vs Control AUROC',
           title='Three-seed mean; score P(disease) / [P(disease) + P(Control)] from 14-class model')
    ax.legend(ncol=2); ax.grid(alpha=.15)
    save_figure(fig, directory, 'disease_vs_control_auc')


def render_report(root, metrics, bootstrap, correctness):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    assets = root / 'assets' / NAME
    nodes = pd.read_csv(assets / 'disease_nodes.tsv', sep='\t', keep_default_na=False)
    coverage_path = assets / 'disease_gene_coverage.tsv'
    coverage = pd.read_csv(coverage_path, sep='\t', keep_default_na=False) if coverage_path.exists() else nodes
    wanted = [column for column in ('class_label', 'disease_id', 'name', 'mapping_status',
              'direct_associated_targets', 'allowed_source_targets', 'exact_gene_match_edges',
              'outside_gene_universe', 'coverage_status') if column in coverage]
    coverage_display = coverage[wanted] if wanted else coverage
    shuffle_audit = read(output / 'disease_gene_shuffle_audit.json')
    strict = pd.read_csv(output / 'comparison/knn_summary.tsv', sep='\t')
    strict = strict.loc[(strict.representation == 'E2') & (strict.scope == 'test_query_train_reference') & (strict.k == 30)]
    means = metrics.groupby('variant')[['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall']].mean()
    stds = metrics.groupby('variant')[['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall']].std()
    table = []
    for arm in ARMS:
        row = {'조건': KOREAN[arm]}
        for key, title in [('macro_OVR_AUROC', 'Macro AUROC'), ('balanced_accuracy', 'BA'), ('macro_f1', 'Macro F1'), ('control_recall', 'Control recall')]:
            row[title] = f'{means.loc[arm, key]:.3f} ± {stds.loc[arm, key]:.3f}'
        row['kNN 순도'] = float(strict.loc[strict.arm.eq(arm), 'cell_type_donor_macro_cell_type_purity'].iloc[0])
        table.append(row)
    differences = bootstrap.loc[bootstrap.metric.eq('macro_OVR_AUROC'),
        ['candidate', 'baseline', 'difference', 'ci_lower_95', 'ci_upper_95']].copy()
    differences.candidate = differences.candidate.map(KOREAN); differences.baseline = differences.baseline.map(KOREAN)
    differences.columns = ['비교 조건', '기준', 'AUROC 차이', '95% 구간 하한', '95% 구간 상한']
    winner = means.loc[list(NEW_ARMS), 'macro_OVR_AUROC'].idxmax()
    actual_delta = float(means.loc['disease_gene', 'macro_OVR_AUROC'] - means.loc['disease_text', 'macro_OVR_AUROC'])
    control_values = means.control_recall
    control_sentence = ('세 조건과 기존 v0 모두 Control recall이 0이었다. 질환 prior 추가만으로 정상 대조군의 최종 분류 문제는 해결되지 않았다.'
        if control_values.eq(0).all() else
        'Control recall을 AUROC와 함께 보고한다. 최고 AUROC 조건이 정상 대조군도 가장 잘 맞힌다는 뜻은 아니다.')
    summary = f'새 세 조건 중 평균 macro AUROC가 가장 높은 조건은 **{KOREAN[winner]}**이었다. 실제 연결 조건의 설명만 조건 대비 평균 AUROC 차이는 **{actual_delta:+.4f}**다.'
    text = f'''# 질환 노드를 추가한 지식 prior 모델: 구현과 대조실험

완료: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')} · 학습 서버 · 물리 GPU0 RTX 3090

{summary} {control_sentence}

## 1. 분석 목적과 비교 범위

외부의 질환 설명과 질환–유전자 관계를 지식 그래프에 추가해, 발현으로 만든 donor 표현을 모든 후보 질환 표현과 비교하도록 확장했다. 정답 질환은 train loss에만 사용한다. 새 donor에게 정답 질환 노드를 골라 입력하거나 연결하지 않는다.

| 조건 | 공통 gene–gene 관계 | 질환 설명 | 질환–유전자 연결 | 최종 분류 |
|---|---|---|---|---|
| 기존 v0 | 유지 | 없음 | 없음 | 기존 MLP decoder; 저장 모델 재사용 |
| 질환 설명만 | 유지 | 있음 | 없음 | 공통 cosine prototype head |
| 실제 연결 | 유지 | 있음 | 외부 자료의 실제 연결 | 공통 cosine prototype head |
| 연결 섞음 | 유지 | 있음 | 양쪽 노드의 연결 수를 유지하며 섞음 | 공통 cosine prototype head |

주 비교는 **새 세 조건 사이**다. 기존 v0와는 E1 목표·분류 head도 다르므로, 그 차이를 질환 관계 하나의 효과로 해석하지 않는다. MAP의 노드·관계 대조학습 아이디어를 적용한 새 구현이며 원 MAP 모델 전체의 재현은 아니다.

## 2. 데이터와 학습·평가 구분

전체 singlet **20,610,023세포 × 78,414유전자**와 기존 **183,441개 gene–gene edge**를 유지했다. 원래 train 1,271 / validation 364 / test 185 donor 그룹 분할과 14개 진단을 그대로 사용했다. 모든 세포의 readout을 만들지만, 진단 감독학습에는 원래 적격 세포만 포함한다. 학습은 donor/type/region bag당 최대 32세포를 반복 추출하므로 모든 train 세포를 매번 통과한 epoch 학습은 아니다.

질환 prior 구축에는 외부 설명·관계만 사용했다. 환자의 진단별 DEG나 test donor의 발현·정답을 prior 생성에 사용하지 않았다. 표준화는 train donor만 사용한다. Validation의 macro donor/class CE로 checkpoint를 선택하고, test는 선택 후 평가한다. 기존 test를 이미 확인한 뒤 수행한 탐색적 확장 실험이며 새로운 독립 cohort 검증은 아니다.

## 3. 외부 질환 prior의 범위

{markdown(coverage_display)}

질환명을 외부 ontology에 명시적으로 매핑하고, 매칭되지 않은 질환·유전자는 상태와 수를 기록했다. Open Targets의 직접 연관에서 허용한 사람 유전학·curated disease-gene 근거만 사용하며, 발현·문헌 text mining·동물 모델·약물·pathway 근거는 edge에 포함하지 않는다. 질환–유전자 관계는 연관 근거이며 발현 증가·감소나 인과 방향으로 변환하지 않았다. 가중치는 허용된 datasource 점수의 최댓값이며 질환 확률이나 보정된 신뢰확률이 아니다. [원 자료의 점수 설명](https://platform-docs.opentargets.org/associations)

원 응답·사용 출처·선별 기준은 `{assets}`에 보존했다. Control에는 질환–유전자 연결을 만들지 않고 train loss로 학습하는 정상 대표 벡터를 사용했다. 진단이 넓거나 서로 겹치는 범주인 Dementia·AD·FTD 등은 prior도 겹칠 수 있다. 연결 섞음은 질환·유전자 각각의 **비가중 degree**와 질환별 가중치 목록을 보존한다. 각 유전자의 가중 degree까지 같게 만든 실험은 아니다.

연결 섞음은 {shuffle_audit['successful_swaps']:,}회의 성공한 두-edge 교환을 수행했다. 최종 그래프의 {shuffle_audit['overlap_fraction']:.1%}는 실제 그래프와 같은 질환–유전자 쌍이다. Degree 제약을 유지하는 대조군으로, 실제 관계를 전부 제거한 그래프는 아니다. MS는 정확한 외부 ontology 매핑을 확인하지 못해 이름만 인코딩하고 질환–유전자 edge를 추가하지 않았다.

## 4. 모델과 실제 학습

```text
고정 BioBERT: 유전자 설명 · 질환 설명 · 관계 문장
                       ↓
gene–gene + disease–gene 유형을 구분한 E1 GNN
  노드 view 정렬 + 관계 기반 대조학습 + 입력 특징 복원
                       ↓ E1 고정
        유전자 표현             질환 대표 표현 13개
             ↓                       ↓
RNA → logCP10K 가중 평균 → train 표준화 → E2
                                      ↓ donor×type×region 평균
                       모든 질환·정상 대표 벡터와 cosine 비교
                                      ↓
                              CE + 0.1 × donor SupCon
```

E1은 각 조건 **1,000 update**, E2는 각 조건 **3 seed × 2,580 update**, 총 **9회** 수행했다. E1에는 환자 RNA·진단 라벨이 들어가지 않는다. 노드 대조학습은 GNN 출력과 고정된 같은 입력 text 특징의 view를 맞추는 목표다. 이름과 설명을 따로 정렬하는 실험은 아니다. 관계 대조학습은 gene–gene와 disease–gene를 구분하고, 후보 안의 알려진 다중 연결을 양성으로 처리한다. 그래프에 관측되지 않은 관계가 생물학적으로 없다고 입증된 것은 아니다.

E2에서 질환 대표 벡터의 공통 투영과 정상 대표 벡터는 train loss로 학습한다. E1 gene/disease 표현과 text encoder는 고정했다. 같은 broad cell type·coarse region의 서로 다른 donor 중 같은 진단은 SupCon 양성, 다른 진단은 음성이다. 진단 정보는 loss의 정답으로만 쓰며 forward 입력에 정답 라벨이 없다.

## 5. 질환 분류와 세포 유형 보존

{markdown(pd.DataFrame(table))}

분류 지표는 3 seed 평균 ± seed 표준편차다. Macro AUROC는 14개 진단 각각 대 나머지의 AUROC를 동등 평균한다. BA는 진단별 recall의 평균이며 전체 정답률과 다르다. 최종 donor 확률은 donor 안의 type×region 그룹 확률을 동등 평균한다.

![그림 1. 질환 prior 조건별 성능](figures/metric_comparison.png)

막대는 세 seed 평균, 점은 각 seed다. 세 seed는 동일 donor 분할을 공유하며 독립적인 세 평가 cohort가 아니다. 기존 v0 막대는 재학습 없이 저장된 모델을 재사용했다.

![그림 2. Primary seed 진단별 오분류](figures/primary_confusion_matrices.png)

색은 각 진단 행 안에서 정규화한 비율, 숫자는 test donor 수다. Control recall과 진단별 support를 함께 확인한다.

![그림 3. 질환별 Control 구분](figures/disease_vs_control_auc.png)

원 14분류 확률에서 해당 질환과 Control만 남겨 `P(질환)/(P(질환)+P(Control))`의 AUROC를 계산했다. 새 이진 분류기를 학습한 값은 아니다. 일부 질환은 test donor가 2–4개라 불확실성이 크다.

![그림 4. 세포 유형 kNN 순도](figures/knn_cell_type_purity.png)

기존과 같은 16,000개 고유 세포 패널과 4,000개 query를 사용했다. 주 값은 primary seed의 **test query 454개 / train reference 10,905개**, k=30 cosine 순도다. 같은 donor의 모든 후보를 제외하고, 유형 안에서 donor를 동등 가중한 뒤 유형을 동등 평균했다. 그림에서 주 비교는 오른쪽 아래 E2의 k=30 type macro 점선이다. k=10·50 민감도와 다른 집계는 원표에 보존했다. E1→E2 변화는 표준화·MLP·학습 loss가 함께 작용한 결과다.

![그림 5. E1의 조건별 embedding](figures/umap_E1_disease_prior.png)

![그림 6. E2의 조건별 embedding](figures/umap_E2_disease_prior.png)

UMAP은 동일 패널에서 조건별로 독립 적합했다. 위 행은 세포 유형, 아래 행은 진단이다. 패널 사이 좌표·회전·군집 간 거리의 숫자를 직접 비교하지 않는다. 전체 split을 포함한 기술적 시각화이며 held-out 일반화 성능은 위 정량 지표로 판단한다.

## 6. 같은 test donor에서의 차이

{markdown(differences)}

Primary seed의 동일 test donor를 진단별 수를 유지하며 1,999회 재추출했다. 두 조건에 같은 donor 가중치를 사용한 paired bootstrap이다. 차이는 실제 연결 조건에서 비교 기준을 뺀 값이다. 개별 95% 구간이며 동시 신뢰구간 보정은 하지 않았다. 고정된 선택 모델과 현재 test cohort에 조건부이며 학습 불확실성·새 연구의 재현성은 포함하지 않는다.

{markdown(correctness[['candidate', 'baseline', 'baseline_only_correct', 'candidate_only_correct', 'p_exact_McNemar', 'q_BH_two_predefined_contrasts']])}

Exact McNemar 검정은 donor의 정답/오답 차이를 검정하며 AUROC 차이의 p값이 아니다. BH-FDR 검정군은 사전에 고정한 두 비교, 실제 연결 대 설명만 / 실제 연결 대 섞은 연결이다. 질환별 bootstrap 구간도 원표에 있으나 개별 탐색 구간이다. kNN 차이에 대한 정식 검정은 하지 않았다.

## 7. 해석과 제한

- {summary}
- 실제 연결이 설명만·연결 섞음보다 일관되게 좋은지를 함께 판단한다. 단일 최고 평균값만으로 관계 prior의 효과를 확정하지 않는다.
- {control_sentence}
- 각 조건의 E1은 seed 20261126으로 한 번 학습했고, 세 seed 반복은 E2 학습에 적용했다. 표준편차에는 E1 재학습·외부 prior 선택의 불확실성이 포함되지 않는다.
- 외부 지식은 집단 수준의 질환–유전자 연관 근거이며 각 donor의 원인 변이나 세포 상태를 직접 알려주지 않는다. 연관 유전자 발현이 높다는 이유만으로 해당 질환 활성이라고 해석하지 않는다.
- 원 통합 자료의 출처·진단 연관과 canonical/source donor ID의 실제 동일인 중복 가능성은 남아 있다. 새로운 연구 단위 외부 평가가 필요하다.
- 전체 유전자를 유지했지만 모든 유전자에 설명·그래프 연결이 있는 것은 아니다. 질환별 prior coverage도 다르므로 진단 간 차이를 모델 구조만으로 설명하지 않는다.

## 8. 실행 위치와 연결 종료 후 동작

설정·구현·외부 prior·학습 결과는 모두 `{root}` 아래에 분리했다. 기존 v0는 수정하지 않았다.

- 설정: `{root / 'configs' / (NAME + '.json')}`
- 외부 자산: `{assets}`
- 학습·embedding·kNN 원표: `{output}`
- 그림·보고서·검정 표: `{report}`
- 로그: `{root / 'logs' / NAME}`

학습 서버의 독립 세션에서 supervisor가 worker를 실행한다. 표준 입출력을 로그로 돌리고 세션을 분리해 SSH/VS Code 종료와 무관하게 진행한다. Checkpoint와 입력·코드 해시를 확인해 재개하며, 원본 데이터나 완료된 v0 결과를 덮어쓰지 않는다. 운영체제 재부팅이나 서버 전원 종료 이후에는 supervisor를 다시 실행해야 한다.
'''
    path = report / 'report.md'
    temporary = path.with_name('report.partial.md'); temporary.write_text(text); temporary.replace(path)
    return path


def compare(root=ROOT, *, skip_umap=False):
    root = Path(root).resolve(); report = root / 'reports' / NAME; report.mkdir(parents=True, exist_ok=True)
    status_path = report / 'comparison_status.json'
    def status(stage, **facts):
        atomic_json(status_path, {'stage': stage, 'complete': stage == 'complete',
            'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'), **facts})
    try:
        status('saved_prediction_audit')
        with threadpool_limits(limits=2): metrics, _, bootstrap, correctness = score_tables(root)
        status('knn_and_umap')
        def geometry_provenance(value):
            value.update(new_training_fits=9, reused_legacy_reference_fits=3,
                matched_head_primary_comparison=list(NEW_ARMS),
                legacy_reference_has_different_head_and_E1_objective=True)
            return value
        geometry_result = geometry.compare(V0, run_root=root / 'results' / NAME,
            output=root / 'results' / NAME / 'comparison', figures=report / 'figures',
            arms=ARMS, study_name=NAME, expected_training_runs=9, seed=SEEDS[0],
            umap_filename_suffix='disease_prior', skip_umap=skip_umap,
            driver_code_sources={'disease_prior_comparison': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}},
            progress=lambda stage, **facts: status('geometry_' + stage, **facts),
            finalize_manifest=geometry_provenance)
        status('writing_report')
        if skip_umap: raise ValueError('a final complete report requires all UMAP panels')
        path = render_report(root, metrics, bootstrap, correctness)
        import re
        local_links = [target for target in re.findall(r'\]\(([^)]+)\)', path.read_text())
                       if not target.startswith(('http:', 'https:', '#'))]
        if any(not (report / target).is_file() or (report / target).stat().st_size == 0
               for target in local_links):
            raise ValueError('report contains a missing or empty local figure link')
        score_manifest = read(report / 'score_comparison_manifest.json')
        verification = {'complete': True, 'report': str(path), 'report_sha256': sha(path),
            'new_training_runs': 9, 'legacy_runs_reused': 3, 'all_genes': 78414, 'all_cells': 20610023,
            'score_manifest_sha256': sha(report / 'score_comparison_manifest.json'),
            'geometry_complete': geometry_result['complete'], 'code_sha256': sha(__file__),
            'figure_files': {p.name: sha(p) for p in (report / 'figures').glob('*') if p.suffix in ('.png', '.pdf')}}
        atomic_json(report / 'final_verification.json', verification)
        readme = root / 'README.md'
        if readme.exists():
            source = readme.read_text()
            start, end = '<!-- disease-prior-current:start -->', '<!-- disease-prior-current:end -->'
            if start in source and end in source:
                left, tail = source.split(start, 1)
                _, right = tail.split(end, 1)
                completed = datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
                block = (f'\n**질환 prior 비교 완료: {completed}.** 새 세 조건의 E1 각 1,000 update와 '
                    'E2 3 seed × 2,580 update, 총 9회 학습·전체 세포 embedding·정량 평가·UMAP을 완료했다. '
                    '[그림·결과 보고서](reports/disease_prior_20261201/report.md) · '
                    '[최종 검증](reports/disease_prior_20261201/final_verification.json) · '
                    '[실행 상태](reports/disease_prior_20261201/status.json)\n')
                temporary = readme.with_name('README.partial.md')
                temporary.write_text(left + start + block + end + right); temporary.replace(readme)
        status('complete', report=str(path))
        return verification
    except BaseException as error:
        status('failed', error=repr(error)); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--skip-umap', action='store_true')
    args = parser.parse_args(); compare(args.root, skip_umap=args.skip_umap)


if __name__ == '__main__':
    main()
