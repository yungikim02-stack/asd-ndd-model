#!/usr/bin/env python3
"""Audit and report the v3 no-GNN ablation against the completed v1 disease-gene model, using saved outputs."""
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
V1 = ROOT.parent / 'v1'
sys.path.insert(0, str(V0 / 'scripts'))
import train_model as training
import compare_text_encoder_embeddings as geometry
from compare_text_encoder_scores import (
    sha, atomic_json, atomic_tsv, aligned_probabilities, bootstrap_score_metrics,
    stratified_donor_weights, paired_correctness, benjamini_hochberg,
    conditional_disease_scores, save_figure,
)

NAME = 'no_gnn_prior_20261201'
NEW_ARMS = ('no_gnn',)
ARMS = ('v1_reference', 'no_gnn')
LABELS = {'v1_reference': 'v1 real disease-gene GNN', 'no_gnn': 'v3 no GNN'}
KOREAN = {'v1_reference': 'v1 실제 질환–유전자 GNN', 'no_gnn': 'v3 GNN 제거'}
COLORS = {'v1_reference': '#078995', 'no_gnn': '#d08c3b'}
SEEDS = (20261126, 20261127, 20261128)
CONTRASTS = (('no_gnn', 'v1_reference'),)
CELLS, GENES, CLASSES, DONORS = 20610023, 78414, 14, 185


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
    root = Path(root); output = root / 'results' / NAME
    manifest = read(output / 'training_manifest.json')
    if (not manifest.get('complete') or manifest.get('runs_completed') != 3
            or tuple(manifest.get('arms', ())) != NEW_ARMS
            or tuple(manifest.get('seeds', ())) != SEEDS):
        raise ValueError('all three fixed-protocol no-GNN fits must complete first')
    if (output / 'v1_reference').resolve() != (V1 / 'results/disease_prior_20261201/disease_gene').resolve():
        raise ValueError('v1_reference must resolve to the original read-only v1 disease_gene outputs')
    inputs = {str(output / 'training_manifest.json'): sha(output / 'training_manifest.json')}
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            run = read(folder / 'run_manifest.json')
            if (not run.get('complete') or run.get('seed') != seed
                    or run.get('updates_completed') != 2580
                    or run.get('all_master_cells_in_readout') != CELLS):
                raise ValueError(f'completed full-cohort run required: {arm}/{seed}')
            if arm == 'no_gnn':
                if run.get('execution_binding') != manifest['execution_binding']:
                    raise ValueError('no-GNN run binding differs from the frozen protocol')
                for flag in ('only_message_passing_removed', 'graph_edges_retained_for_losses'):
                    if run.get(flag) is not True:
                        raise ValueError(f'no-GNN ablation guard missing: {flag}')
                if run.get('source_data_modified') is not False:
                    raise ValueError('source data must remain unmodified')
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
    reference = pd.read_csv(output / 'v1_reference/seed_20261126/test_donor_predictions.tsv', sep='\t')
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
                'only_message_passing_removed': arm == 'no_gnn'})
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
                 for arm in ARMS}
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
    for row, qvalue in zip(correctness, qvalues): row['q_BH_one_predefined_contrast'] = float(qvalue)
    atomic_tsv(report / 'paired_donor_bootstrap.tsv', pd.DataFrame(bootstrap_rows))
    atomic_tsv(report / 'paired_correctness_tests.tsv', pd.DataFrame(correctness))
    figures(report, metrics, disease_auc, matrices, class_names)
    score_manifest = {'complete': True, 'execution_binding': manifest['execution_binding'],
        'runs_completed': 3, 'legacy_reference_runs_reused': 3, 'arms': list(ARMS),
        'seeds': list(SEEDS), 'test_donors': 185, 'all_donor_ids_and_labels_aligned': True,
        'primary_contrasts': [list(pair) for pair in CONTRASTS],
        'bootstrap_repeats': 1999, 'bootstrap_seed': 20261201,
        'bootstrap_scope': 'fixed selected primary models; diagnosis-stratified paired donor samples',
        'BH_family': 'one predefined exact McNemar correctness test; q=p; not an AUROC test',
        'only_GNN_message_passing_removed': True,
        'GG_and_DG_relations_retained_for_contrastive_losses': True,
        'capacity_and_dropout_also_change_with_module_removal': True,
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
        ax.set(ylim=(0, 1.03), title=title, xticks=range(2),
               xticklabels=['v1 GNN', 'v3 no GNN'])
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Bars: three-seed mean; points: individual seeds. E1 objectives and E2 protocol retained.')
    save_figure(fig, directory, 'metric_comparison')
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.5), constrained_layout=True)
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


def compare_geometry(root, *, skip_umap=False, progress=None):
    """Reuse original fixed-panel kernels; read only small rows from full arrays."""
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    directory = output / 'comparison'; directory.mkdir(parents=True, exist_ok=True)
    figure_dir = report / 'figures'; figure_dir.mkdir(parents=True, exist_ok=True)
    panel_path = V0 / 'results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz'
    prepared = V0 / 'results/prepared_20261126'
    panel = geometry.load_panel(panel_path)
    binding = {'panel_sha256': sha(panel_path),
        'metadata': geometry.stat_identity(prepared / 'metadata.tsv.gz'),
        'preparation_sha256': sha(prepared / 'preparation_manifest.json')}
    # Reuse an existing full metadata pass only when all source identities match.
    prior_proof = V1 / 'results/disease_prior_20261201/comparison/panel_alignment.json'
    proof = read(prior_proof) if prior_proof.exists() else {}
    verified = proof.get('alignment', {})
    if (all(proof.get('binding', {}).get(k) == value for k, value in binding.items())
            and verified.get('all_panel_rows_verified') is True
            and verified.get('full_metadata_rows_streamed') == CELLS
            and verified.get('sampled_rows_verified') == len(panel)):
        alignment = {'alignment': verified, 'reused_readonly_proof': str(prior_proof),
                     'proof_sha256': sha(prior_proof)}
    else:
        alignment = {'alignment': geometry.validate_panel_alignment(panel,
            prepared / 'metadata.tsv.gz', expected_full_cells=CELLS)}
    atomic_json(directory / 'panel_alignment.json', {'binding': binding, **alignment})
    panel.to_csv(directory / 'sampled_cell_panel.tsv.gz', sep='\t', index=False)
    details, zero_tables, coordinates, sources, umap_settings = [], [], {}, {}, {}
    for arm in ARMS:
        if progress: progress('geometry_panel', arm=arm)
        path = output / arm / f'seed_{SEEDS[0]}/cell_embeddings.npy'
        identity = geometry.stat_identity(path)
        sample_path = directory / f'{arm}_E2_sample.npy'
        sidecar = sample_path.with_suffix('.json')
        cache_binding = {'source': identity, 'panel_sha256': binding['panel_sha256']}
        if sample_path.exists() and sidecar.exists():
            cached = read(sidecar)
            if cached.get('binding') != cache_binding or cached.get('sha256') != sha(sample_path):
                raise ValueError('sampled embedding cache changed')
            vectors = np.load(sample_path, allow_pickle=False)
        else:
            vectors = geometry.sample_array(path, panel.master_row.to_numpy(), expected_full_cells=CELLS)
            if vectors.shape != (len(panel), 128):
                raise ValueError('v1 and v3 E2 embeddings must both have 128 dimensions')
            if geometry.stat_identity(path) != identity:
                raise ValueError('full embedding changed during fixed-panel collection')
            temporary = sample_path.with_suffix('.partial.npy')
            np.save(temporary, vectors, allow_pickle=False); temporary.replace(sample_path)
            atomic_json(sidecar, {'binding': cache_binding, 'sha256': sha(sample_path)})
        if vectors.shape != (len(panel), 128):
            raise ValueError('both cached E2 panels must retain the same 128 dimensions')
        detail, zero = geometry.query_metrics(panel, vectors, arm=arm, representation='E2')
        details.append(detail); zero_tables.append(zero)
        sources[arm] = {'full_array_stat': identity, 'panel_array_sha256': sha(sample_path)}
        if not skip_umap:
            if progress: progress('geometry_umap', arm=arm)
            points, status, settings = geometry.umap_coordinates(vectors, SEEDS[0])
            coordinates[arm], umap_settings[arm] = points, settings
            table = panel.copy(); table['UMAP_1'], table['UMAP_2'] = points.T
            table['umap_status'] = status
            atomic_tsv(directory / f'{arm}_E2_umap.tsv', table)
    detail = pd.concat(details, ignore_index=True)
    summary = geometry.summarize_queries(detail)
    atomic_tsv(directory / 'knn_query_metrics.tsv', detail)
    atomic_tsv(directory / 'knn_summary.tsv', summary)
    atomic_tsv(directory / 'knn_zero_vectors.tsv', pd.concat(zero_tables, ignore_index=True))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4), sharey=True, constrained_layout=True)
    for ax, scope in zip(axes, geometry.SCOPES):
        for arm in ARMS:
            rows = summary.loc[summary.arm.eq(arm) & summary.scope.eq(scope)].sort_values('k')
            ax.plot(rows.k, rows.cell_type_donor_macro_cell_type_purity, '-o', color=COLORS[arm], label=LABELS[arm])
        ax.set(title=scope.replace('_', ' '), xlabel='Cosine neighbors (k)', ylim=(0, 1.02))
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Cell type purity: type then donor macro'); axes[-1].legend(fontsize=8)
    save_figure(fig, figure_dir, 'knn_cell_type_purity')
    if not skip_umap:
        geometry.plot_umaps(panel, coordinates, 'E2', figure_dir,
            arms=ARMS, filename_suffix='no_gnn_prior')
    manifest = {'complete': not skip_umap, 'representations': ['E2'], 'arms': list(ARMS),
        'primary_seed': SEEDS[0], 'panel_cells': len(panel), 'panel_queries': int(panel.is_query.sum()),
        'k_values': [10, 30, 50], 'same_donor_excluded': True,
        'independent_cosine_umap': True, 'umap_settings': umap_settings,
        'panel_alignment': alignment, 'input_arrays': sources,
        'geometry_code_sha256': sha(geometry.__file__), 'driver_code_sha256': sha(__file__)}
    atomic_json(directory / 'geometry_manifest.json', manifest)
    return manifest


def render_report(root, metrics, bootstrap, correctness):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    summary = metrics.groupby('variant')[['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall']].agg(['mean', 'std'])
    knn = pd.read_csv(output / 'comparison/knn_summary.tsv', sep='\t')
    strict = knn.loc[knn.scope.eq('test_query_train_reference') & knn.k.eq(30)]
    rows = []
    for arm in ARMS:
        row = {'조건': KOREAN[arm]}
        for key, title in (('macro_OVR_AUROC', 'Macro AUROC'), ('balanced_accuracy', 'BA'),
                           ('macro_f1', 'Macro F1'), ('control_recall', 'Control recall')):
            row[title] = f'{summary.loc[arm, (key, "mean")]:.3f} ± {summary.loc[arm, (key, "std")]:.3f}'
        row['kNN 순도 k=30'] = strict.loc[strict.arm.eq(arm), 'cell_type_donor_macro_cell_type_purity'].iloc[0]
        rows.append(row)
    delta = float(summary.loc['no_gnn', ('macro_OVR_AUROC', 'mean')] - summary.loc['v1_reference', ('macro_OVR_AUROC', 'mean')])
    direction = '높았다' if delta > 0 else ('낮았다' if delta < 0 else '같았다')
    primary = bootstrap.loc[bootstrap.metric.isin(['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1'])]
    tests = correctness[['candidate', 'baseline', 'baseline_only_correct', 'candidate_only_correct',
                         'p_exact_McNemar', 'q_BH_one_predefined_contrast']]
    text = f'''# v1의 GNN 제거 대조실험

완료: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')} · 학습 서버

GNN을 제거한 v3의 3-seed 평균 macro AUROC는 기존 v1보다 **{abs(delta):.4f} {direction}**. 차이는 **v3 − v1 = {delta:+.4f}**다. 이 평균 차이와 아래 paired donor 구간, Control recall을 함께 해석한다.

## 비교 목적과 모델

v1 실제 질환–유전자 연결 모델에서 E1의 두 층 GNN 메시지 전달을 제거했다. 그래프 관계 자체를 없앤 실험은 아니다. Gene–gene와 disease–gene 관계는 기존 관계 대조학습의 양성·음성 후보 구성에 그대로 남아 있다. 유전자·질환 설명, 노드 view 정렬, 관계 기반 대조학습, 입력 특징 복원과 기존 E2 학습 목표를 유지했다. v2의 Transformer·질환별 token·새 disease-NCE는 사용하지 않는다.

| 요소 | v1 실제 연결 | v3 GNN 제거 |
| --- | --- | --- |
| 외부 BioBERT 특징·GG/DG 관계 | 사용 | 동일 자료 사용 |
| E1 메시지 전달 | 두 층 GNN | 제거 |
| E1 대조학습·복원 목표 | 기존 v1 | 동일 목표 |
| RNA readout | logCP10K 가중 평균, 128차원 | 동일 방식, 128차원 |
| E2 | 질환 prototype 분류 + donor SupCon | 동일 구조·목표 |

```text
유전자·질환 설명 + 외부 GG/DG 관계
                 ↓
E1: v1 GNN / v3 메시지 전달 제거 → 기존 대조학습·복원 → E1 고정
                 ↓
전체 유전자 RNA logCP10K 가중 평균 → train 표준화 → E2
                 ↓ donor × type × region 평균
모든 질환·Control prototype과 비교 → CE + 0.1 × donor SupCon
```

E1에는 환자 발현이나 진단 정답을 사용하지 않는다. 정답 진단은 E2 train loss의 채점에만 사용하며, forward에서 정답 질환 노드를 선택하지 않는다. 두 GNN 층과 그 dropout을 함께 제거하므로 모델 용량·정규화도 바뀐다. 관측한 차이를 이웃 정보 전달 하나의 독립적인 인과 효과로 단정하지 않는다.

## 데이터와 학습·평가

동일 singlet **20,610,023세포 × 78,414유전자**와 원래 **train 1,271 / validation 364 / test 185 donor 그룹**, 14개 진단을 사용한다. 새 조건은 E1 1,000 update, E2 세 seed 각각 2,580 update다. v1 세 seed의 완료 결과를 읽기 전용으로 재사용했다. 남아 있는 모듈은 v1과 같은 초기화 규칙과 가중치에서 시작한다.

모든 세포의 readout·primary seed embedding을 만들지만, E2는 적격 train donor/type/region bag에서 최대 32세포씩 추출한다. 전체 train 세포를 매 update나 매 epoch마다 모두 학습했다는 뜻은 아니다. 표준화는 train만 사용하고, 원래 방식대로 **전체 적격 validation 세포**에서 macro donor/class CE가 가장 낮은 checkpoint를 선택한다. Test는 선택 후 평가한다. 이미 확인한 test를 재사용한 탐색적 ablation이며 새 독립 cohort 검증은 아니다.

## 질환 분류와 세포 유형 보존

{markdown(pd.DataFrame(rows))}

분류 값은 세 seed 평균 ± seed 표준편차다. Macro AUROC는 14개 진단의 one-vs-rest AUROC를 동일 가중 평균한 값이다. BA는 진단별 recall 평균, Macro F1은 진단별 F1 평균이다. Donor 확률은 그 donor의 type×region 그룹 확률을 동일 가중 평균한다.

![그림 1. 세 seed의 분류 지표](figures/metric_comparison.png)

막대는 세 seed 평균, 검은 점은 각 seed다. Seed가 같아도 같은 test donor를 공유하므로 세 독립 cohort를 뜻하지 않는다. E1은 조건별 한 번 학습하고 E2만 세 seed로 반복한다.

![그림 2. Primary seed 진단별 오분류](figures/primary_confusion_matrices.png)

색은 실제 진단별 정규화 비율, 숫자는 donor 수다. AUROC와 함께 Control recall 및 희소 진단의 오분류를 확인한다.

![그림 3. 질환별 Control 대비 AUROC](figures/disease_vs_control_auc.png)

기존 14분류 확률에서 `P(질환)/(P(질환)+P(Control))`로 계산한 질환별 AUROC다. 새 이진 분류기를 학습한 값은 아니다. 일부 진단의 test donor가 2–4개여서 불확실성이 크다.

![그림 4. E2 세포 유형 kNN 순도](figures/knn_cell_type_purity.png)

기존과 동일한 16,000개 고유 세포·4,000 query 패널, cosine 거리, k=10·30·50을 쓴다. 같은 donor 세포는 이웃 후보에서 제외한다. 주 수치는 **test query 대 train reference**, 유형 안에서 donor를 동일 가중한 뒤 유형을 동일 가중한 k=30 순도다. 모든 세포쌍을 계산한 지표는 아니다. kNN에 대한 정식 유의성 검정은 하지 않았다.

![그림 5. 두 모델의 E2 UMAP](figures/umap_E2_no_gnn_prior.png)

같은 패널을 조건별로 독립 적합했다. 위는 세포 유형, 아래는 진단이다. 패널 간 축·방향·거리 수치를 직접 비교하지 않는다. 모든 split을 포함한 기술적 시각화이며 일반화 성능은 held-out donor 분류로 판단한다.

## 같은 test donor에서의 차이

{markdown(primary[['metric', 'difference', 'ci_lower_95', 'ci_upper_95']])}

Primary seed의 같은 test donor를 진단별 수를 유지하며 **1,999회 paired bootstrap**했다. 모든 차이는 v3 − v1이다. 고정된 선택 모델과 현재 test cohort에 조건부인 개별 95% 구간이며 학습 재실행·새 연구의 불확실성이나 동시 구간 보정은 포함하지 않는다. 질환별 구간은 원표에 탐색 결과로 보존했다.

{markdown(tests)}

Exact McNemar는 두 모델의 donor 정답/오답 차이를 검정한다. AUROC 차이의 p값이 아니다. 사전에 정한 비교가 하나이므로 이 검정군의 **BH q값은 p값과 같다**.

## 결론과 한계

GNN 제거에 따른 평균 AUROC 차이는 {delta:+.4f}다. 구간이 0을 포함하면 현재 cohort에서 어느 조건의 우위를 확정하지 않는다. 질환 분류, Control recall과 세포 유형 순도를 함께 비교한다. 이 실험은 메시지 전달 모듈의 필요성을 점검하며, 외부 GG/DG 관계 지식 전체의 필요성을 검정하지 않는다.

두 조건은 동일한 cohort·분할·학습 목표·budget을 사용하지만, GNN 제거로 parameter 수와 dropout 경로가 함께 바뀐다. 세 seed 표준편차에 E1 재학습 불확실성은 포함되지 않는다. 출처와 진단의 연관 및 서로 다른 biobank의 실제 동일인 중복 가능성이 남아 있어 외부 연구 단위 평가가 필요하다.

## 실행·결과 위치

- 새 모델·설정·결과: `{root}`
- 학습 결과·전체 embedding·kNN 원표: `{output}`
- 그림·보고서·검정 표: `{report}`
- 재사용한 v1 원 결과: `{V1 / 'results/disease_prior_20261201/disease_gene'}`

서버의 분리된 supervisor 세션으로 실행해 SSH·VS Code 연결 종료 후에도 진행한다. 중단 후에는 checkpoint와 입력·코드 identity를 확인해 재개한다. 서버 재부팅·전원 종료 이후에는 supervisor를 다시 실행해야 한다. 원본 데이터와 v1 결과는 수정하지 않았다.
'''
    path = report / 'report.md'; temporary = path.with_suffix('.partial.md')
    temporary.write_text(text); temporary.replace(path)
    return path


def compare(root=ROOT, *, skip_umap=False):
    root = Path(root).resolve(); report = root / 'reports' / NAME
    report.mkdir(parents=True, exist_ok=True)
    def status(stage, **facts):
        atomic_json(report / 'comparison_status.json', {'stage': stage, 'complete': stage == 'complete',
            'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'), **facts})
    try:
        status('saved_prediction_audit')
        with threadpool_limits(limits=2):
            metrics, _, bootstrap, correctness = score_tables(root)
            geometry_manifest = compare_geometry(root, skip_umap=skip_umap, progress=status)
        if skip_umap:
            raise ValueError('a final complete report requires both UMAP panels')
        status('writing_report'); path = render_report(root, metrics, bootstrap, correctness)
        import re
        links = [p for p in re.findall(r'\]\(([^)]+)\)', path.read_text())
                 if not p.startswith(('http:', 'https:', '#'))]
        if any(not (report / p).is_file() or (report / p).stat().st_size == 0 for p in links):
            raise ValueError('report contains a missing or empty local link')
        verification = {'complete': True, 'report': str(path), 'report_sha256': sha(path),
            'new_training_runs': 3, 'reused_v1_runs': 3, 'all_genes': GENES, 'all_cells': CELLS,
            'geometry_complete': geometry_manifest['complete'], 'all_report_links_valid': True,
            'code_sha256': sha(__file__),
            'artifact_sha256': {str(p.relative_to(report)): sha(p) for p in report.rglob('*')
                if p.is_file() and p.suffix in ('.png', '.pdf', '.tsv', '.md')},
            'score_manifest_sha256': sha(report / 'score_comparison_manifest.json'),
            'geometry_manifest_sha256': sha(root / 'results' / NAME / 'comparison/geometry_manifest.json')}
        atomic_json(report / 'final_verification.json', verification)
        readme = root / 'README.md'
        if readme.exists():
            source = readme.read_text()
            start, end = '<!--v3-current-->', '<!--/v3-current-->'
            if start in source and end in source:
                left, tail = source.split(start, 1); _, right = tail.split(end, 1)
                block = (f'\n**v3 GNN 제거 비교 완료.** 새 3-seed 학습과 전체 세포 embedding, '
                    f'질환 분류·kNN·UMAP 평가를 완료했다. [보고서](reports/{NAME}/report.md) · '
                    f'[최종 검증](reports/{NAME}/final_verification.json)\n')
                temporary = readme.with_name('README.partial.md')
                temporary.write_text(left + start + block + end + right); temporary.replace(readme)
        status('complete', report=str(path)); return verification
    except BaseException as error:
        status('failed', error=repr(error)); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--skip-umap', action='store_true')
    args = parser.parse_args(); compare(args.root, skip_umap=args.skip_umap)


if __name__ == '__main__':
    main()

