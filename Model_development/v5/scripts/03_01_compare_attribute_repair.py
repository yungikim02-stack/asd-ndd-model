#!/usr/bin/env python3
"""Compare corrected v5 E1 with the completed full-master v3 using saved outputs.

All report writes stay inside v5. The original v3 predictions/checkpoints are
read-only. This compares a bundle of E1 corrections, not a projector-only ablation.
"""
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
V3 = ROOT.parent / 'v3'
sys.path.insert(0, str(V0 / 'scripts'))
import train_model as training
import compare_text_encoder_embeddings as geometry
from compare_text_encoder_scores import (
    sha, atomic_json, atomic_tsv, aligned_probabilities, bootstrap_score_metrics,
    stratified_donor_weights, paired_correctness, benjamini_hochberg,
    conditional_disease_scores, save_figure,
)

NAME = 'attribute_repair_20261202'
NEW_ARMS = ('attribute_repair',)
ARMS = ('v3_reference', 'attribute_repair')
LABELS = {'v3_reference': 'v3 original E1', 'attribute_repair': 'v5 corrected E1'}
KOREAN = {'v3_reference': 'v3 기존 E1', 'attribute_repair': 'v5 이름–속성 E1'}
COLORS = {'v3_reference': '#078995', 'attribute_repair': '#d08c3b'}
SEEDS = (20261126, 20261127, 20261128)
CONTRASTS = (('attribute_repair', 'v3_reference'),)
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


def settings(root, config_path=None):
    path = Path(config_path) if config_path else Path(root) / 'configs' / f'{NAME}.json'
    return read(path) if path.exists() else {}


def run_folder(root, arm, seed=None, config_path=None):
    config = settings(root, config_path)
    if arm == 'v3_reference':
        path = Path(config.get('baseline_reference', V3 / 'results/no_gnn_prior_20261201/no_gnn'))
    elif arm == 'attribute_repair':
        path = Path(root) / 'results' / NAME / arm
    else:
        raise ValueError(f'unknown comparison arm: {arm}')
    return path / f'seed_{seed}' if seed is not None else path


def verify_runs(root, config_path=None):
    root = Path(root); output = root / 'results' / NAME
    manifest = read(output / 'training_manifest.json')
    if (not manifest.get('complete') or manifest.get('runs_completed') != 3
            or tuple(manifest.get('arms', ())) != NEW_ARMS
            or tuple(manifest.get('seeds', ())) != SEEDS):
        raise ValueError('all three fixed-protocol v5 fits must complete first')
    baseline = run_folder(root, 'v3_reference', config_path=config_path).resolve()
    if baseline.is_relative_to(root.resolve()):
        raise ValueError('v3 reference must stay outside the writable v5 tree')
    inputs = {str(output / 'training_manifest.json'): sha(output / 'training_manifest.json')}
    for arm in ARMS:
        for seed in SEEDS:
            folder = run_folder(root, arm, seed, config_path)
            run = read(folder / 'run_manifest.json')
            if (not run.get('complete') or run.get('seed') != seed
                    or run.get('updates_completed') != 2580
                    or run.get('all_master_cells_in_readout') != CELLS):
                raise ValueError(f'completed full-cohort run required: {arm}/{seed}')
            if arm == 'attribute_repair':
                if run.get('execution_binding') != manifest['execution_binding']:
                    raise ValueError('v5 run binding differs from the frozen protocol')
                for flag in ('true_name_attribute_pairs', 'invalid_attributes_excluded',
                             'canonical_prior_from_name', 'reconstruction_loss_removed'):
                    if run.get(flag) is not True:
                        raise ValueError(f'corrected E1 guard missing: {flag}')
                if run.get('source_data_modified') is not False:
                    raise ValueError('source data must remain unmodified')
            for filename in ('run_manifest.json', 'test_donor_predictions.tsv', 'best_model.pt', 'evaluation.json'):
                path = folder / filename
                inputs[str(path)] = sha(path)
    return manifest, inputs


def score_tables(root, config_path=None):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    report.mkdir(parents=True, exist_ok=True)
    manifest, inputs = verify_runs(root, config_path)
    preparation = read(V0 / 'results/prepared_20261126/preparation_manifest.json')
    classes = preparation['class_to_index']
    class_names = [name for name, _ in sorted(classes.items(), key=lambda pair: pair[1])]
    reference = pd.read_csv(run_folder(root, 'v3_reference', SEEDS[0], config_path) / 'test_donor_predictions.tsv', sep='\t')
    donor_ids, truth = reference.donor_id.tolist(), reference.class_index.to_numpy(dtype=int)
    if len(donor_ids) != 185 or len(set(donor_ids)) != 185 or set(truth) != set(range(14)):
        raise ValueError('original 185-donor / 14-class test cohort is required')
    rows, disease_rows, per_class, matrices, probabilities = [], [], [], [], {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = run_folder(root, arm, seed, config_path)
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
                'corrected_name_attribute_E1': arm == 'attribute_repair'})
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
    weights = stratified_donor_weights(truth, repeats=1999, seed=20261202)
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
        'bootstrap_repeats': 1999, 'bootstrap_seed': 20261202,
        'bootstrap_scope': 'fixed selected primary models; diagnosis-stratified paired donor samples',
        'BH_family': 'one predefined exact McNemar correctness test; q=p; not an AUROC test',
        'E1_changes_are_a_bundle': True,
        'GG_and_DG_relations_retained_for_contrastive_losses': True,
        'same_primary_projector_and_E2': True,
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
               xticklabels=['v3 original', 'v5 corrected'])
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Bars: three-seed mean; points: individual seeds. E1 corrected; E2 protocol retained.')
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


def compare_geometry(root, *, config_path=None, skip_umap=False, progress=None):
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
    prior_proof = V3 / 'results/no_gnn_prior_20261201/comparison/panel_alignment.json'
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
    details, zero_tables, coordinates, sources, umap_settings, quality = [], [], {}, {}, {}, []
    for arm in ARMS:
        if progress: progress('geometry_panel', arm=arm)
        path = run_folder(root, arm, SEEDS[0], config_path) / 'cell_embeddings.npy'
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
                raise ValueError('v3 and v5 E2 embeddings must both have 128 dimensions')
            if geometry.stat_identity(path) != identity:
                raise ValueError('full embedding changed during fixed-panel collection')
            temporary = sample_path.with_suffix('.partial.npy')
            np.save(temporary, vectors, allow_pickle=False); temporary.replace(sample_path)
            atomic_json(sidecar, {'binding': cache_binding, 'sha256': sha(sample_path)})
        if vectors.shape != (len(panel), 128):
            raise ValueError('both cached E2 panels must retain the same 128 dimensions')
        quality.append(embedding_quality(vectors, arm))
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
    atomic_tsv(directory / 'sample_embedding_quality.tsv', pd.DataFrame(quality))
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
        geometry.plot_umaps(panel, {LABELS[arm]: coordinates[arm] for arm in ARMS}, 'E2', figure_dir,
            arms=tuple(LABELS[arm] for arm in ARMS), filename_suffix='attribute_repair')
    manifest = {'complete': not skip_umap, 'representations': ['E2'], 'arms': list(ARMS),
        'primary_seed': SEEDS[0], 'panel_cells': len(panel), 'panel_queries': int(panel.is_query.sum()),
        'k_values': [10, 30, 50], 'same_donor_excluded': True,
        'independent_cosine_umap': True, 'umap_settings': umap_settings,
        'panel_alignment': alignment, 'input_arrays': sources,
        'geometry_code_sha256': sha(geometry.__file__), 'driver_code_sha256': sha(__file__)}
    atomic_json(directory / 'geometry_manifest.json', manifest)
    return manifest


def embedding_quality(vectors, arm):
    """Small-panel numerical audit; never imply a full-array finite scan."""
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not len(vectors) or not np.isfinite(vectors).all():
        raise ValueError('sampled embeddings must be a nonempty finite matrix')
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    nonzero = norms > geometry.ZERO_EPSILON
    directional = vectors[nonzero] / norms[nonzero, None]
    return {'variant': arm, 'scope': 'original_fixed_16000_cell_panel',
        'cells': len(vectors), 'dimensions': vectors.shape[1], 'all_sample_values_finite': True,
        'zero_vectors': int((~nonzero).sum()), 'maximum_absolute_value': float(np.max(np.abs(vectors))),
        'minimum_norm': float(norms.min()), 'median_norm': float(np.median(norms)),
        'maximum_norm': float(norms.max()),
        'constant_nonzero_cosine_direction': bool(len(directional) > 1
            and not np.any(np.ptp(directional, axis=0) > 1e-7))}


def reuse_geometry_results(root, config_path=None):
    """Reuse completed geometry for a prose/figure-layout correction only."""
    root = Path(root); directory = root / 'results' / NAME / 'comparison'
    report = root / 'reports' / NAME
    path = directory / 'geometry_manifest.json'; manifest = read(path)
    if not manifest.get('complete') or tuple(manifest.get('arms', ())) != ARMS:
        raise ValueError('complete matched geometry is required for report-only reuse')
    panel_path = V0 / 'results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz'
    panel = geometry.load_panel(panel_path)
    inputs, coordinates = {}, {}
    for arm in ARMS:
        source = run_folder(root, arm, SEEDS[0], config_path) / 'cell_embeddings.npy'
        if manifest['input_arrays'][arm]['full_array_stat'] != geometry.stat_identity(source):
            raise ValueError('full embedding identity changed; geometry cannot be reused')
        sample = directory / f'{arm}_E2_sample.npy'
        if sha(sample) != manifest['input_arrays'][arm]['panel_array_sha256']:
            raise ValueError('sampled embedding changed; geometry cannot be reused')
        sample_proof = read(sample.with_suffix('.json'))
        if (sample_proof.get('binding', {}).get('panel_sha256') != sha(panel_path)
                or sample_proof.get('binding', {}).get('source') != geometry.stat_identity(source)):
            raise ValueError('saved panel annotation/source binding changed; geometry cannot be reused')
        umap = directory / f'{arm}_E2_umap.tsv'
        saved = pd.read_csv(umap, sep='\t', usecols=['master_row', 'UMAP_1', 'UMAP_2'])
        rows = saved.master_row.to_numpy()
        if not np.array_equal(rows, panel.master_row.to_numpy()):
            raise ValueError('saved UMAP rows differ from the fixed comparison panel')
        inputs[str(sample)] = sha(sample); inputs[str(umap)] = sha(umap)
        coordinates[LABELS[arm]] = saved[['UMAP_1', 'UMAP_2']].to_numpy()
    summary_path = directory / 'knn_summary.tsv'
    summary = pd.read_csv(summary_path, sep='\t')
    expected = {(arm, scope, k) for arm in ARMS for scope in geometry.SCOPES for k in (10, 30, 50)}
    actual = set(summary[['arm', 'scope', 'k']].itertuples(index=False, name=None))
    if actual != expected or len(summary) != len(expected):
        raise ValueError('saved kNN summary does not contain the complete matched grid')
    for stem in ('knn_cell_type_purity', 'umap_E2_attribute_repair'):
        for suffix in ('png', 'pdf'):
            figure = report / 'figures' / f'{stem}.{suffix}'
            if not figure.is_file() or not figure.stat().st_size:
                raise ValueError('saved geometry figure is missing or empty')
            inputs[str(figure)] = sha(figure)
    inputs[str(summary_path)] = sha(summary_path)
    # Only titles/layout are redrawn; the saved coordinate values are unchanged.
    geometry.plot_umaps(panel, coordinates, 'E2', report / 'figures',
        arms=tuple(LABELS[arm] for arm in ARMS), filename_suffix='attribute_repair')
    atomic_json(report / 'geometry_results_reused.json', {'complete': True,
        'geometry_manifest_sha256': sha(path), 'original_driver_code_sha256': manifest.get('driver_code_sha256'),
        'report_driver_code_sha256': sha(__file__), 'original_panel_sha256': sha(panel_path),
        'source_embeddings_and_sample_vectors_unchanged': True,
        'knn_or_UMAP_refitted': False, 'UMAP_titles_redrawn_from_saved_coordinates': True,
        'inputs_sha256': inputs,
        'updated_UMAP_figure_sha256': {suffix: sha(report / 'figures' / f'umap_E2_attribute_repair.{suffix}')
                                      for suffix in ('png', 'pdf')}})
    return {**manifest, 'report_only_reuse': True}


def explicit_bool(series, name):
    """Interpret saved audit booleans without treating the string False as True."""
    values = series.astype(str).str.lower().str.strip()
    if not values.isin(['true', 'false', '1', '0']).all():
        raise ValueError(f'{name} requires explicit boolean values')
    return values.isin(['true', '1'])


def coverage_tables(root, config_path=None):
    """Compare actual biological attribute coverage, not nonempty placeholders."""
    root = Path(root); config = settings(root, config_path)
    assets = Path(config.get('assets', f'assets/{NAME}'))
    if not assets.is_absolute(): assets = root / assets
    path = assets / 'node_audit.tsv'
    audit = pd.read_csv(path, sep='\t', keep_default_na=False)
    required = {'node_id', 'node_type', 'attribute_available', 'has_GG', 'has_DG'}
    if not required <= set(audit):
        raise ValueError(f'attribute audit is missing columns: {sorted(required - set(audit))}')
    if audit.node_id.duplicated().any():
        raise ValueError('attribute audit must contain exactly one row per node')
    if not audit.node_type.isin(['gene', 'disease']).all():
        raise ValueError('attribute audit node type must be gene or disease')
    for column in ('attribute_available', 'has_GG', 'has_DG'):
        audit[column] = explicit_bool(audit[column], column)
    genes = audit.loc[audit.node_type.eq('gene')].copy()
    diseases = audit.loc[audit.node_type.eq('disease')].copy()
    if len(genes) != GENES or len(diseases) != CLASSES - 1:
        raise ValueError('attribute audit must retain every canonical gene and non-Control disease')
    old_nodes = pd.read_csv(V0 / 'assets/full_master_prior_20261126/nodes.tsv', sep='\t', keep_default_na=False)
    if old_nodes.gene_id.duplicated().any() or set(old_nodes.gene_id) != set(genes.node_id):
        raise ValueError('v3/v5 gene audit universes differ')
    old_gene_mask = explicit_bool(old_nodes.description_available, 'v3 description_available')
    original = dict(zip(old_nodes.gene_id, old_gene_mask))
    old_disease_path = V1 / 'assets/disease_prior_20261201/disease_nodes.tsv'
    old_disease = pd.read_csv(old_disease_path, sep='\t', keep_default_na=False)
    # MS's old "description" is only the repeated class abbreviation. Explicitly
    # reject labels/names/empty strings instead of counting any nonempty cell.
    old_disease_mask = {f'DISEASE::{r.class_label}': bool(str(r.description).strip())
        and str(r.description).strip().lower() not in
            {str(r.class_label).strip().lower(), str(r.name).strip().lower()}
        for r in old_disease.itertuples(index=False)}
    if set(old_disease_mask) != set(diseases.node_id):
        raise ValueError('v3/v5 disease audit universes differ')
    rows = []
    for arm in ARMS:
        for kind, frame, old_mask in (('gene', genes, original), ('disease', diseases, old_disease_mask)):
            attribute = (frame.attribute_available.to_numpy() if arm == 'attribute_repair'
                         else frame.node_id.map(old_mask).to_numpy(dtype=bool))
            relation = (frame.has_GG | frame.has_DG).to_numpy()
            rows.append({'variant': arm, 'node_type': kind, 'nodes': len(frame),
                'real_attribute_nodes': int(attribute.sum()),
                'no_attribute_with_relation': int((~attribute & relation).sum()),
                'no_attribute_no_relation': int((~attribute & ~relation).sum()),
                'actual_attribute_objective': ('same-input projection alignment' if arm == 'v3_reference'
                                                else 'name-to-real-attribute contrastive'),
                'attribute_objective_eligible_nodes': len(frame) if arm == 'v3_reference' else int(attribute.sum())})
    table = pd.DataFrame(rows)
    report = root / 'reports' / NAME
    atomic_tsv(report / 'attribute_coverage.tsv', table)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, kind in zip(axes, ('gene', 'disease')):
        selected = table.loc[table.node_type.eq(kind)].set_index('variant').reindex(ARMS)
        bottom = np.zeros(len(ARMS))
        for key, label, color in (
            ('real_attribute_nodes', 'Real additional attribute', '#228b8d'),
            ('no_attribute_with_relation', 'Name/ID only + GG/DG relation', '#d6a638'),
            ('no_attribute_no_relation', 'Name/ID only, no GG/DG relation', '#a7adb6')):
            values = selected[key].to_numpy()
            ax.bar(range(2), values, bottom=bottom, label=label, color=color)
            for x, value, offset in zip(range(2), values, bottom):
                if value: ax.text(x, offset + value / 2, f'{int(value):,}', ha='center', va='center', fontsize=9)
            bottom += values
        ax.set(xticks=range(2), xticklabels=['v3 original', 'v5 corrected'], ylabel='Nodes',
               title='Gene input coverage' if kind == 'gene' else 'Disease input coverage')
    axes[-1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.suptitle('Real attribute availability and positive external relation support')
    save_figure(fig, report / 'figures', 'attribute_coverage')
    atomic_json(report / 'coverage_manifest.json', {'complete': True,
        'node_audit_path': str(path), 'node_audit_sha256': sha(path),
        'original_gene_nodes_sha256': sha(V0 / 'assets/full_master_prior_20261126/nodes.tsv'),
        'original_disease_nodes_sha256': sha(old_disease_path),
        'GG_DG_universe_retained': True,
        'nonempty_placeholder_does_not_count_as_real_attribute': True})
    return table


def per_class_figure(root):
    report = Path(root) / 'reports' / NAME
    table = pd.read_csv(report / 'primary_per_class_metrics.tsv', sep='\t')
    classes = table.loc[table.variant.eq(ARMS[0])].sort_values('class_index').diagnosis.tolist()
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    for i, arm in enumerate(ARMS):
        values = table.loc[table.variant.eq(arm)].sort_values('class_index')
        ax.bar(np.arange(CLASSES) + (i - .5) * .34, values.recall, width=.34,
               color=COLORS[arm], label=LABELS[arm])
    ax.set(xticks=range(CLASSES), xticklabels=classes, ylim=(0, 1.05),
           ylabel='Recall', title='Primary seed: diagnostic-class recall')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1)); ax.grid(axis='y', alpha=.2)
    save_figure(fig, report / 'figures', 'primary_class_recall')


def source_only_context(root, config_path=None):
    evaluation = read(run_folder(root, 'v3_reference', SEEDS[0], config_path) / 'evaluation.json')
    baseline = evaluation.get('source_only_baseline', {})
    test = baseline.get('splits', {}).get('test', {})
    report = Path(root) / 'reports' / NAME
    value = {'available': bool(baseline.get('available') and test),
             'source': str(run_folder(root, 'v3_reference', SEEDS[0], config_path) / 'evaluation.json')}
    if value['available']:
        value.update(features=baseline.get('features'), class_weight=baseline.get('class_weight'),
            macro_OVR_AUROC=test['auroc_ovr_macro'], balanced_accuracy=test['balanced_accuracy'],
            macro_f1=test['macro_f1'], test_donors=test['donors'])
    atomic_json(report / 'source_only_context.json', value)
    return value


def circular_derangement(size, seed=20261202):
    """One reproducible circular mismatch with no self-paired node IDs."""
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError('a mismatched attribute reference requires at least two nodes')
    shift = int(np.random.default_rng(seed).integers(1, size))
    permutation = np.roll(np.arange(size), shift)
    if np.any(permutation == np.arange(size)):
        raise AssertionError('mismatched attribute reference contains a self pair')
    return permutation


def cosine_pair_gap(name_vectors, attribute_vectors, permutation):
    """Same-node cosine minus a fixed, distinct-node attribute reference."""
    names = np.asarray(name_vectors, dtype=np.float64)
    attributes = np.asarray(attribute_vectors, dtype=np.float64)
    permutation = np.asarray(permutation)
    if (names.ndim != 2 or attributes.shape != names.shape or len(names) < 2
            or not np.isfinite(names).all() or not np.isfinite(attributes).all()):
        raise ValueError('name and attribute representations must be matching finite matrices')
    if (permutation.shape != (len(names),) or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(len(names)))
            or np.any(permutation == np.arange(len(names)))):
        raise ValueError('mismatched attribute reference must be a permutation without self pairs')
    name_norms, attribute_norms = np.linalg.norm(names, axis=1), np.linalg.norm(attributes, axis=1)
    if np.any(name_norms <= 1e-15) or np.any(attribute_norms <= 1e-15):
        raise ValueError('cosine alignment diagnostic requires nonzero vectors')
    names = names / name_norms[:, None]
    attributes = attributes / attribute_norms[:, None]
    matched = np.sum(names * attributes, axis=1)
    mismatched = np.sum(names * attributes[permutation], axis=1)
    return matched, mismatched, matched - mismatched


def e1_alignment_diagnostic(root, config_path=None, *, gene_sample_size=1000, sample_seed=20261202):
    """CPU-only training-pool mechanism check, not held-out biological validation.

    The projector is the first randomly initialized module in the unchanged v3
    initialization order. Recreating this Linear/LN/GELU module with the original
    CPU seed reproduces its initial weights without allocating the full E1 graph.
    """
    import torch
    from torch import nn
    root = Path(root); config = settings(root, config_path)
    assets = Path(config.get('assets', f'assets/{NAME}'))
    if not assets.is_absolute(): assets = root / assets
    folder = run_folder(root, 'attribute_repair', config_path=config_path)
    report = root / 'reports' / NAME; report.mkdir(parents=True, exist_ok=True)
    prior_path = folder / 'prior_manifest.json'; prior = read(prior_path)
    if not prior.get('complete') or prior.get('updates') != 1000:
        raise ValueError('alignment diagnostic requires the completed v5 E1 checkpoint')
    checkpoint_path = folder / 'first_encoder.pt'
    binding = {'asset_manifest_sha256': sha(assets / 'asset_manifest.json'),
        'prior_manifest_sha256': sha(prior_path),
        'checkpoint': geometry.stat_identity(checkpoint_path),
        'initial_projector_seed': int(config.get('first_encoder_seed', SEEDS[0])),
        'gene_sample_size': gene_sample_size, 'sample_seed': sample_seed,
        'report_driver_sha256': sha(__file__)}
    target = report / 'e1_alignment_diagnostic.json'; node_path = report / 'e1_alignment_diagnostic.tsv'
    if target.exists() and node_path.exists():
        cached = read(target)
        if cached.get('binding') == binding and cached.get('per_node_sha256') == sha(node_path):
            return cached
    if sha(checkpoint_path) != prior.get('outputs_sha256', {}).get('first_encoder.pt'):
        raise ValueError('E1 checkpoint changed before the alignment diagnostic')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('execution_binding') != prior.get('execution_binding'):
        raise ValueError('E1 checkpoint binding differs from its completed manifest')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(binding['initial_projector_seed'])
        initial = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU()).cpu().eval()
        trained = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU()).cpu().eval()
    prefix = 'encoder.project.'
    state = {key[len(prefix):]: value for key, value in checkpoint['state_dict'].items() if key.startswith(prefix)}
    trained.load_state_dict(state, strict=True)
    del checkpoint, state
    node_audit = pd.read_csv(assets / 'node_audit.tsv', sep='\t', keep_default_na=False)
    records, summaries, samples = [], [], {}
    with torch.inference_mode(), threadpool_limits(limits=2):
        for group_index, kind in enumerate(('gene', 'disease')):
            ids = node_audit.loc[node_audit.node_type.eq(kind), 'node_id'].to_numpy()
            mask = np.load(assets / f'{kind}_attribute_mask.npy', allow_pickle=False)
            indices = np.flatnonzero(mask)
            if len(mask) != len(ids): raise ValueError('alignment audit IDs and attribute masks differ')
            if kind == 'gene':
                if len(indices) < gene_sample_size:
                    raise ValueError('fewer valid gene attributes than the fixed diagnostic sample')
                indices = np.sort(np.random.default_rng(sample_seed).choice(indices, size=gene_sample_size, replace=False))
            elif len(indices) != CLASSES - 1:
                raise ValueError('all thirteen real disease attributes are required by this diagnostic')
            permutation = circular_derangement(len(indices), sample_seed + group_index)
            samples[kind] = {'nodes': len(indices), 'node_ids': ids[indices].tolist(),
                'attribute_reference_ids': ids[indices][permutation].tolist(),
                'permutation_has_no_fixed_points': True}
            name_features = np.load(assets / f'{kind}_name_features.npy', mmap_mode='r', allow_pickle=False)
            attribute_features = np.load(assets / f'{kind}_attribute_features.npy', mmap_mode='r', allow_pickle=False)
            names = torch.from_numpy(np.array(name_features[indices], dtype=np.float32, copy=True))
            attributes = torch.from_numpy(np.array(attribute_features[indices], dtype=np.float32, copy=True))
            for stage, projector in (('initial', initial), ('trained', trained)):
                matched, mismatched, gap = cosine_pair_gap(projector(names).numpy(),
                    projector(attributes).numpy(), permutation)
                summaries.append({'node_type': kind, 'stage': stage, 'nodes': len(indices),
                    'same_pair_cosine_mean': float(matched.mean()),
                    'mismatched_pair_cosine_mean': float(mismatched.mean()),
                    'same_minus_mismatched_mean': float(gap.mean()),
                    'same_minus_mismatched_median': float(np.median(gap)),
                    'fraction_same_above_reference': float(np.mean(gap > 0))})
                records.extend({'node_type': kind, 'node_id': str(ids[index]), 'stage': stage,
                    'reference_attribute_node_id': str(ids[indices[permutation[position]]]),
                    'same_pair_cosine': matched[position], 'mismatched_pair_cosine': mismatched[position],
                    'same_minus_mismatched': gap[position]} for position, index in enumerate(indices))
    atomic_tsv(node_path, pd.DataFrame(records))
    result = {'complete': True, 'binding': binding,
        'scope': 'eligible_E1_training_pool_diagnostic_not_held_out_validation',
        'same_sample_and_mismatch_reference_before_after': True,
        'mismatch_reference': 'one seeded nonzero circular shift separately within genes and diseases',
        'initialization': 'original CPU seed; first-created Linear768→128/LayerNorm/GELU projection',
        'initial_weights_match_original_module_creation_order': True,
        'patient_expression_or_diagnosis_used': False, 'GPU_used': False,
        'biological_or_generalization_validation': False,
        'not_every_eligible_pair_was_necessarily_drawn_during_training': True,
        'mismatched_nodes_are_not_experimentally_proven_biological_negatives': True,
        'summary': summaries, 'samples': samples, 'per_node_sha256': sha(node_path),
        'created_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')}
    atomic_json(target, result)
    return result


def metric_direction_statement(differences):
    """State the direction of observed seed means without implying significance."""
    names = {'macro_OVR_AUROC': 'Macro AUROC', 'balanced_accuracy': 'BA',
             'macro_f1': 'Macro F1', 'control_recall': 'Control recall', 'accuracy': 'Accuracy'}
    lower = [label for key, label in names.items() if differences[key] < -1e-12]
    higher = [label for key, label in names.items() if differences[key] > 1e-12]
    same = [label for key, label in names.items() if abs(differences[key]) <= 1e-12]
    parts = []
    if lower: parts.append('·'.join(lower) + '은 낮아졌다.')
    if higher: parts.append('·'.join(higher) + '은 높아졌다.')
    if same: parts.append('·'.join(same) + '는 같았다.')
    return '세 seed 평균에서 ' + ' '.join(parts)


def render_report(root, metrics, bootstrap, correctness, coverage, source_context, config_path=None):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    endpoints = ['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall', 'accuracy']
    summary = metrics.groupby('variant')[endpoints].agg(['mean', 'std'])
    knn = pd.read_csv(output / 'comparison/knn_summary.tsv', sep='\t')
    strict = knn.loc[knn.scope.eq('test_query_train_reference') & knn.k.eq(30)]
    rows = []
    for arm in ARMS:
        row = {'조건': KOREAN[arm]}
        for key, title in (('macro_OVR_AUROC', 'Macro AUROC'), ('balanced_accuracy', 'BA'),
                           ('macro_f1', 'Macro F1'), ('control_recall', 'Control recall'), ('accuracy', 'Accuracy')):
            row[title] = f'{summary.loc[arm, (key, "mean")]:.3f} ± {summary.loc[arm, (key, "std")]:.3f}'
        selected = strict.loc[strict.arm.eq(arm), 'cell_type_donor_macro_cell_type_purity']
        if len(selected) != 1: raise ValueError('one primary k=30 purity value is required per condition')
        row['kNN 순도 k=30'] = selected.iloc[0]
        rows.append(row)
    differences = {key: float(summary.loc[ARMS[1], (key, 'mean')] - summary.loc[ARMS[0], (key, 'mean')])
                   for key in endpoints}
    delta = differences['macro_OVR_AUROC']
    direction = '높았다' if delta > 0 else ('낮았다' if delta < 0 else '같았다')
    metric_direction = metric_direction_statement(differences)
    core_differences = [differences[key] for key in ('macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall')]
    clinical_gain = ('여러 지표의 평균이 함께 높아졌지만, 구간과 새 연구 검증을 함께 확인해야 한다.'
        if all(value >= -1e-12 for value in core_differences) and any(value > 1e-12 for value in core_differences)
        else '이번 수정의 평균 분류 지표에서 일관된 성능 이득을 확인하지 못했다.')
    primary = bootstrap.loc[bootstrap.metric.isin(['macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1'])]
    auc_interval = primary.loc[primary.metric.eq('macro_OVR_AUROC')].iloc[0]
    interval_statement = ('주 seed의 AUROC 차이 구간이 0을 포함해 우위를 확정하기 어렵다.'
        if auc_interval.ci_lower_95 <= 0 <= auc_interval.ci_upper_95
        else '주 seed의 AUROC 차이 구간은 0을 포함하지 않는다. 이는 고정된 모델과 현재 테스트 코호트에 조건부인 결과다.')
    coverage_display = coverage[['variant', 'node_type', 'nodes', 'real_attribute_nodes',
                                 'no_attribute_with_relation', 'no_attribute_no_relation']].rename(columns={
        'variant': '조건', 'node_type': '노드', 'nodes': '전체', 'real_attribute_nodes': '실제 속성 있음',
        'no_attribute_with_relation': '속성 없음·관계 있음', 'no_attribute_no_relation': '속성·관계 없음'})
    coverage_display['조건'] = coverage_display['조건'].map(KOREAN)
    tests = correctness[['candidate', 'baseline', 'baseline_only_correct', 'candidate_only_correct',
                         'p_exact_McNemar', 'q_BH_one_predefined_contrast']]
    source_text = ('기존 출처 정보만 사용한 분류기의 같은 테스트 결과는 '
        f"Macro AUROC **{source_context['macro_OVR_AUROC']:.4f}**, BA **{source_context['balanced_accuracy']:.4f}**, "
        f"Macro F1 **{source_context['macro_f1']:.4f}**다. "
        '이 분류기는 RNA 없이 donor의 데이터셋별 세포 비율로 진단을 예측했다. '
        '출처와 진단의 연관이 강하므로 높은 AUROC 전체를 질환 생물학의 보존으로 해석할 수 없다.'
        if source_context.get('available') else '출처만 사용한 기존 분류기 결과가 없어 이 문서에서는 수치를 제시하지 않는다.')
    alignment_path = report / 'e1_alignment_diagnostic.json'
    if alignment_path.exists():
        alignment = read(alignment_path)
        align_rows = pd.DataFrame(alignment['summary'])
        alignment_lines = []
        for kind, label in (('gene', '유전자 1,000개'), ('disease', '질환 13개')):
            selected = align_rows.loc[align_rows.node_type.eq(kind)].set_index('stage')
            before = selected.loc['initial', 'same_minus_mismatched_mean']
            after = selected.loc['trained', 'same_minus_mismatched_mean']
            alignment_lines.append(f'{label}의 같은 쌍 cosine − 다른 노드 속성 cosine 평균은 '
                                   f'학습 전 **{before:.4f}**, 학습 후 **{after:.4f}**다.')
        alignment_text = (' '.join(alignment_lines) + '\n\n'
            '고정 seed로 실제 속성이 있는 유전자 1,000개와 질환 13개를 골라, 같은 노드의 이름–속성과 '
            '다른 노드의 속성을 비교했다. 같은 노드를 다시 짝짓지 않는 순환 이동을 그룹별로 고정해 '
            '학습 전후에 동일한 참조를 사용했다. 이는 **E1 학습 대상에서의 정렬 진단**이며, 새로운 속성·'
            '새 코호트의 일반화나 실제 생물학적 기능 검증이 아니다. 대비 속성도 검증된 생물학적 음성을 뜻하지 않는다. '
            '적격 쌍 모두가 E1 업데이트에서 실제 추출되었다고 보장하지 않는다. '
            '[수치와 표본](e1_alignment_diagnostic.json) · [노드별 값](e1_alignment_diagnostic.tsv)')
    else:
        alignment_text = '학습 전후 이름–속성 정렬 진단 파일이 없어 해당 수치를 제시하지 않는다.'
    text = f'''# v3–v5 비교: 이름–속성 대조학습으로 수정한 E1

완료: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')} · 학습 서버 · 물리 GPU1

v5의 세 seed 평균 Macro AUROC는 v3보다 **{abs(delta):.4f} {direction}**. 평균 차이는 **v5 − v3 = {delta:+.4f}**다. BA 차이는 **{differences['balanced_accuracy']:+.4f}**, Macro F1 차이는 **{differences['macro_f1']:+.4f}**, Control recall 차이는 **{differences['control_recall']:+.4f}**다. {interval_statement}

## 1. 무엇을 바꿨나

v3의 속성 대조학습은 동일한 BioBERT 입력을 두 projection으로 변환해 정렬했다. 이름·ID만 있는 유전자도 참여했다. v5는 이름과 실제 기능 설명·질환 정의를 별도로 인코딩해 양성 쌍을 만들고, 추가 속성이 없는 노드를 해당 손실에서 제외한다. 외부 GG·DG 연결이 있으면 관계 대조학습에는 참여한다.

| 요소 | v3 기존 E1 | v5 수정 E1 |
|---|---|---|
| 속성 양성 쌍 | 동일 텍스트의 서로 다른 projection | 같은 노드의 이름 ↔ 실제 추가 속성 |
| 속성 부족 노드 | 동일 텍스트 정렬에 참여 | 속성 대조학습에서 제외 |
| 기능 설명·정의 보완 | 기존 스냅샷 | 출처·ID를 확인한 복구 정보 사용 |
| 최종 H/P 지식벡터 | 설명·대체 텍스트 경로 | 학습된 이름 경로 |
| 텍스트 특징 복원 | 128→768 복원 손실 사용 | 제거 |
| E1 주 projection | Linear 768→128 → LayerNorm → GELU | 동일 구조 |
| BioBERT | 전체 고정·padding 제외 token 평균 | 동일 방식 |
| GG·DG 관계 | 183,441 GG / 8,660 DG | 동일 연결 |
| E2와 분할·학습량 | 기존 v3 | 동일 |

별도 attribute projection과 복원 decoder를 제거해 E1 학습 파라미터는 **460,544 → 246,528개**다. 주 projection 구조와 E2는 유지한다.

이 비교는 **E1 설계 수정 묶음**을 평가한다. 이름 경로 선택, 실제 속성 쌍 구성, 속성 적격성, 일부 설명 복구, 복원 손실 제거가 함께 바뀌므로 차이를 특정 한 요소의 효과로 분리하지 않는다. 새 gated projector나 BioBERT 부분 미세조정은 이번 조건에 포함하지 않는다.

```text
유전자·질환 이름 ─→ 고정 BioBERT ─→ 공유 projection ─→ 이름 지식벡터 H/P
실제 기능 설명·정의 ─→ 고정 BioBERT ─→ 같은 projection ─→ 속성 벡터
                                             ↓
                         실제 이름–속성 대조학습 + GG/DG 관계 대조학습
                                             ↓ E1 학습 후 고정
전체 유전자 RNA의 logCP10K 가중 평균 → 훈련 통계로 표준화 → 기존 E2 MLP
                                             ↓
                      donor × 세포 유형 × 뇌 영역 평균 → 14개 진단 분류
```

E1은 외부 텍스트·관계만 사용한다. 환자 발현과 개인별 진단 라벨은 E1 학습에 쓰지 않는다. E2에서는 진단 CE와 donor SupCon을 사용하고, 정답 질환을 순전파 입력으로 선택하지 않는다. Control은 E1 노드에 없고 E2에서 대표 벡터를 학습한다.

## 2. 입력 정보의 범위

{markdown(coverage_display)}

![그림 1. 실제 추가 속성과 관계 정보의 범위](figures/attribute_coverage.png)

유전자와 질환을 따로 표시했다. 초록은 실제 추가 속성이 있는 노드, 노랑은 이름·ID 수준이지만 관계가 있는 노드, 회색은 두 근거가 모두 없는 노드다. 이름·ID·미확보 안내문·이름 반복은 실제 속성으로 세지 않았다. 회색 노드도 전체 유전자 표현·RNA 집계에는 남지만, 해당 노드에 직접 제공된 기능·관계 감독은 없다. 공유 projection이 만든 벡터를 풍부한 개별 생물학 지식으로 해석하지 않는다.

{alignment_text}

## 3. 데이터와 학습·평가 조건

**20,610,023 singlet 세포 × 78,414유전자**, 기존 **훈련 1,271 / 검증 364 / 테스트 185 donor 그룹**, 14개 진단을 유지했다. 새 v5 E1은 **1,000회** 업데이트했고, 고정한 후 E2를 **세 seed × 각 2,580회** 학습했다. v3의 완료된 세 seed 결과는 읽기 전용으로 재사용했다.

전체 유전자 readout과 주 seed의 전체 세포 embedding을 생성했다. E2 gradient 학습은 적격 훈련 donor×유형×영역 그룹에서 최대 32세포를 추출한다. 전체 세포를 매 업데이트나 매 epoch마다 모두 학습했다는 뜻은 아니다. 표준화는 훈련 donor만으로 계산한다. **전체 적격 검증 세포**의 donor·진단 균형 CE가 가장 낮은 체크포인트를 고른 뒤 테스트를 평가한다.

테스트는 이미 확인한 코호트를 재사용한다. 이번 결과는 탐색적 모델 비교이며 새 외부 코호트 검증이 아니다. donor 수는 통합 자료의 canonical/source 그룹 기준이며, 서로 다른 바이오뱅크의 실제 동일인 중복을 모두 확인한 것은 아니다.

## 4. 질환 분류와 세포 유형 보존

{markdown(pd.DataFrame(rows))}

분류 값은 **세 seed 평균 ± seed 표준편차**다. Macro AUROC는 14개 진단을 각각 나머지 진단과 구분하는 AUROC의 동일 가중 평균이며, ASD 대 Control만의 성능이나 정답률을 뜻하지 않는다. BA는 진단별 recall 평균, Macro F1은 진단별 F1 평균, Accuracy는 최종 정답 donor 비율이다. donor 확률은 그 donor의 유형×영역별 그룹 확률을 동일 가중 평균한다.

![그림 2. 세 seed의 질환 분류 지표](figures/metric_comparison.png)

막대는 평균, 검은 점은 개별 seed다. AUROC와 함께 Macro F1·BA·Control recall을 읽는다. 세 seed는 같은 테스트 donor를 공유하며, E1은 한 번만 학습했으므로 seed 표준편차가 E1 재학습의 불확실성까지 포함하지는 않는다.

![그림 3. 주 seed의 진단별 오분류](figures/primary_confusion_matrices.png)

행이 실제 진단, 열이 예측 진단이다. 색은 실제 진단별 비율, 숫자는 donor 수다. 대각선 밖으로 몰리는 진단이 있는지 확인한다.

![그림 4. 진단별 recall](figures/primary_class_recall.png)

각 실제 진단의 donor 중 해당 진단으로 맞힌 비율이다. Macro AUROC가 높아도 Control이나 특정 질환의 recall이 낮을 수 있다. 일부 질환은 테스트 donor가 2–4개이므로 한 명의 예측이 비율을 크게 바꾼다.

![그림 5. 질환별 Control 대비 AUROC](figures/disease_vs_control_auc.png)

14분류 확률의 `P(질환)/(P(질환)+P(Control))`를 사용한 세 seed 평균이다. 새 이진 분류기를 학습하지 않았다. 희소 질환의 수치를 확정적인 우열로 해석하지 않는다.

![그림 6. 세포 유형 kNN 순도](figures/knn_cell_type_purity.png)

v3와 같은 **16,000개 고유 세포·4,000개 query 패널**에서 cosine 거리와 k=10·30·50을 사용했다. 같은 donor의 세포는 이웃 후보에서 제외한다. 주 수치는 **테스트 query 대 훈련 reference**의 k=30이며, 유형 안에서 donor를 평균한 뒤 유형을 동일 가중 평균한다. 전체 세포쌍의 지표가 아니고, 순도에 대한 정식 유의성 검정은 하지 않았다.

![그림 7. 동일 세포 패널의 E2 UMAP](figures/umap_E2_attribute_repair.png)

위는 세포 유형, 아래는 진단이다. 동일 세포를 사용하되 각 모델에서 UMAP을 독립 적합했다. 패널 간 축·방향·거리 수치는 직접 비교하지 않는다. 모든 분할을 포함한 기술적 시각화이며, 일반화 판단은 분리한 테스트 donor 결과로 한다.

## 5. 같은 테스트 donor에서의 차이

{markdown(primary[['metric', 'difference', 'ci_lower_95', 'ci_upper_95']])}

차이는 **주 seed의 v5 − v3**다. 진단별 donor 수를 유지한 **1,999회 짝지은 부트스트랩**으로 개별 95% 구간을 계산했다. 위의 세 seed 평균 차이와 통계량이 다르다. 구간은 선택된 모델과 현재 코호트에 조건부이며 학습 재실행·새 연구의 불확실성이나 동시 구간 보정은 포함하지 않는다.

{markdown(tests)}

Exact McNemar는 두 모델의 donor별 정답/오답 차이를 검정한다. AUROC 차이의 p값이 아니다. 사전 지정 비교는 v5 대 v3 한 개이므로 **이 검정군의 BH q값은 p값과 같다**. 질환별 AUROC와 recall은 탐색적 분석이다.

## 6. 결론과 추가 검증

{metric_direction}

평균 AUROC 차이는 {delta:+.4f}, Macro F1 차이는 {differences['macro_f1']:+.4f}, Control recall 차이는 {differences['control_recall']:+.4f}다. {interval_statement} 주 seed의 F1·정답률 차이와 세 seed 평균은 서로 다른 통계량이므로 함께 읽는다.

이름–속성 정렬 진단은 E1이 해당 학습 목적을 반영했는지 확인한다. 그 정렬이 좋아져도 새로운 donor의 진단 구분이 함께 좋아진다는 뜻은 아니다. {clinical_gain} 또한 이 비교는 이름 경로 선택·속성 쌍·정보 복구·복원 항 제거를 함께 바꿨으므로, 지표 변화의 원인을 어느 한 변경으로 확정할 수 없다.

{source_text}

다음 검증은 연구 출처를 분리한 평가, 정보가 없는 유전자의 지식 집계 포함 여부, 실제 속성 대조학습과 복원 항 제거의 개별 효과다. projector와 BioBERT 미세조정은 E1 입력·쌍 정의를 고정한 뒤 별도 조건으로 비교한다.

## 7. 실행 환경과 결과 위치

- 서버: **d6**, 물리 **GPU1 RTX 3090 24 GiB**. 다른 GPU의 작업과 분리했다.
- Python: `/workspace/asd-ndd-model/.envs/gnn/bin/python`
- 새 모델·설정: `{root}`
- 학습 결과·전체 embedding·고정 패널 원표: `{output}`
- 보고서·그림·검정 표: `{report}`
- 읽기 전용 v3 기준 결과: `{run_folder(root, 'v3_reference', config_path=config_path)}`

분리된 서버 supervisor에서 실행하고, E1·발현 집계·E2 체크포인트로 재개한다. SSH·VS Code 연결 종료와 독립적으로 동작한다. 서버 재부팅 후에는 실행을 다시 시작해야 한다. 입력 자료와 기존 v3 모델·결과는 수정하지 않았다.
'''
    path = report / 'report.md'; temporary = path.with_suffix('.partial.md')
    temporary.write_text(text); temporary.replace(path)
    return path


def compare(root=ROOT, *, config_path=None, skip_umap=False, reuse_geometry=False):
    root = Path(root).resolve(); report = root / 'reports' / NAME
    report.mkdir(parents=True, exist_ok=True)
    def status(stage, **facts):
        atomic_json(report / 'comparison_status.json', {'stage': stage, 'complete': stage == 'complete',
            'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'), **facts})
    try:
        status('saved_prediction_audit')
        with threadpool_limits(limits=2):
            metrics, _, bootstrap, correctness = score_tables(root, config_path)
            status('attribute_coverage')
            coverage = coverage_tables(root, config_path)
            status('E1_alignment_diagnostic')
            e1_alignment_diagnostic(root, config_path)
            per_class_figure(root)
            source_context = source_only_context(root, config_path)
            if reuse_geometry:
                status('reusing_completed_geometry')
                geometry_manifest = reuse_geometry_results(root, config_path)
            else:
                geometry_manifest = compare_geometry(root, config_path=config_path, skip_umap=skip_umap, progress=status)
        if skip_umap:
            raise ValueError('a final complete report requires both UMAP panels')
        status('writing_report')
        path = render_report(root, metrics, bootstrap, correctness, coverage, source_context, config_path)
        import re
        links = [p for p in re.findall(r'\]\(([^)]+)\)', path.read_text())
                 if not p.startswith(('http:', 'https:', '#'))]
        if any(not (report / p).is_file() or (report / p).stat().st_size == 0 for p in links):
            raise ValueError('report contains a missing or empty local link')
        verification = {'complete': True, 'report': str(path), 'report_sha256': sha(path),
            'new_training_runs': 3, 'reused_v3_runs': 3, 'all_genes': GENES, 'all_cells': CELLS,
            'geometry_complete': geometry_manifest['complete'], 'all_report_links_valid': True,
            'geometry_report_only_reuse': bool(geometry_manifest.get('report_only_reuse')),
            'code_sha256': sha(__file__), 'E1_changes_are_a_bundle': True,
            'artifact_sha256': {str(p.relative_to(report)): sha(p) for p in report.rglob('*')
                if p.is_file() and p.suffix in ('.png', '.pdf', '.tsv', '.md')},
            'score_manifest_sha256': sha(report / 'score_comparison_manifest.json'),
            'geometry_manifest_sha256': sha(root / 'results' / NAME / 'comparison/geometry_manifest.json'),
            'coverage_manifest_sha256': sha(report / 'coverage_manifest.json')}
        verification['e1_alignment_diagnostic_sha256'] = sha(report / 'e1_alignment_diagnostic.json')
        if reuse_geometry:
            verification['geometry_results_reused_sha256'] = sha(report / 'geometry_results_reused.json')
        atomic_json(report / 'final_verification.json', verification)
        readme = root / 'README.md'
        if readme.exists():
            source = readme.read_text(); start, end = '<!--v5-current-->', '<!--/v5-current-->'
            if start in source and end in source:
                left, tail = source.split(start, 1); _, right = tail.split(end, 1)
                block = (f'\n**v5 E1 수정 비교 완료.** 이름–실제 속성 대조학습으로 새 E1을 학습하고, '
                    f'E2 세 seed·전체 세포 embedding·v3 비교를 완료했다. [보고서](reports/{NAME}/report.md) · '
                    f'[최종 검증](reports/{NAME}/final_verification.json)\n')
                temporary = readme.with_name('README.partial.md')
                temporary.write_text(left + start + block + end + right); temporary.replace(readme)
        status('complete', report=str(path)); return verification
    except BaseException as error:
        status('failed', error=repr(error)); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--skip-umap', action='store_true')
    parser.add_argument('--e1-alignment-only', action='store_true')
    parser.add_argument('--reuse-geometry', action='store_true', help='Reuse audited completed geometry for report/layout corrections')
    args = parser.parse_args()
    if args.e1_alignment_only:
        result = e1_alignment_diagnostic(args.root, config_path=args.config)
        print(json.dumps({'complete': result['complete'], 'scope': result['scope'],
                          'summary': result['summary']}, ensure_ascii=False))
    else:
        result = compare(args.root, config_path=args.config, skip_umap=args.skip_umap,
                         reuse_geometry=args.reuse_geometry)
        print(json.dumps({'complete': result['complete'], 'report': result['report']}, ensure_ascii=False))


if __name__ == '__main__':
    main()


