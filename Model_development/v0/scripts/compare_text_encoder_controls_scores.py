#!/usr/bin/env python3
"""Paired score comparison for three text encoders and two textless controls.

All five conditions share the original 185 held-out donors and three E2 seeds.
Four primary-seed contrasts against harmonized BioBERT share 1999 diagnosis-
stratified donor bootstrap draws. Exact McNemar tests address donor correctness;
BH adjustment covers exactly four contrasts, separately from AUROC intervals.
Numerical kernels are reused from the unchanged three-encoder comparison.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from threadpoolctl import threadpool_limits

import compare_text_encoder_scores as kernels
from compare_text_encoder_scores import (
    aligned_probabilities, array_sha, atomic_json, atomic_tsv,
    benjamini_hochberg, binary_auc_kernel, bootstrap_score_metrics,
    conditional_disease_scores, paired_correctness, report_lock, save_figure,
    sha, stratified_donor_weights, weighted_classification_metrics,
    weighted_kernel_auc,
)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('biobert', 'langcell', 'word2vec', 'no_text_random', 'no_text_constant')
CONTRASTS = ARMS[1:]
ARM_NAMES = {'biobert': 'BioBERT', 'langcell': 'LangCell', 'word2vec': 'Word2Vec',
             'no_text_random': 'No text: random', 'no_text_constant': 'No text: constant'}
METRIC_TICK_LABELS = {**ARM_NAMES, 'no_text_random': 'Random\n(no text)',
                      'no_text_constant': 'Constant\n(no text)'}
COLORS = {'biobert': '#26476d', 'langcell': '#128c89', 'word2vec': '#c18a2c',
          'no_text_random': '#9468a5', 'no_text_constant': '#969b9e'}
OVERALL_METRICS = ('balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC')


def write_word2vec_coverage_diagnostic(root=ROOT, config_path=None):
    """Audit native vector collapse without copying the pretrained checkpoint.

    These source features are the unchanged text representation used by the
    adopted Word2Vec arm. All source cache outputs and original node bytes are
    checked before grouping exact float32 rows, with no patient data involved.
    """
    root = Path(root).resolve()
    config_path = Path(config_path or root / 'configs/text_encoder_controls_20261130.json').resolve()
    settings = json.loads(config_path.read_text())
    def local(value):
        path = Path(value)
        return path if path.is_absolute() else root / path
    cache = local(settings['adopt_source_assets']) / 'word2vec/native_cache'
    output = local(settings['output']) / 'comparison'
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'word2vec_coverage_diagnostic.json',
                {'complete': False, 'status': 'validating_native_features'})
    nodes = local(settings['source_prior']) / 'nodes.tsv'
    manifest_path, feature_path, metadata_path = (cache / name for name in
        ('manifest.json', 'native_features.npy', 'feature_metadata.json'))
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('complete') is not True:
        raise ValueError('Word2Vec diagnostic requires a completed native feature cache')
    inputs = {str(path.resolve()): sha(path) for path in
              (config_path, Path(__file__), nodes, manifest_path, feature_path, metadata_path)}
    if inputs[str(nodes.resolve())] != manifest['binding']['nodes_sha256']:
        raise ValueError('Word2Vec diagnostic node bytes differ from the native cache binding')
    for filename, expected in manifest['outputs'].items():
        path = cache / filename
        inputs[str(path.resolve())] = sha(path)
        if inputs[str(path.resolve())] != expected:
            raise ValueError(f'Word2Vec diagnostic native cache output changed: {filename}')
    with nodes.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        if not {'gene_id', 'description_available'} <= set(reader.fieldnames or []):
            raise ValueError('Word2Vec diagnostic requires canonical gene and description-availability columns')
        records = list(reader)
    genes = [row['gene_id'] for row in records]
    flags = [row['description_available'].strip().lower() for row in records]
    if (len(genes) != settings['same_all_master_genes'] or len(set(genes)) != len(genes)
            or any(flag not in ('true', 'false', '1', '0') for flag in flags)):
        raise ValueError('Word2Vec diagnostic canonical genes or description flags are invalid')
    gene_hash = hashlib.sha256(json.dumps(genes, ensure_ascii=False, sort_keys=True,
                                         separators=(',', ':')).encode()).hexdigest()
    if gene_hash != manifest['binding']['gene_order_sha256']:
        raise ValueError('Word2Vec diagnostic gene order differs from the native cache')
    functional = np.asarray([flag in ('true', '1') for flag in flags])
    features = np.load(feature_path, mmap_mode='r', allow_pickle=False)
    metadata = json.loads(metadata_path.read_text())
    if (features.shape != (len(genes), metadata['hidden_size']) or features.dtype != np.float32
            or not np.isfinite(features).all()):
        raise ValueError('Word2Vec diagnostic requires finite native float32 full-gene rows')
    rows = []
    for group, mask in [('all_genes', np.ones(len(genes), dtype=bool)),
                        ('functional_description', functional), ('identifier_only', ~functional)]:
        selected = np.ascontiguousarray(features[mask])
        opaque_rows = selected.view(np.dtype((np.void, selected.dtype.itemsize * selected.shape[1]))).ravel()
        _, counts = np.unique(opaque_rows, return_counts=True)
        coverage = metadata['coverage'][group]
        if coverage['gene_count'] != len(selected):
            raise ValueError('Word2Vec diagnostic group sizes disagree with token coverage metadata')
        rows.append({'input_group': group, 'genes': len(selected), 'distinct_native_vectors': len(counts),
            'largest_identical_vector_group': int(counts.max()) if len(counts) else 0,
            'token_occurrence_coverage': coverage['token_coverage'],
            'unique_token_coverage': coverage['unique_token_coverage'],
            'all_oov_gene_count': coverage['all_oov_gene_count']})
    for filename, digest in inputs.items():
        if sha(filename) != digest:
            raise ValueError('Word2Vec diagnostic input changed during analysis')
    table_path = output / 'word2vec_coverage_diagnostic.tsv'
    atomic_tsv(table_path, pd.DataFrame(rows))
    identifiers = next(row for row in rows if row['input_group'] == 'identifier_only')
    result = {'complete': True, 'native_shape': list(features.shape), 'groups': rows,
        'identifier_only_genes': identifiers['genes'],
        'identifier_only_distinct_native_vectors': identifiers['distinct_native_vectors'],
        'identifier_only_largest_identical_vector_group': identifiers['largest_identical_vector_group'],
        'native_features_npy_sha256': inputs[str(feature_path.resolve())],
        'checkpoint': metadata['checkpoint'], 'descriptions_sha256': metadata['descriptions_sha256'],
        'input_files_sha256': inputs, 'table_sha256': sha(table_path),
        'interpretation': 'Original common placeholder words can match while gene identifiers remain OOV. High token-occurrence coverage does not establish gene-specific semantic coverage; many identifier-only genes have identical native vectors. No generated descriptions or random gene vectors were substituted.',
        'completed_UTC': datetime.now(timezone.utc).isoformat()}
    atomic_json(output / 'word2vec_coverage_diagnostic.json', result)
    return result


def comparison_figures(report, metrics, disease_auc, confusion, bootstrap, class_names, seeds, primary_seed):
    figures = Path(report) / 'figures'; paths = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    metric_titles = {'balanced_accuracy': 'Balanced accuracy', 'macro_f1': 'Macro F1', 'macro_OVR_AUROC': 'Macro one-vs-rest AUROC'}
    primary = metrics.loc[metrics.seed.eq(primary_seed)].set_index('variant').reindex(ARMS)
    for ax, metric in zip(axes, OVERALL_METRICS):
        ax.bar(np.arange(len(ARMS)), primary[metric], color=[COLORS[name] for name in ARMS], alpha=.7, width=.65)
        for index, seed in enumerate(seeds):
            subset = metrics.loc[metrics.seed.eq(seed)].set_index('variant').reindex(ARMS)
            ax.scatter(np.arange(len(ARMS)) + (index - (len(seeds) - 1) / 2) * .12,
                       subset[metric], color=['#24374b', '#7a5ca6', '#df5734'][index], s=24, label=str(seed), zorder=3)
        ax.set(xticks=np.arange(len(ARMS)), xticklabels=[METRIC_TICK_LABELS[name] for name in ARMS], ylim=(0, 1.04), title=metric_titles[metric])
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[0].legend(title='Training seed', fontsize=8, frameon=False)
    fig.suptitle('Three text encoders and two textless controls | identical full-master donor split\nBars: primary seed; points: seed repeats, not independent-donor confidence intervals', fontsize=11)
    paths += save_figure(fig, figures, 'text_encoder_metric_comparison')

    mean_auc = disease_auc.groupby(['variant', 'disease_class_index']).AUROC_conditional.mean().unstack().reindex(ARMS)
    labels = sorted(mean_auc.columns)
    panel = mean_auc[labels].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    shown = ax.imshow(panel, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    ax.set(xticks=np.arange(len(labels)), xticklabels=[class_names[label] for label in labels],
           yticks=np.arange(len(ARMS)), yticklabels=[ARM_NAMES[name] for name in ARMS],
           title='Disease versus Control AUROC | mean of three training seeds\nOriginal 14-way conditional probabilities; no new binary fit')
    for (row, col), value in np.ndenumerate(panel):
        ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8, color='white' if value < .55 else '#15252a')
    fig.colorbar(shown, ax=ax, label='Conditional pairwise AUROC')
    paths += save_figure(fig, figures, 'disease_control_seed_mean_auc')

    fig, axes = plt.subplots(1, len(ARMS), figsize=(30, 6), constrained_layout=True)
    for ax, name in zip(axes, ARMS):
        matrix = confusion[name]
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(normalized, cmap='Blues', vmin=0, vmax=1)
        for (row, col), count in np.ndenumerate(matrix):
            if count:
                ax.text(col, row, str(count), ha='center', va='center', fontsize=7,
                        color='white' if normalized[row, col] > .55 else '#15334b')
        ax.set(xticks=np.arange(len(class_names)), xticklabels=class_names,
               yticks=np.arange(len(class_names)), yticklabels=class_names,
               xlabel='Predicted diagnosis', ylabel='Original diagnosis', title=ARM_NAMES[name])
        plt.setp(ax.get_xticklabels(), rotation=90)
    fig.colorbar(image, ax=axes, shrink=.65, label='Within-diagnosis fraction; labels are donor counts')
    fig.suptitle(f'Primary-seed confusion matrices | seed {primary_seed} | same 185 held-out donor groups')
    paths += save_figure(fig, figures, 'primary_confusion_matrices')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    for contrast_index, name in enumerate(CONTRASTS):
        chosen = bootstrap.loc[bootstrap.variant.eq(name)]
        for ax, section in zip(axes, ('overall', 'disease_control')):
            local = chosen.loc[chosen.endpoint.eq(section)]
            order = list(OVERALL_METRICS) if section == 'overall' else [f'disease_control_{index}' for index in range(1, len(class_names))]
            local = local.set_index('metric').reindex(order)
            y = np.arange(len(local)) + (contrast_index - (len(CONTRASTS) - 1) / 2) * .14
            # Percentile intervals can exclude the point estimate. Explicit
            # horizontal segments retain that case without clipping error bars.
            ax.hlines(y, local.ci_lower_95, local.ci_upper_95, color=COLORS[name], linewidth=2, alpha=.8)
            ax.scatter(local.difference, y, color=COLORS[name], s=28, label=f'{ARM_NAMES[name]} − BioBERT', zorder=3)
            ax.set(yticks=np.arange(len(local)),
                   yticklabels=[metric_titles[metric] for metric in order] if section == 'overall' else class_names[1:],
                   xlabel='Paired score difference')
            ax.axvline(0, color='#6a737a', linewidth=1, linestyle='--'); ax.grid(axis='x', alpha=.15)
            ax.invert_yaxis() if not ax.yaxis_inverted() else None
    axes[0].set_title('Overall donor classification'); axes[1].set_title('Each disease versus Control')
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Primary-model paired donor bootstrap | 95% percentile intervals\nClass-stratified donor resampling; conditional on selected models and the previously inspected test cohort', fontsize=11)
    paths += save_figure(fig, figures, 'paired_bootstrap_differences')
    return paths


def render(root=ROOT, config_path=None, *, bootstraps=None, bootstrap_seed=None):
    root = Path(root).resolve()
    config_path = Path(config_path or root / 'configs/text_encoder_controls_20261130.json').resolve()
    settings = json.loads(config_path.read_text())
    def local(value):
        path = Path(value)
        return path if path.is_absolute() else root / path
    report = local(settings['report']); output = local(settings['output'])
    report.mkdir(parents=True, exist_ok=True)
    repeats = int(settings['report_bootstraps'] if bootstraps is None else bootstraps)
    random_seed = int(settings['report_bootstrap_seed'] if bootstrap_seed is None else bootstrap_seed)
    if repeats < 199:
        raise ValueError('at least 199 donor bootstrap replicates are required for report intervals')
    if settings['primary_seed'] != 20261126 or tuple(settings['arms']) != ARMS or settings['seeds'] != [20261126, 20261127, 20261128]:
        raise ValueError('the comparison requires the fixed five-condition primary-seed design')
    manifest_path = report / 'score_comparison_manifest.json'
    with report_lock(report / 'score_comparison.lock'), threadpool_limits(limits=4):
        # A failed revalidation must not leave a stale completed report marker.
        atomic_json(manifest_path, {'complete': False, 'status': 'validating_saved_predictions',
            'started_UTC': datetime.now(timezone.utc).isoformat()})
        inputs = {}
        def record(path):
            path = Path(path).resolve()
            inputs[str(path)] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
            return path
        record(config_path)
        record(Path(__file__))
        record(Path(kernels.__file__))
        core_path = record(report / 'metrics_manifest.json')
        core = json.loads(core_path.read_text())
        protocol_path = record(output / 'protocol_identity.json')
        protocol = json.loads(protocol_path.read_text())
        if (core.get('complete') is not True or core.get('runs_completed') != 15
                or core.get('execution_binding') != hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                or protocol.get('text_encoder_controls_protocol_sha256') != sha(config_path)):
            raise ValueError('completed core metrics and bound training protocol are required')
        metrics_path = record(report / 'text_encoder_metrics.tsv')
        disease_path = record(report / 'disease_vs_control_auc.tsv')
        for path in (metrics_path, disease_path):
            if core['tables_sha256'][path.name] != sha(path):
                raise ValueError('core metric table differs from its completed manifest')
        metrics = pd.read_csv(metrics_path, sep='\t')
        disease_auc = pd.read_csv(disease_path, sep='\t')
        expected = {(name, seed) for name in ARMS for seed in settings['seeds']}
        if len(metrics) != 15 or set(zip(metrics.variant, metrics.seed)) != expected:
            raise ValueError('all fifteen fixed condition and seed metric rows are required')
        if len(disease_auc) != 195 or set(zip(disease_auc.variant, disease_auc.seed, disease_auc.disease_class_index)) != {
                (name, seed, disease) for name, seed in expected for disease in range(1, 14)}:
            raise ValueError('all 195 disease-Control AUC rows are required')
        prepared_path = record(local(settings['original_prepared']) / 'preparation_manifest.json')
        preparation = json.loads(prepared_path.read_text())
        class_to_index = preparation['class_to_index']
        class_names = [name for name, index in sorted(class_to_index.items(), key=lambda item: item[1])]
        if sorted(class_to_index.values()) != list(range(14)) or class_names[0] != 'Control':
            raise ValueError('expected unchanged original 14-way diagnosis mapping')
        original_path = record(root / 'results/disease_20261126/seed_20261126/test_donor_predictions.tsv')
        original = pd.read_csv(original_path, sep='\t', keep_default_na=False)
        if len(original) != 185 or original.donor_id.duplicated().any():
            raise ValueError('the original 185 held-out canonical donor groups are required')
        donor_ids = original.donor_id.to_numpy(); labels = original.class_index.to_numpy(dtype=np.int64)
        if set(labels) != set(range(14)):
            raise ValueError('every original diagnosis must retain held-out donor support')
        probabilities = {}
        for name in ARMS:
            for seed in settings['seeds']:
                folder = output / name / f'seed_{seed}'
                run_path = record(folder / 'run_manifest.json')
                run = json.loads(run_path.read_text())
                if (run.get('complete') is not True or run.get('variant') != name or run.get('seed') != seed
                        or core['run_manifest_sha256'][f'{name}/seed_{seed}'] != sha(run_path)):
                    raise ValueError('saved run completion identity differs from core metrics')
                path = record(folder / 'test_donor_predictions.tsv')
                if sha(path) != run['output_files']['test_donor_predictions.tsv']['sha256']:
                    raise ValueError('saved test donor predictions changed after evaluation')
                frame = pd.read_csv(path, sep='\t', keep_default_na=False)
                values = aligned_probabilities(frame, donor_ids, labels)
                predictions = values.argmax(axis=1)
                observed = {'balanced_accuracy': balanced_accuracy_score(labels, predictions),
                    'macro_f1': f1_score(labels, predictions, labels=np.arange(14), average='macro', zero_division=0),
                    'macro_OVR_AUROC': np.mean([roc_auc_score(labels == index, values[:, index]) for index in range(14)])}
                stored = metrics.loc[metrics.variant.eq(name) & metrics.seed.eq(seed)].iloc[0]
                if any(not np.isclose(observed[key], stored[key], rtol=1e-10, atol=1e-12) for key in OVERALL_METRICS):
                    raise ValueError('core scores disagree with saved aligned donor probabilities')
                if seed == settings['primary_seed']:
                    probabilities[name] = values
        atomic_json(manifest_path, {'complete': False, 'status': 'computing_paired_donor_intervals',
            'started_UTC': datetime.now(timezone.utc).isoformat(), 'bootstraps': repeats})
        weights = stratified_donor_weights(labels, repeats=repeats, seed=random_seed)
        metrics_by_arm = {name: bootstrap_score_metrics(labels, value, weights) for name, value in probabilities.items()}
        estimates = {name: bootstrap_score_metrics(labels, value, np.ones((1, len(labels)))) for name, value in probabilities.items()}
        intervals = []
        for name in CONTRASTS:
            for metric in estimates[name]:
                distribution = metrics_by_arm[name][metric] - metrics_by_arm['biobert'][metric]
                low, high = np.quantile(distribution, [.025, .975])
                disease_class = int(metric.rsplit('_', 1)[1]) if metric.startswith('disease_control_') else None
                intervals.append({'variant': name, 'baseline': 'biobert', 'primary_seed': settings['primary_seed'],
                    'endpoint': 'disease_control' if disease_class else 'overall', 'metric': metric,
                    'disease_class_index': disease_class, 'disease': class_names[disease_class] if disease_class else '',
                    'candidate_score': float(estimates[name][metric][0]), 'baseline_score': float(estimates['biobert'][metric][0]),
                    'difference': float(estimates[name][metric][0] - estimates['biobert'][metric][0]),
                    'ci_lower_95': float(low), 'ci_upper_95': float(high),
                    'bootstrap_repeats': repeats, 'bootstrap_seed': random_seed, 'test_donors': len(labels),
                    'control_donors': int(np.sum(labels == 0)) if disease_class else None,
                    'disease_donors': int(np.sum(labels == disease_class)) if disease_class else None})
        bootstrap = pd.DataFrame(intervals)
        tests = pd.DataFrame([{'variant': name, 'baseline': 'biobert', 'primary_seed': settings['primary_seed'],
            'endpoint': 'donor_classification_correctness', **paired_correctness(labels, probabilities['biobert'], probabilities[name])}
            for name in CONTRASTS])
        tests['q_BH_four_BioBERT_contrasts'] = benjamini_hochberg(tests.p_exact_McNemar)
        confusion = {}; per_class = []; confusion_rows = []
        for name in ARMS:
            predicted = probabilities[name].argmax(axis=1)
            matrix = confusion_matrix(labels, predicted, labels=np.arange(14)); confusion[name] = matrix
            precision, recall, f1, support = precision_recall_fscore_support(labels, predicted, labels=np.arange(14), zero_division=0)
            for index in range(14):
                per_class.append({'variant': name, 'primary_seed': settings['primary_seed'],
                    'class_index': index, 'diagnosis': class_names[index], 'test_donors': int(support[index]),
                    'precision': float(precision[index]), 'recall': float(recall[index]), 'f1': float(f1[index]),
                    'OVR_AUROC': float(roc_auc_score(labels == index, probabilities[name][:, index]))})
                for target in range(14):
                    confusion_rows.append({'variant': name, 'primary_seed': settings['primary_seed'],
                        'true_class_index': index, 'true_diagnosis': class_names[index],
                        'predicted_class_index': target, 'predicted_diagnosis': class_names[target],
                        'donors': int(matrix[index, target]), 'true_class_fraction': float(matrix[index, target] / support[index])})
        tables = {'paired_donor_bootstrap.tsv': bootstrap, 'paired_correctness_tests.tsv': tests,
                  'primary_per_class_metrics.tsv': pd.DataFrame(per_class),
                  'primary_confusion_matrices.tsv': pd.DataFrame(confusion_rows)}
        for filename, frame in tables.items():
            atomic_tsv(report / filename, frame)
        figure_paths = comparison_figures(report, metrics, disease_auc, confusion, bootstrap,
            class_names, settings['seeds'], settings['primary_seed'])
        # Detect any concurrent modification of source predictions or manifests.
        for filename, identity in inputs.items():
            path = Path(filename)
            if path.stat().st_size != identity['bytes'] or sha(path) != identity['sha256']:
                raise ValueError('a score comparison input changed during analysis')
        outputs = {filename: sha(report / filename) for filename in tables}
        outputs.update({str(path.relative_to(report)): sha(path) for path in figure_paths})
        result = {'schema_version': 1, 'complete': True, 'execution_binding': core['execution_binding'],
            'arms': list(ARMS), 'primary_seed': settings['primary_seed'], 'seeds_shown': settings['seeds'],
            'conditions': list(ARMS), 'runs_completed': 15,
            'contrasts': [f'{name}-biobert' for name in CONTRASTS], 'test_donors': len(labels),
            'class_to_index': class_to_index, 'class_donor_support': {class_names[index]: int(np.sum(labels == index)) for index in range(14)},
            'bootstrap': {'repeats': repeats, 'seed': random_seed, 'rng': 'numpy.default_rng/PCG64',
                'method': 'paired multinomial canonical donor resampling within each original diagnosis class',
                'all_arms_and_endpoints_share_weights': True, 'condition_count': 5, 'contrast_count': 4, 'interval_count': 64, 'weights_sha256': array_sha(weights),
                'interval': 'two-sided 95% percentile of candidate-minus-BioBERT score differences',
                'AUC_method': 'weighted positive-negative pair kernels, ties counted as one half',
                'uncertainty_unit': 'canonical/source donor group; cross-biobank person independence unverified',
                'conditions_on': 'selected primary-seed models, observed test donors, original diagnosis support',
                'training_uncertainty_included': False, 'simultaneous_CI': False},
            'formal_test': {'endpoint': 'primary-seed donor classification correctness',
                'method': 'two-sided exact McNemar using binomial discordant donor counts',
                'multiplicity': 'Benjamini-Hochberg over exactly four prespecified BioBERT contrasts',
                'not_an_AUROC_difference_test': True, 'BH_family_size': 4},
            'disease_control_score': 'P(disease)/(P(disease)+P(Control)) from frozen original 14-way class probabilities; no binary refit',
            'original_test_previously_inspected': True, 'post_hoc_analysis': True,
            'new_confirmatory_test_cohort': False, 'seed_points_are_not_donor_confidence_intervals': True,
            'small_class_limit': 'Some test diagnoses have only two canonical donor groups; within-class bootstrap omits unobserved biological diversity',
            'input_files': inputs, 'output_files_sha256': outputs, 'script_sha256': sha(Path(__file__)),
            'software': {'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__},
            'completed_UTC': datetime.now(timezone.utc).isoformat()}
        atomic_json(manifest_path, result)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--bootstraps', type=int)
    parser.add_argument('--bootstrap-seed', type=int)
    parser.add_argument('--coverage-only', action='store_true', help='audit frozen native Word2Vec rows without requiring completed E2 fits')
    args = parser.parse_args(argv)
    if args.coverage_only:
        result = write_word2vec_coverage_diagnostic(args.root, args.config)
        print(json.dumps({'complete': result['complete'], 'identifier_only_genes': result['identifier_only_genes'],
            'distinct_native_vectors': result['identifier_only_distinct_native_vectors'],
            'largest_identical_vector_group': result['identifier_only_largest_identical_vector_group']}))
        return result
    result = render(args.root, args.config, bootstraps=args.bootstraps, bootstrap_seed=args.bootstrap_seed)
    print(json.dumps({'complete': result['complete'], 'test_donors': result['test_donors'],
        'bootstrap_repeats': result['bootstrap']['repeats'],
        'report_manifest': str(args.root / 'reports/text_encoder_controls_20261130/score_comparison_manifest.json')}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    main()
