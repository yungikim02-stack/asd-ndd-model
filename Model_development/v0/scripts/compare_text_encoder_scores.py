#!/usr/bin/env python3
"""CPU-only, paired donor score comparison after all nine encoder fits finish.

The two contrasts are LangCell minus harmonized BioBERT and Word2Vec minus
harmonized BioBERT. Bootstrap weights are shared across encoders, and donors
are resampled within their original diagnosis classes. Intervals condition on
the selected primary-seed models and this previously inspected test cohort.
They omit training uncertainty and do not establish new-cohort confirmation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('biobert', 'langcell', 'word2vec')
CONTRASTS = ('langcell', 'word2vec')
ARM_NAMES = {'biobert': 'BioBERT', 'langcell': 'LangCell', 'word2vec': 'Word2Vec'}
COLORS = {'biobert': '#26476d', 'langcell': '#128c89', 'word2vec': '#c18a2c'}
OVERALL_METRICS = ('balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    return hashlib.sha256(memoryview(np.ascontiguousarray(values)).cast('B')).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_tsv(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    frame.to_csv(temporary, sep='\t', index=False)
    temporary.replace(path)


def stratified_donor_weights(labels, *, repeats=1999, seed=20261130):
    """Multinomial resampling preserves every observed diagnosis support.

    Each column is one canonical donor, including all of that donor's original
    cell-type/region groups through the saved aggregate prediction. Exactly
    the same row of weights is used for all encoders and all score endpoints.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError('nonempty donor labels and positive integer repeats are required')
    rng = np.random.default_rng(seed)
    weights = np.zeros((repeats, len(labels)), dtype=np.int32)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        weights[:, indices] = rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=repeats)
    return weights


def binary_auc_kernel(truth, scores):
    """Positive-negative comparisons: one for a win and one half for a tie."""
    truth = np.asarray(truth)
    scores = np.asarray(scores, dtype=np.float64)
    if truth.ndim != 1 or scores.shape != truth.shape or not np.isfinite(scores).all():
        raise ValueError('binary labels and finite matching scores are required')
    if not np.isin(truth, [False, True]).all():
        raise ValueError('AUC truth must be binary')
    positive = np.flatnonzero(truth)
    negative = np.flatnonzero(~truth.astype(bool))
    if not len(positive) or not len(negative):
        raise ValueError('AUC requires positive and negative donors')
    left, right = scores[positive, None], scores[negative][None, :]
    kernel = (left > right).astype(np.float64) + .5 * (left == right)
    return positive, negative, kernel


def weighted_kernel_auc(weights, positive, negative, kernel):
    """Equivalent to sklearn binary roc_auc_score with sample_weight.

    A whole matrix of bootstrap replicates is evaluated in one bounded BLAS
    call. The input scores are fixed; repeated donors act through their integer
    multinomial multiplicities, retaining tied-score handling exactly.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim == 1:
        weights = weights[None, :]
    if weights.ndim != 2 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError('AUC sample weights must be finite nonnegative rows')
    positive = np.asarray(positive, dtype=np.int64)
    negative = np.asarray(negative, dtype=np.int64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.shape != (len(positive), len(negative)):
        raise ValueError('AUC kernel dimensions do not match donors')
    wp, wn = weights[:, positive], weights[:, negative]
    denominator = wp.sum(axis=1) * wn.sum(axis=1)
    if np.any(denominator <= 0):
        raise ValueError('each AUC replicate requires positive and negative donor mass')
    return np.sum((wp @ kernel) * wn, axis=1) / denominator


def weighted_classification_metrics(labels, probabilities, weights):
    """Vectorized donor-balanced accuracy and macro F1 for repeated samples."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim == 1:
        weights = weights[None, :]
    if (probabilities.ndim != 2 or probabilities.shape[0] != len(labels)
            or weights.ndim != 2 or weights.shape[1] != len(labels)
            or not np.isfinite(probabilities).all() or not np.isfinite(weights).all()
            or np.any(weights < 0)):
        raise ValueError('classification arrays or sample weights are invalid')
    classes = probabilities.shape[1]
    if np.any(labels < 0) or np.any(labels >= classes):
        raise ValueError('class index is outside the probability columns')
    predicted = probabilities.argmax(axis=1)
    true_indicator = labels[:, None] == np.arange(classes)[None, :]
    predicted_indicator = predicted[:, None] == np.arange(classes)[None, :]
    correct_indicator = true_indicator & predicted_indicator
    support = weights @ true_indicator
    predicted_support = weights @ predicted_indicator
    true_positive = weights @ correct_indicator
    if np.any(support <= 0):
        raise ValueError('every classification replicate needs every diagnosis class')
    return {'balanced_accuracy': np.mean(true_positive / support, axis=1),
            'macro_f1': np.mean(2 * true_positive / (support + predicted_support), axis=1)}


def conditional_disease_scores(probabilities, disease_class):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    raw = probabilities[:, disease_class]
    return raw / np.maximum(raw + probabilities[:, 0], 1e-12)


def bootstrap_score_metrics(labels, probabilities, weights):
    """Three overall scores plus the 13 original disease-Control scores."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    result = weighted_classification_metrics(labels, probabilities, weights)
    classes = probabilities.shape[1]
    one_vs_rest = [weighted_kernel_auc(weights, *binary_auc_kernel(labels == label, probabilities[:, label]))
                   for label in range(classes)]
    result['macro_OVR_AUROC'] = np.mean(one_vs_rest, axis=0)
    for label in range(1, classes):
        selected = np.flatnonzero(np.isin(labels, [0, label]))
        truth = labels[selected] == label
        scores = conditional_disease_scores(probabilities[selected], label)
        result[f'disease_control_{label}'] = weighted_kernel_auc(weights[:, selected], *binary_auc_kernel(truth, scores))
    return result


def benjamini_hochberg(pvalues):
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('BH requires a nonempty vector of p-values in [0, 1]')
    order = np.argsort(values)
    adjusted = np.minimum.accumulate((values[order] * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    result = np.empty(len(values), dtype=np.float64)
    result[order] = np.minimum(adjusted, 1)
    return result


def paired_correctness(labels, baseline_probabilities, candidate_probabilities):
    labels = np.asarray(labels)
    baseline = np.asarray(baseline_probabilities).argmax(axis=1) == labels
    candidate = np.asarray(candidate_probabilities).argmax(axis=1) == labels
    if baseline.shape != candidate.shape or baseline.shape != labels.shape:
        raise ValueError('paired correctness requires matching donor rows')
    b = int(np.sum(baseline & ~candidate)); c = int(np.sum(~baseline & candidate))
    return {'baseline_only_correct': b, 'candidate_only_correct': c,
            'both_correct': int(np.sum(baseline & candidate)),
            'both_incorrect': int(np.sum(~baseline & ~candidate)),
            'discordant_donors': b + c, 'test_donors': len(labels),
            'candidate_minus_baseline_accuracy': float(np.mean(candidate) - np.mean(baseline)),
            'p_exact_McNemar': float(binomtest(min(b, c), b + c, .5).pvalue) if b + c else 1.0}


def aligned_probabilities(frame, donor_ids, labels, *, classes=14):
    if frame.donor_id.duplicated().any() or set(frame.donor_id) != set(donor_ids):
        raise ValueError('saved predictions must contain exactly one row for every original test donor')
    frame = frame.set_index('donor_id').reindex(donor_ids)
    if not np.array_equal(frame.class_index.to_numpy(), labels):
        raise ValueError('saved donor diagnosis labels differ from the original held-out targets')
    columns = [f'probability_{label}' for label in range(classes)]
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)) or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
        raise ValueError('saved predictions must be finite normalized 14-way class probabilities')
    return values


def save_figure(figure, directory, stem):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for extension in ('png', 'pdf'):
        path = directory / f'{stem}.{extension}'
        temporary = path.with_name(f'{stem}.partial.{extension}')
        figure.savefig(temporary, dpi=180, bbox_inches='tight')
        temporary.replace(path); outputs.append(path)
    plt.close(figure)
    return outputs


def comparison_figures(report, metrics, disease_auc, confusion, bootstrap, class_names, seeds, primary_seed):
    figures = Path(report) / 'figures'; paths = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    metric_titles = {'balanced_accuracy': 'Balanced accuracy', 'macro_f1': 'Macro F1', 'macro_OVR_AUROC': 'Macro one-vs-rest AUROC'}
    primary = metrics.loc[metrics.seed.eq(primary_seed)].set_index('variant').reindex(ARMS)
    for ax, metric in zip(axes, OVERALL_METRICS):
        ax.bar(np.arange(3), primary[metric], color=[COLORS[name] for name in ARMS], alpha=.7, width=.65)
        for index, seed in enumerate(seeds):
            subset = metrics.loc[metrics.seed.eq(seed)].set_index('variant').reindex(ARMS)
            ax.scatter(np.arange(3) + (index - (len(seeds) - 1) / 2) * .12,
                       subset[metric], color=['#24374b', '#7a5ca6', '#df5734'][index], s=24, label=str(seed), zorder=3)
        ax.set(xticks=np.arange(3), xticklabels=[ARM_NAMES[name] for name in ARMS], ylim=(0, 1.04), title=metric_titles[metric])
        ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    axes[0].legend(title='Training seed', fontsize=8, frameon=False)
    fig.suptitle('Three frozen text encoders | identical full-master donor split\nBars: primary seed; points: seed repeats, not independent-donor confidence intervals', fontsize=11)
    paths += save_figure(fig, figures, 'text_encoder_metric_comparison')

    mean_auc = disease_auc.groupby(['variant', 'disease_class_index']).AUROC_conditional.mean().unstack().reindex(ARMS)
    labels = sorted(mean_auc.columns)
    panel = mean_auc[labels].to_numpy()
    fig, ax = plt.subplots(figsize=(12, 3.5), constrained_layout=True)
    shown = ax.imshow(panel, cmap='viridis', vmin=0, vmax=1, aspect='auto')
    ax.set(xticks=np.arange(len(labels)), xticklabels=[class_names[label] for label in labels],
           yticks=np.arange(3), yticklabels=[ARM_NAMES[name] for name in ARMS],
           title='Disease versus Control AUROC | mean of three training seeds\nOriginal 14-way conditional probabilities; no new binary fit')
    for (row, col), value in np.ndenumerate(panel):
        ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8, color='white' if value < .55 else '#15252a')
    fig.colorbar(shown, ax=ax, label='Conditional pairwise AUROC')
    paths += save_figure(fig, figures, 'disease_control_seed_mean_auc')

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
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
    for name in CONTRASTS:
        chosen = bootstrap.loc[bootstrap.variant.eq(name)]
        for ax, section in zip(axes, ('overall', 'disease_control')):
            local = chosen.loc[chosen.endpoint.eq(section)]
            order = list(OVERALL_METRICS) if section == 'overall' else [f'disease_control_{index}' for index in range(1, len(class_names))]
            local = local.set_index('metric').reindex(order)
            y = np.arange(len(local)) + (-.10 if name == 'langcell' else .10)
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


@contextmanager
def report_lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('another score comparison is writing this report') from error
        yield


def render(root=ROOT, config_path=None, *, bootstraps=None, bootstrap_seed=None):
    root = Path(root).resolve()
    config_path = Path(config_path or root / 'configs/text_encoder_ablation_20261130.json').resolve()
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
    if settings['primary_seed'] != 20261126 or tuple(settings['arms']) != ARMS or len(settings['seeds']) != 3:
        raise ValueError('the comparison requires the fixed three-arm primary-seed design')
    manifest_path = report / 'score_comparison_manifest.json'
    with report_lock(report / 'score_comparison.lock'), threadpool_limits(limits=4):
        inputs = {}
        def record(path):
            path = Path(path).resolve()
            inputs[str(path)] = {'bytes': path.stat().st_size, 'sha256': sha(path)}
            return path
        record(config_path)
        core_path = record(report / 'metrics_manifest.json')
        core = json.loads(core_path.read_text())
        protocol_path = record(output / 'protocol_identity.json')
        protocol = json.loads(protocol_path.read_text())
        if (core.get('complete') is not True or core.get('runs_completed') != 9
                or core.get('execution_binding') != hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                or protocol.get('text_encoder_protocol_sha256') != sha(config_path)):
            raise ValueError('completed core metrics and bound training protocol are required')
        metrics_path = record(report / 'text_encoder_metrics.tsv')
        disease_path = record(report / 'disease_vs_control_auc.tsv')
        for path in (metrics_path, disease_path):
            if core['tables_sha256'][path.name] != sha(path):
                raise ValueError('core metric table differs from its completed manifest')
        metrics = pd.read_csv(metrics_path, sep='\t')
        disease_auc = pd.read_csv(disease_path, sep='\t')
        expected = {(name, seed) for name in ARMS for seed in settings['seeds']}
        if len(metrics) != 9 or set(zip(metrics.variant, metrics.seed)) != expected:
            raise ValueError('all nine fixed encoder and seed metric rows are required')
        if len(disease_auc) != 117 or set(zip(disease_auc.variant, disease_auc.seed, disease_auc.disease_class_index)) != {
                (name, seed, disease) for name, seed in expected for disease in range(1, 14)}:
            raise ValueError('all 117 disease-Control AUC rows are required')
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
        tests['q_BH_two_BioBERT_contrasts'] = benjamini_hochberg(tests.p_exact_McNemar)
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
            'contrasts': [f'{name}-biobert' for name in CONTRASTS], 'test_donors': len(labels),
            'class_to_index': class_to_index, 'class_donor_support': {class_names[index]: int(np.sum(labels == index)) for index in range(14)},
            'bootstrap': {'repeats': repeats, 'seed': random_seed, 'rng': 'numpy.default_rng/PCG64',
                'method': 'paired multinomial canonical donor resampling within each original diagnosis class',
                'all_arms_and_endpoints_share_weights': True, 'weights_sha256': array_sha(weights),
                'interval': 'two-sided 95% percentile of candidate-minus-BioBERT score differences',
                'AUC_method': 'weighted positive-negative pair kernels, ties counted as one half',
                'uncertainty_unit': 'canonical/source donor group; cross-biobank person independence unverified',
                'conditions_on': 'selected primary-seed models, observed test donors, original diagnosis support',
                'training_uncertainty_included': False, 'simultaneous_CI': False},
            'formal_test': {'endpoint': 'primary-seed donor classification correctness',
                'method': 'two-sided exact McNemar using binomial discordant donor counts',
                'multiplicity': 'Benjamini-Hochberg over exactly two prespecified BioBERT contrasts',
                'not_an_AUROC_difference_test': True},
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
    args = parser.parse_args(argv)
    result = render(args.root, args.config, bootstraps=args.bootstraps, bootstrap_seed=args.bootstrap_seed)
    print(json.dumps({'complete': result['complete'], 'test_donors': result['test_donors'],
        'bootstrap_repeats': result['bootstrap']['repeats'],
        'report_manifest': str(args.root / 'reports/text_encoder_ablation_20261130/score_comparison_manifest.json')}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    main()
