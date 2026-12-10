#!/usr/bin/env python3
"""Summarize the fixed E1/E2/graph repetition grid from donor predictions only.

The two donor-bootstrap intervals are conditional on the selected fixed model
grid. Training and graph variation are reported descriptively; no graph-null
p-value or independent-cohort claim is made. This writes appendix artefacts for
the existing v1 report, never a separate human research report.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
NAME = 'disease_prior_20261201'
ARMS = ('disease_text', 'disease_gene', 'shuffled_disease_gene')
OUTPUT = 'reports/disease_prior_20261201/additional_validation/02_graph_reproducibility'
DEFAULT_CONFIG = 'configs/disease_prior_reproducibility_20261201.json'


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_tsv(path, value):
    path = Path(path); temporary = path.with_name(path.name + '.partial')
    value.to_csv(temporary, sep='\t', index=False); temporary.replace(path)


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def load_math(root=ROOT):
    """Reuse the independently tested donor alignment and AUC win/tie kernels."""
    script = Path(root) / 'scripts/03_02_validate_auroc_significance.py'
    spec = importlib.util.spec_from_file_location('v1_repetition_auc_math', script)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, module.load_kernels(root)


def seed_lists(settings):
    # Accept descriptive runner names and the explicit final ledger vocabulary.
    def get(*keys):
        for key in keys:
            if key in settings:
                values = tuple(int(v) for v in settings[key])
                if not values or len(set(values)) != len(values):
                    raise ValueError('seed lists must be nonempty and unique')
                return values
        raise ValueError('missing seed list: ' + '/'.join(keys))
    return get('E1_seeds', 'e1_seeds', 'first_encoder_seeds'), get('E2_seeds', 'e2_seeds', 'seeds'), get('shuffle_seeds', 'graph_seeds')


def expected_coordinates(e1_seeds, e2_seeds, graph_seeds):
    return {(arm, e1, graph, e2)
            for arm in ARMS for e1 in e1_seeds
            for graph in (graph_seeds if arm == 'shuffled_disease_gene' else (None,))
            for e2 in e2_seeds}


def coordinate(record):
    arm = record['arm']; graph = record.get('graph_seed', record.get('shuffle_seed'))
    if arm != 'shuffled_disease_gene':
        if graph is not None:
            raise ValueError('text and real graph runs must not carry a randomized graph coordinate')
    return arm, int(record['e1_seed']), int(graph) if graph is not None else None, int(record['e2_seed'])


def inspect_readiness(root, settings, config_path, ledger_path):
    """Do not treat prediction file existence or partial grids as completion."""
    e1, e2, graphs = seed_lists(settings); expected = expected_coordinates(e1, e2, graphs)
    if not Path(ledger_path).is_file():
        return None, ['completed aggregation input ledger is not yet available']
    try:
        ledger = json.loads(Path(ledger_path).read_text())
    except (OSError, ValueError) as error:
        return None, [f'aggregation ledger cannot be read: {error}']
    if ledger.get('complete') is not True:
        return None, ['aggregation input ledger is incomplete']
    if ledger.get('config_sha256') != sha(config_path):
        raise ValueError('completed replication ledger belongs to a different frozen configuration')
    runs = ledger.get('runs', [])
    observed = [coordinate(record) for record in runs]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError('completed replication ledger does not contain exactly the crossed model grid')
    if ledger.get('expected_runs') != len(expected):
        raise ValueError('ledger expected run count differs from the prespecified crossed grid')
    training_path = Path(ledger_path).parent / 'training_manifest.json'
    if not training_path.is_file():
        return None, ['completed crossed-grid training manifest is not yet available']
    training = json.loads(training_path.read_text())
    if training.get('complete') is not True:
        return None, ['crossed-grid training manifest is incomplete']
    if (training.get('runs_completed') != len(expected)
            or training.get('execution_binding') != ledger.get('execution_binding')):
        raise ValueError('completed training manifest and aggregation ledger disagree')
    return ledger, []


def freeze_protocol(root, settings, config_path, output, ledger_path, bootstraps, random_seed):
    e1, e2, graphs = seed_lists(settings)
    protocol = {'schema_version': 1, 'analysis': 'E1 seed and graph reproducibility of disease prior',
        'config_sha256': sha(config_path), 'implementation_sha256': sha(__file__),
        'E1_seeds': list(e1), 'E2_seeds': list(e2), 'shuffle_seeds': list(graphs),
        'expected_runs': len(expected_coordinates(e1, e2, graphs)), 'test_donors': 185, 'diagnoses': 14,
        'estimand': 'arithmetic mean of each fixed model macro OvR AUROC, not AUROC of averaged probabilities',
        'arm_weighting': 'text/real: equal E1 then equal E2; shuffled: equal E1 then equal graph then equal E2',
        'contrasts': [['disease_gene', 'disease_text'], ['disease_gene', 'shuffled_disease_gene']],
        'bootstrap': {'repeats': bootstraps, 'seed': random_seed,
            'unit': 'canonical test donor, stratified by diagnosis',
            'same_weights_for_all_models': True, 'ordinary_95_quantiles': [.025, .975],
            'Bonferroni_family95_quantiles': [.0125, .9875],
            'coverage': 'two 97.5% marginal percentile intervals give approximate family 95% coverage'},
        'completion_gate': 'completed bound aggregation ledger, exact 45-run grid, completed 2580-update run manifests',
        'ledger': str(ledger_path),
        'limits': ['donor intervals condition on this fixed model grid and previously inspected test cohort',
            'three E1 seeds and three graph draws are descriptive training/graph repetitions, not new donor cohorts',
            'no graph randomization p-value is estimated from only three graph draws',
            'canonical donor groups may have unresolved actual-person duplicates or source confounding',
            'no independent external dataset validation is performed']}
    path = Path(output) / 'analysis_protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('analysis protocol changed after freezing; refusing overwrite')
    if not path.exists():
        atomic_json(path, protocol)
    return protocol


def load_predictions(root, ledger, align, *, classes=14, required_donors=185):
    donor_ids = truth = None; predictions = {}; rows = []; inputs = {}
    for record in sorted(ledger['runs'], key=lambda r: str(coordinate(r))):
        key = coordinate(record)
        prediction_path = resolve(root, record['predictions'])
        run_path = resolve(root, record['run_manifest'])
        if (record.get('predictions_sha256') != sha(prediction_path)
                or record.get('run_manifest_sha256') != sha(run_path)):
            raise ValueError('donor predictions or run manifest changed after the completed training ledger')
        run = json.loads(run_path.read_text())
        if (run.get('complete') is not True or run.get('updates_completed') != 2580
                or int(run.get('seed', -1)) != key[3]
                or run.get('variant') != key[0]
                or run.get('all_master_cells_in_readout') != 20610023):
            raise ValueError('a completed full-cohort, fixed-budget E2 fit is required for every coordinate')
        if not record.get('adopted') and (run.get('e1_seed') != key[1] or run.get('graph_seed') != key[2]):
            raise ValueError('new fit seed/graph coordinates differ from the aggregation ledger')
        donor_ids, truth, probabilities = align(pd.read_csv(prediction_path, sep='\t'), donor_ids, truth, classes=classes)
        if len(donor_ids) != required_donors:
            raise ValueError('the original held-out donor set must be retained')
        predicted = probabilities.argmax(axis=1)
        auc = float(roc_auc_score(truth, probabilities, multi_class='ovr', average='macro')) if classes > 2 else float(np.mean([
            roc_auc_score(truth == c, probabilities[:, c]) for c in range(classes)]))
        predictions[key] = probabilities
        rows.append({'arm': key[0], 'e1_seed': key[1], 'graph_seed': key[2], 'e2_seed': key[3],
            'macro_OVR_AUROC': auc, 'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
            'macro_f1': float(f1_score(truth, predicted, average='macro', zero_division=0)),
            'control_recall': float(np.mean(predicted[truth == 0] == 0)),
            'adopted': bool(record.get('adopted', False)), 'predictions': str(prediction_path),
            'prediction_sha256': sha(prediction_path), 'run_manifest_sha256': sha(run_path)})
        inputs[str(prediction_path)] = sha(prediction_path); inputs[str(run_path)] = sha(run_path)
    return donor_ids, truth, predictions, pd.DataFrame(rows), inputs


def summarize_metrics(metrics, e1_seeds, graph_seeds):
    e1_rows = []; graph_rows = []
    def select(arm, e1, graph=None):
        value = metrics.loc[(metrics.arm == arm) & (metrics.e1_seed == e1)]
        if graph is not None:
            value = value.loc[value.graph_seed == graph]
        return float(value.macro_OVR_AUROC.mean())
    for e1 in e1_seeds:
        text, real = select('disease_text', e1), select('disease_gene', e1)
        shuffled = [select('shuffled_disease_gene', e1, graph) for graph in graph_seeds]
        e1_rows.append({'e1_seed': e1, 'disease_text_mean_AUROC': text, 'disease_gene_mean_AUROC': real,
            'shuffled_mean_AUROC': float(np.mean(shuffled)),
            'real_minus_text': real - text, 'real_minus_mean_shuffled': real - float(np.mean(shuffled))})
        for graph, value in zip(graph_seeds, shuffled):
            graph_rows.append({'e1_seed': e1, 'graph_seed': graph, 'disease_gene_mean_AUROC': real,
                'shuffled_mean_AUROC': value, 'real_minus_shuffled': real - value})
    summary = metrics.groupby('arm', sort=False).agg(runs=('macro_OVR_AUROC', 'size'),
        mean_macro_OVR_AUROC=('macro_OVR_AUROC', 'mean'),
        descriptive_run_sd=('macro_OVR_AUROC', 'std'),
        min_run_AUROC=('macro_OVR_AUROC', 'min'), max_run_AUROC=('macro_OVR_AUROC', 'max'),
        mean_balanced_accuracy=('balanced_accuracy', 'mean'), mean_macro_f1=('macro_f1', 'mean'),
        mean_control_recall=('control_recall', 'mean')).reset_index()
    return pd.DataFrame(e1_rows), pd.DataFrame(graph_rows), summary


def mean_model_auc_kernel(labels, models, disease_class, kernels):
    values = []
    for probabilities in models:
        positive, negative, block = kernels.binary_auc_kernel(labels == disease_class, probabilities[:, disease_class])
        values.append(block)
    if not values:
        raise ValueError('at least one model is required to define a mean AUROC kernel')
    return positive, negative, np.mean(values, axis=0)


def bootstrap_overall_contrasts(labels, predictions, weights, kernels):
    """Equal model-metric averages; no donor-by-seed pseudo-replication."""
    classes = next(iter(predictions.values())).shape[1]
    arms = {arm: [p for key, p in predictions.items() if key[0] == arm] for arm in ARMS}
    result = {baseline: np.zeros(len(weights), dtype=float) for baseline in ('disease_text', 'shuffled_disease_gene')}
    for c in range(classes):
        matrices = {arm: mean_model_auc_kernel(labels, models, c, kernels) for arm, models in arms.items()}
        positive, negative, real = matrices['disease_gene']
        for baseline in result:
            result[baseline] += kernels.weighted_kernel_auc(weights, positive, negative, real - matrices[baseline][2]) / classes
    return result


def figures(output, e1_table, graph_table, intervals):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'width_ratios': [1.1, 1]})
    x = np.arange(len(e1_table))
    axes[0].plot(x, e1_table.real_minus_text, '-o', color='#b57c2c', label='Real minus disease text')
    axes[0].plot(x, e1_table.real_minus_mean_shuffled, '-o', color='#087b83', label='Real minus mean of three shuffled graphs')
    axes[0].axhline(0, ls='--', lw=1, color='#666666')
    axes[0].set_xticks(x, e1_table.e1_seed.astype(str), rotation=15)
    axes[0].set(xlabel='E1 seed', ylabel='Mean E2-seed macro OvR AUROC difference', title='Paired E1 repetitions')
    axes[0].legend(fontsize=8, frameon=False); axes[0].grid(axis='y', alpha=.18)
    panel = graph_table.pivot(index='e1_seed', columns='graph_seed', values='real_minus_shuffled')
    limit = max(float(np.abs(panel.to_numpy()).max()), .001)
    image = axes[1].imshow(panel.to_numpy(), cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    axes[1].set_xticks(np.arange(panel.shape[1]), panel.columns.astype(str), rotation=20)
    axes[1].set_yticks(np.arange(panel.shape[0]), panel.index.astype(str))
    axes[1].set(xlabel='Shuffled graph seed', ylabel='E1 seed', title='Real minus each shuffled graph')
    for row in range(panel.shape[0]):
        for column in range(panel.shape[1]):
            axes[1].text(column, row, f'{panel.iloc[row, column]:+.4f}', ha='center', va='center', fontsize=9,
                         color='white' if abs(panel.iloc[row, column]) > limit * .65 else 'black')
    fig.colorbar(image, ax=axes[1], label='AUROC difference')
    fig.suptitle('v1 | E1 and graph repetitions; each point averages the same three E2 seeds', fontsize=11)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(Path(output) / f'graph_reproducibility.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    names = {'disease_text': 'Real minus disease text', 'shuffled_disease_gene': 'Real minus mean shuffled'}
    for i, row in enumerate(intervals):
        y = len(intervals) - i - 1
        ax.plot([row['ci_lower_family95'], row['ci_upper_family95']], [y, y], color='#174d6e', lw=3,
                label='Family 95%: two Bonferroni 97.5% marginal CIs' if i == 0 else None)
        ax.plot([row['ci_lower_95'], row['ci_upper_95']], [y+.12, y+.12], color='#9ebbc4', lw=3,
                label='Unadjusted 95% CI' if i == 0 else None)
        ax.scatter(row['difference'], y, s=55, color='#174d6e', zorder=4)
    ax.axvline(0, ls='--', color='#777777', lw=1)
    ax.set_yticks(np.arange(len(intervals))[::-1], [names[row['baseline']] for row in intervals])
    ax.set_xlabel('Mean fixed-model macro OvR AUROC difference')
    ax.set_title('Paired donor uncertainty | all fixed E1, E2 and graph repetitions\n185 test donors; training/graph variation is descriptive', fontsize=11)
    ax.grid(axis='x', alpha=.18); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.24), frameon=False, fontsize=8)
    fig.subplots_adjust(left=.32, right=.97, top=.8, bottom=.29)
    for ext in ('png', 'pdf'):
        fig.savefig(Path(output) / f'pooled_donor_differences.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def run(root=ROOT, config_path=None, *, ledger_path=None, bootstraps=19999, random_seed=20261204, status_only=False):
    root = Path(root).resolve(); config_path = Path(config_path or root / DEFAULT_CONFIG).resolve()
    output = root / OUTPUT
    if not status_only:
        output.mkdir(parents=True, exist_ok=True)
    if not config_path.is_file():
        value = {'complete': False, 'status': 'waiting_for_replication_configuration', 'updated_KST': now()}
        if not status_only:
            atomic_json(output / 'summary.json', value)
        return value
    settings = json.loads(config_path.read_text()); e1, e2, graphs = seed_lists(settings)
    ledger_path = Path(ledger_path or root / 'results' / NAME / 'reproducibility/aggregation_inputs.json').resolve()
    ledger, blockers = inspect_readiness(root, settings, config_path, ledger_path)
    if blockers:
        value = {'complete': False, 'status': 'waiting_for_completed_replication_grid', 'updated_KST': now(),
            'expected_runs': len(expected_coordinates(e1, e2, graphs)), 'blockers': blockers}
        if not status_only:
            # Freeze before a single replication prediction is inspected.
            freeze_protocol(root, settings, config_path, output, ledger_path, bootstraps, random_seed)
            atomic_json(output / 'summary.json', value)
        return value
    if status_only:
        previous = output / 'summary.json'
        return json.loads(previous.read_text()) if previous.exists() else {'complete': False, 'status': 'ready_for_aggregation'}
    if bootstraps < 9999:
        raise ValueError('at least 9999 donor-bootstrap repetitions are required')
    protocol = freeze_protocol(root, settings, config_path, output, ledger_path, bootstraps, random_seed)
    atomic_json(output / 'summary.json', {'complete': False, 'status': 'validating_completed_predictions', 'updated_KST': now()})
    math, kernels = load_math(root)
    with threadpool_limits(limits=2):
        donor_ids, labels, predictions, metrics, inputs = load_predictions(root, ledger, math.align_table)
        e1_table, graph_table, metric_summary = summarize_metrics(metrics, e1, graphs)
        weights = kernels.stratified_donor_weights(labels, repeats=bootstraps, seed=random_seed)
        samples = bootstrap_overall_contrasts(labels, predictions, weights, kernels)
        point = bootstrap_overall_contrasts(labels, predictions, np.ones((1, len(labels))), kernels)
    intervals = []
    for baseline, values in samples.items():
        lo, hi = np.quantile(values, [.025, .975]); alo, ahi = np.quantile(values, [.0125, .9875])
        reference = float(metric_summary.loc[metric_summary.arm == 'disease_gene', 'mean_macro_OVR_AUROC'].iloc[0]
                          - metric_summary.loc[metric_summary.arm == baseline, 'mean_macro_OVR_AUROC'].iloc[0])
        if not np.isclose(point[baseline][0], reference, atol=1e-13, rtol=0):
            raise ValueError('mean-kernel bootstrap estimand differs from the arithmetic mean model AUROC')
        intervals.append({'candidate': 'disease_gene', 'baseline': baseline, 'difference': reference,
            'ci_lower_95': float(lo), 'ci_upper_95': float(hi),
            'ci_lower_family95': float(alo), 'ci_upper_family95': float(ahi),
            'family95_excludes_zero': bool(alo > 0 or ahi < 0)})
    atomic_tsv(output / 'run_metrics.tsv', metrics)
    atomic_tsv(output / 'e1_paired_contrasts.tsv', e1_table)
    atomic_tsv(output / 'e1_graph_contrasts.tsv', graph_table)
    atomic_tsv(output / 'metric_summary.tsv', metric_summary)
    atomic_tsv(output / 'overall_contrasts.tsv', pd.DataFrame(intervals))
    figures(output, e1_table, graph_table, intervals)
    inputs[str(config_path)] = sha(config_path); inputs[str(ledger_path)] = sha(ledger_path)
    value = {'complete': True, 'status': 'complete', 'completed_KST': now(), 'runs_total': len(predictions),
        'E1_seeds': list(e1), 'E2_seeds': list(e2), 'shuffle_seeds': list(graphs),
        'test_donors': len(donor_ids), 'diagnoses': len(np.unique(labels)),
        'overall_contrasts': intervals, 'bootstrap_repeats': bootstraps,
        'positive_e1_counts': {'real_vs_text': int((e1_table.real_minus_text > 0).sum()),
            'real_vs_mean_shuffled': int((e1_table.real_minus_mean_shuffled > 0).sum()), 'total_E1': len(e1)},
        'positive_e1_graph_contrasts': int((graph_table.real_minus_shuffled > 0).sum()),
        'total_e1_graph_contrasts': len(graph_table),
        'E1_difference_ranges': {name: {'min': float(e1_table[name].min()), 'max': float(e1_table[name].max()),
            'descriptive_sd': float(e1_table[name].std(ddof=1))} for name in ('real_minus_text', 'real_minus_mean_shuffled')},
        'uncertainty_scope': 'diagnosis-stratified donor sampling conditional on the fixed crossed training grid',
        'training_and_graph_variability_descriptive': True, 'graph_randomization_pvalue_computed': False,
        'external_validation_performed': False, 'adopted_runs': int(metrics.adopted.sum()),
        'protocol_sha256': sha(output / 'analysis_protocol.json'), 'input_sha256': inputs}
    tracked = ['run_metrics.tsv', 'e1_paired_contrasts.tsv', 'e1_graph_contrasts.tsv', 'metric_summary.tsv',
        'overall_contrasts.tsv', 'graph_reproducibility.png', 'graph_reproducibility.pdf',
        'pooled_donor_differences.png', 'pooled_donor_differences.pdf']
    value['output_sha256'] = {name: sha(output / name) for name in tracked}
    atomic_json(output / 'summary.json', value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--bootstraps', type=int, default=19999)
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--status', action='store_true', help='Read readiness/previous aggregation only')
    args = parser.parse_args(argv)
    value = run(args.root, args.config, ledger_path=args.ledger, bootstraps=args.bootstraps,
                random_seed=args.seed, status_only=args.status)
    print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
