#!/usr/bin/env python3
"""CPU-only paired donor validation of the three-seed mean v1 macro OvR AUROC.

No model, RNA matrix, checkpoint or gene graph is opened. Original predictions
and reports are read only. The output is an appendix data bundle for the existing
v1 report, not a new research report.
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
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
NAME = 'disease_prior_20261201'
ARMS = ('disease_text', 'disease_gene', 'shuffled_disease_gene')
SEEDS = (20261126, 20261127, 20261128)
CONTRASTS = (('disease_gene', 'disease_text'), ('disease_gene', 'shuffled_disease_gene'))
OUTPUT = ROOT / 'reports' / NAME / 'additional_validation/01_mean_auroc'


def timestamp():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_tsv(path, frame):
    temporary = Path(path).with_name(Path(path).name + '.partial')
    frame.to_csv(temporary, sep='\t', index=False)
    temporary.replace(path)


def load_kernels(root=ROOT):
    path = Path(root).parent / 'v0/scripts/compare_text_encoder_scores.py'
    spec = importlib.util.spec_from_file_location('v1_additional_frozen_auc_kernels', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def align_table(frame, donor_ids=None, labels=None, classes=14):
    required = {'donor_id', 'class_index', *[f'probability_{i}' for i in range(classes)]}
    if not required <= set(frame) or frame.donor_id.isna().any() or frame.donor_id.duplicated().any():
        raise ValueError('unique donor IDs, fixed targets and every probability column are required')
    if donor_ids is None:
        donor_ids = sorted(frame.donor_id.tolist())
    if set(frame.donor_id) != set(donor_ids) or len(frame) != len(donor_ids):
        raise ValueError('the same independent donor rows are required for every arm and seed')
    aligned = frame.set_index('donor_id').reindex(donor_ids)
    observed = aligned.class_index.to_numpy()
    if (not np.isfinite(observed).all() or not np.equal(observed, np.floor(observed)).all()
            or set(observed) != set(range(classes))):
        raise ValueError('every diagnosis must occur with an integer class index')
    observed = observed.astype(np.int64)
    if labels is not None and not np.array_equal(observed, labels):
        raise ValueError('donor diagnosis changed between compared predictions')
    values = aligned[[f'probability_{i}' for i in range(classes)]].to_numpy(dtype=np.float64)
    if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1, atol=2e-7, rtol=0)):
        raise ValueError('finite, normalized, nonnegative class probabilities are required')
    return donor_ids, observed, values


def frozen_protocol(root, bootstraps, permutations, random_seed):
    """Write/compare the exact protocol before loading any donor predictions."""
    root = Path(root)
    return {'schema_version': 1, 'created_for': NAME,
        'estimand': 'mean of the three seed-specific macro one-vs-rest AUROCs; candidate minus baseline',
        'arms': list(ARMS), 'E2_seeds': list(SEEDS), 'test_donors': 185, 'diagnoses': 14,
        'contrasts': [list(pair) for pair in CONTRASTS], 'alternative': 'two-sided',
        'independent_resampling_unit': 'canonical test donor, shared across all conditions and E2 seeds',
        'bootstrap': {'method': 'diagnosis-stratified paired donor multinomial bootstrap',
            'repeats': bootstraps, 'seed': random_seed,
            'shared_weights_across_all_arms_and_seeds': True,
            'seed_probabilities_ensembled_before_AUROC': False,
            'seed_donor_rows_pooled_as_independent_samples': False,
            'ordinary_percentile_interval': [0.025, 0.975],
            'two_contrast_Bonferroni_percentile_interval': [0.0125, 0.9875],
            'family_coverage': 'approximate family 95% using two 97.5% marginal intervals'},
        'auxiliary_permutation': {'method': 'joint donor-level swapping of whole 14-class prediction vectors across all three E2 seeds',
            'repeats': permutations, 'seed': random_seed + 1,
            'null': 'the paired prediction vectors are exchangeable under swapping model identity within each donor',
            'scope': 'stronger than equality of AUROC alone; does not retrain the models or permute diagnosis labels',
            'two_sided_rule': '(1 + count(abs(permuted statistic) >= abs(observed statistic))) / (repeats + 1)',
            'primary_p_adjustment': 'Holm FWER over the two fixed contrasts', 'secondary_p_adjustment': 'BH FDR over the same two contrasts'},
        'primary_conclusion': 'Bonferroni-adjusted paired donor confidence intervals for the two mean-AUROC differences',
        'limits': ['selected fixed E1/E2 models and the previously inspected test cohort',
                   'E2 seed averaging is not independent donor replication',
                   'E1 training uncertainty and graph randomization uncertainty belong to the separate repetition experiment',
                   'donor identities are canonical groups; unresolved actual-person duplicates or source confounding are not corrected here'],
        'input_root': str(root / 'results' / NAME), 'implementation_sha256': sha(__file__)}


def load_predictions(root):
    root = Path(root)
    folder = root / 'results' / NAME
    train_manifest = json.loads((folder / 'training_manifest.json').read_text())
    if (train_manifest.get('complete') is not True or train_manifest.get('runs_completed') != 9
            or tuple(train_manifest.get('arms', [])) != ARMS
            or tuple(train_manifest.get('seeds', [])) != SEEDS):
        raise ValueError('the completed three-arm, three-seed v1 grid is required')
    inputs = {str(folder / 'training_manifest.json'): sha(folder / 'training_manifest.json')}
    donor_ids = labels = None
    results = {}
    audit_rows = []
    original_metrics = pd.read_csv(root / 'reports' / NAME / 'metrics.tsv', sep='\t')
    inputs[str(root / 'reports' / NAME / 'metrics.tsv')] = sha(root / 'reports' / NAME / 'metrics.tsv')
    for arm in ARMS:
        for seed in SEEDS:
            run_folder = folder / arm / f'seed_{seed}'
            path = run_folder / 'test_donor_predictions.tsv'
            run_path = run_folder / 'run_manifest.json'
            run = json.loads(run_path.read_text())
            if (run.get('complete') is not True or run.get('seed') != seed
                    or run.get('updates_completed') != 2580
                    or run.get('execution_binding') != train_manifest['execution_binding']):
                raise ValueError('completed original v1 fit with the frozen protocol is required')
            donor_ids, labels, values = align_table(pd.read_csv(path, sep='\t'), donor_ids, labels)
            if len(donor_ids) != 185:
                raise ValueError('original 185 test donors required')
            score = float(roc_auc_score(labels, values, multi_class='ovr', average='macro'))
            original = original_metrics.loc[(original_metrics.variant == arm) & (original_metrics.seed == seed)]
            if len(original) != 1 or not np.isclose(score, original.macro_OVR_AUROC.iloc[0], rtol=0, atol=2e-14):
                raise ValueError('saved probabilities disagree with the previously published AUROC')
            results[(arm, seed)] = values
            inputs[str(path)] = sha(path); inputs[str(run_path)] = sha(run_path)
            audit_rows.append({'arm': arm, 'seed': seed, 'donors': len(donor_ids),
                'macro_OVR_AUROC': score, 'prediction_sha256': inputs[str(path)],
                'run_manifest_sha256': inputs[str(run_path)]})
    return donor_ids, labels, results, inputs, pd.DataFrame(audit_rows)


def seed_macro_auc(labels, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 3 or probabilities.shape[1] != len(labels):
        raise ValueError('predictions must have [seed,donor,class] shape')
    return np.array([roc_auc_score(labels, p, multi_class='ovr', average='macro') for p in probabilities])


def bootstrap_mean_difference(labels, candidate, baseline, weights, kernels):
    """Average each seed's AUC kernels, not the probabilities.

    Every class has the same bootstrap denominator in every seed/condition,
    so averaging win/tie kernels commutes exactly with the final seed mean.
    """
    labels = np.asarray(labels); candidate = np.asarray(candidate); baseline = np.asarray(baseline)
    if candidate.shape != baseline.shape or candidate.ndim != 3:
        raise ValueError('matching [seed,donor,class] probability arrays required')
    differences = np.zeros(len(weights), dtype=np.float64)
    for c in range(candidate.shape[2]):
        blocks = []
        for seed_index in range(candidate.shape[0]):
            positive, negative, a = kernels.binary_auc_kernel(labels == c, candidate[seed_index, :, c])
            _, _, b = kernels.binary_auc_kernel(labels == c, baseline[seed_index, :, c])
            blocks.append(a - b)
        mean_kernel = np.mean(blocks, axis=0)
        differences += kernels.weighted_kernel_auc(weights, positive, negative, mean_kernel)
    return differences / candidate.shape[2]


def swap_coefficients(labels, candidate, baseline):
    """Exact donor-vector swap statistic expressed as a sum of signed terms.

    For each positive-negative pair, the difference after swapping either model
    vector has four values D00, D01, -D01, -D00. It equals
    t_pos*(D00+D01)/2 + t_neg*(D00-D01)/2 for t=+1 (no swap), -1 (swap).
    Contributions are averaged across classes and seeds. All vectors/classes/
    seeds for a donor therefore share ONE swap decision, preserving pairing.
    """
    labels = np.asarray(labels); candidate = np.asarray(candidate); baseline = np.asarray(baseline)
    if candidate.shape != baseline.shape or candidate.ndim != 3:
        raise ValueError('matching [seed,donor,class] probability arrays required')
    seeds, donors, classes = candidate.shape
    coefficients = np.zeros(donors, dtype=np.float64)
    def win(a, b):
        return (a > b).astype(float) + .5 * (a == b)
    for seed in range(seeds):
        for c in range(classes):
            pos = np.flatnonzero(labels == c); neg = np.flatnonzero(labels != c)
            a_pos = candidate[seed, pos, c][:, None]; a_neg = candidate[seed, neg, c][None, :]
            b_pos = baseline[seed, pos, c][:, None]; b_neg = baseline[seed, neg, c][None, :]
            same = win(a_pos, a_neg) - win(b_pos, b_neg)
            cross = win(a_pos, b_neg) - win(b_pos, a_neg)
            scale = 2 * len(pos) * len(neg) * classes * seeds
            coefficients[pos] += (same + cross).sum(axis=1) / scale
            coefficients[neg] += (same - cross).sum(axis=0) / scale
    return coefficients


def adjust_pvalues(values):
    values = np.asarray(values, dtype=float); size = len(values); order = np.argsort(values)
    if np.any((values < 0) | (values > 1)) or not np.isfinite(values).all():
        raise ValueError('valid p-values required')
    holm_sorted = np.minimum(1, np.maximum.accumulate((size - np.arange(size)) * values[order]))
    bh_sorted = np.minimum(1, np.minimum.accumulate((values[order] * size / np.arange(1, size + 1))[::-1])[::-1])
    holm = np.empty(size); bh = np.empty(size)
    holm[order] = holm_sorted; bh[order] = bh_sorted
    return holm, bh


def draw_figure(output, rows, seed_differences):
    frame = pd.DataFrame(rows)
    names = {'disease_text': 'Real disease–gene minus disease text',
             'shuffled_disease_gene': 'Real disease–gene minus shuffled disease–gene'}
    fig, ax = plt.subplots(figsize=(10.7, 4.6))
    for index, row in frame.iterrows():
        y = 1 - index
        ax.plot([row.ci_lower_95, row.ci_upper_95], [y + .08, y + .08],
                color='#9cb9c4', lw=3, label='Unadjusted 95% donor CI' if index == 0 else None)
        ax.plot([row.ci_lower_family95, row.ci_upper_family95], [y, y],
                color='#126a84', lw=3, label='Family 95%: Bonferroni 97.5% marginal CI' if index == 0 else None)
        ax.scatter([row.mean_seed_AUROC_difference], [y], color='#126a84', s=54, zorder=5,
                   label='Three-seed mean difference' if index == 0 else None)
        seed_points = seed_differences[row.baseline]
        ax.scatter(seed_points, np.full(len(seed_points), y - .13), color='#777777', s=23,
                   label='Individual E2 seeds (same test donors)' if index == 0 else None, zorder=4)
    ax.axvline(0, ls='--', color='#555555', lw=1)
    ax.set_yticks([1, 0], [names[name] for name in frame.baseline])
    ax.set_xlabel('Mean seed-specific macro OvR AUROC difference')
    ax.set_ylim(-.5, 1.45); ax.grid(axis='x', alpha=.16)
    ax.set_title('v1 | paired donor uncertainty in the three-seed mean\n185 fixed test donors; identical resampling for all arms and seeds')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.22), frameon=False, ncol=2, fontsize=8)
    fig.subplots_adjust(left=.39, right=.97, top=.82, bottom=.29)
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'mean_auc_paired_differences.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def run(root=ROOT, *, bootstraps=19999, permutations=19999, random_seed=20261202):
    root = Path(root).resolve(); output = root / 'reports' / NAME / 'additional_validation/01_mean_auroc'
    if bootstraps < 9999 or permutations < 9999:
        raise ValueError('the prespecified analysis requires at least 9999 replicates')
    output.mkdir(parents=True, exist_ok=True)
    protocol = frozen_protocol(root, bootstraps, permutations, random_seed)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError('frozen statistical protocol changed; never silently replace the completed analysis')
    if not protocol_path.exists():
        atomic_json(protocol_path, protocol)
    atomic_json(output / 'status.json', {'complete': False, 'stage': 'auditing_original_saved_predictions', 'updated_KST': timestamp()})
    kernels = load_kernels(root)
    donor_ids, labels, probabilities, inputs, audit = load_predictions(root)
    inputs[str(Path(root).parent / 'v0/scripts/compare_text_encoder_scores.py')] = sha(Path(root).parent / 'v0/scripts/compare_text_encoder_scores.py')
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    atomic_json(output / 'input_audit.json', {'complete': True, 'audited_KST': timestamp(),
        'donor_id_sha256': hashlib.sha256('\n'.join(donor_ids).encode()).hexdigest(),
        'aligned_donors': len(donor_ids), 'class_support': {str(c): int(np.sum(labels == c)) for c in np.unique(labels)},
        'source_files_sha256': inputs, 'same_donor_id_and_diagnosis_all_nine_predictions': True})
    save_tsv(output / 'source_prediction_audit.tsv', audit)
    save_tsv(output / 'donor_order.tsv', pd.DataFrame({'donor_id': donor_ids, 'class_index': labels}))
    atomic_json(output / 'status.json', {'complete': False, 'stage': 'shared_stratified_bootstrap', 'updated_KST': timestamp()})
    with threadpool_limits(limits=2):
        weights = kernels.stratified_donor_weights(labels, repeats=bootstraps, seed=random_seed)
        signs = np.random.default_rng(random_seed + 1).choice([-1., 1.], size=(permutations, len(labels)))
        original = {arm: np.stack([probabilities[(arm, seed)] for seed in SEEDS]) for arm in ARMS}
        per_seed = {arm: seed_macro_auc(labels, values) for arm, values in original.items()}
        rows = []; bootstrap_values = {}; permutation_values = {}; seed_differences = {}
        seed_rows = []
        for candidate, baseline in CONTRASTS:
            delta = per_seed[candidate] - per_seed[baseline]; observed = float(delta.mean())
            bootstrap = bootstrap_mean_difference(labels, original[candidate], original[baseline], weights, kernels)
            ordinary = np.quantile(bootstrap, [.025, .975])
            adjusted = np.quantile(bootstrap, [.0125, .9875])
            coefficients = swap_coefficients(labels, original[candidate], original[baseline])
            if not np.isclose(coefficients.sum(), observed, rtol=0, atol=1e-14):
                raise RuntimeError('exact paired vector-swap statistic disagrees with original mean AUROC difference')
            permutation = signs @ coefficients
            exceed = int(np.sum(np.abs(permutation) >= abs(observed) - 1e-15))
            pvalue = (exceed + 1) / (permutations + 1)
            rows.append({'candidate': candidate, 'baseline': baseline,
                'candidate_mean_seed_AUROC': float(per_seed[candidate].mean()),
                'baseline_mean_seed_AUROC': float(per_seed[baseline].mean()),
                'mean_seed_AUROC_difference': observed,
                'ci_lower_95': float(ordinary[0]), 'ci_upper_95': float(ordinary[1]),
                'ci_lower_family95': float(adjusted[0]), 'ci_upper_family95': float(adjusted[1]),
                'marginal_interval_coverage_for_family95': .975,
                'bootstrap_repeats': bootstraps, 'independent_test_donors': len(labels), 'E2_seeds_averaged': len(SEEDS),
                'ci_excludes_zero_family95': bool(adjusted[0] > 0 or adjusted[1] < 0),
                'p_auxiliary_donor_vector_swap_two_sided': pvalue,
                'permutation_MC_standard_error': float(np.sqrt(pvalue * (1 - pvalue) / (permutations + 1))),
                'permutation_repeats': permutations,
                'permutation_null_is_stronger_than_AUROC_equality': True})
            for seed, difference in zip(SEEDS, delta):
                seed_rows.append({'candidate': candidate, 'baseline': baseline, 'seed': seed,
                    'candidate_AUROC': float(per_seed[candidate][SEEDS.index(seed)]),
                    'baseline_AUROC': float(per_seed[baseline][SEEDS.index(seed)]), 'AUROC_difference': float(difference)})
            bootstrap_values[baseline] = bootstrap; permutation_values[baseline] = permutation; seed_differences[baseline] = delta
        holm, bh = adjust_pvalues([row['p_auxiliary_donor_vector_swap_two_sided'] for row in rows])
        for row, ph, qb in zip(rows, holm, bh):
            row['p_auxiliary_Holm_two_contrasts'] = float(ph); row['q_auxiliary_BH_two_contrasts'] = float(qb)
    save_tsv(output / 'paired_mean_auroc.tsv', pd.DataFrame(rows))
    save_tsv(output / 'seed_specific_differences.tsv', pd.DataFrame(seed_rows))
    np.savez_compressed(output / 'resampling_distributions.npz',
        **{f'bootstrap_real_minus_{k}': v for k, v in bootstrap_values.items()},
        **{f'permutation_real_minus_{k}': v for k, v in permutation_values.items()})
    draw_figure(output, rows, seed_differences)
    manifest = {'complete': True, 'completed_KST': timestamp(), 'protocol_sha256': sha(protocol_path),
        'test_donors': len(labels), 'models_retrained': 0, 'RNA_or_checkpoints_opened': False,
        'original_reports_modified': False, 'input_sha256': inputs, 'contrasts': rows,
        'interpretation': 'Intervals and auxiliary tests condition on the selected nine trained models and the previously inspected test donors; original E1 and graph-shuffle uncertainty is not included.',
        'output_sha256': {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name not in {'manifest.json', 'status.json'}}}
    atomic_json(output / 'manifest.json', manifest)
    atomic_json(output / 'status.json', {'complete': True, 'stage': 'complete', 'updated_KST': timestamp(),
        'manifest': str(output / 'manifest.json')})
    print(json.dumps({'complete': True, 'output': str(output), 'contrasts': rows}, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--bootstraps', type=int, default=19999)
    parser.add_argument('--permutations', type=int, default=19999)
    parser.add_argument('--random-seed', type=int, default=20261202)
    args = parser.parse_args()
    run(args.root, bootstraps=args.bootstraps, permutations=args.permutations, random_seed=args.random_seed)


if __name__ == '__main__':
    main()
