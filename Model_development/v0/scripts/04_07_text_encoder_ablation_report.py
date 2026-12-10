"""Saved-prediction metrics for the three harmonized frozen text encoders.

Geometry and paired donor bootstrap analyses are separate additions. These
tables keep every seed separate; seed dispersion is not a donor confidence CI.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import run_full_master_ablations as base
import train_model as training

ARMS = ('biobert', 'langcell', 'word2vec')


def disease_control_auc(table, class_to_index):
    """Exactly the original 14-way conditional disease-versus-Control score."""
    rows = []
    for disease, label in sorted(class_to_index.items(), key=lambda item: item[1]):
        if label == 0:
            continue
        chosen = table.loc[table.class_index.isin([0, label])]
        raw = chosen[f'probability_{label}'].to_numpy(dtype=float)
        conditional = raw / np.maximum(raw + chosen.probability_0.to_numpy(dtype=float), 1e-12)
        truth = chosen.class_index.to_numpy(dtype=int) == label
        rows.append({'disease': disease, 'disease_class_index': label,
            'control_donors': int((~truth).sum()), 'disease_donors': int(truth.sum()),
            'AUROC_conditional': float(roc_auc_score(truth, conditional)) if truth.any() and (~truth).any() else None,
            'AUROC_raw_disease_score': float(roc_auc_score(truth, raw)) if truth.any() and (~truth).any() else None})
    return rows


def align_donors(reference, candidate):
    if reference.donor_id.duplicated().any() or candidate.donor_id.duplicated().any():
        raise ValueError('expected one equal-group-aggregated row per canonical donor ID')
    left = reference.set_index('donor_id')
    right = candidate.set_index('donor_id')
    if set(left.index) != set(right.index):
        raise ValueError('encoder arms do not have identical test donor IDs')
    right = right.reindex(left.index)
    if not np.array_equal(left.class_index.to_numpy(), right.class_index.to_numpy()):
        raise ValueError('encoder arms disagree on original donor target labels')
    return right.reset_index()


def render(root, settings, execution_binding):
    root = Path(root)
    def local(value):
        path = Path(value)
        return path if path.is_absolute() else root / path
    output = local(settings['output']); report = local(settings['report'])
    report.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((output / 'training_manifest.json').read_text())
    if manifest.get('complete') is not True or manifest.get('runs_completed') != 9 or manifest.get('execution_binding') != execution_binding:
        raise ValueError('report requires all nine identity-matched completed training runs')
    preparation = json.loads((local(settings['original_prepared']) / 'preparation_manifest.json').read_text())
    classes = preparation['class_to_index']
    reference = pd.read_csv(root / f"results/disease_20261126/seed_{settings['primary_seed']}/test_donor_predictions.tsv", sep='\t', keep_default_na=False)
    rows = []; pairs = []; run_files = {}
    for name in ARMS:
        for seed in settings['seeds']:
            folder = output / name / f'seed_{seed}'
            run_identity = json.loads((folder / 'run_identity.json').read_text())
            completed = base.cached_run_valid(folder / 'run_manifest.json', run_identity,
                # Exact genes are in a bound selected checkpoint, not inferred
                # by sorting or rebuilding the original master index.
                json.loads((local(settings['source_prior']) / 'biobert_gene_features.json').read_text())['gene_ids'])
            if completed is None:
                raise ValueError('an E2 fit is not complete')
            table = align_donors(reference, pd.read_csv(folder / 'test_donor_predictions.tsv', sep='\t', keep_default_na=False))
            metric = training.classification_metrics(table, 14)
            recorded = completed['splits']['test']
            for key in ('balanced_accuracy', 'macro_f1', 'auroc_ovr_macro'):
                if not np.isclose(recorded[key], metric[key], rtol=1e-10, atol=1e-12):
                    raise ValueError('saved test metrics disagree with unchanged donor predictions')
            matrix = metric['confusion_matrix']
            rows.append({'variant': name, 'seed': seed, 'updates': completed['updates_completed'],
                'selected_update': completed['best_update'], 'balanced_accuracy': metric['balanced_accuracy'],
                'macro_f1': metric['macro_f1'], 'macro_OVR_AUROC': metric['auroc_ovr_macro'],
                'control_recall': matrix[0][0] / sum(matrix[0]) if sum(matrix[0]) else None,
                'test_donors': len(table)})
            pairs.extend({'variant': name, 'seed': seed, **row} for row in disease_control_auc(table, classes))
            run_files[f'{name}/seed_{seed}'] = base.sha(folder / 'run_manifest.json')
    pd.DataFrame(rows).to_csv(report / 'text_encoder_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(pairs).to_csv(report / 'disease_vs_control_auc.tsv', sep='\t', index=False)
    summary = pd.DataFrame(rows).groupby('variant')[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].agg(['mean', 'std'])
    summary.columns = [f'{metric}_seed_{stat}' for metric, stat in summary.columns]
    summary.to_csv(report / 'text_encoder_seed_summary.tsv', sep='\t')
    result = {'complete': True, 'arms': list(ARMS), 'seeds': settings['seeds'], 'runs_completed': 9,
        'execution_binding': execution_binding, 'run_manifest_sha256': run_files,
        'all_three_encoders_row_L2_normalized': True, 'biobert_retrained_with_harmonized_features': True,
        'original_test_previously_inspected': True, 'new_confirmatory_test_cohort': False,
        'identical_original_test_donor_ids_and_targets_verified': True,
        'disease_control_score': 'P(disease)/(P(disease)+P(Control)) from unchanged 14-way model',
        'seed_standard_deviation_is_not_independent_donor_uncertainty': True,
        'independence_limit': 'canonical/source donor groups; cross-biobank person independence unverified',
        'tables_sha256': {name: base.sha(report / name) for name in ('text_encoder_metrics.tsv', 'disease_vs_control_auc.tsv', 'text_encoder_seed_summary.tsv')},
        'completed_KST': base.now()}
    training.write_json(report / 'metrics_manifest.json', result)
    return result
