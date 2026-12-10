"""Saved-prediction audits must preserve paired donors and reject changed labels."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('disease_transformer_report', ROOT / 'scripts/compare_disease_transformer.py')
reporter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reporter
spec.loader.exec_module(reporter)


def prepared_predictions(tmp_path, monkeypatch):
    v0 = tmp_path / 'v0'
    prepared = v0 / 'results/prepared_20261126'
    prepared.mkdir(parents=True)
    classes = {'Control': 0, **{f'Disease_{i}': i for i in range(1, 14)}}
    (prepared / 'preparation_manifest.json').write_text(json.dumps({'class_to_index': classes}))
    monkeypatch.setattr(reporter, 'V0', v0)
    root = tmp_path / 'v1'
    output = root / 'results' / reporter.NAME
    output.mkdir(parents=True)
    (output / 'training_manifest.json').write_text(json.dumps({'complete': True,
        'runs_completed': 9, 'arms': list(reporter.NEW_ARMS), 'seeds': list(reporter.SEEDS),
        'execution_binding': 'synthetic_fixture_only'}))
    labels = np.arange(185) % 14
    values = np.full((185, 14), .01)
    values[np.arange(185), labels] = .87
    table = pd.DataFrame({'donor_id': [f'fixture_{i:03d}' for i in range(185)], 'class_index': labels})
    for label in range(14): table[f'probability_{label}'] = values[:, label]
    for arm_index, arm in enumerate(reporter.ARMS):
        for seed in reporter.SEEDS:
            folder = output / arm / f'seed_{seed}'
            folder.mkdir(parents=True)
            # Different serialized orders must not break donor pairing.
            shuffled = table.sample(frac=1, random_state=seed + arm_index)
            shuffled.to_csv(folder / 'test_donor_predictions.tsv', sep='\t', index=False)
            metric = reporter.training.classification_metrics(shuffled, 14)
            (folder / 'evaluation.json').write_text(json.dumps({'splits': {'test': metric}}))
            (folder / 'run_manifest.json').write_text(json.dumps({'complete': True,
                'seed': seed, 'updates_completed': 2580, 'best_update': 258,
                'all_master_cells_in_readout': 20610023, 'execution_binding': 'synthetic_fixture_only'}))
            (folder / 'best_model.pt').write_bytes(b'not-a-trained-model; checksum fixture only')
    monkeypatch.setattr(reporter, 'figures', lambda *args: None)
    return root


def test_saved_scores_align_donors_and_identical_predictions_have_zero_paired_difference(tmp_path, monkeypatch):
    root = prepared_predictions(tmp_path, monkeypatch)
    metrics, disease_auc, bootstrap, correctness = reporter.score_tables(root)
    assert len(metrics) == 12  # nine new fits plus three previously saved references
    assert metrics[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].eq(1).all().all()
    assert disease_auc.AUROC_conditional.eq(1).all()
    assert bootstrap[['difference', 'ci_lower_95', 'ci_upper_95']].eq(0).all().all()
    assert correctness.p_exact_McNemar.eq(1).all()
    assert correctness.q_BH_two_predefined_contrasts.eq(1).all()
    manifest = reporter.read(root / 'reports' / reporter.NAME / 'score_comparison_manifest.json')
    assert manifest['all_donor_ids_and_labels_aligned'] is True
    assert manifest['legacy_v1_is_architecture_reference_not_matched_causal_control'] is True


def test_changed_test_donor_diagnosis_is_rejected(tmp_path, monkeypatch):
    root = prepared_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'transformer_real/seed_20261126/test_donor_predictions.tsv'
    table = pd.read_csv(path, sep='\t')
    table.loc[0, 'class_index'] = (table.loc[0, 'class_index'] + 1) % 14
    table.to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='held-out targets'):
        reporter.score_tables(root)


def test_incomplete_training_grid_cannot_be_published(tmp_path):
    output = tmp_path / 'results' / reporter.NAME
    output.mkdir(parents=True)
    (output / 'training_manifest.json').write_text(json.dumps({'complete': False, 'runs_completed': 8}))
    with pytest.raises(ValueError, match='all nine'):
        reporter.verify_runs(tmp_path)
