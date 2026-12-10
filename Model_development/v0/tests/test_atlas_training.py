import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import atlas_training as atlas


def metadata(identities=('a', 'b', 'c'), labels=('NONE', 'ROT'), *, cells=3):
    records = []
    for identity in identities:
        for label in labels:
            for i in range(cells):
                records.append({'cell_id': f'{identity}:{label}:{i}', 'dataset_id': 'synthetic',
                    'library_id': f'{identity}:{label}', 'identity_id': identity, 'identity_kind': 'cell_line',
                    'donor_id': identity, 'split_group_id': identity, 'target_label': label,
                    'cell_type': 'Neuron', 'cell_type_source': 'synthetic', 'time_point': 'D52',
                    'treatment': label, 'unit_id': identity+'::'+label, 'supervision_eligible': True,
                    'context_id': 'Neuron|D52'})
    frame = pd.DataFrame(records)
    frame['row_index'] = np.arange(len(frame))
    return frame


def prepared_fixture(tmp_path, *, cells=3):
    frame = metadata(cells=cells)
    rng = np.random.default_rng(4)
    values = rng.normal(size=(len(frame), 6)).astype(np.float32)
    # Different targets have structure, while every real identity still has
    # both targets. A clinical-only sampler cannot represent this fixture.
    values[frame.target_label.eq('ROT'), 0] += 2
    readouts = tmp_path/'readouts.npy'; np.save(readouts, values)
    table = tmp_path/'metadata.tsv.gz'; frame.drop(columns='row_index').to_csv(table, sep='\t', index=False)
    prior = tmp_path/'prior.npz'
    np.savez_compressed(prior, gene_ids=np.array(['G0', 'G1', 'G2']),
        embeddings=rng.normal(size=(3, 6)).astype(np.float32))
    manifest = {'complete': True, 'readouts_path': str(readouts), 'metadata_path': str(table),
        'gene_prior_path': str(prior), 'cells': len(frame), 'readout_dim': 6}
    config = {'max_updates': 2, 'checkpoint_every': 1, 'seeds': [7], 'primary_seed': 7,
        'class_to_index': {'NONE': 0, 'ROT': 1}, 'classification_min_cells': 2,
        'contrastive_min_cells': 2, 'cells_per_bag': 2, 'donors_per_class': 2,
        'save_all_cell_embeddings_primary_seed_only': True}
    fold = {'id': 'synthetic_0', 'train_identity_ids': ['a', 'b'], 'test_identity_ids': ['c']}
    return frame, values, manifest, prior, config, fold


def test_multilabel_identity_masks_exclude_same_identity_even_other_target():
    labels = torch.tensor([0, 1, 0, 1])
    identities = ['a', 'a', 'b', 'b']
    masks = atlas.contrastive_masks(labels, identities, ['Neuron']*4, ['D52']*4)
    assert masks['valid_anchors'].all()
    assert not masks['candidates'][0, 1]  # Same true line, opposite target.
    assert not masks['candidates'][0, 0]
    assert masks['positives'][0, 2] and masks['negatives'][0, 3]
    values = torch.tensor([[1., 0.], [0., 1.], [.8, .2], [.2, .8]], requires_grad=True)
    loss, anchors = atlas.task_supcon_loss(values, labels, identities, ['Neuron']*4, ['D52']*4)
    assert anchors == 4 and loss.item() > 0
    loss.backward()
    assert values.grad.abs().sum() > 0


def test_standardizer_fits_only_training_identity_contexts():
    frame = metadata(cells=2)
    train = frame.identity_id.isin(['a', 'b']).to_numpy()
    values = np.arange(len(frame)*3, dtype=np.float32).reshape(-1, 3)
    mean, std, report = atlas.fit_standardizer(values, frame, train)
    changed = values.copy(); changed[~train] = 1e10
    other_mean, other_std, _ = atlas.fit_standardizer(changed, frame, train)
    np.testing.assert_array_equal(mean, other_mean)
    np.testing.assert_array_equal(std, other_std)
    np.testing.assert_allclose(mean, values[train].mean(0))
    assert report['training_identity_ids'] == ['a', 'b']
    assert not report['test_or_validation_fitted']


def test_fold_identity_and_linked_capture_leakage_is_rejected():
    frame = metadata(cells=2)
    with pytest.raises(ValueError, match='disjoint identity'):
        atlas.select_fold(frame, {'train_identity_ids': ['a', 'b'], 'test_identity_ids': ['b']})
    frame.loc[frame.identity_id.isin(['a', 'c']), 'split_group_id'] = 'shared_capture'
    with pytest.raises(ValueError, match='split groups leak'):
        atlas.select_fold(frame, {'train_identity_ids': ['a', 'b'], 'test_identity_ids': ['c']})


def test_KO_time_holdout_keeps_true_lines_and_disjoint_rows():
    first = metadata(identities=('line1', 'line2'), cells=2)
    first['time_point'] = '0'; first['context_id'] = 'Neuron|0'
    second = first.copy(); second['time_point'] = '6'; second['context_id'] = 'Neuron|6'
    second['cell_id'] += ':6'
    frame = pd.concat([first, second], ignore_index=True); frame['row_index'] = np.arange(len(frame))
    train, test, report = atlas.select_fold(frame, {'train_time_points': ['0'], 'test_time_points': ['6']})
    assert not (train & test).any()
    assert report['shared_identity_ids'] == ['line1', 'line2']
    assert report['policy'] == 'time_holdout_in_observed_line_backgrounds'
    with pytest.raises(ValueError, match='disjoint train/test time'):
        atlas.select_fold(frame, {'train_time_points': ['0', '6'], 'test_time_points': ['6']})


def test_no_supported_cross_identity_stratum_fails_instead_of_CE_only():
    frame = metadata(cells=2); values = np.ones((len(frame), 4), dtype=np.float32)
    frame['cell_type'] = 'Unknown'
    with pytest.raises(ValueError, match='refusing silent CE-only'):
        atlas.TaskBagSampler(values, frame, frame.identity_id.isin(['a', 'b']).to_numpy(),
            {'NONE': 0, 'ROT': 1}, seed=7, classification_min_cells=2, contrastive_min_cells=2)


def test_partial_class_context_keeps_negative_identity_and_valid_positive_anchors():
    frame = metadata(identities=('a', 'b', 'c', 'd'), cells=2)
    frame = frame.loc[(frame.identity_id.isin(['a', 'b']) & frame.target_label.eq('NONE')) |
        (frame.identity_id.isin(['c', 'd']) & frame.target_label.eq('ROT'))].reset_index(drop=True)
    frame['row_index'] = np.arange(len(frame))
    frame['time_point'] = np.where(frame.identity_id.eq('d'), 'd101', 'd100')
    frame['context_id'] = 'Neuron|' + frame.time_point
    values = np.ones((len(frame), 4), dtype=np.float32)
    sampler = atlas.TaskBagSampler(values, frame, np.ones(len(frame), dtype=bool),
        {'NONE': 0, 'ROT': 1}, seed=7, classification_min_cells=2, contrastive_min_cells=2)
    assert sampler.manifest['training_identities_per_class'] == {'0': 2, '1': 2}
    assert sampler.strata == [('Neuron', 'Neuron|d100')]
    batch = sampler.contrastive_batch()
    assert batch['labels'].tolist() == [0, 0, 1]
    assert set(batch['identity_ids']) == {'a', 'b', 'c'}
    assert batch['contexts'] == ['Neuron|d100'] * 3  # d101 was not merged.
    masks = atlas.contrastive_masks(batch['labels'], batch['identity_ids'], batch['cell_types'], batch['contexts'])
    assert masks['valid_anchors'].tolist() == [True, True, False]
    assert masks['negatives'][:2, 2].all()
    embeddings = torch.tensor([[1., 0.], [0., 1.], [.5, .5]], requires_grad=True)
    loss, anchors = atlas.task_supcon_loss(embeddings, batch['labels'], batch['identity_ids'],
        batch['cell_types'], batch['contexts'])
    assert anchors == 2 and loss.item() > 0
    loss.backward()
    assert embeddings.grad.abs().sum() > 0


def test_two_real_updates_freeze_E1_update_E2_projection_decoder_and_export(tmp_path):
    frame, values, manifest, prior, config, fold = prepared_fixture(tmp_path)
    report = atlas.train_fold(manifest, prior, config, fold, 7, tmp_path/'run', device='cpu')
    assert report['complete'] and report['updates_completed'] == 2
    assert report['updates_with_valid_contrastive_anchors'] == 2
    assert report['updates_with_nonzero_contrastive_loss'] == 2
    assert report['frozen_E1_unchanged']
    assert all(report['parameter_groups_updated'].values())
    assert report['classification_train_identities_all_seen']
    assert report['standardizer']['training_identity_ids'] == ['a', 'b']
    assert not report['test_used_for_selection'] and not report['validation_used']
    checkpoint = torch.load(tmp_path/'run/checkpoint_last.pt', map_location='cpu', weights_only=False)
    with np.load(prior) as data:
        np.testing.assert_array_equal(checkpoint['state_dict']['prior.gene_embeddings'].numpy(), data['embeddings'])
    predictions = pd.read_csv(tmp_path/'run/predictions.tsv', sep='\t')
    assert predictions.identity_id.unique().tolist() == ['c']
    assert len(predictions) == 2 and report['metrics']['identities'] == 1
    assert np.load(tmp_path/'run/cell_embeddings.npy').shape == (len(values), 128)
    assert atlas.train_fold(manifest, prior, config, fold, 7, tmp_path/'run', device='cpu')['complete']
    with pytest.raises(ValueError, match='input signature'):
        atlas.train_fold(manifest, prior, {**config, 'max_updates': 3}, fold, 7, tmp_path/'run', device='cpu')


def test_checkpoint_resume_matches_uninterrupted_optimization(tmp_path, monkeypatch):
    _, _, manifest, prior, config, fold = prepared_fixture(tmp_path)
    uninterrupted = tmp_path/'uninterrupted'; interrupted = tmp_path/'interrupted'
    atlas.train_fold(manifest, prior, config, fold, 7, uninterrupted, device='cpu')
    original = atlas.task_supcon_loss; calls = [0]
    def fail_second(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2: raise RuntimeError('synthetic interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(atlas, 'task_supcon_loss', fail_second)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        atlas.train_fold(manifest, prior, config, fold, 7, interrupted, device='cpu')
    assert torch.load(interrupted/'checkpoint_last.pt', map_location='cpu', weights_only=False)['update'] == 1
    monkeypatch.setattr(atlas, 'task_supcon_loss', original)
    atlas.train_fold(manifest, prior, config, fold, 7, interrupted, device='cpu')
    first = torch.load(uninterrupted/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    second = torch.load(interrupted/'checkpoint_last.pt', map_location='cpu', weights_only=False)
    for name in first['state_dict']: assert torch.equal(first['state_dict'][name], second['state_dict'][name]), name
    assert first['history'] == second['history']


def test_completed_cache_rejects_changed_trainer_or_model_code(tmp_path, monkeypatch):
    _, _, manifest, prior, config, fold = prepared_fixture(tmp_path)
    destination = tmp_path/'run'
    report = atlas.train_fold(manifest, prior, config, fold, 7, destination, device='cpu')
    fingerprints = report['run_identity']['code_sha256']
    assert set(fingerprints) == {'scripts/atlas_training.py', 'src/all_brain_model/model.py',
        'src/biobert_graph_contrastive/model.py'}
    checkpoint_identity = atlas._identity(destination/'checkpoint_last.pt')
    monkeypatch.setattr(atlas, '_code_fingerprints', lambda: {**fingerprints,
        'src/biobert_graph_contrastive/model.py': '0'*64})
    with pytest.raises(ValueError, match='code/config/fold/seed/input signature'):
        atlas.train_fold(manifest, prior, config, fold, 7, destination, device='cpu')
    assert atlas._identity(destination/'checkpoint_last.pt') == checkpoint_identity


def test_multiclass_metric_requires_all_classes_for_primary_macro_AUROC():
    table = pd.DataFrame({'unit_id': ['a::x', 'a::y', 'b::x'], 'identity_id': ['a', 'a', 'b'],
        'identity_kind': ['cell_line']*3, 'class_index': [0, 1, 0],
        'probability_0': [.8, .1, .7], 'probability_1': [.1, .8, .2], 'probability_2': [.1, .1, .1]})
    metrics = atlas.classification_metrics(table, {'x': 0, 'y': 1, 'z': 2})
    assert metrics['AUROC'] is None and not metrics['all_classes_represented']
    assert metrics['identities'] == 2 and metrics['units'] == 3
    assert np.sum(metrics['identity_balanced_confusion_matrix']) == 2
