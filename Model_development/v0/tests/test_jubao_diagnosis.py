"""Clinical adapter tests; no downloaded atlas or GPU needed."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
import joblib

from all_brain_model import AllBrainDiseaseModel
from jubao_diagnosis import (DiagnosisBagSampler, DiagnosisSettings, aggregate_diagnosis,
    comparison_summary, create_run_report, file_sha, fit_standardizer, frozen_probes, hierarchical_weights, objectives, optimize_diagnosis,
    read_prepared, set_seed, validate_completed_artifacts, validate_metadata)


def dataset(cells=24):
    records = []
    # Train: three independent pools, one control+one SCZ each. Heldout pools
    # each have two people per class; conditions never become pseudo-donors.
    for split, pools, per_class in [('train', 3, 1), ('val', 1, 2), ('test', 1, 2)]:
        for p in range(pools):
            pool = f'{split}_pool{p}'
            for label, diagnosis in enumerate(['Control', 'SCZ']):
                for d in range(per_class):
                    donor = f'{pool}_{diagnosis}{d}'
                    for timepoint in ['0h', '1h', '6h']:
                        for kind in ['GABA', 'Glut']:
                            for cell in range(cells):
                                row = len(records)
                                records.append({'master_row': row, 'cell_id': f'cell{row}', 'donor_id': donor,
                                    'diagnosis': diagnosis, 'pool_id': pool, 'split_group_id': pool,
                                    'condition': timepoint, 'cell_type': kind, 'model_split': split,
                                    'sample_id': f'{pool}_{timepoint}', 'donor_assignment_verified': True})
    raw = pd.DataFrame(records); metadata, support = validate_metadata(raw)
    rng = np.random.default_rng(9)
    readouts = rng.normal(0, .2, size=(len(metadata), 8)).astype(np.float32)
    readouts[:, 0] += metadata.class_index.to_numpy() * .7
    readouts[:, 1] += metadata.condition.map({'0h': 0, '1h': 1, '6h': 2}).to_numpy() * .4
    readouts[:, 2] += metadata.cell_type.eq('GABA').to_numpy() * .4
    return readouts, metadata


def make_model(readouts, metadata, seed=42):
    set_seed(seed)
    mean, std, _ = fit_standardizer(readouts, metadata)
    prior = np.random.default_rng(3).normal(size=(12, 8)).astype(np.float32)
    return AllBrainDiseaseModel(prior, mean, std, num_classes=2, disease_dim=16, projection_dim=8)


def test_metadata_rejects_donor_pool_leakage_and_conflicting_diagnoses():
    _, metadata = dataset()
    conflicting = metadata.copy(); conflicting.loc[0, 'diagnosis'] = 'SCZ'
    with pytest.raises(ValueError, match='conflicting clinical'): validate_metadata(conflicting)
    leaking = metadata.copy(); donor = leaking.donor_id.iloc[0]
    leaking.loc[leaking.donor_id.eq(donor) & leaking.condition.eq('6h'), 'model_split'] = 'test'
    with pytest.raises(ValueError, match='leakage'): validate_metadata(leaking)
    leaking_pool = metadata.copy(); leaking_pool.loc[leaking_pool.model_split.eq('test'), 'pool_id'] = 'train_pool0'
    with pytest.raises(ValueError, match='pool_id leakage'): validate_metadata(leaking_pool)
    unknown = metadata.copy(); unknown.loc[0, 'cell_type'] = 'Unknown'
    with pytest.raises(ValueError, match='readout_only'): validate_metadata(unknown)


def test_train_only_balanced_scaling_and_treatment_weighting():
    values, metadata = dataset()
    mean, std, record = fit_standardizer(values, metadata)
    altered = values.copy(); altered[metadata.model_split.ne('train')] = 100000.
    second_mean, second_std, _ = fit_standardizer(altered, metadata)
    np.testing.assert_array_equal(mean, second_mean); np.testing.assert_array_equal(std, second_std)
    assert not record['validation_or_test_used']
    part = metadata.loc[metadata.model_split.eq('train')]
    weights = hierarchical_weights(part, binary_treatment=True)
    assert weights.sum() == pytest.approx(1.)
    masses = pd.Series(weights, index=part.index).groupby(part.condition).sum()
    assert masses['0h'] == pytest.approx(.5)
    assert masses['1h'] == pytest.approx(.25)
    assert masses['6h'] == pytest.approx(.25)
    # A replicated type must not gain extra mass under the hierarchical rule.
    repeated = pd.concat([part, part.loc[part.cell_type.eq('GABA')]], ignore_index=True)
    repeated_weights = hierarchical_weights(repeated)
    assert repeated_weights[repeated.cell_type.eq('GABA')].sum() == pytest.approx(.5)


def test_matched_CE_type_donor_schedule_and_valid_supcon():
    values, metadata = dataset()
    samplers = [DiagnosisBagSampler(values, metadata, seed=11, mode=mode) for mode in ['same_time', 'pooled_time']]
    saw_mixed_times = False
    for _ in range(20):
        a, b = [s.classification_batch() for s in samplers]
        assert a['row_indices'] == b['row_indices']; assert torch.equal(a['readouts'], b['readouts'])
        a, b = [s.contrastive_batch() for s in samplers]
        assert a['donor_ids'] == b['donor_ids']; assert a['cell_types'] == b['cell_types']
        assert len(set(a['conditions'])) == 1
        saw_mixed_times |= len(set(b['conditions'])) > 1
        for batch in [a, b]:
            masks = objectives.donor_contrastive_masks(batch['labels'], batch['donor_ids'], batch['cell_types'], batch['contexts'])
            assert masks['valid_anchors'].all(); assert not masks['candidates'].diagonal().any()
            assert len(set(batch['donor_ids'])) == 4
    assert saw_mixed_times; assert samplers[0].ce_hashes == samplers[1].ce_hashes
    assert samplers[0].cl_schedule_hashes == samplers[1].cl_schedule_hashes


def test_donor_diagnosis_mean_balances_type_then_time():
    records = []
    for timepoint, probabilities in [('0h', [.1]), ('1h', [.9, .9]), ('6h', [.5])]:
        for kind, p in enumerate(probabilities):
            records.append({'donor_id': 'person', 'class_index': 0, 'split_group_id': 'pool',
                'model_split': 'test', 'condition': timepoint, 'cell_type': str(kind),
                'prob_Control': 1 - p, 'prob_SCZ': p})
    donors, times = aggregate_diagnosis(pd.DataFrame(records))
    assert donors.prob_SCZ.iloc[0] == pytest.approx(.5)
    assert len(times) == 3


def test_full_budget_updates_E2_projection_decoder_not_prior_and_probes_frozen(tmp_path):
    values, metadata = dataset()
    model = make_model(values, metadata); initial = copy.deepcopy(model.state_dict())
    settings = DiagnosisSettings(max_updates=4, validation_every=2, bootstrap_replicates=20)
    sampler = DiagnosisBagSampler(values, metadata, seed=42, mode='same_time')
    report, groups = optimize_diagnosis(model, values, metadata, tmp_path / 'main', seed=42,
        mode='same_time', device='cpu', settings=settings, sampler=sampler)
    last = torch.load(tmp_path / 'main' / 'last_state.pt', weights_only=False)
    assert report['updates_completed'] == 4; assert report['updates_with_valid_contrastive_anchors'] == 4
    assert torch.equal(last['state_dict']['prior.gene_embeddings'], initial['prior.gene_embeddings'])
    for prefix in ['disease_encoder.', 'projection_head.', 'diagnosis_decoder.']:
        assert any(not torch.equal(last['state_dict'][k], v) for k, v in initial.items() if k.startswith(prefix))
    assert report['splits']['test']['n'] == 4
    assert not report['splits']['test']['cluster_bootstrap']['available']
    before = copy.deepcopy(model.state_dict())
    probes = frozen_probes(groups, tmp_path / 'probes', seed=42)
    for key, value in before.items(): assert torch.equal(value, model.state_dict()[key])
    assert probes['time_0h_1h_6h']['splits']['test']['n_donors'] == 4
    assert probes['time_0h_1h_6h']['splits']['test']['n'] == 12
    assert probes['untreated_vs_treated']['splits']['test']['n'] == 8
    create_run_report(tmp_path / 'main', report, probes)
    assert (tmp_path / 'main' / 'report.md').is_file()
    assert (tmp_path / 'main' / 'figures' / 'heldout_confusions.png').is_file()
    # Test features/labels never affect training scaler or fitted probe.
    changed = groups.copy(); changed.loc[changed.model_split.eq('test'), 'embedding_000'] += 10000
    frozen_probes(changed, tmp_path / 'changed_probes', seed=42)
    for name in ['time_0h_1h_6h', 'untreated_vs_treated']:
        a = joblib.load(tmp_path / 'probes' / f'{name}.joblib')
        b = joblib.load(tmp_path / 'changed_probes' / f'{name}.joblib')
        np.testing.assert_array_equal(a['scaler'].mean_, b['scaler'].mean_)
        np.testing.assert_array_equal(a['classifier'].coef_, b['classifier'].coef_)


def test_resume_exact_optimizer_rng_and_sampling(tmp_path):
    values, metadata = dataset()
    settings = DiagnosisSettings(max_updates=4, validation_every=2, bootstrap_replicates=20)
    full_model = make_model(values, metadata)
    full_sampler = DiagnosisBagSampler(values, metadata, seed=42, mode='pooled_time')
    optimize_diagnosis(full_model, values, metadata, tmp_path / 'full', seed=42,
        mode='pooled_time', device='cpu', settings=settings, sampler=full_sampler)
    interrupted_model = make_model(values, metadata)
    interrupted_sampler = DiagnosisBagSampler(values, metadata, seed=42, mode='pooled_time')
    def interrupt(status):
        if status.get('update') == 2: raise InterruptedError('synthetic interruption after saved update2')
    with pytest.raises(InterruptedError):
        optimize_diagnosis(interrupted_model, values, metadata, tmp_path / 'resumed', seed=42,
            mode='pooled_time', device='cpu', settings=settings, sampler=interrupted_sampler, progress=interrupt)
    restored_model = make_model(values, metadata)
    restored_sampler = DiagnosisBagSampler(values, metadata, seed=42, mode='pooled_time')
    optimize_diagnosis(restored_model, values, metadata, tmp_path / 'resumed', seed=42,
        mode='pooled_time', device='cpu', settings=settings, sampler=restored_sampler)
    a = torch.load(tmp_path / 'full' / 'last_state.pt', weights_only=False)
    b = torch.load(tmp_path / 'resumed' / 'last_state.pt', weights_only=False)
    for key, value in a['state_dict'].items(): assert torch.equal(value, b['state_dict'][key]), key
    assert a['history'] == b['history']; assert a['sampler']['ce_hashes'] == b['sampler']['ce_hashes']


def test_real_data_blocks_missing_donor_assignments_before_files(tmp_path):
    config = {'target_authorized': True, 'task': 'SCZ_vs_control_all_times', 'model_name': 'v0',
        'physical_gpu': 0, 'stop_early': False, 'main_encoder_receives_time_loss': False}
    prepared = {'complete': True, 'task': config['task'], 'unit_type': 'donor', 'donor_assignment_verified': False}
    (tmp_path / 'config.json').write_text(json.dumps(config)); (tmp_path / 'prepared.json').write_text(json.dumps(prepared))
    with pytest.raises(ValueError, match='barcode-to-donor'):
        read_prepared(tmp_path / 'config.json', tmp_path / 'prepared.json')


def test_completed_cache_rejects_missing_modified_artifacts(tmp_path):
    names = ['report.md', 'best_model.pt', 'last_state.pt', 'cell_embeddings.npy', 'evaluation.json', 'batch_schedule.json', 'probes/evaluation.json']
    for name in names:
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'checked')
    report = {'complete': True, 'artifacts': {name: {'sha256': file_sha(tmp_path / name)} for name in names}}
    assert validate_completed_artifacts(tmp_path, report)
    (tmp_path / 'report.md').write_text('changed')
    with pytest.raises(ValueError, match='modified: report.md'): validate_completed_artifacts(tmp_path, report)


def test_comparison_rejects_unmatched_CE_schedules(tmp_path):
    report = {'complete': False, 'updates_completed': 2000, 'best_selected_update': 100,
        'splits': {'test': {'AUROC': .6, 'balanced_accuracy': .5}},
        'auxiliary_probes': {'time_0h_1h_6h': {'splits': {'test': {'macro_OVR_AUROC': .6}}},
            'untreated_vs_treated': {'splits': {'test': {'AUROC': .6}}}},
        'CE_schedule_sha256': 'same', 'CL_type_donor_schedule_sha256': 'same',
        'initial_model_sha256': 'same', 'frozen_prior_sha256': 'same',
        'standardization': {'scaler_sha256': 'same'},
        'identity': {'prepared_manifest_sha256': 'same', 'runner_sha256': 'same', 'core_source_sha256': {}}}
    for mode in ['same_time', 'pooled_time']:
        folder = tmp_path / mode / 'seed_42'; folder.mkdir(parents=True)
        value = copy.deepcopy(report)
        if mode == 'pooled_time': value['CE_schedule_sha256'] = 'different'
        (folder / 'run_manifest.json').write_text(json.dumps(value))
    with pytest.raises(RuntimeError, match='CE_schedule_identical'):
        comparison_summary(tmp_path, {'seeds': [42], 'contrastive_modes': ['same_time', 'pooled_time'],
            'max_updates': 2000, 'task': 'SCZ_vs_control_all_times'})
