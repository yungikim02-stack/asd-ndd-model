import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/data_preparation.py'
spec = importlib.util.spec_from_file_location('all_brain_data_preparation', SCRIPT)
prep = importlib.util.module_from_spec(spec); sys.modules[spec.name] = prep; spec.loader.exec_module(prep)


def metadata(classes=(('Control', 10), ('ASD', 10), ('Dup15q', 6), ('ALS', 3))):
    rows = []
    for label, donors in classes:
        for donor in range(donors):
            for region in ('PFC', 'ACC'):
                rows.append({'donor_id': f'{label}_{donor}', 'diagnosis': label,
                    'diagnosis_original': label, 'label_known': True,
                    'cell_type_original': 'Excitatory neuron', 'region': region,
                    'donor_id_available': True, 'donor_diagnosis_heterogeneous': False,
                    'single_diagnosis_donor_eligible': True, 'dataset': 'synthetic',
                    'donor_mapping_status': 'author_reported'})
    result = pd.DataFrame(rows); result.index = pd.Index([f'cell_{i}' for i in range(len(result))], name='source_id')
    return result


def test_split_support_donor_integrity_original_metadata_and_determinism():
    original = metadata(); copy = original.copy(deep=True)
    cells, donors, report = prep.prepare_metadata(original)
    pd.testing.assert_frame_equal(original, copy)
    for name in original: pd.testing.assert_series_equal(cells[name], original[name])
    assert cells.groupby('donor_id').model_split.nunique().max() == 1
    assert donors.groupby(['class_label', 'split']).size().loc['ASD'].to_dict() == {'test': 2, 'train': 6, 'val': 2}
    assert donors.groupby(['class_label', 'split']).size().loc['Dup15q'].to_dict() == {'test': 2, 'train': 2, 'val': 2}
    assert report['class_to_index'] == {'Control': 0, 'ASD': 1, 'Dup15q': 2}
    assert not cells.loc[cells.diagnosis.eq('ALS'), 'supervised_eligible'].any()
    assert set(cells.loc[cells.diagnosis.eq('ALS'), 'model_split']) == {'readout_only'}
    pd.testing.assert_frame_equal(donors, prep.prepare_metadata(original)[1])


def test_unknown_multi_pathology_and_source_identity_stay_encoded_not_supervised():
    frame = metadata(classes=(('Control', 12),))
    changes = [
        {'donor_id': '', 'donor_id_available': False},
        {'diagnosis': 'AD|PD'}, {'diagnosis': 'AD pathology positive'},
        {'donor_diagnosis_heterogeneous': True}, {'single_diagnosis_donor_eligible': False},
        {'donor_mapping_status': 'author_individual_known_cross_assay_donor_link_unresolved'},
        {'diagnosis': 'yes'}, {'label_known': False},
    ]
    extras = []
    for i, update in enumerate(changes):
        row = frame.iloc[0].to_dict(); row['donor_id'] = f'excluded_{i}'; row.update(update); extras.append(row)
    extra = pd.DataFrame(extras, index=[f'excluded_cell_{i}' for i in range(len(extras))])
    frame = pd.concat([frame, extra]); result, _, report = prep.prepare_metadata(frame)
    assert len(result) == len(frame) == report['encoded_cells']
    assert not result.loc[extra.index, 'supervised_eligible'].any()
    assert result.loc[extra.index, 'supervision_exclusion_reason'].ne('').all()
    assert result.loc['excluded_cell_2', 'clinical_label_status'] == 'pathology_only'
    assert prep.clinical_label('C9ORF72 mutation')[1] == 'unresolved_clinical_semantics'
    assert prep.clinical_label('C9-ALS') == ('ALS', 'single_clinical_label')


def test_exact_type_mapping_unknown_type_classification_only_and_no_majority_labels():
    frame = metadata(classes=(('Control', 12),))
    frame.loc['cell_0', 'cell_type_original'] = 'Exc subtype guessed from marker'
    frame.loc['cell_2', 'region'] = 'some uncertain cortical site'
    frame['donor_crossstudy_identity_unverified'] = True
    # A source-level donor flag cannot override a new clear cell-label conflict.
    frame.loc['cell_4', 'diagnosis'] = 'ASD'
    result, _, _ = prep.prepare_metadata(frame)
    assert result.loc['cell_0', 'broad_cell_type'] == 'Unknown'
    assert result.loc['cell_0', 'supervised_eligible'] and not result.loc['cell_0', 'supcon_eligible']
    assert result.loc['cell_2', 'supervised_eligible'] and not result.loc['cell_2', 'supcon_eligible']
    assert not result.loc[result.donor_id.eq('Control_2'), 'supervised_eligible'].any()
    assert result.loc['cell_6', 'supervised_eligible']  # generic crossstudy caveat does not discard all donors


def test_sparse_cpu_matches_v1_dense_with_full_gene_totals_and_duplicate_coordinates():
    counts = sparse.csr_matrix(([2, 3, 7, 1, 4, 1], [0, 0, 3, 1, 2, 3], [0, 3, 6]), shape=(2, 4))
    genes = np.array([[1., 2., 3.], [4., 1., -1.], [-2., 3., 5.], [7., 2., 1.]], dtype=np.float32)
    result, total = prep.sparse_expression_readout(counts, genes, device='cpu')
    dense = counts.toarray().astype(np.float32)
    reference = prep.import_base_models().expression_weighted_readout(torch.tensor(dense), torch.tensor(genes)).numpy()
    np.testing.assert_allclose(result, reference, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(total, [12, 6])
    with pytest.raises(ValueError, match='integer'):
        prep.sparse_expression_readout(sparse.csr_matrix([[1.5, 0, 2, 3]]), genes, device='cpu')
    with pytest.raises(ValueError, match='positive'):
        prep.sparse_expression_readout(sparse.csr_matrix((1, 4)), genes, device='cpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='optional GPU check; CPU is the required synthetic test')
def test_sparse_gpu_optional_matches_cpu():
    matrix = sparse.csr_matrix([[5, 0, 2], [0, 9, 1]])
    embeddings = np.array([[1, 2], [3, 1], [1, 4]], dtype=np.float32)
    cpu = prep.sparse_expression_readout(matrix, embeddings, device='cpu')[0]
    gpu = prep.sparse_expression_readout(matrix, embeddings, device='cuda:0')[0]
    np.testing.assert_allclose(cpu, gpu, rtol=3e-6, atol=3e-6)


def test_chunks_respect_nnz_boundary_without_changing_counts(tmp_path):
    counts = sparse.csr_matrix([[2, 0, 3], [0, 4, 0], [1, 1, 1], [0, 0, 5]])
    path = tmp_path / 'source.h5ad'; ad.AnnData(counts).write_h5ad(path)
    with h5py.File(path) as handle:
        parts = list(prep.iter_csr_chunks(handle['X'], max_nnz=3, max_rows=4))
        assert [end - start for start, end, _ in parts] == [2, 1, 1]
        assert max(m.nnz for _, _, m in parts) <= 3
        np.testing.assert_array_equal(sparse.vstack([m for _, _, m in parts]).toarray(), counts.toarray())
        with pytest.raises(ValueError, match='one RNA cell'):
            list(prep.iter_csr_chunks(handle['X'], max_nnz=1))


def test_standardizer_is_train_only_donor_group_balanced():
    # donor A has 100 cells group1, one group2. donor B has one group.
    frame = pd.DataFrame({'donor_id': ['A'] * 101 + ['B', 'V', 'T'],
        'broad_cell_type': ['Exc'] * 100 + ['Ast', 'Exc', 'Exc', 'Exc'],
        'coarse_region': ['Cortex'] * 104,
        'supervised_eligible': [True] * 104, 'model_split': ['train'] * 102 + ['val', 'test']})
    values = np.array([0.] * 100 + [4., 10., 1e9, -1e9], dtype=np.float32)[:, None]
    mean, std, report = prep.fit_train_standardizer(values, frame, chunk_rows=13)
    # Each donor gets 1/2; A's two groups each get 1/4.
    np.testing.assert_allclose(mean, [6.])
    np.testing.assert_allclose(std, [np.sqrt(.25*36 + .25*4 + .5*16)])
    values[-2:] = 10000
    np.testing.assert_array_equal(mean, prep.fit_train_standardizer(values, frame)[0])
    assert report['fitted_cells'] == 102 and report['fitted_donors'] == 2
    assert report['validation_or_test_fitted'] is False


def test_final_gate_blocks_before_prior_or_readout_access(tmp_path):
    manifest = tmp_path / 'incomplete.json'; manifest.write_text(json.dumps({'complete': False}))
    target = tmp_path / 'blocked'
    with pytest.raises(ValueError, match='manifest.complete'):
        prep.prepare_readouts(tmp_path/'missing.h5ad', manifest, tmp_path/'missing_prior.npz', target, device='cpu')
    assert not target.exists()


def test_end_to_end_small_synthetic_final_master_exact_order(tmp_path):
    obs = metadata(classes=(('Control', 10), ('ASD', 10)))
    counts = sparse.csr_matrix(np.tile([[3, 0, 5], [1, 7, 2]], (len(obs)//2, 1)), dtype=np.int32)
    master = tmp_path / 'synthetic.h5ad'; genes = ['ENSG1', 'SYMBOL::GENE2', 'ENSG3']
    ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(master)
    manifest = tmp_path / 'final.json'; manifest.write_text(json.dumps({'complete': True,
        'status': 'complete', 'output': str(master), 'shape': list(counts.shape),
        'counts_location': 'X', 'normalization': 'none',
        'var_order_sha256': prep._order_sha(genes), 'obs_order_sha256': prep._order_sha(obs.index)}))
    prior = tmp_path / 'prior.npz'; np.savez(prior, gene_ids=genes,
        embeddings=np.array([[1, 2], [2, 3], [1, 4]], dtype=np.float32))
    result = prep.prepare_readouts(master, manifest, prior, tmp_path / 'prepared', device='cpu', max_nnz=10)
    assert result['complete'] and result['all_master_cells_encoded']
    assert result['cells'] == len(obs) and result['num_classes'] == 2
    loaded = np.load(tmp_path/'prepared/readouts.npy', mmap_mode='r')
    np.testing.assert_allclose(loaded, prep.sparse_expression_readout(counts, np.array([[1, 2], [2, 3], [1, 4]], dtype=np.float32), device='cpu')[0])
    assert (tmp_path/'prepared/train_mean.npy').is_file()
    assert prep.prepare_readouts(master, manifest, prior, tmp_path/'prepared', device='cpu') == result
    with pytest.raises(ValueError, match='split policy'):
        prep.prepare_readouts(master, manifest, prior, tmp_path/'prepared', device='cpu', seed=20261127)
    bad = tmp_path/'badprior.npz'; np.savez(bad, gene_ids=genes[::-1], embeddings=np.ones((3, 2)))
    with pytest.raises(ValueError, match='identical order'):
        prep.prepare_readouts(master, manifest, bad, tmp_path/'badoutput', device='cpu')


def test_classification_support_is_counted_after_minimum_group_cells():
    obs = metadata(classes=(('Control', 12), ('ASD', 12)))
    expanded = obs.loc[obs.index.repeat(3)].copy()
    expanded.index = [f'cell_{i}' for i in range(len(expanded))]
    # One Control donor has only two separate one-cell region groups.
    low = expanded.donor_id.eq('Control_0')
    low_rows = expanded.index[low]
    expanded = expanded.drop(low_rows[[1, 2, 4, 5]])
    result, splits, support = prep.prepare_metadata(expanded, classification_min_cells=3)
    excluded = result.donor_id.eq('Control_0')
    assert not result.loc[excluded, 'supervised_eligible'].any()
    assert set(result.loc[excluded, 'supervision_exclusion_reason']) == {'insufficient_classification_group_cells'}
    assert 'Control_0' not in set(splits.donor_id)
    assert len(result) == len(expanded)
    assert support['classification_min_cells'] == 3
    assert result['broad_cell_type'].dtype.name == 'category'
    pd.testing.assert_series_equal(result.diagnosis, expanded.diagnosis)


def test_config_policy_is_applied_and_cached_readouts_reject_config_drift(tmp_path):
    obs = metadata(classes=(('Control', 12), ('ASD', 12), ('ALS', 10)))
    obs = obs.loc[obs.index.repeat(3)].copy(); obs.index = [f'cell_{i}' for i in range(len(obs))]
    counts = sparse.csr_matrix(np.tile([3, 2], (len(obs), 1)), dtype=np.int32)
    master = tmp_path/'master.h5ad'; genes = ['ENSG1', 'SYMBOL::X']
    ad.AnnData(counts, obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(master)
    manifest = tmp_path/'final.json'
    manifest.write_text(json.dumps({'complete': True, 'output': str(master), 'shape': list(counts.shape),
        'counts_location': 'X', 'normalization': 'none'}))
    prior = tmp_path/'prior.npz'; np.savez(prior, gene_ids=genes, embeddings=np.array([[1, 2], [3, 1]], dtype=np.float32))
    config = tmp_path/'run.json'
    settings = {'model_name': 'v0', 'physical_gpu': 0, 'master_h5ad': str(master), 'master_manifest': str(manifest),
        'primary_seed': 123, 'donor_split_ratio': [.5, .3, .2], 'minimum_class_donors': 12,
        'dup15q_exploratory_minimum_donors': 6, 'minimum_train_donors_per_class': 2,
        'minimum_val_donors_per_class': 3, 'minimum_test_donors_per_class': 2, 'classification_min_cells': 3}
    config.write_text(json.dumps(settings))
    output = tmp_path/'prepared'
    result = prep.prepare_readouts(master, manifest, prior, output, device='cpu', config_path=config)
    policy = result['metadata_policy']['effective_metadata_policy']
    assert result['split_seed'] == 123 and policy['ratios'] == [.5, .3, .2]
    assert policy['minimum_split_donors'] == [2, 3, 2] and policy['min_class_donors'] == 12
    assert result['class_to_index'] == {'Control': 0, 'ASD': 1}
    splits = pd.read_csv(output/'donor_splits.tsv', sep='\t')
    assert splits.groupby(['class_label', 'split']).size().loc['ASD'].to_dict() == {'test': 2, 'train': 6, 'val': 4}
    assert prep.prepare_readouts(master, manifest, prior, output, device='cpu', config_path=config) == result
    settings['minimum_class_donors'] = 13; config.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='split policy'):
        prep.prepare_readouts(master, manifest, prior, output, device='cpu', config_path=config)


def test_readout_physical_gpu_guard_and_primary_seed_consistency(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    with pytest.raises(ValueError, match='physical GPU0'):
        prep.guard_physical_gpu0('cuda:0')
    identity = 'GPU-00000000-0000-4000-8000-000000000003'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', identity)
    monkeypatch.setattr(prep.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=identity+'\n'))
    monkeypatch.setattr(prep.torch.cuda, 'is_available', lambda: True)
    devices=[]; monkeypatch.setattr(prep.torch.cuda, 'set_device', devices.append)
    prep.guard_physical_gpu0('cuda:0'); assert devices == [0]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-00000000-0000-4000-8000-000000000004')
    with pytest.raises(ValueError, match='physical GPU0'):
        prep.guard_physical_gpu0('cuda:0')
    prep.guard_physical_gpu0('cpu')
    config = tmp_path/'run.json'; master = tmp_path/'master.h5ad'; final = tmp_path/'final.json'
    config.write_text(json.dumps({'model_name': 'v0', 'physical_gpu': 0, 'master_h5ad': str(master),
        'master_manifest': str(final), 'primary_seed': 1}))
    with pytest.raises(ValueError, match='primary_seed'):
        prep.metadata_policy(config, master, final, 2)
