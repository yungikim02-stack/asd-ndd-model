"""Meaningful frozen transfer checks: gene/RNA accounting and no external fit."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('external_validation', ROOT / 'scripts/validate_full_master_external.py')
external = importlib.util.module_from_spec(spec); spec.loader.exec_module(external)


def test_exact_mapping_is_feature_order_invariant_and_uses_full_RNA_denominator():
    master = ['ENSG1', 'ENSG2', 'ENSG3']
    vectors = np.array([[1, 0], [0, 1], [.3, .7]], np.float32)
    # Unmapped RNA is deliberately large; dropping it before logCP10K is wrong.
    raw = np.array([[1, 5, 1000], [12, 2, 19]], dtype=np.int64)
    genes = ['ENSG1', 'ENSG2', 'ENSGx']
    project, indices, _ = external.make_gene_projection(genes, master)
    actual, totals, retained = external.mapped_expression_readout(sparse.csr_matrix(raw), project, vectors[indices])
    weights = np.log1p(raw[:, :2] * 10000 / raw.sum(1)[:, None])
    expected = weights @ vectors[:2] / weights.sum(1)[:, None]
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    np.testing.assert_array_equal(totals, raw.sum(1))
    np.testing.assert_array_equal(retained, raw[:, :2].sum(1))
    order = [2, 0, 1]
    project, indices, _ = external.make_gene_projection([genes[i] for i in order], master)
    reordered, _, _ = external.mapped_expression_readout(sparse.csr_matrix(raw[:, order]), project, vectors[indices])
    np.testing.assert_allclose(reordered, actual, rtol=1e-6)


def test_duplicate_genes_are_added_before_log_and_unmatched_vectors_are_not_imputed():
    project, indices, mapping = external.make_gene_projection(['A', 'A', 'B', 'unknown'], ['B', 'A'])
    raw = sparse.csr_matrix([[2, 4, 1, 30]], dtype=np.int64)
    vectors = np.eye(2, dtype=np.float32)
    actual, totals, matched = external.mapped_expression_readout(raw, project, vectors[indices])
    counts = np.array([[1, 6]])
    weights = np.log1p(counts * 10000 / 37.)
    np.testing.assert_allclose(actual, weights @ vectors / weights.sum(1)[:, None], rtol=1e-6)
    assert totals.tolist() == [37] and matched.tolist() == [7]
    assert mapping.master_index.tolist() == [1, 1, 0, -1]
    with pytest.raises(ValueError, match='no exact'):
        external.make_gene_projection(['unknown'], ['A'])


def clinical_frame():
    rows = []
    for donor, label in [('c1', 'Control'), ('c2', 'Control'), ('s1', 'SCZ'), ('s2', 'SCZ')]:
        for i in range(6):
            rows.append({'cell_id': f'{donor}_{i}', 'identity_id': donor, 'identity_kind': 'human_donor',
                         'donor_id': donor, 'target_label': label, 'supervision_eligible': 'True',
                         'cell_type': 'Glut_neuron', 'cell_type_source': 'marker_derived_broad_v1',
                         'time_point': 'd50' if i < 3 else 'd100', 'library_id': donor + ('a' if i < 3 else 'b')})
    return pd.DataFrame(rows)


def test_clinical_filter_excludes_engineered_and_never_splits_repeated_time_donors():
    frame = clinical_frame()
    engineered = frame.iloc[[0]].copy(); engineered['cell_id'] = 'e1'; engineered['identity_kind'] = 'engineered_hESC_background'
    engineered['target_label'] = 'SCZ'; engineered['donor_id'] = 'e1'
    frame = pd.concat([frame, engineered], ignore_index=True)
    mask, clinical = external.clinical_metadata(frame)
    assert mask.sum() == 24 and not mask[-1]
    assert clinical.donor_id.nunique() == 4
    assert clinical.groupby('donor_id').time_point.nunique().eq(2).all()
    assert clinical.broad_cell_type.eq('Excitatory_neuron').all()


def test_frozen_inference_preserves_all_parameters_and_standardizer():
    torch.manual_seed(1); torch.set_num_threads(2)
    model = external.AllBrainDiseaseModel(np.eye(3, dtype=np.float32), np.array([2, 3, 4]),
             np.array([.1, .2, .3]), num_classes=3, disease_dim=6, projection_dim=4, dropout=0)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    _, metadata = external.clinical_metadata(clinical_frame())
    values = np.random.default_rng(2).normal(size=(24, 3)).astype(np.float32)
    metrics, donors, groups, embeddings = external.evaluate_frozen(model, values, metadata,
                                                                  {'Control': 0, 'AD': 1, 'SCZ': 2})
    assert len(donors) == 4 and len(groups) == 4  # times are not independent donors/groups
    assert embeddings.shape == (24, 6)
    assert metrics['all_model_state_unchanged'] is True
    assert metrics['external_fitting_performed'] is False
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    # Predictions do not depend on diagnostic labels supplied for evaluation.
    swapped = metadata.copy(); swapped['target_label'] = swapped.target_label.map({'Control': 'SCZ', 'SCZ': 'Control'})
    _, other, _, _ = external.evaluate_frozen(model, values, swapped, {'Control': 0, 'AD': 1, 'SCZ': 2})
    np.testing.assert_allclose(donors[['probability_0', 'probability_1', 'probability_2']],
                               other[['probability_0', 'probability_1', 'probability_2']])


def test_overlap_gate_rejects_library_or_namespaced_person_match():
    ds = {'id': 'notaras_GSE184878'}
    metadata = pd.DataFrame({'library_id': ['GSM1'], 'donor_id': ['PERSON7']})
    integration = {'metadata_audit': {'datasets': ['other_source']}}
    audit = external.audit_nonoverlap(ds, metadata, integration,
                                      pd.DataFrame({'donor_id': ['other:PERSON7']}), {})
    assert audit['detected_overlap'] and not audit['eligible_new_source_test']
    audit = external.audit_nonoverlap(ds, metadata, integration,
                                      pd.DataFrame({'donor_id': ['none']}), {'input': 'GSM1'})
    assert audit['detected_overlap']


def test_exact_small_donor_permutation_and_fdr():
    metrics = external.binary_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
    assert metrics['SCZ_positive_AUROC'] == 1
    assert metrics['exact_assignments'] == 6
    assert metrics['exact_donor_label_permutation_p_one_sided_AUROC_greater'] == 1 / 6
    np.testing.assert_allclose(external.bh([.01, .04]), [.02, .04])


def test_completed_external_axis_hashes_reject_reordered_metadata():
    import hashlib
    genes = ['A', 'B']; frame = pd.DataFrame({'cell_id': ['c1', 'c2']})
    data = {'gene_order_sha256': hashlib.sha256(b'A\nB').hexdigest(),
            'cell_order_sha256': hashlib.sha256(b'c1\nc2').hexdigest()}
    assert external.validate_source_axes(data, genes, frame)['gene_and_cell_order_match_QC_manifest']
    with pytest.raises(ValueError, match='cell_order'):
        external.validate_source_axes(data, genes, frame.iloc[::-1])


def test_bounded_reader_never_fetches_excluded_reference_expression(tmp_path):
    import h5py
    raw = sparse.csr_matrix([[1, 2, 0], [0, 3, 0], [9, 9, 9], [9, 9, 9],
                            [4, 0, 0], [1, 0, 5]], dtype=np.int32)
    path = tmp_path / 'source.h5'
    with h5py.File(path, 'w') as handle:
        x = handle.create_group('X'); x.attrs['encoding-type'] = 'csr_matrix'; x.attrs['shape'] = raw.shape
        for name in ['data', 'indices', 'indptr']:
            x.create_dataset(name, data=getattr(raw, name))
        mask = np.array([True, True, False, False, True, True])
        blocks = list(external.iter_clinical_csr_chunks(x, mask, max_nnz=2))
        rows = []
        for start, stop, block in blocks:
            assert mask[start:stop].all() and block.nnz <= 2
            np.testing.assert_array_equal(block.toarray(), raw[start:stop].toarray())
            rows.extend(range(start, stop))
        assert rows == [0, 1, 4, 5]


def test_validated_cache_rejects_a_different_frozen_model_before_source_access(tmp_path):
    import json
    folder = tmp_path / 'cached'; folder.mkdir()
    design = tmp_path / 'frozen_design.json'; design.write_text('{"checkpoint":"new"}')
    (folder / 'validated_cache.json').write_text(json.dumps({'complete': True, 'frozen_design_sha256': 'old'}))
    with pytest.raises(ValueError, match='frozen clinical design'):
        external.load_validated_cohort_cache(folder, design)
