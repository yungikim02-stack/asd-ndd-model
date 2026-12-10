"""Fixed disease-attention pooling, train-only scaling and durable recovery."""
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('v2_evidence_cache', ROOT / 'scripts/prepare_expression_evidence.py')
cache = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cache
SPEC.loader.exec_module(cache)


def fixture(tmp_path):
    rng = np.random.default_rng(22)
    genes = rng.normal(size=(8, 4)).astype(np.float32)
    diseases = rng.normal(size=(3, 4)).astype(np.float32)
    counts = rng.integers(0, 6, size=(11, 8), dtype=np.int32)
    counts[:, 0] += 1
    counts[7:, 1] = 10000  # Held-out cells deliberately have a distinct profile.
    matrix = sparse.csr_matrix(counts)
    path = tmp_path / 'master.h5ad'
    ids = [f'gene_{i}' for i in range(8)]
    with h5py.File(path, 'w') as handle:
        x = handle.create_group('X')
        x.attrs['shape'] = matrix.shape; x.attrs['encoding-type'] = 'csr_matrix'
        for key in ('data', 'indices', 'indptr'):
            x.create_dataset(key, data=getattr(matrix, key))
        var = handle.create_group('var'); var.attrs['_index'] = '_index'
        var.create_dataset('_index', data=np.array(ids, dtype=h5py.string_dtype()))
    merge = {'shape': list(matrix.shape), 'nnz': matrix.nnz, 'raw_count_sum': int(matrix.sum()),
             'cell_order_sha256': 'synthetic_original_cell_order'}
    weights = np.zeros(len(counts)); weights[:7] = 1 / 7
    return path, genes, diseases, counts, merge, weights, ids


def dense_oracle(counts, genes, diseases, temperature=.1):
    logged = np.log1p(np.asarray(counts, dtype=np.float64) * (1e4 / np.sum(counts, axis=1))[:, None])
    g = genes.astype(np.float64); p = diseases.astype(np.float64)
    logits = (p / np.linalg.norm(p, axis=1, keepdims=True)) @ (g / np.linalg.norm(g, axis=1, keepdims=True)).T / temperature
    attention = np.exp(logits - logits.max(axis=1, keepdims=True))
    result = [logged @ g / logged.sum(axis=1, keepdims=True)]
    for row in attention:
        weighted = logged * row[None, :]
        result.append(weighted @ g / weighted.sum(axis=1, keepdims=True))
    return np.stack(result, axis=1).reshape(len(counts), -1)


def run(inputs, output, progress=lambda *a, **k: None, **kwargs):
    path, genes, diseases, counts, merge, weights, ids = inputs
    return cache.prepare_evidence_cache(path, genes, diseases, output, weights, merge, 'cpu', progress,
        execution_binding='synthetic_only', canonical_genes=ids,
        max_rows=3, max_nnz=1000, checkpoint_seconds=0, **kwargs)


def test_fixed_sparse_pool_matches_dense_all_gene_attention_and_normalization(tmp_path):
    _, genes, diseases, counts, _, _, _ = fixture(tmp_path)
    projection, metadata = cache.build_evidence_projection(genes, diseases)
    actual, totals = cache.evidence_readout_block(sparse.csr_matrix(counts), projection,
        tokens=4, token_dim=4)
    np.testing.assert_allclose(actual, dense_oracle(counts, genes, diseases), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(totals, counts.sum(1))
    assert metadata['all_genes_retained'] and not metadata['trainable_gene_attention']
    assert metadata['projection_dim'] == 20 and metadata['output_dim'] == 16


def test_zero_count_genes_stay_in_universe_and_do_not_contribute_to_cell_readout(tmp_path):
    _, genes, diseases, _, _, _, _ = fixture(tmp_path)
    counts = np.zeros((2, 8), dtype=np.int32); counts[0, 0] = 3; counts[1, 6] = 2
    projection, _ = cache.build_evidence_projection(genes, diseases)
    output, _ = cache.evidence_readout_block(counts, projection, tokens=4, token_dim=4)
    expected = np.stack([np.tile(genes[0], 4), np.tile(genes[6], 4)])
    np.testing.assert_allclose(output, expected, atol=2e-6)


def test_complete_cache_uses_train_only_moments_and_reuses_verified_outputs(tmp_path):
    inputs = fixture(tmp_path); output = tmp_path / 'cache'
    manifest = run(inputs, output)
    values = np.load(output / 'readouts.npy')
    expected = dense_oracle(inputs[3], inputs[1], inputs[2])
    np.testing.assert_allclose(values, expected, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(np.load(output / 'train_mean.npy'), values[:7].mean(0), atol=3e-7)
    np.testing.assert_allclose(np.load(output / 'train_std.npy'), np.maximum(values[:7].std(0), .001), atol=3e-7)
    assert not np.allclose(np.load(output / 'train_mean.npy'), values.mean(0), atol=1e-4)
    assert manifest['complete'] and manifest['all_cells_encoded'] and manifest['all_genes_retained']
    assert manifest['observed_nnz'] == inputs[4]['nnz']
    assert manifest['observed_count_sum'] == inputs[4]['raw_count_sum']
    assert run(inputs, output) == manifest


class Interrupted(RuntimeError):
    pass


def interrupt_after_six(stage, **facts):
    if stage == 'full_cell_expression_evidence' and facts['processed_cells'] >= 6:
        raise Interrupted('simulated worker interruption after durable commit')


def test_resumed_cache_and_scalers_are_bit_identical_to_uninterrupted_pass(tmp_path):
    inputs = fixture(tmp_path)
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    run(inputs, full)
    with pytest.raises(Interrupted):
        run(inputs, resumed, interrupt_after_six)
    progress = json.loads((resumed / 'readouts_progress.json').read_text())
    assert progress['processed_cells'] == 6 and len(progress['committed_spans']) == 2
    assert not (resumed / 'readouts_manifest.json').exists()
    run(inputs, resumed)
    for name in ('readouts.npy', 'train_mean.npy', 'train_std.npy'):
        np.testing.assert_array_equal(np.load(full / name), np.load(resumed / name))


def test_corrupted_committed_prefix_is_rejected(tmp_path):
    inputs = fixture(tmp_path); output = tmp_path / 'cache'
    with pytest.raises(Interrupted):
        run(inputs, output, interrupt_after_six)
    values = np.load(output / 'readouts.npy.partial', mmap_mode='r+')
    values[0, 0] += 1; values.flush(); del values
    with pytest.raises(ValueError, match='checksum/ledger'):
        run(inputs, output)


def test_shape_correct_uncomputed_tail_is_never_treated_as_completed_rows(tmp_path):
    inputs = fixture(tmp_path); output = tmp_path / 'cache'
    with pytest.raises(Interrupted):
        run(inputs, output, interrupt_after_six)
    path = output / 'readouts_progress.json'; value = json.loads(path.read_text())
    value['processed_cells'] = 9
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='ledger'):
        run(inputs, output)


def test_changed_prior_or_gene_order_cannot_resume(tmp_path):
    inputs = fixture(tmp_path); output = tmp_path / 'cache'
    with pytest.raises(Interrupted):
        run(inputs, output, interrupt_after_six)
    changed = list(inputs); changed[1] = inputs[1].copy(); changed[1][0, 0] += .1
    with pytest.raises(ValueError, match='identity changed'):
        run(changed, output)
    changed = list(inputs); changed[-1] = list(reversed(inputs[-1]))
    with pytest.raises(ValueError, match='identity changed'):
        run(changed, output)


def test_actual_master_gene_axis_must_match_declared_gene_order(tmp_path):
    inputs = list(fixture(tmp_path)); inputs[-1] = list(reversed(inputs[-1]))
    with pytest.raises(ValueError, match='gene axis'):
        run(inputs, tmp_path / 'cache')


@pytest.mark.parametrize('temperature', [0, -1, float('nan'), float('inf')])
def test_invalid_attention_temperature_is_rejected(temperature):
    with pytest.raises(ValueError, match='temperature'):
        cache.build_evidence_projection(np.eye(3), np.eye(3), temperature=temperature)


def test_noninteger_rna_and_empty_library_are_rejected():
    projection, _ = cache.build_evidence_projection(np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match='integer raw counts'):
        cache.evidence_readout_block(np.array([[1., .1, 0]]), projection, tokens=4, token_dim=3)
    with pytest.raises(ValueError, match='positive full-gene'):
        cache.evidence_readout_block(np.zeros((1, 3)), projection, tokens=4, token_dim=3)


def test_raw_count_accounting_mismatch_never_publishes_complete_cache(tmp_path):
    inputs = list(fixture(tmp_path)); inputs[4] = {**inputs[4], 'raw_count_sum': inputs[4]['raw_count_sum'] + 1}
    output = tmp_path / 'cache'
    with pytest.raises(ValueError, match='NNZ/raw-count sum'):
        run(inputs, output)
    assert not (output / 'readouts_manifest.json').exists()
