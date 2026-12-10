"""Scientific protocol, verified restart boundaries, and exact E1 continuation."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_text_encoder_ablation as module
from text_encoder_ablation_report import align_donors, disease_control_auc


def test_all_arms_get_same_nonfitted_scale_and_capacity():
    for native in (768, 256, 200):
        x = np.random.default_rng(native).normal(size=(8, native)).astype(np.float32)
        got = module.harmonize_features(x, native_dim=native)
        assert got.shape == (8, 768)
        np.testing.assert_allclose(np.linalg.norm(got, axis=1), 1, atol=2e-7)
        np.testing.assert_array_equal(got[:, native:], 0)
        np.testing.assert_allclose(got[:, :native], x / np.linalg.norm(x, axis=1, keepdims=True), atol=1e-7)
    with pytest.raises(ValueError, match='nonzero'):
        module.harmonize_features(np.zeros((3, 200)), native_dim=200)
    with pytest.raises(ValueError, match='zero-padded'):
        module.harmonize_features(np.ones((3, 768)), native_dim=256)


def test_fixed_protocol_rejects_silent_scope_or_budget_change(tmp_path):
    original = json.loads((ROOT / 'configs/text_encoder_ablation_20261130.json').read_text())
    module.load_config(ROOT / 'configs/text_encoder_ablation_20261130.json')
    for key, changed in [('same_all_master_cells', 40000), ('first_encoder_updates', 500), ('stop_early', True)]:
        path = tmp_path / 'config.json'; path.write_text(json.dumps({**original, key: changed}))
        with pytest.raises(ValueError, match='fixed scientific protocol'):
            module.load_config(path)


def fixture_counts(tmp_path):
    counts = sparse.csr_matrix([[1, 2, 0, 0, 0], [0, 1, 3, 0, 0], [1, 0, 1, 4, 0], [0, 0, 1, 0, 8]], dtype=np.int32)
    master = tmp_path / 'master.h5ad'
    with h5py.File(master, 'w') as handle:
        group = handle.create_group('X')
        for name, data in [('data', counts.data), ('indices', counts.indices.astype(np.int64)), ('indptr', counts.indptr.astype(np.int64))]:
            group.create_dataset(name, data=data)
        group.attrs['shape'] = counts.shape
    priors = {name: np.random.default_rng(seed).normal(size=(5, 128)).astype(np.float32)
              for name, seed in zip(module.ARMS, (1, 2, 3))}
    merge = {'shape': list(counts.shape), 'nnz': counts.nnz, 'raw_count_sum': int(counts.sum())}
    return counts, master, priors, merge


@pytest.mark.parametrize('corrupt', [False, True])
def test_readout_restart_checks_committed_bytes_and_rewrites_uncommitted_tail(tmp_path, corrupt):
    counts, master, priors, merge = fixture_counts(tmp_path)
    weights = np.array([.4, .6, 0, 0]); genes = tuple(f'g{i}' for i in range(5))
    output = tmp_path / 'output'
    def interrupt(stage, **fields):
        if stage == 'joint_full_cell_readouts':
            raise InterruptedError('simulate process interruption after durable commit')
    with pytest.raises(InterruptedError):
        module.joint_readouts(master, priors, output, weights, merge, 'cpu', interrupt,
            execution_binding='synthetic', canonical_genes=genes, max_rows=2, checkpoint_seconds=0)
    checkpoint = json.loads((output / 'readouts_progress.json').read_text())
    assert checkpoint['processed_cells'] == 2
    for name in priors:
        array = np.load(output / name / 'readouts.npy.partial', mmap_mode='r+')
        array[0 if corrupt else 2] = -9876  # either committed prefix or uncommitted tail
        array.flush(); del array
    if corrupt:
        with pytest.raises(ValueError, match='committed prefix checksum'):
            module.joint_readouts(master, priors, output, weights, merge, 'cpu', lambda *a, **k: None,
                execution_binding='synthetic', canonical_genes=genes, max_rows=2, checkpoint_seconds=0)
        return
    manifest = module.joint_readouts(master, priors, output, weights, merge, 'cpu', lambda *a, **k: None,
        execution_binding='synthetic', canonical_genes=genes, max_rows=2, checkpoint_seconds=0)
    assert manifest['observed_nnz'] == counts.nnz
    normalized = np.log1p(counts.toarray() * 10000 / np.asarray(counts.sum(1)))
    for name, prior in priors.items():
        expected = normalized @ prior / normalized.sum(1)[:, None]
        np.testing.assert_allclose(np.load(output / name / 'readouts.npy'), expected, rtol=4e-6, atol=4e-7)
        mean = np.sum(expected[:2] * weights[:2, None], axis=0)
        std = np.maximum(np.sqrt(np.sum((expected[:2] - mean) ** 2 * weights[:2, None], axis=0)), .001)
        np.testing.assert_allclose(np.load(output / name / 'train_mean.npy'), mean, atol=3e-7)
        np.testing.assert_allclose(np.load(output / name / 'train_std.npy'), std, atol=3e-7)
    changed = {name: value.copy() for name, value in priors.items()}; changed['biobert'][0, 0] += 1
    with pytest.raises(ValueError, match='identity mismatch'):
        module.joint_readouts(master, changed, output, weights, merge, 'cpu', lambda *a, **k: None,
            execution_binding='synthetic', canonical_genes=genes)


def test_shape_correct_array_without_checksum_ledger_is_never_resumed():
    arrays = {'biobert': np.zeros((8, 128), np.float32)}
    with pytest.raises(ValueError, match='no complete checksum ledger'):
        module.verify_readout_prefix(arrays, [], 4)


def test_e1_optimizer_and_rng_resume_is_identical_to_uninterrupted_run(tmp_path):
    settings = json.loads((ROOT / 'configs/text_encoder_ablation_20261130.json').read_text())
    settings.update(first_encoder_updates=4, first_encoder_checkpoint_every=2)
    genes = tuple(f'g{i}' for i in range(12))
    features = module.harmonize_features(np.random.default_rng(5).normal(size=(12, 200)), native_dim=200)
    edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]])
    weights = torch.ones(edges.shape[1])
    uninterrupted = module.prepare_prior('biobert', features, genes, edges, weights, tmp_path / 'whole',
        settings, 'fixture', 'cpu', lambda *a, **k: None)
    def stop(stage, **fields):
        if fields.get('update') == 2:
            raise InterruptedError('simulated E1 interruption')
    with pytest.raises(InterruptedError):
        module.prepare_prior('biobert', features, genes, edges, weights, tmp_path / 'resume', settings, 'fixture', 'cpu', stop)
    continued = module.prepare_prior('biobert', features, genes, edges, weights, tmp_path / 'resume',
        settings, 'fixture', 'cpu', lambda *a, **k: None)
    np.testing.assert_array_equal(uninterrupted, continued)
    checkpoint = torch.load(tmp_path / 'resume/first_encoder.pt', weights_only=False)
    assert checkpoint['gene_ids'] == genes and checkpoint['updates'] == 4


def test_conditional_auc_and_alignment_keep_original_donor_units():
    reference = pd.DataFrame({'donor_id': ['a', 'b', 'c', 'd'], 'class_index': [0, 0, 1, 1],
        'probability_0': [.7, .1, .1, .05], 'probability_1': [.1, .02, .4, .1]})
    aligned = align_donors(reference, reference.iloc[::-1])
    assert aligned.donor_id.tolist() == reference.donor_id.tolist()
    rows = disease_control_auc(aligned, {'Control': 0, 'Disease': 1})
    assert rows[0]['AUROC_conditional'] == 1
    assert rows[0]['control_donors'] == rows[0]['disease_donors'] == 2
    with pytest.raises(ValueError, match='target labels'):
        align_donors(reference, reference.assign(class_index=0))


def test_completed_features_keep_native_checkpoint_provenance(tmp_path):
    checkpoint = tmp_path / 'encoder.bin'; checkpoint.write_bytes(b'official frozen encoder')
    record = {'checkpoint_path': str(checkpoint), 'checkpoint': {'sha256': module.base.sha(checkpoint)}}
    module.validate_encoder_sources(record)
    checkpoint.write_bytes(b'changed frozen encoder')
    with pytest.raises(ValueError, match='checkpoint source bytes changed'):
        module.validate_encoder_sources(record)


def test_detached_worker_has_new_session_and_redirected_streams(tmp_path, monkeypatch):
    captured = {}
    class Child:
        pid = 123456
    def spawn(command, **kwargs):
        captured.update(command=command, **kwargs)
        return Child()
    monkeypatch.setattr(module.subprocess, 'Popen', spawn)
    result = module.main(['--root', str(tmp_path), '--config', str(ROOT / 'configs/text_encoder_ablation_20261130.json'),
                          '--detach', '--stage', 'report'])
    assert result['session_detached'] and result['pid'] == 123456
    assert captured['start_new_session'] and captured['close_fds']
    assert captured['stdin'] == module.subprocess.DEVNULL
    assert captured['stderr'] == module.subprocess.STDOUT
    assert captured['env']['CUDA_VISIBLE_DEVICES'] == '0'
    assert '--detach' not in captured['command']
    assert Path(result['log']).is_file()


def test_gpu_lease_rechecks_physical_idle_and_releases_on_exception(monkeypatch):
    import run_workflow
    class Lease:
        released = False
        def release(self):
            self.released = True
    busy, usable = Lease(), Lease()
    leases = iter((busy, usable)); available = iter((False, True)); checks = []
    monkeypatch.setattr(module.gpu0_lease, 'try_acquire', lambda owner: next(leases))
    monkeypatch.setattr(run_workflow, 'gpu0_available', lambda: (next(available), {'physical_gpu': 0}))
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: None)
    monkeypatch.setattr(module.training, 'require_gpu0', lambda device: checks.append(device))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(RuntimeError, match='child failed'):
        with module.physical_gpu0(lambda *a, **k: None) as device:
            assert busy.released and not usable.released and device == 'cuda:0'
            raise RuntimeError('child failed')
    assert usable.released and checks == ['cuda:0']
