"""Scope/leakage guards and interruption recovery for the real orchestration."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SPEC = importlib.util.spec_from_file_location('disease_runner', ROOT / 'scripts/run_disease_prior.py')
runner = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(runner)


@pytest.mark.parametrize('field,value', [('same_all_master_genes', 512),
    ('disease_encoder_updates', 2000), ('E1_uses_patient_labels', True),
    ('E1_uses_patient_expression', True), ('stop_early', True),
    ('same_original_donor_split', False), ('arms', ['disease_gene']),
    ('seeds', [20261126]), ('report', '/tmp/disease_prior_20261201')])
def test_reject_scope_budget_or_independence_changes(tmp_path, field, value):
    settings = json.loads((ROOT / 'configs/disease_prior_20261201.json').read_text())
    settings[field] = value
    path = tmp_path / 'bad.json'; path.write_text(json.dumps(settings))
    with pytest.raises(ValueError): runner.config(path)


def test_bipartite_null_preserves_degrees_and_disease_weights():
    original = np.array([[0, 0, 0, 1, 1, 1, 2, 2, 3, 3], [0, 1, 2, 2, 3, 4, 4, 5, 6, 7]], dtype=np.int64)
    weights = np.arange(1, 11, dtype=np.float32) / 10
    rewired, moved, audit = runner.bipartite_shuffle(original, weights, 4, 8, 123)
    again, moved_again, _ = runner.bipartite_shuffle(original, weights, 4, 8, 123)
    assert np.array_equal(rewired, again) and np.array_equal(moved, moved_again)
    assert np.array_equal(np.bincount(rewired[0], minlength=4), np.bincount(original[0], minlength=4))
    assert np.array_equal(np.bincount(rewired[1], minlength=8), np.bincount(original[1], minlength=8))
    assert len(set(map(tuple, rewired.T))) == original.shape[1]
    for disease in range(4):
        assert np.array_equal(np.sort(moved[rewired[0] == disease]), np.sort(weights[original[0] == disease]))
    assert audit['successful_swaps'] == 100 and audit['overlap_fraction'] < 1


def test_nonrewirable_null_does_not_silently_pass():
    with pytest.raises(ValueError, match='no successful swaps'):
        runner.bipartite_shuffle(np.array([[0, 0], [0, 1]]), np.ones(2), 1, 2, 123, 1)


def test_readiness_requires_tests_before_any_worker(tmp_path, monkeypatch):
    settings = json.loads((ROOT / 'configs/disease_prior_20261201.json').read_text())
    config = tmp_path / 'config.json'; config.write_text(json.dumps(settings))
    ready = tmp_path / settings['report'] / 'ready_to_run.json'
    ready.parent.mkdir(parents=True); ready.write_text(json.dumps({'complete': True, 'tests_passed': False}))
    def forbidden(*a, **kw): raise AssertionError('worker should not be started')
    monkeypatch.setattr(runner.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='tests passed'):
        runner.supervise(tmp_path, config)


def test_E1_checkpoint_resume_is_identical_to_uninterrupted_fit(tmp_path, monkeypatch):
    from disease_prior.model import DiseaseGenePriorPretrainer
    settings = json.loads((ROOT / 'configs/disease_prior_20261201.json').read_text())
    settings.update(first_encoder_updates=6, first_encoder_checkpoint_every=2,
                    first_encoder_attribute_sample_size=8, first_encoder_relation_sample_size=8)
    deps = runner.dependencies(settings)
    rng = np.random.default_rng(42)
    def features(n):
        value = rng.normal(size=(n, 16)).astype(np.float32)
        return value / np.linalg.norm(value, axis=1, keepdims=True)
    inputs = (features(9), features(3), features(2),
        torch.tensor([[0, 1, 2, 3, 5, 7], [1, 2, 3, 4, 6, 8]]), torch.ones(6),
        np.array([[0, 0, 1, 1, 2, 2], [0, 1, 3, 4, 6, 7]]), np.ones(6, dtype=np.float32))
    complete = tmp_path / 'complete'; resumed = tmp_path / 'resumed'
    expected = runner.pretrain('disease_gene', complete, inputs, settings, 'unit-binding', 'cpu', lambda *a, **kw: None, deps)
    real_loss = DiseaseGenePriorPretrainer.pretraining_loss
    calls = [0]
    def interrupt(self, **kwargs):
        calls[0] += 1
        if calls[0] == 4: raise RuntimeError('simulated disconnect at update4')
        return real_loss(self, **kwargs)
    monkeypatch.setattr(DiseaseGenePriorPretrainer, 'pretraining_loss', interrupt)
    with pytest.raises(RuntimeError, match='simulated disconnect'):
        runner.pretrain('disease_gene', resumed, inputs, settings, 'unit-binding', 'cpu', lambda *a, **kw: None, deps)
    assert torch.load(resumed / 'prior_last_state.pt', weights_only=False)['update'] == 2
    monkeypatch.setattr(DiseaseGenePriorPretrainer, 'pretraining_loss', real_loss)
    actual = runner.pretrain('disease_gene', resumed, inputs, settings, 'unit-binding', 'cpu', lambda *a, **kw: None, deps)
    assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
    assert (complete / 'prior_training.tsv').read_bytes() == (resumed / 'prior_training.tsv').read_bytes()
    assert runner.read(resumed / 'prior_manifest.json')['updates'] == 6
    # Completed outputs are validated before reuse, rather than silently read.
    cached = runner.pretrain('disease_gene', resumed, inputs, settings, 'unit-binding', 'cpu', lambda *a, **kw: None, deps)
    assert all(np.array_equal(a, b) for a, b in zip(cached, actual))
    with pytest.raises(ValueError, match='bound.*identity|identity'):
        runner.pretrain('disease_gene', resumed, inputs, settings, 'changed-binding', 'cpu', lambda *a, **kw: None, deps)
def test_graph_identity_hash_accepts_empty_typed_edges_and_preserves_nonempty_digest():
    import hashlib
    import numpy as np
    empty = hashlib.sha256(b'').hexdigest()
    assert runner.graph_array_sha(np.empty((2, 0), dtype=np.int64)) == empty
    assert runner.graph_array_sha(np.empty(0, dtype=np.float32)) == empty
    values = np.arange(20, dtype=np.int64).reshape(2, 10)[:, ::2]
    assert runner.graph_array_sha(values) == hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()

