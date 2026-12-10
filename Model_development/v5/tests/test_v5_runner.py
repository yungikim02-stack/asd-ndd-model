"""Meaningful runner checks: protocol separation, same E2, durable E1 resume."""
from pathlib import Path
import copy
import importlib.util
import inspect
import json

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tested_v5_runner', ROOT / 'scripts/02_01_run_attribute_repair.py')
runner = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(runner)
SETTINGS = runner.config(ROOT / 'configs/attribute_repair_20261202.json')
DEPS = runner.dependencies(SETTINGS)


@pytest.mark.parametrize('key,value', [
    ('same_all_master_cells', 1000), ('same_all_master_genes', 512),
    ('physical_gpu', 0), ('physical_gpu_uuid', 'GPU-unverified'),
    ('first_encoder_updates', 999), ('disease_encoder_updates', 2579),
    ('first_encoder_feature_weight', 1.), ('true_name_attribute_pairs', False),
    ('invalid_attributes_excluded', False), ('canonical_prior_from_name', False),
    ('all_genes_retained_in_RNA_readout', False), ('BioBERT_frozen', False),
    ('contrastive_weight', 0.), ('contrastive_min_cells', 3),
    ('cells_per_bag', 16), ('checkpoint_validation_uses_all_groups_and_cells', False),
    ('stop_early', True), ('seeds', [20261126]), ('arms', ['attribute_repair', 'other'])])
def test_reject_unmatched_comparison_protocol(tmp_path, key, value):
    settings = copy.deepcopy(SETTINGS); settings[key] = value
    path = tmp_path / 'changed.json'; path.write_text(json.dumps(settings))
    with pytest.raises(ValueError): runner.config(path)


def test_literal_original_v3_e2_and_same_original_sampler():
    old = runner.module_from_file('readonly_v3_runner_for_v5_test',
        Path(SETTINGS['v3_root']) / 'scripts/02_01_run_no_gnn_prior.py')
    v3_deps, _ = old.dependencies(old.config(Path(SETTINGS['v3_root']) /
        'configs/no_gnn_prior_20261201.json'))
    assert DEPS[7] is v3_deps[7]
    for name in ('DonorBagSampler', 'optimize_model', 'disease_update', 'evaluate_groups'):
        assert getattr(DEPS[5], name) is getattr(v3_deps[5], name)


def tiny_inputs():
    rng = np.random.default_rng(8)
    def feature(n):
        value = rng.normal(size=(n, 768)).astype(np.float32)
        return value / np.linalg.norm(value, axis=1, keepdims=True)
    genes = feature(12); diseases = feature(13)
    ga, da = feature(12), feature(13)
    gm, dm = np.ones(12, bool), np.ones(13, bool)
    gm[[2, 6]] = False; dm[10] = False
    ga[~gm] = 0; da[~dm] = 0
    return dict(gene_name_features=genes, disease_name_features=diseases,
        gene_attribute_features=ga, disease_attribute_features=da,
        gene_attribute_mask=gm, disease_attribute_mask=dm,
        gg_edge_index=torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]]),
        gg_edge_weight=torch.ones(6),
        dg_edge_index=np.stack((np.arange(13), np.arange(13) % 12)),
        dg_edge_weight=np.ones(13, np.float32), relation_features=feature(2))


def test_corrected_e1_exact_resume_and_no_reconstruction(tmp_path):
    settings = {**SETTINGS, 'first_encoder_updates': 4, 'first_encoder_checkpoint_every': 2,
        'first_encoder_attribute_sample_size': 20, 'first_encoder_relation_sample_size': 8,
        'torch_threads': 1}
    inputs = tiny_inputs()
    full = runner.pretrain(tmp_path / 'full', inputs, settings, 'test-v5', 'cpu', lambda *a, **k: None, DEPS)
    def interrupt(stage, **detail):
        if stage == 'E1_training' and detail['update'] == 4:
            raise ConnectionError('simulated disconnect before final checkpoint')
    with pytest.raises(ConnectionError):
        runner.pretrain(tmp_path / 'resume', inputs, settings, 'test-v5', 'cpu', interrupt, DEPS)
    state = torch.load(tmp_path / 'resume/prior_last_state.pt', weights_only=False)
    assert state['update'] == 2
    resumed = runner.pretrain(tmp_path / 'resume', inputs, settings, 'test-v5', 'cpu', lambda *a, **k: None, DEPS)
    assert all(np.array_equal(a, b) for a, b in zip(full, resumed))
    history = pd.read_csv(tmp_path / 'resume/prior_training.tsv', sep='\t')
    assert len(history) == 4 and history.attribute_valid_anchors.gt(0).all()
    assert history.gg_valid_anchors.gt(0).all() and history.dg_valid_anchors.gt(0).all()
    if 'feature_loss' in history:
        assert history.feature_loss.eq(0).all()
    manifest = runner.read(tmp_path / 'resume/prior_manifest.json')
    assert manifest['canonical_prior_from_name'] and manifest['invalid_attributes_excluded']
    assert manifest['reconstruction_loss_removed'] and not manifest['patient_expression_used']
    assert manifest['valid_gene_attributes'] == 10
    with pytest.raises(ValueError, match='identity mismatch'):
        runner.pretrain(tmp_path / 'resume', inputs, settings, 'wrong-binding', 'cpu', lambda *a, **k: None, DEPS)


def test_readiness_rejects_untested_code_before_starting_child(tmp_path, monkeypatch):
    settings = {**SETTINGS}
    path = tmp_path / 'config.json'; path.write_text(json.dumps(settings))
    report = tmp_path / settings['report']; report.mkdir(parents=True)
    runner.save(report / 'ready_to_run.json', dict(complete=True, tests_passed=False,
        config_sha256=runner.sha(path)))
    invoked = []
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: invoked.append(a))
    with pytest.raises(ValueError, match='readiness'): runner.supervise(tmp_path, path)
    assert not invoked


def test_scientific_hashes_exclude_report_but_include_asset_and_model_sources():
    source = inspect.getsource(runner.code_snapshot)
    assert '03_01_compare_attribute_repair.py' not in source
    assert '01_01_prepare_attributes.py' in source
    assert '02_01_run_attribute_repair.py' in source
    assert 'src/attribute_repair/model.py' in source


def test_preflight_does_not_allocate_cuda_or_start_training(capsys):
    runner.main(['--preflight'])
    result = json.loads(capsys.readouterr().out)
    assert result['training_started'] is False
    assert result['physical_gpu'] == 1 and result['config_valid']
