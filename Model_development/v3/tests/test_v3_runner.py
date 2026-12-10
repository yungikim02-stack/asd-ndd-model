"""Protocol tests for the one-change v1 no-message-passing runner."""
from pathlib import Path
import copy
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('tested_v3_runner', ROOT / 'scripts/02_01_run_no_gnn_prior.py')
runner = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(runner)
SETTINGS = runner.config(ROOT / 'configs/no_gnn_prior_20261201.json')
DEPS, LEGACY = runner.dependencies(SETTINGS)


@pytest.mark.parametrize('key,value', [
    ('same_all_master_cells', 1000), ('same_all_master_genes', 512),
    ('message_passing_layers', 2), ('reference_first_encoder_layers', 0),
    ('first_encoder_updates', 999), ('disease_encoder_updates', 2579),
    ('contrastive_weight', 0), ('contrastive_min_cells', 3),
    ('cells_per_bag', 16), ('checkpoint_validation_uses_all_groups_and_cells', False),
    ('stop_early', True), ('seeds', [20261126]), ('arms', ['disease_gene', 'no_gnn'])])
def test_reject_changes_outside_authorized_ablation(tmp_path, key, value):
    settings = copy.deepcopy(SETTINGS); settings[key] = value
    path = tmp_path / 'changed.json'; path.write_text(json.dumps(settings))
    with pytest.raises(ValueError): runner.config(path)


def test_original_e2_class_and_original_training_helpers_are_literal_aliases():
    original = LEGACY.dependencies(SETTINGS)
    assert DEPS[7] is original[7]
    assert DEPS[5].DonorBagSampler is original[5].DonorBagSampler
    assert DEPS[5].optimize_model is original[5].optimize_model
    assert DEPS[5].disease_update is original[5].disease_update
    assert DEPS[5].evaluate_groups is original[5].evaluate_groups
    assert DEPS[6] is not original[6]


def toy_metadata():
    records = []
    for label in range(3):
        for donor in range(3):
            for kind in ('A', 'B'):
                for cell in range(25):
                    records.append(dict(donor_id=f'{label}_{donor}', class_index=label,
                        broad_cell_type=kind, coarse_region='cortex', model_split='train',
                        supcon_eligible=True, master_row=len(records)))
    return pd.DataFrame(records)


def test_same_classification_and_contrastive_cell_schedules_and_resume():
    training = DEPS[5]; view = toy_metadata()
    rows = np.repeat(np.arange(len(view), dtype=np.float32)[:, None], 128, axis=1)
    left = training.DonorBagSampler(rows, view, num_classes=3, seed=20261126)
    right = LEGACY.dependencies(SETTINGS)[5].DonorBagSampler(rows, view, num_classes=3, seed=20261126)
    assert left.manifest == right.manifest
    for step in range(8):
        for name in ('classification_batch', 'contrastive_batch'):
            a, b = getattr(left, name)(), getattr(right, name)()
            for key in ('readouts', 'cell_mask', 'labels'): assert torch.equal(a[key], b[key])
            for key in ('donor_ids', 'cell_types', 'contexts'): assert a[key] == b[key]
        if step == 3:
            saved = copy.deepcopy(left.state_dict())
            left = training.DonorBagSampler(rows, view, num_classes=3, seed=99)
            left.load_state_dict(saved)
    assert DEPS[3].digest_json(left.state_dict()) == DEPS[3].digest_json(right.state_dict())


def tiny_prior_inputs():
    rng = np.random.default_rng(4)
    def features(n):
        result = rng.normal(size=(n, 768)).astype(np.float32)
        return result / np.linalg.norm(result, axis=1, keepdims=True)
    gg = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]])
    dg = np.stack((np.arange(13), np.arange(13) % 12))
    return features(12), features(13), features(2), gg, torch.ones(6), dg, np.ones(13, np.float32)


def test_reused_e1_optimization_resumes_exactly_after_disconnect(tmp_path):
    settings = {**SETTINGS, 'first_encoder_updates': 4, 'first_encoder_checkpoint_every': 2,
        'first_encoder_attribute_sample_size': 8, 'first_encoder_relation_sample_size': 8,
        'torch_threads': 1}
    inputs = tiny_prior_inputs()
    full = LEGACY.pretrain('no_gnn', tmp_path / 'full', inputs, settings, 'test-binding', 'cpu', lambda *a, **k: None, DEPS)
    def interrupt(stage, **record):
        if stage == 'E1_training' and record.get('update') == 4: raise ConnectionError('synthetic terminal disconnect')
    with pytest.raises(ConnectionError):
        LEGACY.pretrain('no_gnn', tmp_path / 'resume', inputs, settings, 'test-binding', 'cpu', interrupt, DEPS)
    checkpoint = torch.load(tmp_path / 'resume/prior_last_state.pt', weights_only=False)
    assert checkpoint['update'] == 2
    resumed = LEGACY.pretrain('no_gnn', tmp_path / 'resume', inputs, settings, 'test-binding', 'cpu', lambda *a, **k: None, DEPS)
    assert all(np.array_equal(a, b) for a, b in zip(full, resumed))
    history = pd.read_csv(tmp_path / 'resume/prior_training.tsv', sep='\t')
    assert len(history) == 4
    assert history.attribute_valid_anchors.gt(0).all()
    assert history.gg_valid_anchors.gt(0).all()
    assert history.dg_valid_anchors.gt(0).all()
    assert runner.read(tmp_path / 'resume/prior_manifest.json')['patient_expression_used'] is False


def test_ready_guard_rejects_untested_code_before_worker(tmp_path, monkeypatch):
    settings = {**SETTINGS, 'assets': f'assets/{runner.NAME}', 'output': f'results/{runner.NAME}',
        'report': f'reports/{runner.NAME}', 'logs': f'logs/{runner.NAME}'}
    path = tmp_path / 'config.json'; path.write_text(json.dumps(settings))
    report = tmp_path / settings['report']; report.mkdir(parents=True)
    runner.save(report / 'ready_to_run.json', {'complete': True, 'tests_passed': False})
    invoked = []
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **k: invoked.append(a))
    with pytest.raises(ValueError, match='readiness'): runner.supervise(tmp_path, path)
    assert not invoked


def test_report_source_is_excluded_from_scientific_execution_binding():
    import inspect
    source = inspect.getsource(runner.build_identity)
    assert '03_01_compare_no_gnn_prior.py' not in source
    assert '02_01_run_no_gnn_prior.py' in source
    assert 'src/no_gnn_prior/model.py' in source
