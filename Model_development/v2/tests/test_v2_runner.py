"""Disease supervision, paired schedules and checkpoint recovery for v2."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SPEC = importlib.util.spec_from_file_location('v2_runner', ROOT / 'scripts/run_disease_transformer.py')
runner = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(runner)


def fixture_data(tmp_path, classes=3, dimension=8):
    rows = []
    rng = np.random.default_rng(71)
    values = []
    for label in range(classes):
        for split, donors in [('train', 4), ('val', 2), ('test', 2)]:
            for donor in range(donors):
                for kind in ['Ast', 'Exc']:
                    for cell in range(7):
                        index = len(rows)
                        rows.append({'master_row': index, 'cell_id': f'cell{index}',
                            'donor_id': f'{label}_{split}_{donor}', 'class_index': label,
                            'broad_cell_type': kind, 'coarse_region': 'Cortex',
                            'model_split': split, 'supervised_eligible': True,
                            'supcon_eligible': True, 'dataset': 'synthetic_test'})
                        value = rng.normal(size=classes * dimension).astype(np.float32) * .1
                        value[label] += 1
                        values.append(value)
    path = tmp_path / 'fixture.npy'; np.save(path, np.stack(values))
    return np.load(path, mmap_mode='r'), pd.DataFrame(rows)


def settings():
    return runner.read(ROOT / 'configs/disease_transformer_20261201.json')


@pytest.mark.parametrize('key,value', [
    ('same_all_master_genes', 512), ('same_all_master_cells', 10000),
    ('every_new_contrastive_objective_uses_disease', False),
    ('E1_gene_only_contrastive_loss', True), ('E1_uses_patient_labels', True),
    ('E1_uses_patient_expression', True), ('E2_prior_frozen', False),
    ('same_original_donor_split', False), ('stop_early', True),
    ('contrastive_weight', 0), ('first_encoder_attribute_weight', 0),
    ('disease_encoder_updates', 100), ('validation_panel_max_cells_per_group', 8),
    ('arms', ['transformer_real']), ('seeds', [20261126]), ('output', '/tmp/disease_transformer_20261201')])
def test_protocol_refuses_scope_or_disease_contrastive_changes(tmp_path, key, value):
    value_settings = settings(); value_settings[key] = value
    path = tmp_path / 'config.json'; path.write_text(json.dumps(value_settings))
    with pytest.raises(ValueError): runner.config(path)


def test_plans_use_training_only_and_two_distinct_donors_per_class(tmp_path):
    data, frame = fixture_data(tmp_path)
    plan = runner.DiseaseBagPlan(frame, num_classes=3, seed=17, updates=30, cells_per_bag=4)
    again = runner.DiseaseBagPlan(frame, num_classes=3, seed=17, updates=30, cells_per_bag=4)
    assert np.array_equal(plan.rows, again.rows) and plan.keys == again.keys
    source = frame.set_index('master_row')
    actual = plan.rows[plan.rows >= 0]
    assert source.loc[actual, 'model_split'].eq('train').all()
    assert set(key[0] for batch in plan.keys for key in batch) == set(frame.loc[frame.model_split.eq('train'), 'donor_id'])
    for index, keys in enumerate(plan.keys):
        assert len({key[0] for key in keys}) == 6
        for bag, label, key in zip(plan.rows[index], plan.labels, keys):
            selected = source.loc[bag[bag >= 0]]
            assert selected.class_index.eq(label).all()
            assert selected.donor_id.eq(key[0]).all()
            assert selected.broad_cell_type.eq(key[1]).all()


def test_cache_remap_and_sampler_resume_match_original_global_rows(tmp_path):
    data, frame = fixture_data(tmp_path)
    plan = runner.DiseaseBagPlan(frame, num_classes=3, seed=17, updates=6, cells_per_bag=4)
    selected = np.unique(plan.rows[plan.rows >= 0]); values = np.array(data[selected])
    proxy = runner.CachedRows(data, selected, values)
    sampler = runner.PlannedSampler(plan, proxy)
    first = sampler.classification_batch()
    torch.testing.assert_close(first['readouts'], torch.from_numpy(np.array(data[plan.rows[0]])))
    state = sampler.state_dict(); expected = sampler.classification_batch()
    resumed = runner.PlannedSampler(plan, proxy); resumed.load_state_dict(state)
    actual = resumed.classification_batch()
    assert expected['donor_ids'] == actual['donor_ids']
    assert expected['sampled_master_rows_sha256'] == actual['sampled_master_rows_sha256']
    torch.testing.assert_close(expected['readouts'], actual['readouts'])
    heldout = frame.loc[frame.model_split.eq('test'), 'master_row'].to_numpy()
    assert np.array_equal(proxy[heldout], data[heldout])
    changed = runner.DiseaseBagPlan(frame, num_classes=3, seed=18, updates=6, cells_per_bag=4)
    with pytest.raises(ValueError, match='schedule changed'):
        runner.PlannedSampler(changed, proxy).load_state_dict(state)


def test_fixed_validation_panel_sorts_and_remaps_groups_without_test_rows(tmp_path):
    data, frame = fixture_data(tmp_path)
    opts = settings(); opts['validation_panel_max_cells_per_group'] = 3
    deps = runner.dependencies(opts)
    values, groups = runner.validation_panel(frame, data, tmp_path / 'panel', opts, 'fixture', deps, lambda *a, **kw: None)
    selected = np.load(tmp_path / 'panel/validation_panel/master_rows.npy')
    assert np.array_equal(values, data[selected])
    assert frame.iloc[selected].model_split.eq('val').all()
    for key, compact_indices, label in groups:
        original = frame.iloc[selected[compact_indices]]
        assert len(original) == 3
        assert original.donor_id.eq(key[0]).all() and original.broad_cell_type.eq(key[1]).all()
        assert original.class_index.eq(label).all()
    # Selection depends on donor/type/region and row identities, not diagnosis.
    flipped = frame.copy(); flipped['class_index'] = 2 - flipped.class_index
    runner.validation_panel(flipped, data, tmp_path / 'panel_other_labels', opts, 'fixture', deps, lambda *a, **kw: None)
    other = np.load(tmp_path / 'panel_other_labels/validation_panel/master_rows.npy')
    assert np.array_equal(selected, other)


def test_every_update_uses_real_disease_nce_and_separate_clinical_logits(tmp_path):
    from disease_transformer.model import DiseaseTransformerClassifier
    data, frame = fixture_data(tmp_path)
    opts = settings(); deps = runner.dependencies(opts)
    torch.manual_seed(31)
    model = DiseaseTransformerClassifier(torch.randn(9, 8), torch.randn(2, 8),
        torch.zeros(24), torch.ones(24), num_classes=3, disease_dim=8,
        projection_dim=8, transformer_heads=2, transformer_layers=1, dropout=0.)
    plan = runner.DiseaseBagPlan(frame, num_classes=3, seed=17, updates=1, cells_per_bag=4)
    sampler = runner.PlannedSampler(plan, data)
    genes, diseases = model.prior.gene_embeddings.clone(), model.prior.disease_embeddings.clone()
    before = model.control_memory.clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    result = runner.disease_update(model, sampler, optimizer, 'cpu', opts, deps)
    assert result['valid_contrastive_anchors'] == 6 and result['disease_candidates'] == 3
    assert result['contrastive_loss'] > 0 and result['classification_loss'] > 0
    assert not torch.equal(before, model.control_memory)
    assert torch.equal(genes, model.prior.gene_embeddings) and torch.equal(diseases, model.prior.disease_embeddings)


def test_disease_only_E1_interrupt_resume_is_bit_identical(tmp_path, monkeypatch):
    from disease_transformer.model import DiseaseOnlyPriorPretrainer
    opts = settings(); opts.update(first_encoder_updates=6, first_encoder_hidden_dim=8,
        first_encoder_checkpoint_every=2, first_encoder_relation_sample_size=6,
        first_encoder_dropout=.1)
    deps = runner.dependencies(opts)
    rng = np.random.default_rng(17)
    def feature(n):
        array = rng.normal(size=(n, 16)).astype(np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)
    inputs = (feature(9), feature(3), feature(2), torch.tensor([[0, 1, 3, 4, 6, 7], [1, 2, 4, 5, 7, 8]]),
        torch.ones(6), np.array([[0, 0, 1, 1, 2, 2], [0, 1, 3, 4, 6, 7]]), np.ones(6, dtype=np.float32))
    expected = runner.pretrain_prior(tmp_path / 'full', inputs, opts, 'fixture', 'cpu', lambda *a, **kw: None, deps)
    original = DiseaseOnlyPriorPretrainer.pretraining_loss; calls = [0]
    def interrupt(self, **kwargs):
        calls[0] += 1
        if calls[0] == 4: raise RuntimeError('synthetic interruption')
        return original(self, **kwargs)
    monkeypatch.setattr(DiseaseOnlyPriorPretrainer, 'pretraining_loss', interrupt)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        runner.pretrain_prior(tmp_path / 'resume', inputs, opts, 'fixture', 'cpu', lambda *a, **kw: None, deps)
    monkeypatch.setattr(DiseaseOnlyPriorPretrainer, 'pretraining_loss', original)
    actual = runner.pretrain_prior(tmp_path / 'resume', inputs, opts, 'fixture', 'cpu', lambda *a, **kw: None, deps)
    assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
    assert (tmp_path / 'full/prior_training.tsv').read_bytes() == (tmp_path / 'resume/prior_training.tsv').read_bytes()


def test_E2_interrupted_transformer_training_resumes_exactly(tmp_path, monkeypatch):
    from disease_transformer.model import DiseaseTransformerClassifier
    data, frame = fixture_data(tmp_path)
    opts = settings(); opts.update(disease_encoder_updates=6, validation_every=2,
        evaluation_cell_chunk=16, validation_panel_max_cells_per_group=3)
    deps = runner.dependencies(opts)
    panel, groups = runner.validation_panel(frame, data, tmp_path / 'panel', opts, 'fixture', deps, lambda *a, **kw: None)
    plan = runner.DiseaseBagPlan(frame, num_classes=3, seed=17, updates=6, cells_per_bag=4)
    torch.manual_seed(3); genes, diseases = torch.randn(9, 8), torch.randn(2, 8)
    def model():
        torch.manual_seed(37)
        return DiseaseTransformerClassifier(genes, diseases, torch.zeros(24), torch.ones(24),
            num_classes=3, disease_dim=8, projection_dim=8, transformer_heads=2,
            transformer_layers=1, dropout=.1)
    expected = runner.optimize(model(), data, frame, panel, groups, runner.PlannedSampler(plan, data),
        tmp_path / 'full', settings=opts, binding='fixture', seed=17, variant='transformer_real', device='cpu',
        progress=lambda *a, **kw: None, deps=deps)
    original = runner.disease_update; calls = [0]
    def interrupt(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 4: raise RuntimeError('synthetic E2 interruption')
        return original(*args, **kwargs)
    monkeypatch.setattr(runner, 'disease_update', interrupt)
    with pytest.raises(RuntimeError, match='synthetic E2 interruption'):
        runner.optimize(model(), data, frame, panel, groups, runner.PlannedSampler(plan, data),
            tmp_path / 'resume', settings=opts, binding='fixture', seed=17, variant='transformer_real', device='cpu',
            progress=lambda *a, **kw: None, deps=deps)
    monkeypatch.setattr(runner, 'disease_update', original)
    actual = runner.optimize(model(), data, frame, panel, groups, runner.PlannedSampler(plan, data),
        tmp_path / 'resume', settings=opts, binding='fixture', seed=17, variant='transformer_real', device='cpu',
        progress=lambda *a, **kw: None, deps=deps)
    assert actual['updates_completed'] == 6 and expected['updates_completed'] == 6
    assert (tmp_path / 'full/training.tsv').read_bytes() == (tmp_path / 'resume/training.tsv').read_bytes()
    assert expected['splits'] == actual['splits']
    left = torch.load(tmp_path / 'full/last_state.pt', weights_only=False)
    right = torch.load(tmp_path / 'resume/last_state.pt', weights_only=False)
    for key in left['state_dict']: assert torch.equal(left['state_dict'][key], right['state_dict'][key]), key


def test_supervisor_cannot_launch_without_tested_readiness(tmp_path, monkeypatch):
    opts = settings(); path = tmp_path / 'config.json'; path.write_text(json.dumps(opts))
    ready = tmp_path / opts['report'] / 'ready_to_run.json'; ready.parent.mkdir(parents=True)
    ready.write_text(json.dumps({'complete': True, 'tests_passed': False}))
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('worker launched')))
    with pytest.raises(ValueError, match='readiness'):
        runner.supervise(tmp_path, path)


def test_full_heldout_stream_matches_legacy_groups_and_reads_master_rows_in_order(tmp_path):
    from disease_transformer.model import DiseaseTransformerClassifier
    data, frame = fixture_data(tmp_path)
    opts = settings(); deps = runner.dependencies(opts)
    torch.manual_seed(31)
    model = DiseaseTransformerClassifier(torch.randn(9, 8), torch.randn(2, 8),
        torch.zeros(24), torch.ones(24), num_classes=3, disease_dim=8,
        projection_dim=8, transformer_heads=2, transformer_layers=1, dropout=0.)
    groups = deps['training'].evaluation_groups(frame, 'val') + deps['training'].evaluation_groups(frame, 'test')
    expected_metrics, expected_donors, expected_table = deps['training'].evaluate_groups(
        model, data, groups, device='cpu', cell_chunk=5)
    class RecordingReadouts:
        def __init__(self, values): self.values, self.requests = values, []
        def __len__(self): return len(self.values)
        def __getitem__(self, indices):
            self.requests.extend(np.asarray(indices).tolist()); return self.values[indices]
    recorded = RecordingReadouts(data)
    actual_metrics, actual_donors, actual_table = runner.stream_evaluate_groups(model, recorded,
        groups, device='cpu', deps=deps, cell_chunk=11)
    assert recorded.requests == sorted(recorded.requests)
    assert len(recorded.requests) == sum(len(rows) for _, rows, _ in groups)
    assert len(recorded.requests) == len(set(recorded.requests))
    columns = [f'probability_{index}' for index in range(3)]
    assert np.allclose(expected_table[columns], actual_table[columns], atol=1e-6, rtol=1e-6)
    assert expected_table[['donor_id', 'class_index', 'cells']].equals(actual_table[['donor_id', 'class_index', 'cells']])
    assert expected_donors[['donor_id', 'class_index', 'evaluated_cells', 'evaluated_groups']].equals(
        actual_donors[['donor_id', 'class_index', 'evaluated_cells', 'evaluated_groups']])
    assert np.array_equal(expected_donors[columns].to_numpy().argmax(1), actual_donors[columns].to_numpy().argmax(1))
    assert np.isclose(expected_metrics['macro_donor_class_ce'], actual_metrics['macro_donor_class_ce'], atol=1e-6)
