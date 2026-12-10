"""Crossed-design, reuse provenance and shared-GPU guards (no real RNA/GPU)."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('v1_repeat_runner_tests', ROOT / 'scripts/02_02_repeat_disease_prior.py')
runner = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(runner)
CONFIG = ROOT / 'configs/disease_prior_reproducibility_20261201.json'
ORIGINAL = runner.read(ROOT / 'configs/disease_prior_20261201.json')


def test_crossed_seed_grid_is_not_a_confounded_one_to_one_pairing():
    value = runner.load_settings(CONFIG)
    cells = runner.cell_plan(value, ORIGINAL)
    assert len(cells) == len({cell['id'] for cell in cells}) == 15
    assert sum(cell['adopt_original'] for cell in cells) == 3
    for arm in ('disease_text', 'disease_gene'):
        selected = [c for c in cells if c['arm'] == arm]
        assert {c['e1_seed'] for c in selected} == set(value['e1_seeds'])
        assert all(c['graph_seed'] is None for c in selected)
    shuffled = [c for c in cells if c['arm'] == 'shuffled_disease_gene']
    assert {(c['e1_seed'], c['graph_seed']) for c in shuffled} == {
        (e1, graph) for e1 in value['e1_seeds'] for graph in value['graph_seeds']}
    plan = runner.execution_plan(value, ORIGINAL)
    assert (plan['E1_total'], plan['E1_new'], plan['E2_total'], plan['E2_new']) == (15, 12, 45, 36)
    assert plan['raw_count_passes_for_new_priors'] == 1
    assert plan['new_full_cell_E2_embedding_exports'] == 0


@pytest.mark.parametrize('field,value', [('same_all_master_cells', 10000),
    ('same_all_master_genes', 512), ('same_original_donor_split', False),
    ('first_encoder_updates', 999), ('disease_encoder_updates', 2000),
    ('physical_gpu', 1), ('export_new_full_cell_embeddings', True),
    ('independent_data_validation', True), ('full_cell_readouts', False),
    ('e1_seeds', [1, 1, 2]), ('graph_seeds', [1, 2]),
    ('e2_seeds', [1, 2, 3]), ('output', '/tmp/unapproved')])
def test_config_rejects_scope_budget_or_unsupported_policy_changes(tmp_path, field, value):
    data = runner.read(CONFIG); data[field] = value
    path = tmp_path / 'bad.json'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError): runner.load_settings(path)


def test_plan_only_is_read_only_and_does_not_import_or_launch_model(monkeypatch):
    monkeypatch.setattr(runner, 'original_driver', lambda *_: pytest.fail('model import'))
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('process launch'))
    with redirect_stdout(StringIO()) as out:
        runner.main(['--plan', '--config', str(CONFIG)])
    assert json.loads(out.getvalue())['E2_total'] == 45


def test_reuse_rejects_other_e1_or_graph_seed_before_opening_source(tmp_path):
    driver = SimpleNamespace(graph_array_sha=lambda _: 'hash')
    deps = (np, None, None, None, None, None, None, None)
    for cell in ({'adopt_original': False, 'e1_seed': 20261202, 'arm': 'disease_gene'},
                 {'adopt_original': True, 'e1_seed': ORIGINAL['first_encoder_seed'],
                  'arm': 'shuffled_disease_gene', 'graph_seed': 9}):
        with pytest.raises(ValueError, match='unmatched'):
            runner.validate_original_adoption(cell, tmp_path, ORIGINAL, 'binding', None, None, driver, deps)


def test_original_prior_reuse_checks_graph_identity_and_output_bytes(tmp_path):
    cell = {'id': 'disease_gene/e1_20261126', 'adopt_original': True,
        'e1_seed': ORIGINAL['first_encoder_seed'], 'graph_seed': None, 'arm': 'disease_gene'}
    marker = {'complete': True, 'updates': 1000, 'execution_binding': 'binding', 'variant': 'disease_gene',
        'dg_edges_sha256': 'right', 'dg_weights_sha256': 'right', 'outputs_sha256': {'gene_embeddings.npy': 'invalid'}}
    runner.save(tmp_path / 'prior_manifest.json', marker)
    runner.save(tmp_path / 'prior_identity.json', {k: marker[k] for k in
        ('execution_binding', 'variant', 'dg_edges_sha256', 'dg_weights_sha256')})
    (tmp_path / 'gene_embeddings.npy').write_bytes(b'synthetic altered prior')
    driver = SimpleNamespace(graph_array_sha=lambda _: 'wrong')
    deps = (np, None, None, None, None, None, None, None)
    with pytest.raises(ValueError, match='exact seed/graph/binding'):
        runner.validate_original_adoption(cell, tmp_path, ORIGINAL, 'binding', None, None, driver, deps)
    driver.graph_array_sha = lambda _: 'right'
    with pytest.raises(ValueError, match='checksum changed'):
        runner.validate_original_adoption(cell, tmp_path, ORIGINAL, 'binding', None, None, driver, deps)


def test_supervisor_requires_tested_exact_code_and_config_before_launch(tmp_path, monkeypatch):
    settings = runner.read(CONFIG)
    report = tmp_path / settings['report']; report.mkdir(parents=True)
    runner.save(report / 'ready_to_run.json', {'tests_passed': False})
    monkeypatch.setattr(runner.subprocess, 'Popen', lambda *_a, **_k: pytest.fail('process launch'))
    with pytest.raises(ValueError, match='tested readiness'):
        runner.supervise(tmp_path, CONFIG)


def test_shared_gpu_lease_waits_then_checks_gpu_and_releases(monkeypatch):
    log = []
    lease = SimpleNamespace(release=lambda: log.append('release'))
    attempts = iter([None, lease])
    monkeypatch.setitem(sys.modules, 'gpu0_lease', SimpleNamespace(try_acquire=lambda owner: next(attempts)))
    monkeypatch.setitem(sys.modules, 'run_workflow', SimpleNamespace(gpu0_available=lambda: (True, {})))
    monkeypatch.setitem(sys.modules, 'train_model', SimpleNamespace(require_gpu0=lambda device: log.append(device)))
    monkeypatch.setattr(runner.time, 'sleep', lambda seconds: log.append(('wait', seconds)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    with runner.gpu0(lambda stage, **detail: log.append(stage)) as device:
        assert device == 'cuda:0'
        assert log[:3] == ['waiting_for_GPU0', ('wait', 30), 'cuda:0']
    assert log[-1] == 'release'
