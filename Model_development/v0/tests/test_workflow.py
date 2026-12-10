import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_workflow.py'
spec = importlib.util.spec_from_file_location('v0_workflow', SCRIPT)
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


def test_master_gate_requires_complete_real_counts_and_exact_path(tmp_path):
    master = tmp_path / 'master.h5ad'
    manifest = tmp_path / 'integration_manifest.json'
    config = {'master_h5ad': str(master), 'master_manifest': str(manifest)}
    assert workflow.master_ready(config)[0] is False
    master.write_bytes(b'synthetic test fixture')
    good = {'complete': True, 'merge': {'complete': True, 'output': str(master),
        'counts_location': 'X', 'normalization': 'none'}}
    manifest.write_text(json.dumps(good))
    assert workflow.master_ready(config) == (True, 'complete')
    for change in [{'complete': False}, {'regression_test_bypass': True}, {'status': 'complete_regression_fixture'}]:
        manifest.write_text(json.dumps(dict(good, **change)))
        assert workflow.master_ready(config)[0] is False
    for change in [{'complete': False}, {'output': str(tmp_path/'other.h5ad')}, {'normalization': 'logCP10K'}]:
        manifest.write_text(json.dumps(dict(good, merge=dict(good['merge'], **change))))
        assert workflow.master_ready(config)[0] is False


def test_stages_use_v0_paths_and_correct_prepared_manifest():
    root = SCRIPT.parents[1]
    config = {'master_h5ad': '/synthetic/master.h5ad', 'master_manifest': '/synthetic/integration.json',
        'primary_seed': 20261126}
    stages = workflow.workflow_stages(root/'configs/run_20261126.json', config)
    assert [s['name'] for s in stages] == ['gene_prior', 'cell_readouts', 'disease_training', 'result_report']
    for stage in stages:
        if stage.get('requires_gpu',True):
            assert stage['command'][-2:] == ['--device', 'cuda:0']
        assert '/Model_development/v0/' in stage['command'][2]
        assert 'GNN_pilot' not in ' '.join(stage['command'])
    command = stages[2]['command']
    assert command[command.index('--prepared')+1].endswith('/preparation_manifest.json')
    assert '--all-seeds' in command
