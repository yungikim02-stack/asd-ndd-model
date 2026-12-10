"""CPU-only checks that a queued experiment cannot jump existing workflows."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sysvi_queue_tested', ROOT / 'scripts/02_03_run_sysvi_prior.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def setup(tmp_path):
    value = json.loads((ROOT / f'configs/{queue.NAME}.json').read_text())
    value['predecessor_v3_root'] = str(tmp_path / 'v3')
    value['predecessor_v1_repeat_root'] = str(tmp_path / 'previous_v1')
    value['v0_root'] = str(tmp_path / 'v0')
    root = tmp_path / 'new_v1'
    root.mkdir()
    config = root / 'config.json'
    put(config, value)
    return root, config, value


def complete_predecessors(value):
    v3 = Path(value['predecessor_v3_root'])
    report = v3 / 'reports/no_gnn_prior_20261201'
    output = v3 / 'results/no_gnn_prior_20261201'
    done = {'complete': True, 'status': 'complete', 'stage': 'complete'}
    put(report / 'status.json', done)
    put(report / 'supervisor_status.json', done)
    put(output / 'training_manifest.json', {**done, 'runs_completed': 3,
        'arms': ['no_gnn'], 'seeds': value['seeds'], 'execution_binding': 'matched'})
    for seed in value['seeds']:
        put(output / f'no_gnn/seed_{seed}/run_manifest.json',
            {**done, 'updates_completed': 2580, 'execution_binding': 'matched'})
    put(report / 'comparison_status.json', done)
    put(report / 'final_verification.json', {**done, 'new_training_runs': 3,
        'reused_v1_runs': 3, 'all_cells': 20610023, 'all_genes': 78414,
        'geometry_complete': True, 'all_report_links_valid': True})
    v1 = Path(value['predecessor_v1_repeat_root'])
    repeat = v1 / 'reports/disease_prior_20261201/additional_validation/02_graph_reproducibility'
    output = v1 / 'results/disease_prior_20261201/reproducibility'
    put(repeat / 'status.json', done)
    put(repeat / 'supervisor_status.json', {'stage': 'complete'})
    put(output / 'training_manifest.json', {**done, 'runs_completed': 45,
        'new_E2_fits': 36, 'adopted_original_E2_fits': 9})
    put(repeat / 'summary.json', {**done, 'runs_total': 45})
    return report, repeat, output


def test_absent_predecessors_never_complete(setup):
    _, _, value = setup
    ready, checks = queue.predecessor_checks(value)
    assert not ready and checks and not any(item['passed'] for item in checks)


def test_complete_training_without_reporting_is_not_complete(setup):
    _, _, value = setup
    report, _, _ = complete_predecessors(value)
    (report / 'final_verification.json').unlink()
    ready, checks = queue.predecessor_checks(value)
    assert not ready
    assert not next(x for x in checks if 'final verification' in x['check'])['passed']


def test_previously_queued_repetitions_keep_priority(setup):
    _, _, value = setup
    _, repeat, _ = complete_predecessors(value)
    put(repeat / 'status.json', {'stage': 'waiting_for_GPU0', 'complete': False})
    assert not queue.predecessor_checks(value)[0]


def test_failed_supervisor_with_stale_complete_worker_cannot_start(setup):
    _, _, value = setup
    _, repeat, _ = complete_predecessors(value)
    put(repeat / 'supervisor_status.json', {'stage': 'failed'})
    assert not queue.predecessor_checks(value)[0]


def test_seed_protocol_binding_is_required(setup):
    _, _, value = setup
    complete_predecessors(value)
    path = Path(value['predecessor_v3_root']) / 'results/no_gnn_prior_20261201/no_gnn/seed_20261126/run_manifest.json'
    put(path, {'complete': True, 'updates_completed': 2580, 'execution_binding': 'different'})
    assert not queue.predecessor_checks(value)[0]


def test_all_training_reporting_and_previous_queue_gates_pass(setup):
    _, _, value = setup
    complete_predecessors(value)
    ready, checks = queue.predecessor_checks(value)
    assert ready and all(x['passed'] for x in checks)


def test_corrupt_or_nonobject_json_fails_closed(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{not atomic')
    assert queue.optional(path) is None
    path.write_text('[]')
    assert queue.optional(path) is None


def test_projector_and_fixed_budget_cannot_change_silently(setup):
    root, config, value = setup
    assert queue.settings(config, root)['E2_input_dim'] == 128
    for key, bad in [('E2_input_dim', 158), ('max_updates', 1), ('sysvi_dim', 0)]:
        put(config, {**value, key: bad})
        with pytest.raises(ValueError):
            queue.settings(config, root)


def test_waiting_predecessor_does_not_import_models_or_touch_gpu(setup):
    root, config, _ = setup
    with patch.object(queue, 'readiness', return_value=(True, 'ready')), \
         patch.object(queue, 'load_lease') as lease, \
         patch.object(queue, 'load_workflow') as model, \
         patch.object(queue, 'physical_gpu0_available') as gpu, \
         patch.object(queue.time, 'sleep', side_effect=StopIteration):
        with pytest.raises(StopIteration):
            queue.supervise(root, config)
        lease.assert_not_called()
        model.assert_not_called()
        gpu.assert_not_called()
    state = queue.read(root / f'reports/{queue.NAME}/status.json')
    assert state['stage'] == 'waiting_for_predecessors'
    assert state['GPU_reserved'] is False and state['training_started'] is False


def test_unmanaged_gpu_process_releases_lease_and_does_not_spawn(setup):
    root, config, value = setup
    complete_predecessors(value)
    lease = Mock()
    lease_module = SimpleNamespace(try_acquire=Mock(return_value=lease))
    with patch.object(queue, 'readiness', return_value=(True, 'ready')), \
         patch.object(queue, 'load_lease', return_value=lease_module), \
         patch.object(queue, 'physical_gpu0_available', return_value=(False, {'pid': 99999})), \
         patch.object(queue.subprocess, 'Popen') as spawn, \
         patch.object(queue.time, 'sleep', side_effect=StopIteration):
        with pytest.raises(StopIteration):
            queue.supervise(root, config)
        lease.release.assert_called_once()
        spawn.assert_not_called()


def test_gpu_lease_is_inherited_and_waited_until_child_exit(setup):
    root, config, value = setup
    complete_predecessors(value)
    lease = Mock()
    lease.fileno.return_value = 77
    lease_module = SimpleNamespace(try_acquire=Mock(return_value=lease))
    child = Mock(pid=55555)
    def finished():
        assert not lease.release.called
        put(root / f'reports/{queue.NAME}/status.json', {'complete': True, 'stage': 'complete'})
        return 0
    child.wait.side_effect = finished
    with patch.object(queue, 'readiness', return_value=(True, 'ready')), \
         patch.object(queue, 'load_lease', return_value=lease_module), \
         patch.object(queue, 'physical_gpu0_available', return_value=(True, {})), \
         patch.object(queue.subprocess, 'Popen', return_value=child) as spawn:
        queue.supervise(root, config)
    assert spawn.call_args.kwargs['pass_fds'] == (77,)
    assert '--lease-fd' in spawn.call_args.args[0]
    lease.release.assert_called_once()
    assert queue.read(root / f'reports/{queue.NAME}/supervisor_status.json')['complete'] is True
