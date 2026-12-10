import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import gpu0_lease
import run_workflow as workflow


def test_lease_excludes_other_open_description_and_releases_idempotently(tmp_path, monkeypatch):
    path = tmp_path/'gpu0.lock'
    monkeypatch.setattr(gpu0_lease, 'LOCK_PATH', path)
    first = gpu0_lease.try_acquire('first')
    try:
        assert first is not None and first.fileno() >= 0
        assert gpu0_lease.try_acquire('second') is None
        assert json.loads(path.read_text())['owner'] == 'first'
    finally:
        first.release(); first.release()
    assert first.released
    with pytest.raises(ValueError, match='released'):
        first.fileno()
    second = gpu0_lease.try_acquire('second')
    assert second is not None
    second.release()


def test_cross_process_flock_exclusion(tmp_path, monkeypatch):
    path = tmp_path/'gpu0.lock'; monkeypatch.setattr(gpu0_lease, 'LOCK_PATH', path)
    code = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import gpu0_lease
gpu0_lease.LOCK_PATH = Path(sys.argv[2])
lease = gpu0_lease.try_acquire('child')
print('held' if lease else 'busy')
if lease: lease.release()
'''
    def contend():
        return subprocess.run([sys.executable, '-c', code, str(Path(gpu0_lease.__file__).parent), str(path)],
            capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    lease = gpu0_lease.try_acquire('parent')
    try:
        assert contend() == 'busy'
    finally:
        lease.release()
    assert contend() == 'held'


def test_inherited_child_keeps_lease_after_parent_closes_it(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu0_lease, 'LOCK_PATH', tmp_path/'gpu0.lock')
    lease = gpu0_lease.try_acquire('parent')
    code = "import os,sys; os.fstat(int(sys.argv[1])); print('ready',flush=True); sys.stdin.readline()"
    child = subprocess.Popen([sys.executable, '-u', '-c', code, str(lease.fileno())],
        pass_fds=(lease.fileno(),), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'ready'
        lease.release()
        # This models a vanished parent before CUDA initialization: no GPU
        # process exists yet, but the child's inherited lease still excludes us.
        assert gpu0_lease.try_acquire('contender') is None
    finally:
        child.communicate('exit\n', timeout=10)
        lease.release()
    assert child.returncode == 0
    after = gpu0_lease.try_acquire('after_child')
    assert after is not None
    after.release()


def setup_workflow(tmp_path, monkeypatch, *, stages=None):
    root = tmp_path/'workflow'; root.mkdir()
    config = root/'config.json'; config.write_text(json.dumps({'model_name': 'v0', 'physical_gpu': 0}))
    monkeypatch.setattr(workflow, 'HERE', root)
    monkeypatch.setattr(gpu0_lease, 'LOCK_PATH', root/'reports/physical_gpu0_execution.lock')
    monkeypatch.setattr(workflow, 'master_ready', lambda _: (True, 'complete'))
    if stages is not None:
        monkeypatch.setattr(workflow, 'workflow_stages', lambda *_: stages)
    return root, config


def test_workflow_waits_for_common_lease_before_gpu_query(tmp_path, monkeypatch):
    script = tmp_path/'stage.py'; script.write_text('pass')
    stage = {'name': 'gpu', 'command': [sys.executable, '-u', str(script)], 'complete_manifest': str(tmp_path/'done.json')}
    root, config = setup_workflow(tmp_path, monkeypatch, stages=[stage])
    monkeypatch.setattr(workflow, 'gpu0_available', lambda: pytest.fail('must first acquire lease'))
    owner = gpu0_lease.try_acquire('other_workflow')
    try:
        state = workflow.run(config, once=True)
        assert state['status'] == 'waiting_for_GPU0'
        assert state['gpu']['reason'] == 'physical_GPU0_execution_lease_held'
        assert gpu0_lease.try_acquire('not_released_by_waiter') is None
    finally:
        owner.release()


def test_workflow_external_gpu_process_causes_wait_and_releases_lease(tmp_path, monkeypatch):
    script = tmp_path/'stage.py'; script.write_text('pass')
    stage = {'name': 'gpu', 'command': [sys.executable, '-u', str(script)], 'complete_manifest': str(tmp_path/'done.json')}
    root, config = setup_workflow(tmp_path, monkeypatch, stages=[stage])
    def busy_gpu():
        assert gpu0_lease.try_acquire('must_already_be_held') is None
        return False, {'reason': 'physical_GPU0_has_active_compute_processes', 'processes': [{'pid': 'external'}]}
    monkeypatch.setattr(workflow, 'gpu0_available', busy_gpu)
    state = workflow.run(config, once=True)
    assert state['status'] == 'waiting_for_GPU0'
    assert state['gpu']['processes'] == [{'pid': 'external'}]
    free = gpu0_lease.try_acquire('after_busy_check'); assert free is not None; free.release()


def test_workflow_children_inherit_gpu_lease_and_cpu_report_does_not(tmp_path, monkeypatch):
    root, config = setup_workflow(tmp_path, monkeypatch)
    script = root/'stage.py'
    script.write_text('''import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import gpu0_lease
gpu0_lease.LOCK_PATH=Path(sys.argv[2])
lease=gpu0_lease.try_acquire('stage_child_probe')
Path(sys.argv[3]).write_text(json.dumps({'complete':True,'lease_was_free':lease is not None}))
if lease:lease.release()
''')
    stages = []
    for name, needs_gpu in [('gpu_stage', True), ('result_report', False)]:
        target = root/(name+'.json')
        stages.append({'name': name, 'requires_gpu': needs_gpu, 'complete_manifest': str(target),
            'command': [sys.executable, '-u', str(script), str(Path(gpu0_lease.__file__).parent),
                str(gpu0_lease.LOCK_PATH), str(target)]})
    monkeypatch.setattr(workflow, 'workflow_stages', lambda *_: stages)
    checks = []
    def gpu_free():
        assert gpu0_lease.try_acquire('availability_checked_under_lock') is None
        checks.append(True)
        return True, {'uuid': 'synthetic_gpu0_uuid', 'physical_index': 0}
    monkeypatch.setattr(workflow, 'gpu0_available', gpu_free)
    state = workflow.run(config, poll_seconds=.01)
    assert state['complete'] and len(checks) == 1
    assert json.loads((root/'gpu_stage.json').read_text())['lease_was_free'] is False
    assert json.loads((root/'result_report.json').read_text())['lease_was_free'] is True
    free = gpu0_lease.try_acquire('after_workflow'); assert free is not None; free.release()


def test_workflow_failed_child_releases_shared_lease(tmp_path, monkeypatch):
    script = tmp_path/'failed.py'; script.write_text('raise SystemExit(3)')
    stage = {'name': 'gpu', 'command': [sys.executable, '-u', str(script)], 'complete_manifest': str(tmp_path/'done.json')}
    _, config = setup_workflow(tmp_path, monkeypatch, stages=[stage])
    monkeypatch.setattr(workflow, 'gpu0_available', lambda: (True, {'uuid': 'synthetic_gpu0_uuid', 'physical_index': 0}))
    state = workflow.run(config, poll_seconds=.01)
    assert state['status'] == 'failed' and not state['complete']
    free = gpu0_lease.try_acquire('after_failed_child'); assert free is not None; free.release()
