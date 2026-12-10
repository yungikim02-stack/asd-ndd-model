"""Stage verified SEA-AD mirrors on NVMe and safely resume the same QC plan.

No original count file, capture boundary, QC threshold, or completed shard is
changed. SIGTERM is sent only to the exact previous coordinator; its executor
waits for running captures before releasing its lock. Workers are never killed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from source_read_mirrors import copy_verified, identity, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def alive(pid):
    try:
        state = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()[0]
        return state not in {'Z', 'X', 'x'}
    except (OSError, ValueError, TypeError, IndexError):
        return False


def verify_coordinator(pid, script, *, proc_root=Path('/proc')):
    cmd = (Path(proc_root)/str(int(pid))/'cmdline').read_bytes().split(b'\0')
    script = str(Path(script).resolve()).encode()
    if script not in cmd or b'--run' not in cmd:
        raise ValueError('refusing to signal a process that is not this H5AD QC coordinator')
    return [part.decode() for part in cmd if part]


def accelerate(root=ROOT, *, plan_path=None, source_ids=('sea_ad_dlpfc', 'sea_ad_mtg'),
               cache_dir=Path('/tmp/ASD_NDD_v0_read_cache'), coordinator_pid=217894):
    root = Path(root).resolve(); plan_path = Path(plan_path or root/'staging/h5ad_qc_jobs/jobplan.json').resolve()
    plan = json.loads(plan_path.read_text()); cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not source_ids or len(set(source_ids)) != len(source_ids): raise ValueError('unique source IDs required')
    if any(sid not in plan['sources'] for sid in source_ids): raise ValueError('source is outside the immutable QC plan')
    status_path = root/'reports/h5ad_NVMe_acceleration_status_20261127.json'
    manifest_path = root/'metadata/h5ad_read_mirrors_20261127.json'
    lock_path = root/'reports/h5ad_NVMe_acceleration_20261127.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True); lock = lock_path.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {'schema_version': 1, 'status': 'starting', 'pid': os.getpid(),
        'started_UTC': datetime.now(timezone.utc).isoformat(), 'GPU_used': False,
        'coordinator_to_resume': coordinator_pid, 'jobplan': str(plan_path),
        'jobplan_sha256': sha256(plan_path), 'cache_dir': str(cache_dir),
        'source_ids': list(source_ids), 'complete': False,
        'canonical_inputs_and_QC_modified': False, 'entries': []}
    last_log = 0.
    def progress(updates):
        nonlocal last_log
        state.update(updates); state['heartbeat_UTC'] = datetime.now(timezone.utc).isoformat()
        write_json(status_path, state)
        if time.monotonic() - last_log >= 30.:
            last_log = time.monotonic(); print(json.dumps(updates), flush=True)
    try:
        progress({'status': 'staging_verified_read_mirrors'})
        for sid in source_ids:
            source = plan['sources'][sid]
            target = cache_dir/f'{sid}.h5ad'
            entry = copy_verified(source['spec']['path'], target,
                expected_source_stat=source['source_stat'], progress=progress)
            entry['source_id'] = sid; state['entries'].append(entry)
            progress({'status': 'source_mirror_verified', 'last_verified_source': sid})
        if sha256(plan_path) != state['jobplan_sha256']:
            raise RuntimeError('immutable QC plan changed while mirrors were staged')
        from parallel_h5ad_qc import _verify_plan
        _verify_plan(plan)
        manifest = {'schema_version': 1, 'complete': True, 'entries': state['entries'],
            'jobplan': str(plan_path), 'jobplan_sha256': state['jobplan_sha256'],
            'created_UTC': datetime.now(timezone.utc).isoformat(),
            'changes_QC_or_canonical_provenance': False,
            'purpose': 'readonly byte-identical NVMe physical read cache; same row ordering and count bytes'}
        write_json(manifest_path, manifest)
        progress({'status': 'waiting_for_capture_boundary', 'mirror_manifest': str(manifest_path),
            'mirror_manifest_sha256': sha256(manifest_path)})
        qc_status = root/'reports/h5ad_qc_status_20261126.json'
        old = json.loads(qc_status.read_text())
        # If another controlled restart has already occurred, do not terminate
        # that new coordinator or silently start a concurrent writer.
        if int(old['pid']) != int(coordinator_pid):
            raise RuntimeError('H5AD coordinator changed; verified mirrors are ready but restart needs review')
        if alive(coordinator_pid):
            old_command = verify_coordinator(coordinator_pid, root/'scripts/parallel_h5ad_qc.py')
            state['previous_coordinator_command'] = old_command
            write_json(root/'reports/h5ad_qc_status_before_NVMe_20261127.json', old)
            os.kill(int(coordinator_pid), signal.SIGTERM)
            state['coordinator_SIGTERM_sent_UTC'] = datetime.now(timezone.utc).isoformat()
        deadline = time.monotonic() + 7200.
        while alive(coordinator_pid):
            if time.monotonic() > deadline: raise TimeoutError('old coordinator did not finish its active captures within two hours')
            progress({'status': 'waiting_for_capture_boundary'})
            time.sleep(5.)
        stopped = json.loads(qc_status.read_text())
        remaining_workers = [pid for pid in stopped.get('worker_pids', []) if alive(pid)]
        if remaining_workers: raise RuntimeError(f'old capture workers are still alive: {remaining_workers}')
        write_json(root/'reports/h5ad_qc_status_after_NVMe_stop_20261127.json', stopped)
        command = [sys.executable, '-u', str(root/'scripts/parallel_h5ad_qc.py'),
            '--run', '--plan', str(plan_path), '--workers', '2', '--read-mirrors', str(manifest_path)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
            MKL_NUM_THREADS='2', NUMBA_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        logfile = root/'logs/h5ad_parallel_qc_NVMe_20261127.log'
        with logfile.open('a') as log:
            process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launch = {'pid': process.pid, 'command': command, 'log': str(logfile),
            'started_UTC': datetime.now(timezone.utc).isoformat(), 'same_immutable_jobplan': True,
            'completed_shards_reused': True, 'GPU_used': False, 'mirror_manifest': str(manifest_path)}
        write_json(root/'reports/h5ad_parallel_qc_NVMe_launch_20261127.json', launch)
        # Check the child has entered its own validated runner before declaring
        # the acceleration setup complete. It may still hash SSD files once.
        for _ in range(30):
            if process.poll() is not None: raise RuntimeError(f'new H5AD coordinator exited: {process.returncode}')
            current = json.loads(qc_status.read_text())
            if current.get('pid') == process.pid and current.get('read_mirrors'):
                break
            time.sleep(1.)
        else: raise RuntimeError('new H5AD coordinator did not publish validated mirror provenance')
        state['resumed_coordinator'] = launch
        progress({'status': 'complete', 'complete': True})
        return state
    except BaseException as error:
        progress({'status': 'failed', 'complete': False, 'error': f'{type(error).__name__}: {error}'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/ASD_NDD_v0_read_cache'))
    parser.add_argument('--source-id', action='append')
    parser.add_argument('--coordinator-pid', type=int, default=217894)
    args = parser.parse_args()
    result = accelerate(args.root, plan_path=args.plan,
        source_ids=args.source_id or ('sea_ad_dlpfc', 'sea_ad_mtg'), cache_dir=args.cache_dir,
        coordinator_pid=args.coordinator_pid)
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
