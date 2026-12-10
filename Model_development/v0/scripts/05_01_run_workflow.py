"""Detached v0 workflow: wait for the complete master, then use physical GPU0.

This process never modifies source data or terminates another GPU user's work.
Status, logs and stage outputs survive the interactive terminal closing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import gpu0_lease

HERE = Path(__file__).resolve().parents[1]
KST = ZoneInfo('Asia/Seoul')


def now():
    return datetime.now(KST).isoformat()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def master_ready(config):
    """A full merge and matching raw-count output are required before any GPU use."""
    manifest = read_json(config['master_manifest'])
    if not manifest or manifest.get('complete') is not True:
        return False, 'waiting_for_final_integration_manifest'
    if manifest.get('regression_test_bypass') is True or manifest.get('status') in {'blocked', 'failed', 'complete_regression_fixture'}:
        return False, 'integration_manifest_is_not_a_final_real_run'
    merge = manifest.get('merge', manifest)
    if merge.get('complete') is not True:
        return False, 'waiting_for_complete_count_merge'
    output = merge.get('output', manifest.get('output'))
    if not output or Path(output).resolve() != Path(config['master_h5ad']).resolve():
        return False, 'integration_output_path_mismatch'
    if merge.get('counts_location') != 'X' or merge.get('normalization') != 'none':
        return False, 'integration_is_not_raw_counts_in_X'
    if not Path(output).is_file():
        return False, 'final_master_file_missing'
    return True, 'complete'


def gpu0_available():
    """Resolve nvidia-smi physical index 0 to its UUID before masking CUDA."""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
            text=True, capture_output=True, check=True, timeout=20)
        devices = dict(line.strip().split(', ', 1) for line in result.stdout.splitlines() if line.strip())
        uuid = devices['0']
        jobs = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
            '--format=csv,noheader,nounits'], text=True, capture_output=True, check=True, timeout=20)
        active = []
        for line in jobs.stdout.splitlines():
            parts = [part.strip() for part in line.split(',')]
            if len(parts) == 3 and parts[0] == uuid:
                active.append({'pid': parts[1], 'memory_MiB': parts[2]})
        if active:
            return False, {'reason': 'physical_GPU0_has_active_compute_processes', 'uuid': uuid, 'processes': active}
        return True, {'uuid': uuid, 'physical_index': 0}
    except (OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
        return False, {'reason': 'physical_GPU0_not_ready', 'error': str(error)}


def workflow_stages(config_path, config):
    prior = HERE / 'assets/full_master_prior_20261126'
    prepared = HERE / 'results/prepared_20261126'
    disease = HERE / 'results/disease_20261126'
    python = str(Path(sys.executable).absolute())
    return [
        {'name': 'gene_prior', 'complete_manifest': str(prior / 'prior_manifest.json'),
         'command': [python, '-u', str(HERE / 'scripts/prepare_prior.py'), '--config', str(config_path),
             '--output', str(prior), '--device', 'cuda:0']},
        {'name': 'cell_readouts', 'complete_manifest': str(prepared / 'preparation_manifest.json'),
         'command': [python, '-u', str(HERE / 'scripts/data_preparation.py'),
             '--master', config['master_h5ad'], '--final-manifest', config['master_manifest'],
             '--gene-prior', str(prior / 'frozen_gene_prior.npz'), '--output', str(prepared),
             '--seed', str(config['primary_seed']), '--config', str(config_path), '--device', 'cuda:0']},
        {'name': 'disease_training', 'complete_manifest': str(disease / 'seed_summary.json'),
         'command': [python, '-u', str(HERE / 'scripts/train_model.py'), '--config', str(config_path),
             '--prepared', str(prepared / 'preparation_manifest.json'), '--output', str(disease),
             '--all-seeds', '--device', 'cuda:0']},
        {'name': 'result_report', 'requires_gpu': False,
         'complete_manifest': str(HERE / 'reports/full_master_20261126/report_manifest.json'),
         'command': [python, '-u', str(HERE / 'scripts/write_report.py'), '--config', str(config_path),
             '--results', str(disease), '--output', str(HERE / 'reports/full_master_20261126')]},
    ]


def _child_still_running(previous):
    child = previous.get('child_pid')
    if not child:
        return False
    try:
        parts = Path(f'/proc/{int(child)}/cmdline').read_bytes().split(b'\0')
        return str(HERE / 'scripts').encode() in b' '.join(parts)
    except (OSError, ValueError):
        return False


def run(config_path, *, once=False, poll_seconds=30):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    if config.get('model_name') != 'v0' or config.get('physical_gpu') != 0:
        raise ValueError('this workflow is authorized only for model v0 on physical GPU0')
    status_path = HERE / 'reports/workflow_status.json'
    lock_path = HERE / 'reports/workflow.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read_json(status_path) or {}
    if _child_still_running(previous):
        raise RuntimeError('a previous workflow child is still active; refusing a duplicate run')
    state = {'schema_version': 1, 'model_name': 'v0', 'pid': os.getpid(), 'started_at_KST': now(),
        'config': str(config_path), 'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'physical_gpu': 0, 'complete': False, 'stages': [],
        'ETA_file': str(HERE.parents[1] / 'Data/reports/ETA_20261126.md')}

    def record(status, **fields):
        state.update(fields, status=status, updated_at_KST=now())
        write_json(status_path, state)

    stages = workflow_stages(config_path, config)
    record('starting')
    while True:
        ready, reason = master_ready(config)
        if ready:
            break
        record('waiting_for_data', reason=reason)
        if once:
            return state
        time.sleep(poll_seconds)
    for stage in stages:
        # Each stage owns provenance validation and safe reuse. Never trust a
        # bare complete flag to reuse a cache from another master/configuration.
        if stage['name'] == 'cell_readouts':
            prepared = Path(stage['complete_manifest']).parent
            if prepared.exists() and not Path(stage['complete_manifest']).exists() and any(prepared.iterdir()):
                # A stopped encoding pass has no committed preparation manifest.
                # Keep its files, then rebuild this bounded, deterministic stage.
                saved = HERE / 'archive/interrupted_runs' / datetime.now(KST).strftime('%Y%m%dT%H%M%S.%f')
                saved.mkdir(parents=True)
                prepared.rename(saved / prepared.name)
                record('preserved_incomplete_readouts', preserved_at=str(saved / prepared.name))
        if not Path(stage['command'][2]).is_file():
            record('failed', stage=stage['name'], error='required stage script missing')
            return state
        lease = None
        device = {'uuid': '', 'physical_index': None}
        while stage.get('requires_gpu', True):
            lease = gpu0_lease.try_acquire(f'full_master:{stage["name"]}:pid{os.getpid()}')
            if lease is None:
                device = {'reason': 'physical_GPU0_execution_lease_held',
                    'lease_path': str(gpu0_lease.LOCK_PATH)}
            else:
                # Availability must be checked while holding the common lease.
                # A different user's unmanaged GPU process still makes us wait.
                try:
                    available, device = gpu0_available()
                except BaseException:
                    lease.release()
                    raise
                if available:
                    break
                lease.release(); lease = None
            record('waiting_for_GPU0', stage=stage['name'], gpu=device)
            if once:
                return state
            time.sleep(poll_seconds)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMBA_NUM_THREADS='2',
            PYTHONUNBUFFERED='1')
        logfile = HERE / 'logs' / f"{stage['name']}_gpu0_20261126.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        attempt = {'stage': stage['name'], 'started_at_KST': now(), 'command': stage['command'],
            'log': str(logfile), 'manifest': stage['complete_manifest'], 'gpu': device}
        state['stages'].append(attempt)
        try:
            with logfile.open('a') as log:
                child = subprocess.Popen(stage['command'], cwd=HERE, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(lease.fileno(),) if lease is not None else ())
                record('running', stage=stage['name'], child_pid=child.pid)
                while child.poll() is None:
                    time.sleep(poll_seconds)
                    record('running', stage=stage['name'], child_pid=child.pid)
                attempt.update(exit_code=child.returncode, finished_at_KST=now())
        finally:
            # A normal child has exited here. On a parent-side exception an
            # inherited active-child FD continues holding the lease safely.
            if lease is not None:
                lease.release()
        completion = read_json(stage['complete_manifest'])
        if child.returncode or not completion or completion.get('complete') is not True:
            record('failed', stage=stage['name'], child_pid=None,
                error='stage did not complete; inspect its log and manifest before restarting')
            return state
        attempt['status'] = 'complete'
        record('stage_complete', child_pid=None)
    record('complete', complete=True, finished_at_KST=now(), child_pid=None)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'configs/run_20261126.json')
    parser.add_argument('--once', action='store_true', help='Write one waiting status; do not sleep if blocked.')
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    if not 5 <= args.poll_seconds <= 60:
        parser.error('--poll-seconds must be between 5 and 60')
    try:
        result = run(args.config, once=args.once, poll_seconds=args.poll_seconds)
    except Exception as error:
        previous = read_json(HERE / 'reports/workflow_status.json') or {}
        if previous.get('pid') == os.getpid():
            previous.update(status='failed', complete=False, updated_at_KST=now(), error=repr(error))
            write_json(HERE / 'reports/workflow_status.json', previous)
        raise
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 1 if result['status'] == 'failed' else 0


if __name__ == '__main__':
    raise SystemExit(main())
