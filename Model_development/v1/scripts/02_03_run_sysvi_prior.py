#!/usr/bin/env python3
"""Queue the paired ASD-core SysVI/v1 experiment after existing model jobs.

The supervisor imports no tensor library and reserves no GPU while waiting.
It requires completed predecessor training AND reporting, then acquires the
same inherited GPU0 lease as the existing workflows. All new writes stay in
the named experiment; completed E1 priors are read-only inputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = 'sysvi_prior_gnn_ablation_20261201'
CODE = ['scripts/02_03_run_sysvi_prior.py', 'scripts/06_02_sysvi_prior_workflow.py',
        'src/sysvi_prior/model.py', 'src/sysvi_prior/__init__.py']


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def optional(path):
    try:
        value = read(path)
        return value if isinstance(value, dict) else None
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def local(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def settings(path, root=ROOT):
    value = read(path)
    fixed = {'name': NAME, 'expected_shape': [73340, 30031], 'expected_donors': 96,
             'input_mode': 'expression_plus_projected_sysvi', 'sysvi_dim': 30,
             'sysvi_projector_dim': 128, 'projection_fusion': 'sum_sqrt2',
             'E2_input_dim': 128, 'prior_gene_dim': 128, 'physical_gpu': 0,
             'reuse_external_only_E1': True, 'new_E1_training': False,
             'source_E1_updates': 1000, 'same_original_donor_split': True,
             'diagnosis_policy': 'original_donor_split_priority',
             'class_labels': ['Control', 'ASD', 'Dup15q'],
             'seeds': [20261126, 20261127, 20261128], 'primary_seed': 20261126,
             'max_updates': 2580, 'validation_every': 258, 'patience': 11,
             'stop_early': False, 'wait_for_existing_v1_repetitions': True}
    for key, expected in fixed.items():
        if value.get(key) != expected:
            raise ValueError(f'Fixed paired SysVI/projector protocol changed: {key}')
    if set(value.get('source_priors', {})) != {'gnn_on', 'gnn_off'}:
        raise ValueError('Exactly the existing GNN-on and GNN-off priors are required')
    root = Path(root).resolve()
    for key in ['output', 'report', 'logs']:
        target = local(root, value[key]).resolve()
        if not target.is_relative_to(root) or NAME not in target.parts:
            raise ValueError('All new results must remain in the separate named v1 experiment')
    if value.get('poll_seconds', 30) < 1 or value.get('poll_seconds', 30) > 60:
        raise ValueError('Queue polling must remain between 1 and 60 seconds')
    return value


def record_check(checks, label, path, predicate):
    value = optional(path)
    passed = value is not None and bool(predicate(value))
    facts = {'check': label, 'path': str(path), 'passed': passed}
    if value is not None:
        facts.update({k: value[k] for k in ['stage', 'status', 'complete', 'error'] if k in value})
    checks.append(facts)
    return value if passed else None


def predecessor_checks(value):
    checks = []
    v3 = Path(value['predecessor_v3_root'])
    report = v3 / 'reports/no_gnn_prior_20261201'
    output = v3 / 'results/no_gnn_prior_20261201'
    record_check(checks, 'v3 worker and reporting complete', report / 'status.json',
                 lambda x: x.get('complete') is True and x.get('status') == x.get('stage') == 'complete')
    record_check(checks, 'v3 detached supervisor completed successfully', report / 'supervisor_status.json',
                 lambda x: x.get('complete') is True and x.get('stage') == 'complete')
    manifest = record_check(checks, 'v3 three new E2 fits completed', output / 'training_manifest.json',
                 lambda x: x.get('complete') is True and x.get('runs_completed') == 3
                 and x.get('arms') == ['no_gnn'] and x.get('seeds') == value['seeds'])
    for seed in value['seeds']:
        record_check(checks, f'v3 seed {seed} completed and bound',
                     output / f'no_gnn/seed_{seed}/run_manifest.json',
                     lambda x: manifest is not None and x.get('complete') is True
                     and x.get('updates_completed') == 2580
                     and x.get('execution_binding') == manifest.get('execution_binding'))
    record_check(checks, 'v3 comparison complete', report / 'comparison_status.json',
                 lambda x: x.get('complete') is True and x.get('stage') == 'complete')
    final = record_check(checks, 'v3 full final verification and report complete', report / 'final_verification.json',
                 lambda x: x.get('complete') is True and x.get('new_training_runs') == 3
                 and x.get('reused_v1_runs') == 3 and x.get('all_cells') == 20610023
                 and x.get('all_genes') == 78414 and x.get('geometry_complete') is True
                 and x.get('all_report_links_valid') is True)
    if final is not None and 'report_sha256' in final:
        path = report / 'report.md'
        checks.append({'check': 'v3 final report checksum', 'path': str(path),
                       'passed': path.is_file() and sha(path) == final['report_sha256']})
    # This repetition grid was already queued before the user's new request.
    # Waiting for it explicitly prevents the non-FIFO lease from jumping ahead.
    v1 = Path(value['predecessor_v1_repeat_root'])
    repeat_report = v1 / 'reports/disease_prior_20261201/additional_validation/02_graph_reproducibility'
    repeat_output = v1 / 'results/disease_prior_20261201/reproducibility'
    record_check(checks, 'previously queued v1 repetition worker/report complete', repeat_report / 'status.json',
                 lambda x: x.get('complete') is True and x.get('status') == x.get('stage') == 'complete')
    record_check(checks, 'previously queued v1 repetition supervisor complete', repeat_report / 'supervisor_status.json',
                 lambda x: x.get('stage') == 'complete')
    record_check(checks, 'v1 repetition 45-run grid complete', repeat_output / 'training_manifest.json',
                 lambda x: x.get('complete') is True and x.get('runs_completed') == 45
                 and x.get('new_E2_fits') == 36 and x.get('adopted_original_E2_fits') == 9)
    record_check(checks, 'v1 repetition aggregation and figures complete', repeat_report / 'summary.json',
                 lambda x: x.get('complete') is True and x.get('status') == 'complete'
                 and x.get('runs_total') == 45)
    return all(item['passed'] for item in checks), checks


def code_identity(root):
    return {name: sha(Path(root) / name) for name in CODE}


def readiness(root, value, config_path):
    report = local(root, value['report'])
    ready = optional(report / 'ready_to_run.json')
    if not ready or ready.get('complete') is not True or ready.get('tests_passed') is not True:
        return False, 'tested readiness marker is missing'
    try:
        if ready.get('config_sha256') != sha(config_path) or ready.get('code_sha256') != code_identity(root):
            return False, 'code/config changed after preflight and tests'
    except OSError:
        return False, 'a tested code/config file is missing'
    preflight = report / 'input_verification.json'
    if not preflight.exists() or ready.get('input_verification_sha256') != sha(preflight):
        return False, 'input verification changed'
    for path, expected in ready.get('predecessor_config_sha256', {}).items():
        if not Path(path).is_file() or sha(path) != expected:
            return False, 'a predecessor configuration changed since the queue was prepared'
    for path, expected in ready.get('reused_code_sha256', {}).items():
        if not Path(path).is_file() or sha(path) != expected:
            return False, 'reused v1/v0 model code changed after tests'
    for path, expected in ready.get('source_file_stats', {}).items():
        try:
            stat = Path(path).stat()
        except OSError:
            return False, 'a verified input file is missing'
        actual = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}
        if actual != expected:
            return False, 'a verified input file changed while queued'
    return True, 'ready'


def load_workflow(root):
    path = Path(root) / 'scripts/06_02_sysvi_prior_workflow.py'
    spec = importlib.util.spec_from_file_location('sysvi_prior_workflow', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_lease(value):
    path = Path(value['v0_root']) / 'scripts/06_01_gpu0_lease.py'
    spec = importlib.util.spec_from_file_location('sysvi_queue_shared_gpu0_lease', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def physical_gpu0_available():
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
                         text=True, capture_output=True, check=True)
    mapping = dict(line.strip().split(', ', 1) for line in gpu.stdout.splitlines() if line.strip())
    uuid = mapping['0']
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
                          text=True, capture_output=True, check=True)
    processes = [line.strip() for line in apps.stdout.splitlines() if line.strip().startswith(uuid + ',')]
    return not processes, {'physical_gpu': 0, 'uuid': uuid, 'compute_processes': processes}


def worker(root, config_path, lease_fd):
    value = settings(config_path, root)
    okay, reason = readiness(root, value, config_path)
    complete, checks = predecessor_checks(value)
    if not okay or not complete:
        raise RuntimeError(f'Worker cannot bypass tested readiness or predecessor completion: {reason}')
    lease_path = Path(value['v0_root']) / 'reports/physical_gpu0_execution.lock'
    if lease_fd is None or os.fstat(lease_fd).st_ino != lease_path.stat().st_ino:
        raise RuntimeError('Worker requires the inherited shared GPU0 lease FD')
    report = local(root, value['report'])
    state = {'complete': False, 'status': 'running', 'pid': os.getpid(), 'started_KST': now()}
    def progress(stage, **detail):
        state.update(stage=stage, detail=detail, updated_KST=now())
        save(report / 'status.json', state)
        print(json.dumps({'stage': stage, **detail, 'time_KST': now()}, default=str), flush=True)
    try:
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        progress('predecessors_verified', checks=checks)
        module = load_workflow(root)
        result = module.run(Path(root), value, device='cuda:0', progress=progress)
        if not isinstance(result, dict) or result.get('complete') is not True:
            raise RuntimeError('Workflow returned without completing both arms, all seeds and reporting')
        state.update(status='complete', complete=True, completed_KST=now())
        progress('complete', result=result)
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error))
        progress('failed')
        raise


def supervise(root, config_path):
    root = Path(root).resolve()
    value = settings(config_path, root)
    report, logs = (local(root, value[key]) for key in ['report', 'logs'])
    report.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = 0
    def emit(stage, *, overall=True, **detail):
        state = {'stage': stage, 'status': 'complete' if stage == 'complete' else 'queued',
                 'complete': stage == 'complete', 'supervisor_pid': os.getpid(),
                 'updated_KST': now(), 'session_detached': True, **detail}
        save(report / 'supervisor_status.json', state)
        if overall:
            save(report / 'status.json', state)
        print(json.dumps(state, ensure_ascii=False, default=str), flush=True)
    lease = None
    try:
        existing = optional(report / 'status.json')
        if existing and existing.get('complete') is True:
            emit('complete', already_complete=True)
            return
        while True:
            okay, reason = readiness(root, value, config_path)
            if not okay:
                emit('waiting_for_tested_readiness', reason=reason)
                time.sleep(value['poll_seconds'])
                continue
            complete, checks = predecessor_checks(value)
            if not complete:
                emit('waiting_for_predecessors', predecessor_checks=checks,
                     GPU_reserved=False, training_started=False)
                time.sleep(value['poll_seconds'])
                continue
            lease = load_lease(value).try_acquire(NAME)
            if lease is None:
                emit('waiting_for_GPU0', predecessor_checks=checks, reason='shared lease held')
                time.sleep(value['poll_seconds'])
                continue
            available, detail = physical_gpu0_available()
            if not available:
                lease.release(); lease = None
                emit('waiting_for_GPU0', reason='physical GPU0 has a compute process', GPU=detail)
                time.sleep(value['poll_seconds'])
                continue
            attempt += 1
            log = logs / f'worker_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root),
                       '--config', str(Path(config_path).resolve()), '--worker', '--lease-fd', str(lease.fileno())]
            try:
                with log.open('ab', buffering=0) as handle:
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle,
                        stderr=subprocess.STDOUT, cwd=root, close_fds=True, pass_fds=(lease.fileno(),),
                        env={**os.environ, 'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': '0',
                             **{key: str(value['torch_threads']) for key in
                                ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']}})
                    emit('worker_running', overall=False, child_pid=child.pid, attempt=attempt, log=str(log))
                    code = child.wait()
            finally:
                lease.release(); lease = None
            result = optional(report / 'status.json')
            if code == 0 and result and result.get('complete') is True:
                emit('complete', log=str(log), attempt=attempt)
                return
            if attempt >= value['maximum_worker_attempts']:
                emit('failed', overall=False, exit_code=code, log=str(log), retry_limit_reached=True)
                raise RuntimeError('Worker failed after bounded checkpoint-resume attempts')
            emit('retry_wait', overall=False, exit_code=code, log=str(log), attempt=attempt)
            time.sleep(value['poll_seconds'])
    finally:
        if lease is not None:
            lease.release()
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--plan', action='store_true')
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--detach', action='store_true')
    action.add_argument('--supervise', action='store_true')
    action.add_argument('--worker', action='store_true')
    parser.add_argument('--lease-fd', type=int)
    args = parser.parse_args()
    value = settings(args.config, args.root)
    if args.plan:
        complete, checks = predecessor_checks(value)
        print(json.dumps({'settings': value, 'predecessors_complete': complete, 'checks': checks,
                          'new_E2_fits': 6, 'new_E1_fits': 0, 'GPU_acquired': False}, ensure_ascii=False, indent=2))
    elif args.preflight:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        module = load_workflow(args.root)
        result = module.preflight(args.root, value)
        if not isinstance(result, dict) or result.get('complete') is not True:
            raise RuntimeError('Input preflight did not complete')
        save(local(args.root, value['report']) / 'input_verification.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    elif args.detach:
        logs = local(args.root, value['logs']); logs.mkdir(parents=True, exist_ok=True)
        path = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        with path.open('ab', buffering=0) as stream:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                '--root', str(args.root), '--config', str(args.config.resolve()), '--supervise'],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                cwd=args.root, start_new_session=True, close_fds=True,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'})
        record = {'pid': child.pid, 'log': str(path), 'started_KST': now(), 'session_detached': True,
                  'training_started': False, 'wait_for_predecessors': True}
        save(logs / 'launch.json', record)
        print(json.dumps(record, ensure_ascii=False, indent=2))
    elif args.supervise:
        supervise(args.root, args.config)
    else:
        worker(args.root, args.config, args.lease_fd)


if __name__ == '__main__':
    main()
