"""Retry missing Mathys inputs after a directory rename, preserving frozen QC.

The parent plan/status stay immutable until all failed jobs have valid terminal
results. A separate, one-source retry plan changes only its physical count path.
No global NAS alias, QC code, criteria, or previously completed shard is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'mathys2023_rosmap'
NORMAL = {'passed', 'excluded_insufficient_pre_doublet_cells',
          'excluded_insufficient_post_doublet_cells'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name+'.', suffix='.partial', delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
        name = stream.name
    os.replace(name, path)


def write_unchanged_or_new(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError(f'existing recovery artifact differs: {path}')
    else:
        write(path, value)


def pid_alive(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        state = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()[0]
        return state not in {'Z', 'X', 'x'}
    except (ValueError, TypeError, FileNotFoundError):
        return False


def check_old_coordinator(state):
    pids = [state.get('pid'), *state.get('worker_pids', [])]
    if any(pid_alive(pid) for pid in pids):
        raise RuntimeError('previous H5AD coordinator/worker is still alive')


def records_by_id(records):
    result = {}
    for record in records:
        identifier = record.get('library_id')
        if not identifier or identifier in result:
            raise ValueError('missing or duplicated library ID')
        result[identifier] = record
    return result


def aggregate(base, retry, parent_plan, retry_plan):
    """Replace exactly the failed IDs, keeping old successful records verbatim."""
    old = records_by_id(base['results'])
    jobs = {job['library_id']: job for job in parent_plan['jobs']}
    selected = {job['library_id']: job for job in retry_plan['jobs']}
    new = records_by_id(retry['results'])
    if set(old) != set(jobs) or set(new) != set(selected):
        raise ValueError('full baseline or retry library scope mismatch')
    if retry.get('status') != 'complete' or retry.get('completed_libraries') != len(selected):
        raise ValueError('retry is not complete')
    if retry.get('criteria') != parent_plan['criteria']:
        raise ValueError('retry QC criteria changed')
    source = retry_plan['sources'][SOURCE]
    expected_source = {**source['source_stat'], 'path': source['spec']['path'],
                       'matrix_key': source['spec']['matrix_key']}
    for identifier, result in new.items():
        if old[identifier].get('status') != 'blocked_processing_error':
            raise ValueError('retry would replace a previously valid result')
        if result.get('status') not in NORMAL:
            raise ValueError('retry still contains unresolved results')
        if result.get('criteria') != parent_plan['criteria']:
            raise ValueError('one retry result has changed QC criteria')
        if result.get('source_stats') != {SOURCE: expected_source}:
            raise ValueError('retry result has unexpected source identity')
        if result.get('input_cells') != selected[identifier]['input_rows']:
            raise ValueError('retry input row count changed')
        if result.get('source_rows') != {SOURCE: selected[identifier]['input_rows']}:
            raise ValueError('retry source row accounting changed')
    if any(record.get('status') not in NORMAL for key, record in old.items() if key not in selected):
        raise ValueError('baseline has unresolved jobs outside the retry scope')
    answer = deepcopy(base)
    answer['results'] = [deepcopy(new.get(record['library_id'], record)) for record in base['results']]
    answer.update(status='complete', completed_libraries=len(jobs), planned_libraries=len(jobs),
                  pending_libraries=0, input_cells=sum(r.get('input_cells', 0) for r in answer['results']),
                  kept_cells=sum(r.get('kept_cells', 0) for r in answer['results']),
                  failed_libraries=sum(r['status'] != 'passed' for r in answer['results']),
                  blocked_sources=[], last_library=deepcopy(retry.get('last_library') or retry['results'][-1]),
                  worker_pids=retry.get('worker_pids', []),
                  elapsed_seconds=base.get('elapsed_seconds', 0)+retry.get('elapsed_seconds', 0))
    # Never embed the old blocked records under a historical nested dict: the
    # finalizer deliberately checks every nested status, including last_library.
    answer.pop('error', None)
    return answer


def prepare(root, replacement, directory):
    root, replacement, directory = Path(root).resolve(), Path(replacement).resolve(), Path(directory)
    parent_path = root/'staging/h5ad_qc_jobs/jobplan.json'
    canonical = root/'reports/h5ad_qc_status_20261126.json'
    parent = read(parent_path)
    baseline_bytes = canonical.read_bytes()
    baseline_digest = hashlib.sha256(baseline_bytes).hexdigest()
    base = json.loads(baseline_bytes)
    check_old_coordinator(base)
    signature = parent['signature']
    for path, digest in [(signature['manifest_path'], signature['manifest_sha256']),
                         (signature['reference_path'], signature['reference_sha256']),
                         *signature.get('QC_code_sha256', {}).items()]:
        if sha(path) != digest:
            raise ValueError('frozen parent input/reference/QC digest changed')
    old = records_by_id(base['results'])
    job_map = {job['library_id']: job for job in parent['jobs']}
    if set(old) != set(job_map) or base.get('criteria') != parent['criteria']:
        raise ValueError('baseline status does not cover the immutable parent plan')
    failed = {key for key, value in old.items() if value.get('status') not in NORMAL}
    if not failed:
        raise ValueError('no unresolved jobs to recover')
    for key in failed:
        result = old[key]
        if result.get('status') != 'blocked_processing_error' or 'FileNotFoundError' not in result.get('error', ''):
            raise ValueError('scope includes an error other than a missing source path')
        if {member['source_id'] for member in job_map[key]['members']} != {SOURCE}:
            raise ValueError('scope includes another source')
        if (Path(job_map[key]['output'])/'summary.json').exists():
            # A completed prior retry is allowed, but the unchanged QC worker
            # must validate its source_stats/criteria before reuse.
            summary = read(Path(job_map[key]['output'])/'summary.json')
            if summary.get('status') not in NORMAL:
                raise ValueError('retry output has an unresolved saved summary')
    source = deepcopy(parent['sources'][SOURCE])
    stat = replacement.stat()
    if {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns} != source['source_stat']:
        raise ValueError('replacement size/mtime differs from frozen source')
    import h5py
    with h5py.File(replacement, 'r') as handle:
        node = handle[source['spec']['matrix_key']]
        shape = [int(n) for n in (node.shape if isinstance(node, h5py.Dataset) else node.attrs['shape'])]
    expected_shape = [source['spec']['expected_cells'], source['spec']['expected_genes']]
    if shape != expected_shape:
        raise ValueError('replacement matrix shape differs from frozen source')
    snapshot = directory/'base_status_before_recovery.json'
    write_unchanged_or_new(snapshot, base)
    source['spec']['path'] = str(replacement)
    manifest = directory/'relocated_mathys_source.json'
    write_unchanged_or_new(manifest, {'schema_version': 1, 'purpose': 'physical path relocation only',
        'parent_manifest': signature['manifest_path'], 'parent_manifest_sha256': signature['manifest_sha256'],
        'old_path': parent['sources'][SOURCE]['spec']['path'], 'sources': [source['spec']],
        'QC_criteria_changed': False, 'source_metadata_shape': shape,
        'identity_evidence': 'size, mtime and shape; not a historical whole-file SHA256 comparison'})
    derived = deepcopy(parent)
    derived['signature']['manifest_path'] = str(manifest.resolve())
    derived['signature']['manifest_sha256'] = sha(manifest)
    derived['sources'] = {SOURCE: source}
    derived['jobs'] = [deepcopy(job) for job in parent['jobs'] if job['library_id'] in failed]
    derived.update(planned_libraries=len(failed), planned_input_rows=sum(j['input_rows'] for j in derived['jobs']),
                   source_metadata_rows=source['metadata_rows'], blocked_sources=[])
    derived['recovery_parent'] = {'plan_path': str(parent_path), 'plan_sha256': sha(parent_path),
        'baseline_snapshot': str(snapshot), 'baseline_snapshot_sha256': sha(snapshot),
        'canonical_status_sha256_before_retry': baseline_digest, 'preserved_libraries': len(old)-len(failed)}
    if sha(canonical) != baseline_digest:
        raise ValueError('canonical status changed during recovery preparation')
    retry_path = directory/'retry_jobplan.json'
    write_unchanged_or_new(retry_path, derived)
    return parent, base, derived, retry_path


def verify_retry_shards(retry, retry_plan):
    import h5py
    jobs = {job['library_id']: job for job in retry_plan['jobs']}
    for result in retry['results']:
        path = Path(jobs[result['library_id']]['output'])
        saved = read(path/'summary.json')
        for key in ['library_id', 'status', 'criteria', 'source_stats', 'input_cells', 'kept_cells', 'source_rows']:
            if saved.get(key) != result.get(key):
                raise ValueError('retry status and saved QC summary disagree')
        if result['status'] == 'passed':
            with h5py.File(path/'singlets.h5ad', 'r') as handle:
                x = handle['X']
                rows = int(x.shape[0] if isinstance(x, h5py.Dataset) else x.attrs['shape'][0])
            if rows != result['kept_cells'] or rows < 1:
                raise ValueError('retry shard has invalid kept-cell accounting')


def run_existing_plan(path, workers, status):
    from parallel_h5ad_qc import run_plan
    return run_plan(path, workers=workers, status_path=status)


def execute(root, replacement, *, run=False, workers=2):
    root = Path(root).resolve()
    staging = root/'staging/mathys_path_recovery_20261129'
    reports = root/'reports/mathys_path_recovery_20261129'
    reports.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    with (reports/'recovery.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = {'started_UTC': datetime.now(timezone.utc).isoformat(), 'status': 'preparing',
                  'canonical_status_changed': False, 'QC_criteria_changed': False, 'GPU_used': False}
        try:
            parent, base, derived, retry_path = prepare(root, replacement, staging)
            report.update(status='prepared', retry_plan=str(retry_path), retry_plan_sha256=sha(retry_path),
                          retry_libraries=len(derived['jobs']), retry_input_cells=derived['planned_input_rows'],
                          preserved_libraries=len(parent['jobs'])-len(derived['jobs']),
                          canonical_status=str(root/'reports/h5ad_qc_status_20261126.json'),
                          parent_plan_sha256=sha(root/'staging/h5ad_qc_jobs/jobplan.json'),
                          source_replacement=str(Path(replacement).resolve()),
                          baseline_snapshot=str(staging/'base_status_before_recovery.json'))
            write(reports/'recovery_status.json', report)
            if not run:
                return report
            report.update(status='running', pid=os.getpid(), workers=workers,
                          retry_status=str(reports/'retry_qc_status.json'))
            write(reports/'recovery_status.json', report)
            retry = run_existing_plan(retry_path, workers, reports/'retry_qc_status.json')
            combined = aggregate(base, retry, parent, derived)
            verify_retry_shards(retry, derived)
            # Existing QC has released this lock. Reacquire for publication so
            # a second H5AD coordinator cannot race the final status replacement.
            with (root/'reports/h5ad_parallel_coordinator.lock').open('a') as publication_lock:
                fcntl.flock(publication_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                canonical = root/'reports/h5ad_qc_status_20261126.json'
                if sha(canonical) != derived['recovery_parent']['canonical_status_sha256_before_retry']:
                    raise ValueError('canonical status changed during scoped recovery')
                check_old_coordinator(base)
                combined['recovery'] = {'status': 'complete', 'retry_plan': str(retry_path),
                    'retry_status': str(reports/'retry_qc_status.json'), 'retry_status_sha256': sha(reports/'retry_qc_status.json'),
                    'baseline_snapshot': report['baseline_snapshot'],
                    'preserved_libraries': report['preserved_libraries'], 'retried_libraries': report['retry_libraries'],
                    'replacement_path': report['source_replacement'], 'QC_criteria_changed': False}
                import pandas as pd
                tsv = canonical.with_suffix('.libraries.tsv')
                temporary_tsv = tsv.with_name(tsv.name+'.recovery.partial')
                pd.DataFrame(combined['results']).to_csv(temporary_tsv, sep='\t', index=False)
                with temporary_tsv.open('rb') as stream:
                    os.fsync(stream.fileno())
                os.replace(temporary_tsv, tsv)
                write(canonical, combined)
                report['canonical_status_changed'] = True
            report.update(status='complete', canonical_status_changed=True,
                          canonical_status_sha256=sha(canonical), completed_UTC=datetime.now(timezone.utc).isoformat(),
                          full_status_counts=dict(Counter(r['status'] for r in combined['results'])))
            write(reports/'recovery_status.json', report)
            return report
        except Exception as error:
            report.update(status='failed', error=f'{type(error).__name__}: {error}')
            write(reports/'recovery_status.json', report)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--replacement', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    args = parser.parse_args(argv)
    print(json.dumps(execute(args.root, args.replacement, run=args.run, workers=args.workers), ensure_ascii=False))


if __name__ == '__main__':
    main()
