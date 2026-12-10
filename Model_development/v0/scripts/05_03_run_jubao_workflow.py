"""Run both approved clinical contrastive modes after real atlas inputs arrive.

The acquisition and original broad-brain QC jobs are independent processes.
This supervisor waits for all selected physical captures and genuine per-cell
clinical metadata. It never substitutes a pool for a person or an activation
label for a diagnosis, and it only uses physical GPU0.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run_workflow import gpu0_available, now, read_json, write_json

HERE = Path(__file__).resolve().parents[1]
EXPERIMENT = 'jubao_diagnosis_20261127'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clinical_inputs_ready(config):
    """Check all captures before the expensive count/pretraining stages."""
    source = read_json(config['capture_input_manifest'])
    blockers = []
    if not source or source.get('complete') is not True:
        blockers.append('all_physical_capture_downloads_and_integrity_checks_pending')
    libraries = (source or {}).get('libraries', [])
    expected = set(config['expected_capture_ids'])
    observed = [str(row.get('library_id', '')) for row in libraries]
    if len(observed) != len(set(observed)):
        blockers.append('duplicate_physical_capture_ids')
    if set(observed) != expected:
        blockers.append('requested_capture_scope_incomplete_or_mismatched')
    missing_metadata = []
    missing_counts = []
    unverified_times = []
    for row in libraries:
        if row.get('time_assignment_verified') is not True:
            unverified_times.append(row.get('library_id'))
        if (not row.get('count_h5_path') or not Path(row['count_h5_path']).is_file()
                or row.get('capture_identity_verified') is not True):
            missing_counts.append(row.get('library_id'))
        metadata = row.get('cell_metadata_path')
        donor_flags = [row[key] for key in ('donor_assignments_verified', 'cell_metadata_donor_assignment_verified') if key in row]
        type_flags = [row[key] for key in ('author_cell_types_verified', 'cell_metadata_author_annotation_verified') if key in row]
        if (not metadata or not Path(metadata).is_file()
                or not donor_flags or not all(value is True for value in donor_flags)
                or not type_flags or not all(value is True for value in type_flags)):
            missing_metadata.append(row.get('library_id'))
    if missing_counts:
        blockers.append('verified_RNA_count_files_pending')
    if unverified_times:
        blockers.append('capture_time_labels_unverified_or_conflicting')
    if missing_metadata or not libraries:
        blockers.append('verified_barcode_to_donor_diagnosis_and_author_cell_type_map_pending')
    return not blockers, {
        'blockers': blockers,
        'expected_captures': len(expected),
        'available_captures': len(libraries),
        'metadata_pending_captures': missing_metadata,
        'count_files_pending_captures': missing_counts,
        'time_label_pending_captures': unverified_times,
        'clinical_metadata_notice': 'Pool membership is not a barcode-to-person assignment.',
    }


def stages(config_path, config):
    python = str(Path(sys.executable).absolute())
    qc_python = config.get('qc_python', python)
    prepared = Path(config['prepared_dir'])
    prior = Path(config['prior_dir'])
    results = Path(config['results_dir'])
    dataset = Path(config['master_manifest'])
    return [
        {'name': 'atlas_count_QC_and_fixed_split', 'requires_gpu': False,
         'manifest': str(dataset),
         'command': [qc_python, '-u', str(HERE / 'scripts/jubao_preparation.py'), 'counts',
                     '--input-manifest', config['capture_input_manifest'],
                     '--config', str(config_path), '--output', str(dataset.parent),
                     '--seed', str(config['split_seed']), '--unit-type', 'donor']},
        {'name': 'shared_frozen_gene_prior', 'requires_gpu': True,
         'manifest': str(prior / 'prior_manifest.json'),
         'command': [python, '-u', str(HERE / 'scripts/prepare_prior.py'),
                     '--config', str(config_path), '--output', str(prior), '--device', 'cuda:0']},
        {'name': 'shared_all_cell_readouts', 'requires_gpu': True,
         'manifest': str(prepared / 'preparation_manifest.json'),
         'command': [python, '-u', str(HERE / 'scripts/jubao_preparation.py'), 'readouts',
                     '--dataset-manifest', str(dataset), '--prior', str(prior / 'frozen_gene_prior.npz'),
                     '--config', str(config_path), '--output', str(prepared), '--device', 'cuda:0']},
        {'name': 'both_clinical_modes_and_frozen_probes', 'requires_gpu': True,
         'manifest': str(results / 'comparison_summary.json'),
         'command': [python, '-u', str(HERE / 'scripts/jubao_diagnosis.py'),
                     '--config', str(config_path), '--prepared', str(prepared / 'preparation_manifest.json'),
                     '--output', str(results), '--mode', 'both', '--all-seeds', '--device', 'cuda:0']},
    ]


def validate_config(config):
    if config.get('model_name') != 'v0' or config.get('physical_gpu') != 0:
        raise ValueError('Only existing v0 on physical GPU0 is authorized.')
    if config.get('target_authorized') is not True or config.get('task') != 'SCZ_vs_control_all_times':
        raise ValueError('The clinical target must be explicitly authorized.')
    if config.get('contrastive_modes') != ['same_time', 'pooled_time']:
        raise ValueError('This workflow must retain both requested contrastive modes.')
    expected = config.get('expected_capture_ids', [])
    if not expected or len(expected) != len(set(expected)):
        raise ValueError('The complete selected physical capture list must be frozen.')
    if config.get('max_updates') != 2000 or config.get('stop_early') is not False:
        raise ValueError('The two modes must receive the same 2000 optimizer updates.')


def download_eta(config):
    """Network-only estimate; missing clinical metadata has no knowable ETA."""
    download = read_json(config['download_status']) or {}
    assets = download.get('assets', {})
    if isinstance(assets, dict):
        records = list(assets.values())
    elif isinstance(assets, list):
        records = assets
    else:
        records = []
    rates = [float(row.get('current_rate_bytes_s', 0) or row.get('bytes_per_second', 0)
                   or row.get('speed_Bps', 0) or 0)
             for row in records if row.get('status') == 'downloading']
    size_path = Path(config['capture_input_manifest']).parents[1] / 'metadata/remote_asset_sizes_20261127.json'
    sizes = read_json(size_path) or {}
    total = sizes.get('known_total_bytes') if sizes.get('failures') == 0 else None
    downloaded = download.get('downloaded_bytes', 0)
    rate = sum(rates)
    remaining_seconds = max(0, total - downloaded) / rate if total is not None and rate > 0 else None
    return {'completed_archives': download.get('complete_assets', 0),
            'planned_archives': download.get('planned_assets', len(config['expected_capture_ids'])),
            'downloaded_bytes': downloaded, 'verified_scope_total_bytes': total,
            'current_reported_bytes_per_second': rate,
            'network_only_remaining_seconds_at_reported_rate': remaining_seconds,
            'network_only_finish_KST_at_reported_rate':
                (datetime.fromisoformat(now()) + timedelta(seconds=remaining_seconds)).isoformat()
                if remaining_seconds is not None else None,
            'network_estimate_caveat': 'Throughput extrapolation only; excludes verification, QC, metadata acquisition and model training.',
            'download_status_file': config['download_status'],
            'training_ETA': None,
            'training_ETA_reason': 'Cannot estimate until verified per-cell clinical metadata and the full count input are available.'}


def run(config_path, *, once=False, poll_seconds=30):
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    validate_config(config)
    report_dir = Path(config['report_dir'])
    report_dir.mkdir(parents=True, exist_ok=True)
    lock = (report_dir / 'workflow.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = report_dir / 'workflow_status.json'
    previous = read_json(status_path) or {}
    child_pid = previous.get('child_pid')
    if child_pid:
        try:
            cmd = Path(f'/proc/{int(child_pid)}/cmdline').read_bytes()
            if str(HERE / 'scripts').encode() in cmd:
                raise RuntimeError('A previous workflow child is still running; refusing a duplicate.')
        except (FileNotFoundError, ProcessLookupError):
            pass
    digest = sha(config_path)
    state = {'schema_version': 1, 'experiment': EXPERIMENT, 'model_name': 'v0',
             'pid': os.getpid(), 'started_at_KST': now(), 'complete': False,
             'config': str(config_path), 'config_sha256': digest,
             'physical_gpu': 0, 'stages': []}

    def record(status, **updates):
        state.update(updates, status=status, updated_at_KST=now())
        state['ETA'] = download_eta(config)
        write_json(status_path, state)
        eta = report_dir / 'ETA.md'
        network = state['ETA'].get('network_only_finish_KST_at_reported_rate')
        network_text = (f'현재 속도를 유지할 때 원자료 다운로드만의 예상 완료: **{network}**. '
                        '네트워크 속도에 따른 잠정값이며 무결성 검사·QC·metadata 확보·학습 시간은 포함하지 않는다.\n\n') if network else ''
        training_text = ('학습·평가 완료. 결과 비교 보고서: '
                         f"`{Path(config['results_dir']) / 'report.md'}`.\n\n") if status == 'complete' else (
            '학습 완료 ETA: 아직 산출할 수 없음. 전체 RNA 입력과 실제 세포별 donor·진단·유형 '
            '정보 확보 후 단계별 처리 속도로 다시 계산한다. 다운로드 완료 시각과 학습 완료 시각은 다르다.\n\n')
        eta.write_text(
            '# Jubao 임상 진단 A/B 실행 상태\n\n'
            f"갱신: {state['updated_at_KST']}\n\n"
            f"현재 상태: `{status}`. 원자료 다운로드·검증 완료 "
            f"{state['ETA']['completed_archives']}/{state['ETA']['planned_archives']}개.\n\n"
            + network_text + training_text +
            '원자료 다운로드와 기존 통합 데이터 QC는 이 감독 프로세스와 독립적으로 계속된다.\n'
        )

    record('starting')
    while True:
        if sha(config_path) != digest:
            raise RuntimeError('Configuration changed during supervision; restart explicitly with the reviewed configuration.')
        ready, readiness = clinical_inputs_ready(config)
        if ready:
            break
        record('waiting_for_clinical_atlas_inputs', readiness=readiness, child_pid=None)
        if once:
            return state
        time.sleep(poll_seconds)

    for stage in stages(config_path, config):
        # Each stage verifies its source identities and artifact hashes before
        # reusing a completed cache. Reinvoke that validator even if a previous
        # supervisor recorded completion: unchanged JSON cannot prove unchanged
        # counts, readouts, checkpoints, reports or exported embeddings.
        path = Path(stage['manifest'])
        while stage['requires_gpu']:
            available, device = gpu0_available()
            if available:
                break
            record('waiting_for_GPU0', stage=stage['name'], gpu=device)
            if once:
                return state
            time.sleep(poll_seconds)
        device = device if stage['requires_gpu'] else {'uuid': '', 'physical_index': None}
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   NUMBA_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        log_path = HERE / 'logs' / EXPERIMENT / f"{stage['name']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        attempt = {'name': stage['name'], 'started_at_KST': now(), 'command': stage['command'],
                   'log': str(log_path), 'manifest': stage['manifest']}
        state['stages'].append(attempt)
        with log_path.open('a') as log:
            child = subprocess.Popen(stage['command'], cwd=HERE, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            record('running', stage=stage['name'], child_pid=child.pid, gpu=device)
            while child.poll() is None:
                time.sleep(poll_seconds)
                record('running', stage=stage['name'], child_pid=child.pid)
        completion = read_json(path) or {}
        attempt.update(exit_code=child.returncode, finished_at_KST=now())
        if child.returncode or completion.get('complete') is not True:
            record('failed', child_pid=None, stage=stage['name'],
                   error='Stage did not complete; inspect its log and manifest.')
            return state
        attempt.update(status='complete', manifest_sha256=sha(path))
        record('stage_complete', child_pid=None, stage=stage['name'])
    record('complete', complete=True, child_pid=None, finished_at_KST=now())
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / f'configs/{EXPERIMENT}.json')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=30)
    args = parser.parse_args()
    if not 5 <= args.poll_seconds <= 60:
        parser.error('--poll-seconds must be between5 and60')
    try:
        result = run(args.config, once=args.once, poll_seconds=args.poll_seconds)
    except Exception as error:
        config = read_json(args.config) or {}
        if config.get('report_dir'):
            path = Path(config['report_dir']) / 'workflow_status.json'
            previous = read_json(path) or {}
            if previous.get('pid') == os.getpid():
                previous.update(status='failed', complete=False, updated_at_KST=now(), error=repr(error))
                write_json(path, previous)
        raise
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(result['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
