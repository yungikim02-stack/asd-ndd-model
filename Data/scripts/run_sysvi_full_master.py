#!/usr/bin/env python3
"""Detached full-master SysVI preparation, training, comparison and publication."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
NAME = 'sysvi_full_master_20261202'
CODE = ['run_sysvi_full_master.py', 'prepare_sysvi_full_master.py',
        'prepare_sysvi_full_metadata.py', 'train_sysvi_full_master.py', 'evaluate_sysvi_full_master.py',
        'select_sysvi_disease_genes.py', 'compare_sysvi_gene_versions.py']


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def optional(path):
    try:
        return read(path)
    except (OSError, json.JSONDecodeError):
        return None


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    p = Path(path).resolve()
    stat = p.stat()
    return {'path': str(p), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def settings(path):
    v = read(path)
    required = {'name': NAME, 'expected_shape': [20610023, 78414], 'expected_batches': 75,
                'physical_gpu': 0, 'batch_key': 'dataset', 'patient_labels_used_for_integration': False,
                'original_source_modified': False}
    for key, expected in required.items():
        if v.get(key) != expected:
            raise ValueError(f'Full master integration scope changed: {key}')
    if v['training']['n_latent'] != 30 or v['preparation']['n_model_genes'] != 3000:
        raise ValueError('Expected shared 3000-gene input and 30D latent/PCA comparison')
    if v.get('gene_versions') != {'hvg3000': {'selection': 'hvg', 'n_genes': 3000},
                                 'disease3000': {'selection': 'external_disease_genes', 'n_genes': 3000}}:
        raise ValueError('Exactly the requested HVG3000 and external-disease3000 versions are required')
    for key in ['output', 'report', 'logs']:
        p = Path(v[key]).resolve()
        if not p.is_relative_to(ROOT) or p.name != NAME:
            raise ValueError('All new artifacts must remain in the named Data experiment')
    if Path(v['source_data']).resolve().is_relative_to(Path(v['output']).resolve()):
        raise ValueError('The original master must be a separate read-only input')
    return v


def code_identity():
    return {name: sha(ROOT / 'scripts' / name) for name in CODE}


def readiness(config, path):
    ready = optional(Path(config['report']) / 'ready_to_run.json')
    if not ready or not ready.get('complete') or not ready.get('tests_passed'):
        return False, 'tested readiness record missing'
    if ready.get('config_sha256') != sha(path) or ready.get('code_sha256') != code_identity():
        return False, 'tested code/configuration changed'
    for input_path, expected in ready.get('source_file_stats', {}).items():
        if identity(input_path) != expected:
            return False, 'verified source changed'
    return True, 'ready'


def preflight(config):
    import h5py
    source = Path(config['source_data'])
    final = read(config['source_manifest'])
    if final.get('complete') is not True or final.get('merge', {}).get('shape') != config['expected_shape']:
        raise ValueError('Original all-source count merge is incomplete or belongs to another matrix')
    previous = read(config['source_preparation_manifest'])
    if previous.get('complete') is not True or previous.get('cells') != config['expected_shape'][0]:
        raise ValueError('Frozen donor/evaluation metadata is incomplete')
    with h5py.File(source, 'r') as handle:
        if list(map(int, handle['X'].attrs['shape'])) != config['expected_shape']:
            raise ValueError('Original H5AD shape changed')
        if len(handle['obs/dataset/categories']) != config['expected_batches']:
            raise ValueError('Original technical dataset categories changed')
    audit = read(Path(config['report']) / 'shard_feature_axis_audit.json')
    if audit.get('complete') is not True:
        raise ValueError('All-library feature audit incomplete')
    # Account for the full dense input, discovery reference, PCA/latent and safety margin.
    n, g = config['expected_shape'][0], config['preparation']['n_model_genes']
    required = len(config['gene_versions']) * n * g * 4 + 80 * (1 << 30)
    partial = Path(config['output']) / 'model_input.npy.partial'
    if not (Path(config['output']) / 'preparation_manifest.json').exists() and not partial.exists():
        if shutil.disk_usage(ROOT).free < required:
            raise ValueError('Insufficient disk space for bounded-memory full-cell preparation')
    result = {'complete': True, 'verified_KST': now(), 'source_identity': identity(source),
              'metadata_identity': identity(config['source_metadata']),
              'shape': config['expected_shape'], 'source_datasets': config['expected_batches'],
              'common_features_audit': str(Path(config['report']) / 'shard_feature_axis_audit.json'),
              'raw_count_matrix_read': False, 'GPU_acquired': False,
              'source_counts_will_be_modified': False}
    save(Path(config['report']) / 'preflight.json', result)
    return result


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def emit(config, stage, **detail):
    state = {'stage': stage, 'complete': stage == 'complete', 'pid': os.getpid(),
             'updated_KST': now(), **detail}
    save(Path(config['report']) / 'status.json', state)
    print(json.dumps(state, ensure_ascii=False, default=str), flush=True)


def publish(config):
    import h5py
    import numpy as np
    from anndata.io import write_elem
    out, report = Path(config['output']), Path(config['report'])
    if config.get('gene_versions'):
        comparison = read(report / 'comparison_verification.json')
        if comparison.get('complete') is not True:
            raise ValueError('The paired same-cell gene-version comparison must complete before publication')
        versions = {}
        for arm in config['gene_versions']:
            version_config = {**config, 'gene_versions': {}, 'version': arm,
                'output': str(out / arm), 'report': str(report / 'versions' / arm),
                'evaluation_dir': str(report / 'evaluation' / arm)}
            versions[arm] = publish(version_config)
        result = {'complete': True, 'completed_KST': now(), 'cells': config['expected_shape'][0],
            'original_genes': config['expected_shape'][1], 'model_genes_per_version': 3000,
            'datasets': 75, 'gene_versions': versions, 'source_counts_modified': False,
            'same_cell_panel': True, 'same_normalization_denominator': True,
            'report': str(report / 'report.md'), 'report_sha256': sha(report / 'report.md'),
            'comparison_verification': comparison,
            'gene_selection_comparison': read(report / 'gene_selection_comparison.json'),
            'code_sha256': code_identity()}
        save(report / 'final_verification.json', result)
        return result
    report.mkdir(parents=True, exist_ok=True)
    evaluation_dir = Path(config.get('evaluation_dir', report / 'evaluation'))
    training, latent = read(out / 'training_manifest.json'), read(out / 'latent_manifest.json')
    evaluated = read(evaluation_dir / 'evaluation_verification.json')
    if not all(x.get('complete') for x in [training, latent, evaluated]):
        raise ValueError('Complete full training, latent export and before/after comparison before publishing')
    source_id = read(out / 'preparation_manifest.json')['source_identity']
    if identity(config['source_data']) != source_id:
        raise ValueError('Original raw counts changed during integration')
    final, partial = out / 'sysvi_integrated.h5ad', out / 'sysvi_integrated.h5ad.partial'
    if not final.exists():
        target = os.path.relpath(config['source_data'], out)
        embeddings = np.load(out / 'embeddings.npy', mmap_mode='r')
        baseline = np.load(out / 'pca_embeddings.npy', mmap_mode='r')
        with h5py.File(config['source_data'], 'r') as original, h5py.File(partial, 'w') as result:
            result.attrs.update({'encoding-type': 'anndata', 'encoding-version': '0.1.0'})
            for key in ['X', 'obs', 'var']:
                result[key] = h5py.ExternalLink(target, '/' + key)
            for key in ['layers', 'obsm', 'varm', 'obsp', 'varp']:
                write_elem(result, key, {})
            original.copy('uns', result)
            for key, array in [('X_sysvi', embeddings), ('X_pca_before', baseline)]:
                saved = result['obsm'].create_dataset(key, shape=array.shape, dtype=np.float32,
                    chunks=(min(len(array), 8192), array.shape[1]), compression='lzf')
                saved.attrs.update({'encoding-type': 'array', 'encoding-version': '0.2.0'})
                for a in range(0, len(array), 65536):
                    saved[a:a + 65536] = array[a:a + 65536]
            write_elem(result['uns'], 'sysvi', {
                'method': 'SysVI', 'batch_key': config['batch_key'], 'n_latent': 30,
                'scope': config['integration_scope'], 'input_normalization': config['preparation']['normalization'],
                'raw_counts_preserved_in_X': True, 'counts_storage': 'relative external HDF5 link to original immutable master',
                'raw_counts_source': config['source_data'], 'raw_source_identity_json': json.dumps(source_id),
                'model_path': str(out / 'model'), 'model_gene_table': str(out / 'genes.tsv'),
                'configuration_json': json.dumps(config, ensure_ascii=False),
                'evaluation_report': str(report / 'report.md')})
        partial.replace(final)
    with h5py.File(final, 'r') as handle:
        assert list(handle['X'].attrs['shape']) == config['expected_shape']
        assert handle['obsm/X_sysvi'].shape == (config['expected_shape'][0], 30)
        assert handle['obsm/X_pca_before'].shape == (config['expected_shape'][0], 30)
        assert isinstance(handle.get('X', getlink=True), h5py.ExternalLink)
        assert Path(handle['X'].file.filename).resolve() == Path(config['source_data']).resolve()
    body = (evaluation_dir / 'report.md').read_text()
    relative_evaluation = os.path.relpath(evaluation_dir, report)
    body = re.sub(r'(!?\[[^\]]*\]\()((?!https?://)[^)]+)(\))',
                  lambda match: match[1] + relative_evaluation + '/' + match[2] + match[3], body)
    version_title = 'HVG 3,000개' if config.get('version') == 'hvg3000' else '외부 질환 관련 유전자 3,000개'
    header = ('# 전체 뇌질환 데이터의 SysVI 배치 보정과 전후 비교\n\n'
              f'완료: {now()} · 전체 20,610,023세포 × 원래 78,414유전자 · 75개 자료 출처\n\n'
              f'모든 QC 통과 세포를 유지하고, 3,093개 개별 라이브러리에서 공통으로 측정한 유전자 중 {version_title}를 '
              'SysVI 입력으로 사용했다. '
              '결과는 전체 세포의 30차원 통합 임베딩이며, 원래 RNA count를 보정 발현으로 덮어쓰지 않았다.\n\n'
              'SysVI에는 자료 출처만 기술 배치로 제공했다. 개별 세포의 진단·세포 유형·뇌 영역·공여자 정답은 '
              '통합 모델 입력이나 loss에 사용하지 않았다. 고정 검증 표본을 제외한 모든 세포를 '
              '20회 학습했고 전체 세포의 posterior mean을 원래 순서로 출력했다.\n\n'
              '전체 통합은 transductive 학습이다. 아래 비교는 고정한 동일 세포 표본에서의 전후 평가이며, '
              '라벨이 없는 세포도 통합에는 포함하지만 해당 라벨이 필요한 지표에는 포함할 수 없다.\n\n'
              f'결과 파일: `{final}`. 이 파일의 X/obs/var는 같은 integrated 폴더의 원본 master를 '
              '상대 HDF5 링크로 참조하므로 두 파일을 함께 보관해야 한다. '
              '전체 통합 표현은 `embeddings.npy`에도 독립 저장했다.\n\n')
    (report / 'report.md').write_text(header + body)
    result = {'complete': True, 'completed_KST': now(), 'cells': config['expected_shape'][0],
              'original_genes': config['expected_shape'][1], 'model_genes': 3000, 'datasets': 75,
        'source_counts_modified': False, 'source_identity': source_id,
              'full_latent_shape': latent['shape'], 'training': training, 'latent': latent,
              'evaluation_verification': evaluated, 'integrated_h5ad': identity(final),
              'counts_are_external_reference': True, 'report': str(report / 'report.md'),
              'report_sha256': sha(report / 'report.md'), 'code_sha256': code_identity()}
    save(report / 'final_verification.json', result)
    return result


def supervise(config, path):
    report, logs, out = (Path(config[key]) for key in ['report', 'logs', 'output'])
    for directory in [report, logs, out]:
        directory.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def state(stage, **detail):
        v = {'stage': stage, 'complete': stage == 'complete', 'supervisor_pid': os.getpid(),
             'updated_KST': now(), 'session_detached': True, **detail}
        save(report / 'supervisor_status.json', v)
        print(json.dumps(v, ensure_ascii=False, default=str), flush=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1',
           **{k: '4' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']}}
    def child(command, stage, attempt, lease=None):
        log = logs / f'{stage}_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        with log.open('ab', buffering=0) as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, cwd=ROOT, close_fds=True,
                pass_fds=() if lease is None else (lease.fileno(),),
                env=env if lease is None else {**env, 'CUDA_VISIBLE_DEVICES': '0'})
            state(stage, child_pid=process.pid, attempt=attempt, log=str(log), GPU_reserved=lease is not None)
            return process.wait(), log
    try:
        if optional(report / 'final_verification.json') and read(report / 'final_verification.json').get('complete'):
            state('complete', already_complete=True)
            return
        for attempt in range(1, config['maximum_worker_attempts'] + 1):
            try:
                ready, reason = readiness(config, path)
                if not ready:
                    raise ValueError(reason)
                command = [config['python'], '-u', str(Path(__file__).resolve()), '--config', str(path)]
                code, log = child(command + ['--prepare'], 'preparation', attempt)
                if code:
                    raise RuntimeError(f'Preparation failed ({code}); {log}')
                lease_module = load_module(config['gpu_lease_module'], 'full_sysvi_gpu0_lease')
                for arm in config['gene_versions']:
                    folder = out / arm
                    lease = None
                    while lease is None:
                        ready, reason = readiness(config, path)
                        if not ready:
                            raise ValueError(reason)
                        lease = lease_module.try_acquire(NAME + '/' + arm)
                        if lease is not None:
                            gpu = subprocess.run(['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                                                 text=True, capture_output=True, check=True)
                            if gpu.stdout.strip():
                                lease.release()
                                lease = None
                        if lease is None:
                            state('waiting_for_GPU0', version=arm, GPU_reserved=False)
                            time.sleep(config['poll_seconds'])
                    try:
                        train = [config['python'], '-u', str(ROOT / 'scripts/train_sysvi_full_master.py'),
                            '--config', str(path), '--out', str(folder), '--stage', 'all', '--device', 'cuda:0',
                            '--lease-fd', str(lease.fileno())]
                        code, log = child(train, 'training_and_export_' + arm, attempt, lease)
                    finally:
                        lease.release()
                    if code:
                        raise RuntimeError(f'SysVI training/export failed ({arm}, {code}); {log}')
                    evaluation = [config['python'], '-u', str(ROOT / 'scripts/evaluate_sysvi_full_master.py'),
                        '--panel-metadata', str(out / 'panel_metadata.tsv'), '--before-embeddings', str(folder / 'pca_panel.npy'),
                        '--after-embeddings', str(folder / 'embeddings.npy'), '--output', str(report / 'evaluation' / arm),
                        '--threads', str(config['evaluation']['threads']), '--seed', str(config['evaluation']['seed']),
                        '--reference-class-support', str(Path(config['source_metadata']).parent / 'class_support.json')]
                    code, log = child(evaluation, 'comparison_' + arm, attempt)
                    if code:
                        raise RuntimeError(f'Comparison failed ({arm}, {code}); {log}')
                combined = [config['python'], '-u', str(ROOT / 'scripts/compare_sysvi_gene_versions.py'),
                    '--hvg-evaluation', str(report / 'evaluation/hvg3000'),
                    '--disease-evaluation', str(report / 'evaluation/disease3000'), '--output', str(report),
                    '--gene-overlap', str(report / 'gene_selection_comparison.json'),
                    '--gene-provenance', str(report / 'disease_gene_selection_manifest.json')]
                code, log = child(combined, 'combined_comparison', attempt)
                if code:
                    raise RuntimeError(f'Paired gene-version comparison failed ({code}); {log}')
                code, log = child(command + ['--publish'], 'publication', attempt)
                if code:
                    raise RuntimeError(f'Publication failed ({code}); {log}')
                state('complete', attempt=attempt, report=str(report / 'report.md'), GPU_reserved=False)
                return
            except Exception as error:
                state('retry_wait' if attempt < config['maximum_worker_attempts'] else 'failed',
                      attempt=attempt, error=repr(error), GPU_reserved=False)
                if attempt == config['maximum_worker_attempts']:
                    raise
                time.sleep(config['poll_seconds'])
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--publish', action='store_true')
    action.add_argument('--detach', action='store_true')
    action.add_argument('--supervise', action='store_true')
    action.add_argument('--status', action='store_true')
    args = parser.parse_args()
    config = settings(args.config)
    if args.status:
        names = [('report', 'supervisor_status.json'), ('report', 'status.json')]
        names += [('output', arm + '/' + name) for arm in config['gene_versions']
                  for name in ['training_status.json', 'latent_manifest.json']]
        names += [('report', 'final_verification.json')]
        for key, name in names:
            path = Path(config[key]) / name
            value = optional(path)
            if value and name == 'final_verification.json':
                value = {k: value[k] for k in ['complete', 'completed_KST', 'cells', 'model_genes_per_version', 'report']}
            print(json.dumps({'path': str(path), 'state': value}, ensure_ascii=False, default=str))
    elif args.preflight:
        print(json.dumps(preflight(config), ensure_ascii=False, indent=2))
    elif args.prepare:
        preflight(config)
        module = load_module(ROOT / 'scripts/prepare_sysvi_full_master.py', 'full_sysvi_preparation')
        module.prepare(config, lambda stage, **detail: emit(config, stage, **detail))
    elif args.publish:
        result = publish(config)
        emit(config, 'complete', final_verification=str(Path(config['report']) / 'final_verification.json'))
    elif args.detach:
        okay, reason = readiness(config, args.config)
        if not okay:
            raise RuntimeError(reason)
        logs = Path(config['logs'])
        logs.mkdir(parents=True, exist_ok=True)
        current = optional(Path(config['report']) / 'supervisor_status.json')
        if current and Path(f'/proc/{current.get("supervisor_pid", 0)}/cmdline').exists():
            cmd = Path(f'/proc/{current["supervisor_pid"]}/cmdline').read_bytes()
            if b'run_sysvi_full_master.py' in cmd and b'--supervise' in cmd:
                print(json.dumps({'already_registered': True, **current}, ensure_ascii=False))
                return
        log = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        with log.open('ab', buffering=0) as stream:
            process = subprocess.Popen([config['python'], '-u', str(Path(__file__).resolve()),
                '--config', str(args.config.resolve()), '--supervise'], stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, close_fds=True, start_new_session=True,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'})
        value = {'supervisor_pid': process.pid, 'log': str(log), 'started_KST': now(),
                 'session_detached': True, 'full_cells': config['expected_shape'][0]}
        save(logs / 'launch.json', value)
        print(json.dumps(value, ensure_ascii=False, indent=2))
    else:
        supervise(config, args.config)


if __name__ == '__main__':
    main()
