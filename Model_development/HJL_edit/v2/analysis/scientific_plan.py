"""Freeze the v2 scientific comparison before training; verify v1 references."""
from __future__ import annotations
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RUN = 'v2_transformer_dg_multipositive_raw_s0'
REPORT = ROOT / 'reports' / RUN
CONFIG = ROOT / 'configs/v2_transformer_raw.json'
BASELINE_ROOT = ROOT.parent / 'v1'
BASELINE_RUN = 'diagnostic_checkpoint_reevaluation_gpu1_20261204'
BASELINE_REPORT = BASELINE_ROOT / 'reports' / BASELINE_RUN
BASELINE_RESULTS = BASELINE_ROOT / 'results' / BASELINE_RUN


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def source_manifest():
    paths = [CONFIG, ROOT / 'vendor_manifest.json']
    for directory in ('src', 'vendor', 'analysis', 'scripts'):
        paths.extend(path for path in (ROOT / directory).rglob('*.py') if path.name != '03_monitor.py')
    return {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))}


def baseline_bundle():
    """Read-only provenance checks for the already seen v1 baseline test."""
    protocol_path = BASELINE_REPORT / 'protocol.json'
    protocol = read(protocol_path)
    identity = {key: value for key, value in protocol.items() if key not in ('frozen_KST', 'identity_sha256')}
    if binding(identity) != protocol['identity_sha256']:
        raise ValueError('v1 GPU evaluation protocol identity changed')
    audit = read(BASELINE_REPORT / 'verification/final_audit.json')
    if not audit.get('complete'):
        raise ValueError('v1 GPU evaluation lacks a completed independent audit')
    tests = read(BASELINE_REPORT / 'test_comparison.json')
    if not tests.get('complete') or tests.get('test_used_for_checkpoint_selection'):
        raise ValueError('v1 reference test comparison is incomplete or selected on test')
    selection = read(BASELINE_REPORT / 'selection.json')
    if sha(BASELINE_REPORT / 'selection.json') != tests['selection_sha256']:
        raise ValueError('v1 test metrics do not bind their frozen validation selection')
    from .diagnostic_metrics import select_epoch
    records = [json.loads(line) for line in (BASELINE_REPORT / 'epoch_records.jsonl').read_text().splitlines() if line]
    old_rows = [row for row in records if row['arm'] == 'v1']
    expected = select_epoch(old_rows)
    if expected['selected_epoch'] != selection['selected_epoch']:
        raise ValueError('v1 reference is not the frozen validation AUROC choice')
    files = {path: sha(path) for path in [protocol_path, BASELINE_REPORT / 'selection.json',
        BASELINE_REPORT / 'test_comparison.json', BASELINE_REPORT / 'epoch_records.jsonl',
        BASELINE_REPORT / 'verification/final_audit.json']}
    for relative, expected_sha in protocol['source_sha256'].items():
        path = BASELINE_ROOT / relative
        if sha(path) != expected_sha:
            raise ValueError(f'v1 evaluation source changed: {relative}')
        files[path] = expected_sha
    train_config = read(BASELINE_ROOT / 'configs/v1_transformer_raw.json')
    train_output = BASELINE_ROOT / train_config['output']
    training = read(train_output / 'protocol.json')
    files[train_output / 'protocol.json'] = sha(train_output / 'protocol.json')
    for relative, expected_sha in training['source_code_sha256'].items():
        path = BASELINE_ROOT / relative
        if sha(path) != expected_sha:
            raise ValueError(f'v1 training source changed: {relative}')
        files[path] = expected_sha
    for candidate in protocol['checkpoints']['v1']:
        path = Path(candidate['path'])
        if sha(path) != candidate['sha256']:
            raise ValueError('v1 candidate checkpoint changed')
        files[path] = candidate['sha256']
    summaries = []
    for label, display in [('v1_diagnosis_selected', 'v1 진단 선택'), ('v1_RNA_selected', 'v1 RNA 선택')]:
        item = tests['models'][label]
        epoch = item['epoch']
        row = next(row for row in old_rows if row['epoch'] == epoch)
        candidate = next(row for row in protocol['checkpoints']['v1'] if row['epoch'] == epoch)
        if item['checkpoint_sha256'] != candidate['sha256'] or item['selection_sha256'] != tests['selection_sha256']:
            raise ValueError('v1 reference model/selection hash differs')
        directory = BASELINE_RESULTS / 'v1' / f'epoch_{epoch:02d}'
        validation_path = directory / 'validation_metrics.json'
        validation = read(validation_path)
        if validation['checkpoint_sha256'] != candidate['sha256'] or validation['protocol_identity_sha256'] != protocol['identity_sha256'] or validation['epoch_record'] != row:
            raise ValueError('v1 validation provenance differs')
        if read(directory / 'test_metrics.json') != item:
            raise ValueError('v1 test model record differs from its completed artifact')
        for completed in (validation, item):
            for relative, expected_sha in completed['artifact_sha256'].items():
                path = directory / relative
                if sha(path) != expected_sha:
                    raise ValueError(f'v1 reference artifact changed: {path}')
                files[path] = expected_sha
        files[validation_path] = sha(validation_path)
        files[directory / 'test_metrics.json'] = sha(directory / 'test_metrics.json')
        summaries.append({'model': display, 'epoch': epoch,
            'validation_AUROC': row['validation_macro_AUROC'], 'validation_AP': row['validation_macro_AP'],
            'test_AUROC': item['test']['macro_AUROC'], 'test_AP': item['test']['macro_AP'],
            'checkpoint_sha256': candidate['sha256'], 'reference_test_metric_path': str(directory / 'test_metrics.json')})
    settings = read(CONFIG)
    cache_manifest = Path(settings['data_cache']) / 'manifest.json'
    if sha(cache_manifest) != protocol['cache_manifest_sha256']:
        raise ValueError('v2 configured cache differs from v1 GPU reference')
    if sha(ROOT / settings['knowledge']) != protocol['shared_cache_identity']['knowledge_sha256']:
        raise ValueError('v2 knowledge differs from v1 baseline')
    files[cache_manifest] = sha(cache_manifest)
    return {'baseline_protocol_identity_sha256': protocol['identity_sha256'],
        'baseline_backend': protocol['backend'], 'metrics': summaries,
        'file_sha256': {str(path): value for path, value in sorted(files.items())}}


def freeze_scientific_plan():
    REPORT.mkdir(parents=True, exist_ok=True)
    bundle = baseline_bundle()
    settings = read(CONFIG)
    identity = {'schema_version': 1, 'run': RUN, 'configuration': settings,
        'source_sha256': source_manifest(), 'knowledge_sha256': sha(ROOT / settings['knowledge']),
        'cache_manifest_sha256': sha(Path(settings['data_cache']) / 'manifest.json'),
        'baseline_manifest_sha256': binding(bundle), 'baseline_backend': bundle['baseline_backend'],
        'selection': {'criterion': 'maximum_validation_ASD_vs_Control_donor_macro_AUROC',
            'epochs': list(range(1,9)), 'tie_tolerance': 1e-12, 'tie_policy': 'earliest epoch', 'AP_not_tiebreak': True,
            'test_used_for_checkpoint_selection': False},
        'RNA_selection': 'minimum_validation_masked_reconstruction_MSE; keep best.pt separate',
        'evaluation': {'device': 'physical GPU1', 'dtype': 'FP32', 'batch_size': 8, 'TF32': False,
            'autocast': False, 'cell_types': ['L2/3 IT', 'L4-5 IT', 'Pvalb'],
            'axis': 'train-only equal-donor ASD-minus-Control, fixed sign, unit norm',
            'aggregation': 'donor-type mean cell projection then equal mean over3 cell types',
            'min_cells_per_donor_type': 10, 'min_donors_per_class': 2},
        'DG_definition': 'D-to-all3000genes; uniform row-L1 target over all known adjacent genes; equal disease mean CE; GG MAP unchanged',
        'DG_KL_definition': 'DG CE minus fixed target entropy, constant offset with identical gradients',
        'DG_norm_floor': settings['dg_norm_floor'],
        'DG_numerical_policy': 'DG-only normalization denominator floor for zero/near-zero missing-text vectors; GG and trainable initialization unchanged',
        'test_policy': 'No v2 test embeddings or diagnosis scoring until all8 validation metrics and immutable selection.json exist',
        'comparison_scope': 'v1 diagnosis-selected and RNA-selected protected GPU metrics; same previously seen test, not independent confirmatory validation',
        'initialization': 'fresh training seed0; not a fine-tune of v1 weights', 'trained_model_modified': True}
    path = REPORT / 'scientific_plan.json'
    if path.exists():
        previous = read(path)
        if previous['identity_sha256'] != binding(identity):
            raise ValueError('The frozen scientific plan changed; do not reuse this run')
        if read(REPORT / 'baseline_manifest.json') != bundle:
            raise ValueError('Frozen v1 reference bundle changed')
        return previous
    if (ROOT / settings['output'] / 'protocol.json').exists():
        raise ValueError('Scientific plan must be frozen before full training starts')
    plan = {'frozen_KST': now(), 'identity_sha256': binding(identity), **identity}
    write(REPORT / 'baseline_manifest.json', bundle)
    write(path, plan)
    return plan


def verify_scientific_plan():
    plan = read(REPORT / 'scientific_plan.json')
    identity = {key: value for key, value in plan.items() if key not in ('frozen_KST', 'identity_sha256')}
    if binding(identity) != plan['identity_sha256']:
        raise ValueError('Scientific plan identity changed')
    if source_manifest() != plan['source_sha256']:
        raise ValueError('Scientific source/config changed after the pre-training freeze')
    bundle = read(REPORT / 'baseline_manifest.json')
    if binding(bundle) != plan['baseline_manifest_sha256']:
        raise ValueError('Baseline manifest identity changed')
    for path, expected in bundle['file_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Protected baseline artifact changed: {path}')
    settings = plan['configuration']
    if sha(ROOT / settings['knowledge']) != plan['knowledge_sha256'] or sha(Path(settings['data_cache']) / 'manifest.json') != plan['cache_manifest_sha256']:
        raise ValueError('Scientific knowledge/cache identity changed')
    return plan


def baseline_metrics():
    plan = verify_scientific_plan()
    bundle = read(REPORT / 'baseline_manifest.json')
    if binding(bundle) != plan['baseline_manifest_sha256']:
        raise ValueError('Baseline metrics changed')
    return bundle['metrics']
