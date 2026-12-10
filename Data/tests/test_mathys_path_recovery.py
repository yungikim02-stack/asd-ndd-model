"""A relocated source must not silently drop scope or rewrite completed QC."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

import h5py
import pytest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location('mathys_recovery', SCRIPTS/'resume_mathys_path_recovery.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def fixture(tmp_path):
    root = tmp_path/'Data'
    stage = root/'staging/h5ad_qc_jobs'
    stage.mkdir(parents=True)
    (root/'reports').mkdir()
    replacement = tmp_path/'wordvec-disease/PFC427_raw_data.h5ad'
    replacement.parent.mkdir()
    with h5py.File(replacement, 'w') as f:
        f.create_group('X').attrs['shape'] = [6, 2]
    stat = replacement.stat()
    manifest = root/'manifest.json'
    module.write(manifest, {'sources': []})
    reference = root/'reference.json'
    module.write(reference, {})
    qc = root/'frozen_qc.py'
    qc.write_text('# frozen\n')
    criteria = {'minimum_cells_per_library': 300}
    source = {'spec': {'path': str(tmp_path/'iPSC-disease/PFC427_raw_data.h5ad'),
                      'matrix_key': 'X', 'expected_cells': 6, 'expected_genes': 2},
              'source_stat': {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
              'metadata_rows': 6}
    jobs, results = [], []
    for name, state in [('keep', 'passed'), ('excluded', 'excluded_insufficient_pre_doublet_cells'),
                        ('missing1', 'blocked_processing_error'), ('missing2', 'blocked_processing_error')]:
        identifier = 'mathys2023_rosmap:'+name
        jobs.append({'job_id': name, 'library_id': identifier,
                     'members': [{'source_id': module.SOURCE}], 'input_rows': 3,
                     'output': str(root/'processed/libraries'/name)})
        results.append({'library_id': identifier, 'status': state, 'criteria': deepcopy(criteria),
                        'input_cells': 3 if state != 'blocked_processing_error' else 0,
                        'kept_cells': 2 if state == 'passed' else 0,
                        'error': 'FileNotFoundError: old directory missing' if state == 'blocked_processing_error' else None})
    parent = {'prepared_complete': True, 'signature': {
        'manifest_path': str(manifest), 'manifest_sha256': module.sha(manifest),
        'reference_path': str(reference), 'reference_sha256': module.sha(reference),
        'QC_code_sha256': {str(qc): module.sha(qc)}},
        'root': str(root), 'sources': {module.SOURCE: source,
             'another_completed_source': {'spec': {'path': '/missing/another.h5ad'}}},
        'jobs': jobs, 'criteria': criteria, 'planned_libraries': 4, 'blocked_sources': []}
    base = {'status': 'finished_with_unresolved_sources', 'pid': None, 'worker_pids': [],
            'criteria': criteria, 'planned_libraries': 4, 'completed_libraries': 4,
            'results': results, 'last_library': deepcopy(results[-1]), 'blocked_sources': []}
    module.write(stage/'jobplan.json', parent)
    module.write(root/'reports/h5ad_qc_status_20261126.json', base)
    return root, replacement, parent, base


def prepare(tmp_path):
    root, replacement, parent, base = fixture(tmp_path)
    saved = module.sha(root/'staging/h5ad_qc_jobs/jobplan.json')
    values = module.prepare(root, replacement, root/'staging/mathys_path_recovery_20261129')
    assert module.sha(root/'staging/h5ad_qc_jobs/jobplan.json') == saved
    return root, replacement, *values


def retry_status(derived):
    source = derived['sources'][module.SOURCE]
    identity = {**source['source_stat'], 'path': source['spec']['path'], 'matrix_key': 'X'}
    results = [{'library_id': job['library_id'], 'status': 'passed', 'criteria': derived['criteria'],
                'source_stats': {module.SOURCE: deepcopy(identity)}, 'input_cells': job['input_rows'],
                'source_rows': {module.SOURCE: job['input_rows']}, 'kept_cells': 2}
               for job in derived['jobs']]
    return {'status': 'complete', 'criteria': derived['criteria'], 'completed_libraries': len(results),
            'results': results, 'last_library': deepcopy(results[-1])}


def test_preparation_scopes_only_missing_source_without_changing_parent(tmp_path):
    root, replacement, parent, base, derived, path = prepare(tmp_path)
    assert set(derived['sources']) == {module.SOURCE}
    assert len(derived['jobs']) == 2
    assert derived['sources'][module.SOURCE]['spec']['path'] == str(replacement)
    assert derived['sources'][module.SOURCE]['source_stat'] == parent['sources'][module.SOURCE]['source_stat']
    assert derived['signature']['QC_code_sha256'] == parent['signature']['QC_code_sha256']
    assert module.read(root/'reports/h5ad_qc_status_20261126.json') == base
    assert module.read(path) == derived


def test_aggregate_preserves_full_scope_and_removes_recursive_old_error(tmp_path):
    _, _, parent, base, derived, _ = prepare(tmp_path)
    old = deepcopy(base)
    combined = module.aggregate(base, retry_status(derived), parent, derived)
    assert combined['status'] == 'complete'
    assert combined['planned_libraries'] == combined['completed_libraries'] == 4
    assert combined['results'][:2] == old['results'][:2]
    assert base == old
    from finalize_integration import _nested_dispositions
    blockers, _ = _nested_dispositions(combined)
    assert blockers == []


@pytest.mark.parametrize('fault', ['missing', 'duplicate', 'unresolved', 'changed_criteria', 'wrong_path'])
def test_incomplete_or_changed_retry_cannot_certify_completion(tmp_path, fault):
    _, _, parent, base, derived, _ = prepare(tmp_path)
    retry = retry_status(derived)
    if fault == 'missing':
        retry['results'].pop()
    elif fault == 'duplicate':
        retry['results'].append(deepcopy(retry['results'][0]))
    elif fault == 'unresolved':
        retry['results'][0]['status'] = 'blocked_processing_error'
    elif fault == 'changed_criteria':
        retry['results'][0]['criteria'] = {'minimum_cells_per_library': 1}
    else:
        retry['results'][0]['source_stats'][module.SOURCE]['path'] = '/another/file.h5ad'
    with pytest.raises(ValueError):
        module.aggregate(base, retry, parent, derived)


def test_replacement_identity_mismatch_rejected_before_any_qc(tmp_path):
    root, replacement, _, base = fixture(tmp_path)
    original = module.sha(root/'reports/h5ad_qc_status_20261126.json')
    with replacement.open('ab') as f:
        f.write(b'changed')
    with pytest.raises(ValueError, match='size/mtime'):
        module.prepare(root, replacement, root/'retry')
    assert module.sha(root/'reports/h5ad_qc_status_20261126.json') == original


def test_normal_qc_exclusion_from_retry_is_valid_and_not_a_processing_error(tmp_path):
    _, _, parent, base, derived, _ = prepare(tmp_path)
    retry = retry_status(derived)
    retry['results'][0].update(status='excluded_insufficient_pre_doublet_cells', kept_cells=0)
    combined = module.aggregate(base, retry, parent, derived)
    assert combined['status'] == 'complete'
    assert combined['failed_libraries'] == 2  # preserved + newly valid QC exclusion


def test_changed_frozen_reference_rejects_preparation(tmp_path):
    root, replacement, parent, _ = fixture(tmp_path)
    Path(parent['signature']['reference_path']).write_text('{"changed":true}\n')
    with pytest.raises(ValueError, match='frozen parent'):
        module.prepare(root, replacement, root/'retry')


def test_canonical_change_during_preparation_is_not_accepted_as_new_baseline(tmp_path, monkeypatch):
    root, replacement, _, _ = fixture(tmp_path)
    original = module.write_unchanged_or_new
    canonical = root/'reports/h5ad_qc_status_20261126.json'
    def concurrent_change(path, value):
        original(path, value)
        if Path(path).name == 'relocated_mathys_source.json':
            changed = module.read(canonical)
            changed['another_coordinator_updated'] = True
            module.write(canonical, changed)
    monkeypatch.setattr(module, 'write_unchanged_or_new', concurrent_change)
    with pytest.raises(ValueError, match='changed during recovery preparation'):
        module.prepare(root, replacement, root/'retry')


def test_failed_run_keeps_original_status_blocked(tmp_path, monkeypatch):
    root, replacement, _, _ = fixture(tmp_path)
    old = module.sha(root/'reports/h5ad_qc_status_20261126.json')
    def incomplete(path, workers, status):
        retry = retry_status(module.read(path))
        retry['status'] = 'finished_with_unresolved_sources'
        module.write(status, retry)
        return retry
    monkeypatch.setattr(module, 'run_existing_plan', incomplete)
    with pytest.raises(ValueError, match='not complete'):
        module.execute(root, replacement, run=True)
    assert module.sha(root/'reports/h5ad_qc_status_20261126.json') == old
    assert module.read(root/'reports/mathys_path_recovery_20261129/recovery_status.json')['status'] == 'failed'


def test_successful_retry_publishes_only_verified_full_status(tmp_path, monkeypatch):
    root, replacement, _, base = fixture(tmp_path)
    def completed(path, workers, status):
        derived = module.read(path)
        retry = retry_status(derived)
        for job, result in zip(derived['jobs'], retry['results']):
            output = Path(job['output'])
            output.mkdir(parents=True)
            module.write(output/'summary.json', result)
            with h5py.File(output/'singlets.h5ad', 'w') as f:
                f.create_dataset('X', shape=(2, 2))
        module.write(status, retry)
        return retry
    monkeypatch.setattr(module, 'run_existing_plan', completed)
    report = module.execute(root, replacement, run=True)
    canonical = module.read(root/'reports/h5ad_qc_status_20261126.json')
    assert report['canonical_status_changed']
    assert canonical['status'] == 'complete'
    assert canonical['results'][:2] == base['results'][:2]
    assert (root/'reports/h5ad_qc_status_20261126.libraries.tsv').is_file()
