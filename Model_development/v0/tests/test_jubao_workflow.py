"""Clinical inputs cannot silently fall back to pool labels or a partial batch."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_jubao_workflow as workflow


def test_complete_counts_without_per_cell_donor_map_cannot_start(tmp_path):
    counts = tmp_path / 'rna.h5'
    counts.write_bytes(b'workflow-gate-only')
    manifest = tmp_path / 'captures.json'
    manifest.write_text(json.dumps({'complete': True, 'libraries': [{
        'library_id': 'capture0', 'count_h5_path': str(counts),
        'capture_identity_verified': True, 'donor_members': ['person1', 'person2'],
    }]}))
    ready, report = workflow.clinical_inputs_ready({
        'capture_input_manifest': str(manifest), 'expected_capture_ids': ['capture0']})
    assert not ready
    assert 'verified_barcode_to_donor_diagnosis_and_author_cell_type_map_pending' in report['blockers']


def test_annotated_first_batch_cannot_satisfy_full_atlas_scope(tmp_path):
    counts = tmp_path / 'rna.h5'
    counts.touch()
    annotations = tmp_path / 'author.tsv'
    annotations.write_text('barcode\tdonor_id\tdiagnosis\tcell_type\n')
    manifest = tmp_path / 'captures.json'
    manifest.write_text(json.dumps({'complete': True, 'libraries': [{
        'library_id': 'capture0', 'count_h5_path': str(counts),
        'capture_identity_verified': True, 'cell_metadata_path': str(annotations),
        'cell_metadata_donor_assignment_verified': True,
        'cell_metadata_author_annotation_verified': True,
    }]}))
    ready, report = workflow.clinical_inputs_ready({
        'capture_input_manifest': str(manifest), 'expected_capture_ids': ['capture0', 'capture1']})
    assert not ready
    assert 'requested_capture_scope_incomplete_or_mismatched' in report['blockers']


def test_waiting_for_metadata_never_allocates_gpu(tmp_path):
    config = {
        'model_name': 'v0', 'physical_gpu': 0, 'target_authorized': True,
        'task': 'SCZ_vs_control_all_times', 'max_updates': 2000, 'stop_early': False,
        'contrastive_modes': ['same_time', 'pooled_time'], 'expected_capture_ids': ['capture0'],
        'capture_input_manifest': str(tmp_path / 'missing.json'),
        'report_dir': str(tmp_path / 'reports'), 'download_status': str(tmp_path / 'download.json'),
    }
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    with patch.object(workflow, 'gpu0_available') as gpu, patch.object(workflow.subprocess, 'Popen') as child:
        state = workflow.run(path, once=True)
    assert state['status'] == 'waiting_for_clinical_atlas_inputs'
    gpu.assert_not_called()
    child.assert_not_called()


def test_acquisition_canonical_annotation_flags_are_recognized(tmp_path):
    counts = tmp_path / 'rna.h5'
    counts.touch()
    annotations = tmp_path / 'author.tsv'
    annotations.touch()
    library = {'library_id': 'capture0', 'count_h5_path': str(counts),
               'capture_identity_verified': True, 'cell_metadata_path': str(annotations),
               'donor_assignments_verified': True, 'author_cell_types_verified': True,
               'time_assignment_verified': True}
    manifest = tmp_path / 'captures.json'
    config = {'capture_input_manifest': str(manifest), 'expected_capture_ids': ['capture0']}
    manifest.write_text(json.dumps({'complete': True, 'libraries': [library]}))
    assert workflow.clinical_inputs_ready(config)[0]
    library['cell_metadata_donor_assignment_verified'] = False
    manifest.write_text(json.dumps({'complete': True, 'libraries': [library]}))
    assert not workflow.clinical_inputs_ready(config)[0]
    del library['cell_metadata_donor_assignment_verified']
    library['time_assignment_verified'] = False
    manifest.write_text(json.dumps({'complete': True, 'libraries': [library]}))
    ready, report = workflow.clinical_inputs_ready(config)
    assert not ready
    assert 'capture_time_labels_unverified_or_conflicting' in report['blockers']
