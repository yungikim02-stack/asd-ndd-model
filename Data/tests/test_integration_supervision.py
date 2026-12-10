import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import json
import pytest
import numpy as np
import anndata as ad
from scipy import sparse
from resolve_geo_status import attempt_records,reconcile
from supervise_integration import alive
from stream_10x_h5 import decompress_h5ad


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_completed_asset_not_equated_to_another_asset():
    manifest={'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'},{'library_id':'B'}]}]}
    state={'planned_matrix_assets':2,'completed_matrix_assets':1,'pending_or_excluded':[{'source_id':'GSE1','asset_id':'B','status':'pending_source_reader'}]}
    results,waiting=attempt_records(state,manifest)
    assert results[('GSE1','A')]['resolved'] and waiting==[('GSE1','B')]


def test_latest_completed_retry_clears_only_its_exact_asset(tmp_path):
    manifest={'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'},{'library_id':'B'}]}]}
    original=tmp_path/'manifests/geo_sources_20261126.json';write(original,manifest)
    errors=[{'source_id':'GSE1','asset_id':x,'status':'pending_source_reader'} for x in ['A','B']]
    main=tmp_path/'reports/geo_all_qc_status_20261126.json'
    write(main,{'status':'finished_with_unresolved_sources','planned_matrix_assets':2,'completed_matrix_assets':2,
        'started_UTC':'2026-11-26T01:00:00','pending_or_excluded':errors})
    retry_manifest=tmp_path/'manifests/retry.json';write(retry_manifest,{'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'}]}]})
    retry_status=tmp_path/'reports/retry.json';write(retry_status,{'status':'complete_selected_scope','planned_matrix_assets':1,'completed_matrix_assets':1,
        'started_UTC':'2026-11-26T02:00:00','pending_or_excluded':[]})
    write(tmp_path/'reports/geo_retry_queue_test.json',{'retry_manifest':str(retry_manifest),'retry_status':str(retry_status)})
    result=reconcile(tmp_path,write=False)
    assert result['status']=='finished_with_unresolved_sources'
    assert result['resolved_assets']==[{'source_id':'GSE1','asset_id':'A','status_path':str(retry_status)}]
    assert [r['asset_id'] for r in result['pending_or_excluded']]==['B']


def test_running_main_cannot_be_certified_from_finished_retries(tmp_path):
    manifest={'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'}]}]}
    write(tmp_path/'manifests/geo_sources_20261126.json',manifest)
    write(tmp_path/'reports/geo_all_qc_status_20261126.json',{'status':'running','planned_matrix_assets':1,'completed_matrix_assets':1,'pending_or_excluded':[]})
    assert reconcile(tmp_path,write=False)['status']=='running'


def test_manifest_scope_mismatch_refused():
    with pytest.raises(ValueError,match='scope differs'):
        attempt_records({'planned_matrix_assets':1},{'studies':[]})


def test_reloaded_remaining_scope_requires_complete_original_union(tmp_path):
    original={'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'},{'library_id':'B'},{'library_id':'C'}]}]}
    write(tmp_path/'manifests/geo_sources_20261126.json',original)
    write(tmp_path/'reports/geo_all_qc_status_20261126.json',{'status':'superseded_complete_prefix','planned_matrix_assets':3,'completed_matrix_assets':1,'started_UTC':'01','pending_or_excluded':[]})
    suffix=tmp_path/'manifests/remaining.json';write(suffix,{'studies':[{'accession':'GSE1','libraries':[{'library_id':'B'},{'library_id':'C'}]}]})
    status=tmp_path/'reports/remaining.json';write(status,{'status':'complete_selected_scope','planned_matrix_assets':2,'completed_matrix_assets':2,'started_UTC':'02','pending_or_excluded':[]})
    write(tmp_path/'reports/geo_remaining_qc_launch_20261126.json',{'status_path':str(status),'manifest':str(suffix),'command':['python','worker.py']})
    result=reconcile(tmp_path,write=False)
    assert result['status']=='complete_selected_scope' and result['completed_matrix_assets']==3
    write(status,{'status':'finished_with_unresolved_sources','planned_matrix_assets':2,'completed_matrix_assets':1,'started_UTC':'02','pending_or_excluded':[]})
    assert reconcile(tmp_path,write=False)['status']=='running'


def test_gzip_h5ad_crc_and_exact_counts(tmp_path):
    import gzip,shutil
    original=tmp_path/'source.h5ad';ad.AnnData(sparse.csr_matrix([[0,1],[4,0]],dtype=np.int64)).write_h5ad(original)
    zipped=tmp_path/'source.h5ad.gz'
    with original.open('rb') as inp,gzip.open(zipped,'wb') as out:shutil.copyfileobj(inp,out)
    actual=decompress_h5ad(zipped,tmp_path/'cache')
    assert Path(actual).read_bytes()==original.read_bytes()
    np.testing.assert_array_equal(ad.read_h5ad(actual).X.toarray(),[[0,1],[4,0]])
    assert decompress_h5ad(zipped,tmp_path/'cache')==actual


def test_alive_never_accepts_nonsensical_pid():
    assert not alive(-1) and not alive(None)


def test_clinical_review_preserves_cells_but_excludes_supervision(tmp_path):
    from test_finalize_integration import fixture_root,make_shard
    import finalize_integration as final
    fixture_root(tmp_path,{'A':2})
    path=make_shard(tmp_path,'A',['Control','ASD'],donors=['D1','D2'])
    source=ad.read_h5ad(path);source.obs['clinical_metadata_review_required']=[True,False];source.write_h5ad(path)
    result=final.finalize(tmp_path)
    master=ad.read_h5ad(result['output'])
    assert master.n_obs==2 and master.X.sum()==3
    assert master.obs.diagnosis_original.tolist()==['Control','ASD']
    assert master.obs.clinical_metadata_review_required.tolist()==[True,False]
    assert master.obs.single_diagnosis_donor_eligible.tolist()==[False,True]


def test_reference_only_geo_needs_physical_native_proof(tmp_path):
    from test_finalize_integration import fixture_root
    import finalize_integration as final
    fixture_root(tmp_path,{})
    write(tmp_path/'manifests/geo_sources_20261126.json',{'studies':[{'accession':'GSE1','libraries':[{'library_id':'A'}]}]})
    disposition={'source_id':'GSE1','asset_id':'A','status':'excluded_source_scope','reason':'physical capture unresolved',
        'source_exclusion_complete':True,'source_input_rows':2,'reference_manifest':str(tmp_path/'reference/proof.json')}
    states={'geo_qc':{'state':{'pending_or_excluded':[disposition]}}}
    scope=final._expected_sources(tmp_path,states)
    assert any(r['reason']=='reference_only_source_missing_native_preservation_proof' for r in scope['blockers'])
    native=tmp_path/'reference/counts';native.parent.mkdir(parents=True,exist_ok=True);native.write_bytes(b'original RNA')
    import hashlib
    write(tmp_path/'reference/proof.json',{'complete':True,'source_id':'GSE1','source_input_rows':2,
        'files':[{'preserved_path':str(native),'size_bytes':native.stat().st_size,'sha256':hashlib.sha256(native.read_bytes()).hexdigest()}]})
    scope=final._expected_sources(tmp_path,states)
    assert not scope['blockers'] and 'GSE1' not in scope['sources']
    assert scope['explicit_source_exclusions'][0]['asset_dispositions']==[disposition]


def eta_fixture(tmp_path,monkeypatch):
    import supervise_integration as supervisor
    root=tmp_path/'Data';(root/'reports').mkdir(parents=True)
    monkeypatch.setattr(supervisor,'ROOT',root)
    monkeypatch.setattr(supervisor,'alive',lambda pid:pid==123)
    write(tmp_path/'Model_development/v0/reports/workflow_status.json',{
        'status':'held_for_atlas_selection','pid':None,'hold_reason':'User selected a separate atlas.'})
    return supervisor,root,{'h5ad':{'status':'running','pid':123,'planned_libraries':10,'completed_libraries':2},
        'geo':{'status':'running','planned_matrix_assets':7,'completed_matrix_assets':1},
        'non_geo':{'status':'running','pid':123}}


def test_eta_unresolved_input_cannot_get_rolling_completion_date(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad'].update(status='finished_with_unresolved_sources',completed_libraries=10,
        results=[{'status':'excluded_insufficient_pre_doublet_cells'},
            {'status':'blocked_processing_error','error':'FileNotFoundError: missing counts'}])
    report=supervisor.update_eta(states,[])
    assert report['status']=='blocked' and report['integration_ETA_KST_range'] is None
    assert report['integration_remaining_hours_range'] is None
    assert report['integration_blockers'][0]['failed_libraries']==1
    assert report['first_model_evaluation_ETA_KST_range'] is None
    assert not report['model_automatic_continuation_enabled']
    markdown=(root/'reports/ETA_20261126.md').read_text()
    assert '산출 보류' in markdown and '자동으로 이어진다' not in markdown


def test_eta_normal_qc_exclusions_do_not_become_input_failure(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad']['results']=[{'status':'excluded_insufficient_pre_doublet_cells'}]
    report=supervisor.update_eta(states,[])
    assert not report['integration_blockers'] and report['integration_ETA_KST_range']
    assert report['first_model_evaluation_ETA_KST_range'] is None
    assert report['model_after_integration_hours_range'] is None


def test_eta_stopped_worker_has_no_completion_forecast(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad']['pid']=456
    report=supervisor.update_eta(states,[])
    assert report['integration_ETA_KST_range'] is None
    assert report['integration_blockers'][0]['reason']=='worker_stopped'


def test_eta_all_attempted_merge_unverified_has_no_fixed_eight_hour_floor(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad'].update(status='complete',completed_libraries=10)
    states['geo'].update(status='complete_selected_scope',completed_matrix_assets=7)
    states['non_geo']['status']='complete'
    report=supervisor.update_eta(states,[])
    assert report['status']=='awaiting_merge_verification'
    assert report['integration_remaining_hours_range'] is None and report['integration_ETA_KST_range'] is None


def test_eta_atlas_download_completion_is_a_separate_scope(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad'].update(status='finished_with_unresolved_sources')
    write(tmp_path/'Model_development/v0/reports/jubao_diagnosis_20261127/workflow_status.json',{
        'status':'waiting_for_clinical_atlas_inputs','ETA':{'completed_archives':60,'planned_archives':60,
            'downloaded_bytes':273145521153,'training_ETA':None},
        'readiness':{'blockers':['verified_barcode_to_donor_diagnosis_and_author_cell_type_map_pending']}})
    report=supervisor.update_eta(states,[])
    assert report['status']=='blocked' and report['integration_ETA_KST_range'] is None
    atlas=report['separate_atlas_workflow']
    assert atlas['completed_archives']==60 and atlas['training_ETA'] is None
    assert atlas['scope_is_distinct_from_expanded_integration']
    assert '273,145,521,153' in (root/'reports/ETA_20261126.md').read_text()


def test_eta_blocked_second_cycle_cannot_shadow_completion_flag(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad'].update(status='finished_with_unresolved_sources',completed_libraries=10,
        results=[{'status':'blocked_processing_error','error':'FileNotFoundError: missing counts'}])
    states['geo'].update(status='complete_selected_scope',completed_matrix_assets=7)
    states['non_geo']['status']='complete'
    history=[{'time':1000,'h5ad':10,'geo':7},{'time':1030,'h5ad':10,'geo':7}]
    report=supervisor.update_eta(states,history)
    assert report['status']=='blocked'
    assert report['integration_remaining_hours_range'] is None
    assert report['integration_ETA_KST_range'] is None
    assert report['first_model_evaluation_ETA_KST_range'] is None
    assert '통합 완료 예상: **완료**' not in (root/'reports/ETA_20261126.md').read_text()


def mathys_recovery_fixture(tmp_path,monkeypatch):
    supervisor,root,states=eta_fixture(tmp_path,monkeypatch)
    states['h5ad'].update(status='finished_with_unresolved_sources',planned_libraries=1801,
        completed_libraries=1801,results=[{'status':'blocked_processing_error',
            'error':'FileNotFoundError: old project path'} for _ in range(86)])
    states['geo'].update(status='complete_selected_scope',completed_matrix_assets=7)
    states['non_geo']['status']='complete'
    directory=root/'reports/mathys_path_recovery_20261129'
    recovery={'status':'running','pid':123,'started_UTC':'2026-11-28T16:00:00+00:00',
        'retry_plan_sha256':'a'*64,'retry_libraries':86,'preserved_libraries':1715,
        'canonical_status_changed':False,'retry_status':str(directory/'retry_qc_status.json')}
    retry={'status':'running','pid':123,'started_UTC':'2026-11-28T16:01:00+00:00',
        'jobplan_sha256':'a'*64,'planned_libraries':86,'completed_libraries':3}
    write(directory/'recovery_status.json',recovery);write(directory/'retry_qc_status.json',retry)
    return supervisor,root,states,directory,recovery,retry


def test_eta_shows_running_mathys_subset_without_releasing_canonical_gate(tmp_path,monkeypatch):
    supervisor,root,states,directory,recovery,retry=mathys_recovery_fixture(tmp_path,monkeypatch)
    report=supervisor.update_eta(states,[])
    progress=report['mathys_path_recovery']
    assert progress['status']=='running' and progress['current_run_progress_verified']
    assert progress['completed_libraries']==3 and progress['planned_libraries']==86
    assert progress['preserved_libraries']==1715 and not progress['canonical_status_changed']
    assert report['status']=='blocked' and report['integration_blockers'][0]['failed_libraries']==86
    assert report['integration_ETA_KST_range'] is None and report['first_model_evaluation_ETA_KST_range'] is None
    assert not report['model_automatic_continuation_enabled']
    text=(root/'reports/ETA_20261126.md').read_text()
    assert 'Mathys 경로 복구 재처리: **진행 중** — 3/86 capture' in text
    assert '기존 H5AD 오류 기록은 유지' in text


@pytest.mark.parametrize('stale_field,stale_value',[
    ('pid',456),('jobplan_sha256','b'*64),('started_UTC','2026-11-28T15:59:00+00:00')])
def test_eta_recovery_does_not_reuse_previous_run_complete_count(tmp_path,monkeypatch,stale_field,stale_value):
    supervisor,root,states,directory,recovery,retry=mathys_recovery_fixture(tmp_path,monkeypatch)
    retry.update(status='complete',completed_libraries=86)
    retry[stale_field]=stale_value;write(directory/'retry_qc_status.json',retry)
    report=supervisor.update_eta(states,[])
    assert report['mathys_path_recovery']['status']=='running'
    assert not report['mathys_path_recovery']['current_run_progress_verified']
    assert report['mathys_path_recovery']['completed_libraries']==0
    assert report['integration_ETA_KST_range'] is None
    text=(root/'reports/ETA_20261126.md').read_text()
    assert '86/86 capture' not in text and '이번 실행의 QC 진행 기록을 기다린다' in text


@pytest.mark.parametrize('status,pid,completed,label',[
    ('prepared',None,0,'준비 완료·미실행'),('running',456,3,'중단됨'),
    ('complete',123,86,'검증·게시 완료')])
def test_eta_recovery_prepared_stopped_complete_are_distinct(tmp_path,monkeypatch,status,pid,completed,label):
    supervisor,root,states,directory,recovery,retry=mathys_recovery_fixture(tmp_path,monkeypatch)
    recovery.update(status=status,pid=pid,canonical_status_changed=status=='complete')
    if pid is not None:retry['pid']=pid
    if status=='complete':
        retry.update(status='complete',completed_libraries=86)
        states['h5ad'].update(status='complete',results=[])
    write(directory/'recovery_status.json',recovery);write(directory/'retry_qc_status.json',retry)
    report=supervisor.update_eta(states,[])
    assert report['mathys_path_recovery']['status']==('stopped' if status=='running' else status)
    assert report['mathys_path_recovery']['completed_libraries']==completed
    assert report['integration_ETA_KST_range'] is None
    assert report['status']!='integration_complete'  # Scoped recovery never means merged master.
    assert not report['model_automatic_continuation_enabled']
    assert label in (root/'reports/ETA_20261126.md').read_text()


def test_eta_removes_old_recovery_progress_if_status_file_disappears(tmp_path,monkeypatch):
    supervisor,root,states,directory,recovery,retry=mathys_recovery_fixture(tmp_path,monkeypatch)
    assert supervisor.update_eta(states,[])['mathys_path_recovery']
    (directory/'recovery_status.json').unlink()
    report=supervisor.update_eta(states,[])
    assert report['mathys_path_recovery'] is None
    assert 'Mathys 경로 복구 재처리' not in (root/'reports/ETA_20261126.md').read_text()
