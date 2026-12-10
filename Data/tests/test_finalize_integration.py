import json
from pathlib import Path
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import finalize_integration as final
from merge_shards import CORE_OBS


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n')


def fixture_root(root, sources):
    write_json(root/'manifests/h5ad_sources_20261126.json',{'sources':[
        {'source_id':name,'expected_cells':count} for name,count in sources.items()]})
    write_json(root/'manifests/geo_sources_20261126.json',{'studies':[]})
    write_json(root/'manifests/non_geo_sources_20261126.json',{'sources':[]})
    for job in final.JOB_NAMES:
        write_json(root/'reports'/f'{job}_status_20261126.json',{'status':'complete'})


def make_shard(root,name,diagnoses,donors=None,pathology=False):
    directory=root/'processed/libraries'/name;directory.mkdir(parents=True)
    n=len(diagnoses)
    obs=pd.DataFrame(index=pd.Index([f'{name}:{i}' for i in range(n)],name='cell_id'))
    for column in CORE_OBS:obs[column]=''
    obs['dataset']=name;obs['study_id']=name;obs['source_cell_id']=[f'C{i}' for i in range(n)]
    obs['source_row']=np.arange(n);obs['library_id']=name+':capture';obs['library_resolution']='documented_capture'
    obs['donor_id']=pd.Categorical(donors if donors is not None else ['D1']*n)
    obs['donor_mapping_status']='source_reported_id'
    obs['diagnosis_original']=diagnoses;obs['diagnosis']=diagnoses
    obs['label_known']=[bool(d) for d in diagnoses]
    obs['qc_n_counts']=np.arange(1,n+1);obs['qc_n_genes']=1
    obs['qc_pct_mito']=np.nan;obs['qc_mito_evaluated']=False;obs['qc_doublet_score']=.1;obs['qc_pass']=True
    if pathology:obs['diagnosis_basis']='Pathologic_diagnosis_of_AD'
    var=pd.DataFrame({'symbol':['G'],'id_mapping_status':['ensembl_id'],'mito':[False]},index=['ENSG_TEST'])
    path=directory/'singlets.h5ad'
    data=ad.AnnData(sparse.csr_matrix(np.arange(1,n+1)[:,None],dtype=np.int32),obs=obs,var=var)
    data.write_h5ad(path)
    write_json(directory/'summary.json',{'status':'passed','library_id':name+':capture',
        'input_cells':n,'kept_cells':n,'source_rows':{name:n},'output_shard':str(path)})
    return path


@pytest.mark.parametrize('status',['running','preparing_metadata','failed','finished_with_unresolved_sources','pilot_limit_completed'])
def test_incomplete_job_refuses_before_any_merge(tmp_path,monkeypatch,status):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'reports/geo_qc_status_20261126.json',{'status':status})
    monkeypatch.setattr(final,'merge_h5ad_shards',lambda *a,**k:pytest.fail('must not merge incomplete jobs'))
    result=final.finalize(tmp_path)
    assert result['status']=='blocked' and not result['complete']
    assert any(b.get('job')=='geo_qc' for b in result['blockers'])
    assert not Path(result['output']).exists()


def test_missing_required_non_geo_job_blocks(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    (tmp_path/'reports/non_geo_qc_status_20261126.json').unlink()
    result=final.finalize(tmp_path)
    assert not result['complete']
    assert any(b.get('reason')=='required_job_status_missing' for b in result['blockers'])


def test_terminal_job_with_nested_pending_record_still_blocks(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'reports/geo_qc_status_20261126.json',{'status':'complete_selected_scope',
        'pending_or_excluded':[{'source_id':'GSE_PENDING','status':'pending_source_reader'}]})
    assert not final.check_status_gate(tmp_path)['passed']
    assert final.finalize(tmp_path)['status']=='blocked'


def test_all_geo_status_overrides_legacy_complete_status(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'reports/geo_all_qc_status_20261126.json',{'status':'running'})
    report=final.finalize(tmp_path)
    assert report['status']=='blocked'
    assert report['job_status_gate']['jobs']['geo_qc']['path'].endswith('geo_all_qc_status_20261126.json')


def test_resolved_historical_geo_error_is_recorded_not_permanently_blocking(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'processed/libraries/old_asset_error/processing_error.json',
        {'source_id':'A','asset_id':'old_limit_attempt','status':'blocked_processing_error','error':'old reader limit'})
    write_json(tmp_path/'reports/geo_all_qc_status_20261126.json',{'status':'complete_selected_scope',
        'planned_matrix_assets':1,'completed_matrix_assets':1,
        'results':[{'status':'passed','source_rows':{'A':1}}],'pending_or_excluded':[]})
    report=final.finalize(tmp_path)
    assert report['complete']
    assert len(report['historical_processing_errors_resolved_by_current_job'])==1


def test_active_geo_errors_are_not_relabelled_as_historical(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'processed/libraries/current_error/processing_error.json',
        {'source_id':'A','asset_id':'still_running','status':'blocked_processing_error'})
    write_json(tmp_path/'reports/geo_all_qc_status_20261126.json',{'status':'running',
        'planned_matrix_assets':2,'completed_matrix_assets':1,'results':[{'status':'passed','source_rows':{'A':1}}]})
    report=final.finalize(tmp_path)
    assert not report['complete'] and not report['historical_processing_errors_resolved_by_current_job']
    assert any(b.get('reason')=='unresolved_library_processing_error' for b in report['blockers'])


def test_source_scope_and_duplicate_exclusions_need_explicit_reasons(tmp_path):
    fixture_root(tmp_path,{})
    path=tmp_path/'reports/geo_qc_status_20261126.json'
    write_json(path,{'status':'complete_selected_scope','pending_or_excluded':[
        {'source_id':'DUP','status':'excluded_duplicate_source','reason':'exact original capture and count identity verified'}]})
    gate=final.check_status_gate(tmp_path)
    assert gate['passed'] and gate['explicit_exclusions']
    write_json(path,{'status':'complete_selected_scope','pending_or_excluded':[
        {'source_id':'DUP','status':'excluded_duplicate_source'}]})
    assert not final.check_status_gate(tmp_path)['passed']
    write_json(path,{'status':'complete_selected_scope','pending_or_excluded':[
        {'source_id':'DUP','status':'blocked_processing_error','reason':'missing reader'}]})
    assert not final.check_status_gate(tmp_path)['passed']


def test_failed_scrublet_never_becomes_allowable_scope_exclusion(tmp_path):
    fixture_root(tmp_path,{})
    folder=tmp_path/'processed/libraries/failed'
    write_json(folder/'summary.json',{'status':'excluded_scrublet_failure','kept_cells':0,
        'source_rows':{'A':300},'scrublet_error':'dependency failure'})
    report=final.collect_completed_shards(tmp_path)
    assert not report['shard_paths'] and report['blockers']
    assert not report['QC_exclusions']


def test_small_library_exclusion_counts_as_qc_disposition(tmp_path):
    fixture_root(tmp_path,{})
    folder=tmp_path/'processed/libraries/small'
    write_json(folder/'summary.json',{'status':'excluded_insufficient_post_doublet_cells',
        'kept_cells':0,'source_rows':{'A':310},'minimum_cells_per_library':300})
    report=final.collect_completed_shards(tmp_path)
    assert not report['blockers'] and len(report['QC_exclusions'])==1
    assert report['input_rows_by_source']=={'A':310}


@pytest.mark.parametrize('expected',[{'A':1,'B':4},{'A':2}])
def test_missing_source_or_incomplete_row_coverage_blocks(tmp_path,monkeypatch,expected):
    fixture_root(tmp_path,expected);make_shard(tmp_path,'A',['ASD'])
    monkeypatch.setattr(final,'merge_h5ad_shards',lambda *a,**k:pytest.fail('coverage gate must run first'))
    report=final.finalize(tmp_path)
    assert report['status']=='blocked'
    assert any(b['reason'] in {'in_scope_source_has_no_QC_disposition','source_row_coverage_incomplete'} for b in report['blockers'])


def test_donor_audit_detects_new_global_conflict_and_separates_pathology(tmp_path):
    a=make_shard(tmp_path,'A',['ASD',''],donors=['NEW_DONOR',None])
    b=make_shard(tmp_path,'B',['Dup15q'],donors=['NEW_DONOR'])
    c=make_shard(tmp_path,'C',['AD_pathology_negative'],donors=['NEW_DONOR'],pathology=True)
    report=final.audit_master_metadata([a,b,c],tmp_path/'audit')
    assert report['cells']==4 and report['unknown_donor_cells']==1 and report['unknown_label_cells']==1
    assert report['clinical_label_conflict_donors']==1 and report['pathology_label_conflict_donors']==0
    assert report['cross_semantic_donors']==1
    donors=pd.read_csv(report['sidecars']['donor_audit'],sep='\t',keep_default_na=False)
    assert donors.donor_id.tolist()==['NEW_DONOR']
    assert not donors.iloc[0].clinical_single_label_training_eligible
    assert donors.iloc[0].donor_diagnosis_heterogeneous
    assert donors.iloc[0].donor_crossstudy_identity_unverified
    assert json.loads(donors.iloc[0].clinical_label_sets_json)==[['ASD'],['Dup15q']]
    with h5py.File(a,'r') as handle:
        obs=final.read_elem(handle['obs'])
        assert obs.diagnosis_original.tolist()==['ASD','']


def test_pathology_and_clinical_labels_alone_are_not_conflict(tmp_path):
    a=make_shard(tmp_path,'A',['Control'],donors=['D'])
    b=make_shard(tmp_path,'B',['AD_pathology_positive'],donors=['D'],pathology=True)
    report=final.audit_master_metadata([a,b],tmp_path/'audit')
    assert report['clinical_label_conflict_donors']==0
    assert report['pathology_label_conflict_donors']==0 and report['cross_semantic_donors']==1


def test_metadata_audit_does_not_read_expression(tmp_path,monkeypatch):
    path=make_shard(tmp_path,'A',['ASD'])
    original=final.read_elem
    def metadata_only(node,*args,**kwargs):
        assert node.name=='/obs'
        return original(node,*args,**kwargs)
    monkeypatch.setattr(final,'read_elem',metadata_only)
    assert final.audit_master_metadata([path],tmp_path/'audit')['expression_values_read'] is False


def test_complete_gate_stream_merge_and_sidecar_pointer(tmp_path):
    fixture_root(tmp_path,{'A':2,'B':1})
    a=make_shard(tmp_path,'A',['Control','ASD'],donors=['D0','D1'])
    b=make_shard(tmp_path,'B',['Dup15q'],donors=['D2'])
    report=final.finalize(tmp_path,chunk_rows=1)
    assert report['status']=='complete' and report['complete'] and report['count_merge_complete']
    assert report['metadata_audit']['cells']==3 and report['merge']['shape']==[3,1]
    result=ad.read_h5ad(report['output'])
    np.testing.assert_array_equal(result.X.toarray(),[[1],[2],[1]])
    assert result.obs.diagnosis_original.tolist()==['Control','ASD','Dup15q']
    assert result.obs.donor_id_available.tolist()==[True,True,True]
    assert result.obs.donor_diagnosis_heterogeneous.tolist()==[False,False,False]
    assert result.obs.single_diagnosis_donor_eligible.tolist()==[True,True,True]
    assert Path(result.uns['integration']['master_metadata_audit_sidecar']).exists()
    assert Path(result.uns['integration']['completion_manifest_sidecar']).exists()
    saved=json.loads((tmp_path/'reports/integration_manifest.json').read_text())
    assert saved['complete'] and saved['merge']['raw_count_sum']==4
    assert saved['backed_fancy_index_check']['passed']
    assert saved['master_donor_flags']['complete']
    with pytest.raises(FileExistsError):final.finalize(tmp_path)
    assert json.loads((tmp_path/'reports/integration_manifest.json').read_text())['complete']


def test_actual_backed_noncontiguous_rows_and_reordered_columns(tmp_path):
    fixture_root(tmp_path,{'A':3})
    path=make_shard(tmp_path,'A',['ASD']*3,donors=['D0','D1','D2'])
    original=ad.read_h5ad(path)
    obs=original.obs.copy();obs['qc_n_counts']=[3,7,11];obs['qc_n_genes']=2
    var=pd.DataFrame({'symbol':['G1','G2'],'id_mapping_status':['ensembl_id']*2,'mito':[False]*2},index=['G1','G2'])
    ad.AnnData(sparse.csr_matrix([[1,2],[3,4],[5,6]],dtype=np.int32),obs=obs,var=var).write_h5ad(path)
    report=final.finalize(tmp_path)
    assert report['backed_fancy_index_check']['passed']
    backed=ad.read_h5ad(report['output'],backed='r')
    try:
        selected=backed.X[np.array([2,0]),:]
        assert selected.indices.dtype==selected.indptr.dtype
        np.testing.assert_array_equal(selected[:,np.array([1,0])].toarray(),[[6,5],[2,1]])
    finally:backed.file.close()


def test_mixed_master_csr_indices_refused_even_if_shape_is_valid(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    report=final.finalize(tmp_path)
    with h5py.File(report['output'],'a') as handle:
        values=handle['X/indices'][()].astype(np.int32)
        del handle['X/indices'];handle['X'].create_dataset('indices',data=values)
    with pytest.raises(RuntimeError,match='both be int64'):
        final.verify_backed_fancy_indexing(report['output'])


def test_merge_failure_cannot_claim_complete(tmp_path,monkeypatch):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    def failure(*args,**kwargs):raise RuntimeError('synthetic disk failure')
    monkeypatch.setattr(final,'merge_h5ad_shards',failure)
    with pytest.raises(RuntimeError,match='disk failure'):final.finalize(tmp_path)
    report=json.loads((tmp_path/'reports/integration_manifest.json').read_text())
    assert report['status']=='failed' and report['complete'] is False


def test_bypass_restricted_to_tests_and_never_certifies_all_sources(tmp_path,monkeypatch):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    (tmp_path/'reports/geo_qc_status_20261126.json').unlink()
    monkeypatch.delenv('PYTEST_CURRENT_TEST',raising=False)
    with pytest.raises(ValueError,match='regression tests'):final.finalize(tmp_path,require_complete=False)
    monkeypatch.setenv('PYTEST_CURRENT_TEST','synthetic_fixture_only')
    report=final.finalize(tmp_path,require_complete=False)
    assert report['status']=='complete_regression_fixture' and not report['complete']
    assert report['count_merge_complete'] and report['regression_test_bypass']


def test_master_flags_use_global_conflicts_and_leave_every_row_and_count(tmp_path):
    fixture_root(tmp_path,{'A':3,'B':1,'C':1})
    make_shard(tmp_path,'A',['ASD','Control','ASD|SCZ'],donors=['NEW','', 'COMORBID'])
    make_shard(tmp_path,'B',['Dup15q'],donors=['NEW'])
    make_shard(tmp_path,'C',[''],donors=['NO_LABEL'])
    report=final.finalize(tmp_path)
    master=ad.read_h5ad(report['output'])
    assert master.shape==(5,1) and master.X.sum()==8
    assert master.obs.diagnosis_original.tolist()==['ASD','Control','ASD|SCZ','Dup15q','']
    assert master.obs.donor_id_available.tolist()==[True,False,True,True,True]
    assert master.obs.donor_diagnosis_heterogeneous.tolist()==[True,False,False,True,False]
    assert master.obs.single_diagnosis_donor_eligible.tolist()==[False]*5
    assert report['metadata_audit']['donor_count_unit'].startswith('canonical/source donor groups')


def test_bounded_flags_keep_pathology_separate_from_clinical_without_full_obs_read(tmp_path,monkeypatch):
    fixture_root(tmp_path,{'A':1,'B':1})
    a=make_shard(tmp_path,'A',['Control'],donors=['D'])
    b=make_shard(tmp_path,'B',['AD_pathology_positive'],donors=['D'],pathology=True)
    audit=final.audit_master_metadata([a,b],tmp_path/'audit')
    output=tmp_path/'master.h5ad'
    final.merge_h5ad_shards([a,b],output,tmp_path/'merged')
    monkeypatch.setattr(final,'read_elem',lambda *a,**k:pytest.fail('must not reload full obs'))
    flags=final.add_master_donor_flags(output,audit,chunk_rows=1)
    assert flags['full_obs_loaded'] is False and flags['expression_values_read'] is False
    result=ad.read_h5ad(output)
    assert result.obs.donor_diagnosis_heterogeneous.tolist()==[False,False]
    assert result.obs.single_diagnosis_donor_eligible.tolist()==[True,True]
    assert result.obs.diagnosis.tolist()==['Control','AD_pathology_positive']
    assert 'clinical/pathology task separately' in result.uns['integration']['computed_donor_flag_definitions']['single_diagnosis_donor_eligible']


@pytest.mark.parametrize('missing_boolean',[False,True])
def test_bounded_nullable_boolean_roundtrip_reads_only_requested_rows(tmp_path,monkeypatch,missing_boolean):
    path=tmp_path/'nullable.h5'
    with h5py.File(path,'w') as handle:
        final.write_elem(handle,'label_known',pd.array([True,False,pd.NA,True,pd.NA,False],dtype='boolean'))
    with h5py.File(path,'r') as handle:
        assert handle['label_known'].attrs['encoding-type']=='nullable-boolean'
        original_getitem=h5py.Dataset.__getitem__;reads=[]
        def bounded_getitem(dataset,key):
            if dataset.name in {'/label_known/values','/label_known/mask'}:
                assert isinstance(key,slice) and key.start==1 and key.stop==5
                reads.append(dataset.name)
            return original_getitem(dataset,key)
        monkeypatch.setattr(h5py.Dataset,'__getitem__',bounded_getitem)
        result=final._read_obs_column_chunk(handle,'label_known',1,5,missing_boolean=missing_boolean)
    assert result.dtype==np.dtype(bool)
    np.testing.assert_array_equal(result,[False,missing_boolean,True,missing_boolean])
    assert reads==['/label_known/values','/label_known/mask']


@pytest.mark.parametrize('malformation',['missing_mask','wrong_shape','wrong_rank','wrong_dtype'])
def test_bounded_nullable_boolean_rejects_invalid_storage(tmp_path,malformation):
    with h5py.File(tmp_path/'invalid.h5','w') as handle:
        node=handle.create_group('label_known');node.attrs['encoding-type']='nullable-boolean'
        node.create_dataset('values',data=np.zeros((2,1) if malformation=='wrong_rank' else 2,dtype=bool))
        if malformation!='missing_mask':
            node.create_dataset('mask',data=np.zeros(1 if malformation=='wrong_shape' else 2,
                dtype=np.int8 if malformation=='wrong_dtype' else bool))
        with pytest.raises(ValueError,match='nullable boolean'):
            final._read_obs_column_chunk(handle,'label_known',0,1)


def test_nullable_flags_fail_closed_and_match_explicit_booleans_without_changing_data(tmp_path,monkeypatch):
    shard=make_shard(tmp_path,'A',['Control']*6,donors=['D']*6)
    audit=final.audit_master_metadata([shard],tmp_path/'audit')
    expected=[True,False,False,False,False,True]
    flags_by_encoding={}
    for encoding in ['plain','nullable']:
        output=tmp_path/f'{encoding}.h5ad'
        final.merge_h5ad_shards([shard],output,tmp_path/f'{encoding}_metadata')
        known=pd.array([True,False,pd.NA,True,True,True],dtype='boolean')
        review=pd.array([False,False,False,pd.NA,True,False],dtype='boolean')
        with h5py.File(output,'a') as handle:
            for name,values,fill in [('label_known',known,False),('clinical_metadata_review_required',review,True)]:
                del handle['obs'][name]
                final.write_elem(handle['obs'],name,values if encoding=='nullable' else np.asarray(values.fillna(fill),dtype=bool))
        before=ad.read_h5ad(output)
        with monkeypatch.context() as patch:
            patch.setattr(final,'read_elem',lambda *a,**k:pytest.fail('must not reload full obs'))
            flags=final.add_master_donor_flags(output,audit,chunk_rows=2)
        after=ad.read_h5ad(output)
        assert flags['full_obs_loaded'] is False and flags['expression_values_read'] is False
        assert after.obs.single_diagnosis_donor_eligible.tolist()==expected
        assert after.obs.donor_id_available.tolist()==[True]*6
        assert after.obs.donor_diagnosis_heterogeneous.tolist()==[False]*6
        np.testing.assert_array_equal(after.X.toarray(),before.X.toarray())
        pd.testing.assert_frame_equal(after.obs[before.obs.columns],before.obs)
        flags_by_encoding[encoding]=after.obs[flags['columns']]
        with pytest.raises(ValueError,match='master already has computed donor flag'):
            final.add_master_donor_flags(output,audit,chunk_rows=2)
    pd.testing.assert_frame_equal(flags_by_encoding['plain'],flags_by_encoding['nullable'])


def non_geo_children_fixture(root, *, origin_required=False):
    fixture_root(root,{'A':1});make_shard(root,'A',['Control'],donors=['D0'])
    children=['brainscope::cohort::one','brainscope::cohort::two']
    for i in range(len(children)):ad.AnnData(sparse.csr_matrix([[1]],dtype=np.int32)).write_h5ad(root/f'{i}.h5ad')
    write_json(root/'manifests/non_geo_sources_20261126.json',{'sources':[{'source_id':'brainscope','status':'ready'}]})
    write_json(root/'manifests/h5ad_non_geo_converted_20261126.json',{'entries':[
        {'source_id':child,'parent_source_id':'brainscope','path':str(root/f'{i}.h5ad'),
            'conversion_complete':True,'requires_origin_audit':origin_required}
        for i,child in enumerate(children)]})
    write_json(root/'reports/non_geo_entry_dispositions_20261126.json',{'entries':[
        {'source_id':child,'parent_source_id':'brainscope','source_input_rows':1,'QC_source_rows':1,
            'origin_excluded_rows':0,'reference_only_rows':0,'pending_rows':0}
        for child in children]})
    return children


def test_partial_non_geo_child_group_cannot_certify_parent_coverage(tmp_path):
    children=non_geo_children_fixture(tmp_path)
    make_shard(tmp_path,children[0],['ASD'],donors=['D1'])
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':children[0],'parent_source_id':'brainscope','status':'passed'}]})
    report=final.finalize(tmp_path)
    assert not report['complete']
    assert any(item.get('source_id')==children[1] and item.get('reason')=='non_geo_child_has_no_current_terminal_disposition'
        for item in report['blockers'])
    parent=next(record for record in report['source_coverage'] if record['kind']=='non_geo_parent')
    assert not parent['source_accounted']


def test_all_non_geo_children_and_origin_audits_are_aggregated_to_parent(tmp_path):
    children=non_geo_children_fixture(tmp_path,origin_required=True)
    for i,child in enumerate(children):make_shard(tmp_path,child,['ASD'],donors=[f'D{i+1}'])
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':child,'parent_source_id':'brainscope','status':'passed','origin_audit_status':'resolved'}
            for child in children]})
    report=final.finalize(tmp_path)
    assert report['complete']
    parent=next(record for record in report['source_coverage'] if record['kind']=='non_geo_parent')
    assert parent['source_accounted'] and parent['QC_accounted_input_rows']==2
    assert parent['included_child_source_ids']==children


def test_non_geo_duplicate_child_needs_explicit_disposition_not_counts(tmp_path):
    children=non_geo_children_fixture(tmp_path,origin_required=True)
    make_shard(tmp_path,children[0],['ASD'],donors=['D1'])
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':children[0],'status':'passed','origin_audit_status':'passed'},
            {'source_id':children[1],'status':'excluded_duplicate_source','reason':'original capture and cell/count identity verified'}]})
    path=tmp_path/'reports/non_geo_entry_dispositions_20261126.json';entries=json.loads(path.read_text())
    entries['entries'][1].update(QC_source_rows=0,origin_excluded_rows=1)
    write_json(path,entries)
    report=final.finalize(tmp_path)
    assert report['complete']
    parent=next(record for record in report['source_coverage'] if record['kind']=='non_geo_parent')
    assert parent['explicitly_excluded_child_source_ids']==[children[1]]
    assert parent['QC_accounted_input_rows']==1


def test_non_geo_origin_overlap_audit_cannot_be_replaced_by_qc_pass(tmp_path):
    children=non_geo_children_fixture(tmp_path,origin_required=True)
    for i,child in enumerate(children):make_shard(tmp_path,child,['ASD'],donors=[f'D{i+1}'])
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':child,'status':'passed'} for child in children]})
    report=final.finalize(tmp_path)
    assert not report['complete']
    assert sum(item.get('reason')=='required_origin_overlap_audit_unresolved' for item in report['blockers'])==2


def test_non_geo_parent_without_expanded_manifest_never_completes(tmp_path):
    fixture_root(tmp_path,{'A':1});make_shard(tmp_path,'A',['ASD'])
    write_json(tmp_path/'manifests/non_geo_sources_20261126.json',{'sources':[{'source_id':'brainscope','status':'ready'}]})
    report=final.finalize(tmp_path)
    assert not report['complete']
    assert any(item.get('reason')=='expanded_non_geo_source_manifest_missing' for item in report['blockers'])


def test_partial_origin_exclusion_accounts_all_original_rows(tmp_path):
    children=non_geo_children_fixture(tmp_path,origin_required=True)
    ad.AnnData(sparse.csr_matrix([[1],[1],[1]],dtype=np.int32)).write_h5ad(tmp_path/'0.h5ad')
    make_shard(tmp_path,children[0],['ASD','ASD'],donors=['D1','D1'])
    make_shard(tmp_path,children[1],['ASD'],donors=['D2'])
    disposition=tmp_path/'reports/non_geo_entry_dispositions_20261126.json';data=json.loads(disposition.read_text())
    data['entries'][0].update(source_input_rows=3,QC_source_rows=2,origin_excluded_rows=1,origin_audit_status='resolved')
    data['entries'][1]['origin_audit_status']='resolved';write_json(disposition,data)
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':child,'status':'passed'} for child in children]})
    report=final.finalize(tmp_path)
    assert report['complete'] and report['metadata_audit']['cells']==4
    child=next(record for record in report['source_coverage'] if record['source_id']==children[0])
    assert child['expected_input_rows']==2 and child['origin_disposition']['source_input_rows']==3


@pytest.mark.parametrize('bad_counts',[{'pending_rows':1,'QC_source_rows':0},{'source_input_rows':2},{'QC_source_rows':'invalid'}])
def test_unresolved_or_inconsistent_origin_disposition_never_merges(tmp_path,bad_counts):
    children=non_geo_children_fixture(tmp_path)
    for i,child in enumerate(children):make_shard(tmp_path,child,['ASD'],donors=[f'D{i+1}'])
    disposition=tmp_path/'reports/non_geo_entry_dispositions_20261126.json';data=json.loads(disposition.read_text())
    data['entries'][0].update(bad_counts);write_json(disposition,data)
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':child,'status':'passed'} for child in children]})
    report=final.finalize(tmp_path)
    assert not report['complete'] and report['status']=='blocked'
    assert any(item.get('reason') in {'origin_disposition_has_pending_rows','origin_disposition_row_accounting_invalid'} for item in report['blockers'])


def test_old_passed_duplicate_shard_cannot_reenter_current_master(tmp_path):
    children=non_geo_children_fixture(tmp_path)
    for i,child in enumerate(children):make_shard(tmp_path,child,['ASD'],donors=[f'D{i+1}'])
    path=tmp_path/'reports/non_geo_entry_dispositions_20261126.json';data=json.loads(path.read_text())
    data['entries'][1].update(QC_source_rows=0,origin_excluded_rows=1,status='excluded_duplicate_source',reason='verified identical capture')
    write_json(path,data)
    write_json(tmp_path/'reports/non_geo_qc_status_20261126.json',{'status':'complete',
        'results':[{'source_id':children[0],'status':'passed'},
            {'source_id':children[1],'status':'excluded_duplicate_source','reason':'verified identical capture'}]})
    report=final.finalize(tmp_path)
    assert report['complete'] and report['metadata_audit']['cells']==2
    assert len(report['historical_QC_shards_omitted_by_current_scope'])==1
    assert (tmp_path/'processed/libraries'/children[1]/'singlets.h5ad').exists()


def test_mixed_included_excluded_shard_requires_rebuild(tmp_path):
    shard=tmp_path/'singlets.h5ad'
    result=final.select_in_scope_shards({'shard_paths':[str(shard)],'library_records':[
        {'summary_path':str(tmp_path/'summary.json'),'summary':{'status':'passed',
            'source_rows':{'IN':1,'OUT':1},'output_shard':str(shard)}}]},
        {'explicit_source_exclusions':[{'source_id':'OUT','reason':'verified duplicate'}]})
    assert result['blockers'][0]['reason']=='QC_shard_mixes_currently_excluded_and_included_sources'
    assert not result['omitted_QC_shards']
