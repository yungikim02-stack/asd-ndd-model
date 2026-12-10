import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import parallel_h5ad_qc as parallel
from common_qc import QCConfig


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n')


def source_fixture(root,sid,counts,libraries):
    genes=['ENSG00000000001','ENSG00000000002']
    var=pd.DataFrame({'gene_symbol':['G1','G2']},index=genes)
    path=root/f'{sid}.h5ad'
    ad.AnnData(sparse.csr_matrix(counts,dtype=np.int32),var=var).write_h5ad(path)
    obs=pd.DataFrame({'source_row':np.arange(len(counts)),
        'source_cell_id':[sid+':cell'+str(i) for i in range(len(counts))],
        'study':'study','donor_link_status':'source_reported','cell_type':'Neuron',
        'library_id':libraries,'library_resolution':'documented_capture',
        'capture_identity_verified':True,'donor_id':'','diagnosis_original':'',
        'diagnosis':'','diagnosis_missing':True,'region':'brain','sex':'',
        'cell_equivalence_key':''})
    spec={'source_id':sid,'path':str(path),'matrix_key':'X','capture_identity_verified':True,
        'status':'metadata_adapter_available'}
    return spec,obs,var


def make_plan(root,fixtures):
    manifest=root/'manifests/h5ad_sources_20261126.json'
    write_json(manifest,{'sources':[entry[0] for entry in fixtures]})
    reference=root/'metadata/reference.json'
    write_json(reference,{'symbol_to_ids':{},'id_to_symbols':{},'mitochondrial_ids':[],'sources':[]})
    lookup={entry[0]['source_id']:(entry[1],entry[2]) for entry in fixtures}
    def metadata_only(spec):
        obs,var=lookup[spec['source_id']]
        return obs.copy(),var.copy()
    config=QCConfig(minimum_genes=1,minimum_umi=1,minimum_cells_per_library=1,umi_mad_multiplier=100.)
    path=parallel.prepare_plan(manifest,root/'staging/jobs',root/'processed/libraries',
        root=root,reference_path=reference,config=config,metadata_loader=metadata_only)
    return path


def test_prepare_joins_two_sources_in_one_capture_without_qc_or_cohort_pickle(tmp_path):
    a=source_fixture(tmp_path,'A',[[1,0],[2,0]],['study:pool']*2)
    b=source_fixture(tmp_path,'B',[[3,0],[4,0]],['study:pool']*2)
    status=tmp_path/'reports/h5ad_qc_status_20261126.json'
    write_json(status,{'status':'running','pid':99999999,'completed_libraries':4})
    original=status.read_bytes()
    plan_path=make_plan(tmp_path,[a,b]);plan=json.loads(plan_path.read_text())
    assert status.read_bytes()==original
    assert len(plan['jobs'])==1 and plan['jobs'][0]['input_rows']==4
    assert [m['source_id'] for m in plan['jobs'][0]['members']]==['A','B']
    assert plan['source_metadata_rows']==4 and plan['prepared_complete']
    assert not plan['counts_read_during_preparation']
    assert not plan['whole_cohort_DataFrames_sent_to_workers']
    for member in plan['jobs'][0]['members']:
        selected=pd.read_parquet(member['obs_path'])
        assert selected.source_row.tolist()==[0,1]
        assert selected.study_id.eq('study').all()
        assert selected.cell_type_original.eq('Neuron').all()
        assert selected.label_known.eq(False).all()
        assert 'source_row' not in member # only paths/digests/row counts cross process boundaries


def test_spawn_real_qc_combines_all_source_rows_and_resumes_exactly(tmp_path):
    fixtures=[source_fixture(tmp_path,'A',[[1,0],[2,0]],['study:pool']*2),
              source_fixture(tmp_path,'B',[[3,0],[4,0]],['study:pool']*2)]
    plan_path=make_plan(tmp_path,fixtures)
    result=parallel.run_plan(plan_path,workers=1,test_scores_by_library={'study:pool':[.1,.4,.2,.3]})
    assert result['status']=='complete' and result['process_start_method']=='spawn'
    assert result['input_cells']==4 and result['kept_cells']==3
    plan=json.loads(plan_path.read_text());output=Path(plan['jobs'][0]['output'])
    data=ad.read_h5ad(output/'singlets.h5ad')
    np.testing.assert_array_equal(data.X.toarray(),[[1,0],[3,0],[4,0]])
    assert data.obs.dataset.tolist()==['A','B','B']
    assert data.obs.source_row.tolist()==[0,0,1]
    assert data.obs.qc_doublet_score.tolist()==[.1,.2,.3]
    assert not data.obs.label_known.any()
    before=(output/'summary.json').read_bytes()
    resumed=parallel.run_plan(plan_path,workers=1,test_scores_by_library={'study:pool':[]})
    assert resumed['status']=='complete' and resumed['results'][0]['reused_completed_library']
    assert (output/'summary.json').read_bytes()==before


def test_two_spawned_workers_execute_concurrently_with_isolated_score_fixtures(tmp_path):
    fixture=source_fixture(tmp_path,'A',[[1,0],[2,0],[3,0],[4,0]],
        ['study:one','study:one','study:two','study:two'])
    plan_path=make_plan(tmp_path,[fixture]);barrier=tmp_path/'worker_barrier'
    scores={'study:one':{'scores':[.1,.4],'barrier_dir':str(barrier)},
            'study:two':{'scores':[.4,.1],'barrier_dir':str(barrier)}}
    result=parallel.run_plan(plan_path,workers=2,test_scores_by_library=scores)
    assert result['status']=='complete' and result['kept_cells']==2
    assert len(result['worker_pids'])==2
    assert len(list(barrier.iterdir()))==2
    plan=json.loads(plan_path.read_text())
    kept={job['library_id']:ad.read_h5ad(Path(job['output'])/'singlets.h5ad').X.toarray().tolist()
          for job in plan['jobs']}
    assert kept=={'study:one':[[1,0]],'study:two':[[4,0]]}


def test_verified_nvme_read_path_preserves_canonical_provenance_and_qc(tmp_path):
    from source_read_mirrors import copy_verified
    fixture=source_fixture(tmp_path,'A',[[1,0],[2,0],[3,0]],['study:one']*3)
    plan_path=make_plan(tmp_path,[fixture]);plan=json.loads(plan_path.read_text())
    original=Path(fixture[0]['path'])
    proof=copy_verified(original,tmp_path/'NVMe/A.h5ad',reserve_bytes=0)
    manifest=tmp_path/'read_mirrors.json'
    write_json(manifest,{'complete':True,'changes_QC_or_canonical_provenance':False,'entries':[proof]})
    result=parallel.run_plan(plan_path,workers=1,test_scores_by_library={'study:one':[.1,.4,.2]},
        read_mirrors_path=manifest)
    assert result['status']=='complete' and result['kept_cells']==2
    record=result['results'][0]
    assert record['source_stats']['A']['path']==str(original)
    assert record['physical_count_reads']==[{'canonical_path':str(original),
        'physical_path':str(tmp_path/'NVMe/A.h5ad'),'calls':1,'rows':3}]
    output=Path(plan['jobs'][0]['output'])
    saved=json.loads((output/'summary.json').read_text())
    assert saved['source_stats']['A']['path']==str(original)
    np.testing.assert_array_equal(ad.read_h5ad(output/'singlets.h5ad').X.toarray(),[[1,0],[3,0]])
    before=(output/'summary.json').read_bytes()
    resumed=parallel.run_plan(plan_path,workers=1,test_scores_by_library={'study:one':[]},read_mirrors_path=manifest)
    assert resumed['results'][0]['physical_count_reads']==[]
    assert (output/'summary.json').read_bytes()==before


def test_changed_raw_source_refused_before_spawn(tmp_path):
    fixture=source_fixture(tmp_path,'A',[[1,0]],['study:one'])
    plan_path=make_plan(tmp_path,[fixture])
    path=Path(fixture[0]['path']);path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='raw count source changed'):
        parallel.run_plan(plan_path,workers=1)
    assert not (tmp_path/'reports/h5ad_qc_status_20261126.json').exists()


def test_fragment_digest_failure_is_blocked_and_never_passed(tmp_path):
    fixture=source_fixture(tmp_path,'A',[[1,0]],['study:one'])
    plan_path=make_plan(tmp_path,[fixture]);plan=json.loads(plan_path.read_text())
    member=plan['jobs'][0]['members'][0]
    Path(member['obs_path']).write_bytes(b'corrupted metadata')
    result=parallel.run_plan(plan_path,workers=1,test_scores_by_library={'study:one':[.1]})
    assert result['status']=='finished_with_unresolved_sources'
    assert result['results'][0]['status']=='blocked_processing_error'
    assert not (Path(plan['jobs'][0]['output'])/'singlets.h5ad').exists()


@pytest.mark.parametrize('coordinator_status',['running','interrupted','failed'])
def test_active_coordinator_is_not_silently_overwritten(tmp_path,coordinator_status):
    fixture=source_fixture(tmp_path,'A',[[1,0]],['study:one'])
    plan_path=make_plan(tmp_path,[fixture])
    status=tmp_path/'reports/h5ad_qc_status_20261126.json'
    # Parent PID stays alive, but no process is signalled or terminated by the runner.
    import os
    write_json(status,{'status':coordinator_status,'pid':os.getppid()})
    with pytest.raises(RuntimeError,match='still active'):
        parallel.run_plan(plan_path,workers=1)
    assert json.loads(status.read_text())['pid']==os.getppid()


def test_fake_scorer_forbidden_outside_pytest(tmp_path,monkeypatch):
    monkeypatch.delenv('PYTEST_CURRENT_TEST',raising=False)
    with pytest.raises(ValueError,match='regression tests'):
        parallel.run_plan(tmp_path/'missing_plan.json',test_scores_by_library={})


def test_changed_qc_configuration_does_not_reuse_job_plan(tmp_path):
    fixture=source_fixture(tmp_path,'A',[[1,0]],['study:one'])
    plan_path=make_plan(tmp_path,[fixture]);plan=json.loads(plan_path.read_text())
    with pytest.raises(ValueError,match='different sources/reference/QC'):
        parallel.prepare_plan(plan['signature']['manifest_path'],plan_path.parent,
            root=tmp_path,reference_path=plan['signature']['reference_path'],
            config=QCConfig(),metadata_loader=lambda spec:(fixture[1],fixture[2]))


@pytest.mark.parametrize('state,expected',[('Z',False),('X',False),('R',True),('S',True)])
def test_exited_unreaped_process_does_not_block_resume(monkeypatch,state,expected):
    monkeypatch.setattr(parallel.os,'kill',lambda pid,signal:None)
    # Parentheses are legal in process names; the state follows the last one.
    monkeypatch.setattr(parallel.Path,'read_text',lambda path:f'42 (worker (qc)) {state} 1 0 0')
    assert parallel._pid_alive(42) is expected


@pytest.mark.parametrize('pid',[None,'invalid',0,-1])
def test_invalid_coordinator_pid_is_inactive(pid):
    assert parallel._pid_alive(pid) is False
