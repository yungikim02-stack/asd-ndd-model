"""Numerical guards for donor weighting and RNA-mass interventions."""
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from asd_ndd.gnn_benchmark.data import transform_common_count_row
from asd_ndd.gnn_benchmark.perturbation import _change, _profile
from asd_ndd.gnn_benchmark.evaluation import evaluate_primary


def test_recomputed_library_keeps_rna_outside_the_common_gene_universe():
    # Ten common-gene counts plus ninety unrepresented counts originally.
    data = {"genes": np.array(["A", "B"]), "counts": sparse.csr_matrix([[6., 4.]]),
            "library_sizes": np.array([100.]), "hvg_indices": np.array([0])}
    changed = sparse.csr_matrix([[3., 4.]])
    fixed = transform_common_count_row(data, 0, changed, "library_fixed", hvg=False)
    recomputed = transform_common_count_row(data, 0, changed, "recompute", hvg=False)
    np.testing.assert_allclose(fixed, np.log1p(np.array([3., 4.])*100), rtol=1e-6)
    np.testing.assert_allclose(recomputed, np.log1p(np.array([3., 4.])*10000/97), rtol=1e-6)
    assert not np.allclose(recomputed, np.log1p(np.array([3., 4.])*10000/7))


def test_mass_matched_changes_preserve_requested_rna_and_do_not_mutate_input():
    original = sparse.csr_matrix([[10., 8., 0.]])
    target = _change(original, [0], [-7.5])
    control = _change(original, [1], [-7.5])
    assert target.sum() == original.sum()-7.5
    assert control.sum() == target.sum()
    np.testing.assert_array_equal(original.toarray(), [[10., 8., 0.]])
    with pytest.raises(ValueError):
        _change(original, [1], [-9.])
    positive = _change(original, [1, 2], [2., 5.5])
    assert positive.sum()-original.sum() == 7.5


def test_expression_profile_weights_donors_instead_of_cells():
    obs = pd.DataFrame({"donor_id": ["a", "a", "a", "b"]})
    data = {"obs": obs, "counts": sparse.csr_matrix([[1.], [1.], [1.], [9.]]),
            "library_sizes": np.ones(4)*10}
    mean, detection = _profile(data, np.arange(4), np.array([0]))
    assert mean[0] == 5000.  # (1000 + 9000)/2, not a four-cell average.
    assert detection[0] == 1.


def test_primary_classifier_never_trains_on_test_donors():
    obs = pd.DataFrame({"donor_id": np.repeat(["a", "b", "c", "d"], 2),
                        "cell_type": ["T"]*8, "condition": np.repeat(["control", "ASD", "control", "ASD"], 2),
                        "y": np.repeat([0, 1, 0, 1], 2), "log1p_total_counts": np.ones(8),
                        "log1p_n_genes": np.ones(8), "batch_capture": ["x"]*8,
                        "batch_sequencing": ["y"]*8})
    z = np.c_[obs.y.to_numpy()*2-1, np.arange(8)*.01]
    splits = [{"id": "test", "train": ["a", "b"], "test": ["c", "d"]}]
    scores, predictions, _, _ = evaluate_primary(z, obs, splits)
    assert scores.loc[scores.predictor.eq("embedding"), "auroc"].iloc[0] == 1.
    assert set(predictions.donor_id) == {"c", "d"}
    with pytest.raises(ValueError):
        evaluate_primary(z, obs, [{"id": "bad", "train": ["a", "b", "c"], "test": ["c", "d"]}])


def test_summary_does_not_mark_training_only_as_finished(tmp_path, monkeypatch):
    import json
    from asd_ndd.gnn_benchmark import summary
    monkeypatch.setattr(summary,"PROJECT",tmp_path)
    monkeypatch.setattr(summary,"load_dataset",lambda path:{
        "splits":[{"id":f"f{i}"} for i in range(3)],
        "manifest":{"cell_types":["A","B","C"],"cells":12}})
    out=tmp_path/'GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/test/velmeshev/scnet/all_splits/seed_1'
    out.mkdir(parents=True)
    (out/'manifest.json').write_text(json.dumps({"status":"complete","optimizer_updates":3000}))
    (out/'status.json').write_text(json.dumps({"state":"complete"}))
    result=summary.collect_runs('test',models=['scnet'],seeds=[1],datasets=['velmeshev'])
    assert not result['status'].status.eq('complete').any()
    assert result['status'].iloc[0].status=='trained_pending_evaluation'


def test_aggregate_requires_every_fold_and_seed():
    from asd_ndd.gnn_benchmark.summary import aggregate_scores
    records=[]
    for typ in ['A','B','C']:
        for i,auc in enumerate([.4,.6,.8]):
            records.append({'pipeline':'P1','dataset':'velmeshev','model':'scnet','seed':1,
                            'split':f'f{i}','cell_type':typ,'predictor':'embedding',
                            'auroc':auc,'balanced_accuracy':.5})
    statuses=pd.DataFrame([{'pipeline':p,'dataset':'velmeshev','model':'scnet','seed':s,
                           'status':'complete' if p=='P1' and s==1 else 'pending'}
                          for p in ['P1','P2'] for s in [1,2]])
    collected={'scores':pd.DataFrame(records),'status':statuses,'purity':pd.DataFrame()}
    table,seed_table=aggregate_scores(collected,models=['scnet'],seeds=[1,2],datasets=['velmeshev'],bootstrap=0)
    p1=table.loc[table.pipeline.eq('P1')].iloc[0]
    assert p1.status=='incomplete' and np.isnan(p1.macro_auroc)
    assert p1.observed_seed_mean_auroc==pytest.approx(.6)
    assert seed_table.iloc[0].macro_auroc==pytest.approx(.6)


def test_bootstrap_does_not_pool_differently_calibrated_seed_probabilities():
    from asd_ndd.gnn_benchmark.summary import _conditional_auc_ci
    rows=[]
    for seed,probabilities in [(1,[.6,.7,.8,.9]),(2,[.1,.2,.3,.4])]:
        for donor,y,p in zip(['a','b','c','d'],[0,0,1,1],probabilities):
            rows.append({'seed':seed,'split':'f0','cell_type':'T','donor_id':donor,
                         'y':y,'probability':p,'predictor':'embedding'})
    result=_conditional_auc_ci(pd.DataFrame(rows),repeats=100)
    assert result['low']==1. and result['high']==1.


def test_posthoc_bin_audit_distinguishes_count_change_from_model_input_change(tmp_path):
    import json
    from asd_ndd.gnn_benchmark.input_audit import audit_c4_input_transform
    run=tmp_path/'run';prepared=tmp_path/'prepared'
    (run/'evaluation/tables').mkdir(parents=True);(run/'evaluation/metrics').mkdir()
    prepared.mkdir()
    (run/'manifest.json').write_text(json.dumps({'model':'cgc'}))
    np.save(prepared/'execution_gene_indices.npy',np.arange(4))
    np.savez(prepared/'cgc_priors.npz',execution_indices=np.arange(4))
    effects=pd.DataFrame([{'split':'f0','donor_id':'d','cell_type':'T','query_index':0,'gene':'A',
                           'factor':factor,'normalization':'library_fixed','embedding_delta_norm':delta}
                          for factor,delta in [(.99,0.),(10.,.3)]])
    source=run/'evaluation/tables/c4_target_effects.tsv';effects.to_csv(source,sep='\t',index=False)
    original=source.read_bytes()
    data={'genes':np.array(['A','B','C','D']),'counts':sparse.csr_matrix([[1.,2.,3.,4.]]),
          'library_sizes':np.array([100.])}
    result=audit_c4_input_transform(run,prepared,data=data)
    assert result['status_counts']=={'input_transform_no_change':1,'input_transform_changed':1}
    assert source.read_bytes()==original
    assert result['neural_model_inference_performed'] is False


def test_numeric_looking_donor_ids_remain_strings_for_c3_bootstrap(tmp_path,monkeypatch):
    from asd_ndd.gnn_benchmark import summary
    meta=tmp_path/'Common/data/metadata/gnn_benchmark_v1/velmeshev'
    meta.mkdir(parents=True)
    pd.DataFrame({'donor_id':['100001','100002'],'y':[0,1]}).to_csv(meta/'obs.tsv',sep='\t',index=False)
    source=tmp_path/'c3.tsv'
    pd.DataFrame([{'pipeline':'P1','dataset':'velmeshev','model':'scnet','seed':1,'donor_id':d,
                   'source_type':'A','target_type':'B','normalization':'library_fixed',
                   'marker_minus_control_gain':effect} for d,effect in [('100001',.1),('100002',.3)]]).to_csv(source,sep='\t',index=False)
    frame=summary._read(source)
    assert all(isinstance(d,str) for d in frame.donor_id)
    monkeypatch.setattr(summary,'PROJECT',tmp_path)
    result=summary.aggregate_perturbations({'c3':frame,'c4':pd.DataFrame()})['c3_summary'].iloc[0]
    assert result.c3_effect==pytest.approx(.2)
    assert result.conditional_ci_low==pytest.approx(.2)
    assert result.conditional_ci_high==pytest.approx(.2)


def test_all_zero_target_queries_have_no_fabricated_rank():
    from asd_ndd.gnn_benchmark.summary import aggregate_perturbations
    frame=pd.DataFrame([{'pipeline':'P2','dataset':'perez','model':'cgc','seed':1,'donor_id':'line',
                         'gene':'GABRA5','factor':2.,'normalization':'library_fixed','status':'zero_input_change'}])
    result=aggregate_perturbations({'c3':pd.DataFrame(),'c4':frame})
    assert result['c4_summary'].empty
    assert result['c4_query_status'].iloc[0].query_conditions==1


def test_runtime_device_sidecar_fallback_and_backend_are_preserved(tmp_path):
    import json
    from asd_ndd.gnn_benchmark.summary import _resource_fields
    (tmp_path/'training_device.json').write_text(json.dumps({'device':'cuda:0','physical_gpu':'1','peak_own_memory_mib':512}))
    (tmp_path/'execution_backend.json').write_text(json.dumps({'backend':'bounded_cuda','activation_checkpointing':True}))
    (tmp_path/'cpu_canonicalization.json').write_text(json.dumps({'status':'complete','gpu_vs_cpu_max_abs_error':1e-6}))
    fields=_resource_fields(tmp_path,{})
    assert fields['training_device']=='cuda:0'
    assert fields['training_device_source']=='training_device.json'
    assert fields['physical_gpu']=='1' and fields['execution_backend']=='bounded_cuda'
    assert fields['evaluation_device']=='cpu' and fields['peak_own_gpu_mib']==512
    overridden=_resource_fields(tmp_path,{'device':'cpu'})
    assert overridden['training_device']=='cpu'
    assert overridden['recorded_device_conflict'] is True
    scaled=_resource_fields(tmp_path,{'pipeline':'P2','model':'scgae',
                                    'encoder_backend':'spektral_equations_torch_scaled_v2',
                                    'preprocessing_backend':'scgae_global_zscore_v1'})
    assert scaled['optimizer_backend']=='torch.optim.AdamW'
    assert scaled['preprocessing_backend']=='scgae_global_zscore_v1'
    official=_resource_fields(tmp_path,{'pipeline':'P1','model':'cgc',
                                      'optimizer_backend':'cgc_official_optimizer_v1',
                                      'optimizer':{'optimizer':'Uni-Core0.0.1 Adam FP32','warmup_updates':500}})
    assert official['optimizer_backend']=='cgc_official_optimizer_v1'
    assert official['optimizer_provenance_source']=='manifest.json.optimizer_backend'
    assert '500' in official['optimizer_contract_details']


@pytest.mark.parametrize('pipeline,model,legacy,current,reason',[
    ('P1','scgae',{}, {'preprocessing_backend':'scgae_global_zscore_v1'},'excluded_scgae_preprocessing_contract'),
    ('P2','scgae',{'encoder_backend':'spektral_equations_torch_v1','preprocessing_backend':'scgae_global_zscore_v1'},
     {'encoder_backend':'spektral_equations_torch_scaled_v2','preprocessing_backend':'scgae_global_zscore_v1'},'excluded_scgae_preprocessing_contract'),
    ('P1','cgc',{}, {'optimizer_backend':'cgc_official_optimizer_v1'},'excluded_cgc_native_optimizer_contract'),
])
def test_main_qualification_requires_explicit_corrected_tags(pipeline,model,legacy,current,reason):
    from asd_ndd.gnn_benchmark.summary import main_run_qualification
    excluded=main_run_qualification(legacy,pipeline,model)
    assert excluded['qualified'] is False and excluded['reason']==reason
    assert main_run_qualification(current,pipeline,model)['qualified'] is True


def test_completed_legacy_cgc_is_excluded_without_rewriting_its_run(tmp_path,monkeypatch):
    import json,hashlib
    from asd_ndd.gnn_benchmark import summary
    monkeypatch.setattr(summary,'PROJECT',tmp_path)
    types=['A','B','C'];splits=[{'id':f'f{i}'} for i in range(3)]
    monkeypatch.setattr(summary,'load_dataset',lambda path:{'splits':splits,'manifest':{'cell_types':types,'cells':12}})
    run=tmp_path/'GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/test/velmeshev/cgc/all_splits/seed_1'
    tables=run/'evaluation/tables';metrics=run/'evaluation/metrics';tables.mkdir(parents=True);metrics.mkdir()
    for name,value in [('manifest.json',{'pipeline':'P1','model':'cgc','status':'complete','optimizer_updates':3000}),
                       ('completion.json',{'status':'complete'}),('status.json',{'state':'complete'})]:
        (run/name).write_text(json.dumps(value))
    pd.DataFrame([{'split':split['id'],'cell_type':typ,'predictor':'embedding','auroc':1.,'balanced_accuracy':1.}
                  for split in splits for typ in types]).to_csv(tables/'within_split_metrics.tsv',sep='\t',index=False)
    for name in ['c3_marker_effects.tsv','c4_target_effects.tsv']:(tables/name).write_text('status\ncomputed\n')
    for name in ['evaluation.json','perturbation.json']:
        (metrics/name).write_text(json.dumps({'evaluation_protocol':'shared_supported128_v2','status':'completed'}))
    before={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file()}
    result=summary.collect_runs('test',models=['cgc'],seeds=[1],datasets=['velmeshev'])
    p1=result['status'].loc[result['status'].pipeline.eq('P1')].iloc[0]
    assert p1.status=='excluded_cgc_native_optimizer_contract' and not p1.main_qualified
    assert result['scores'].empty and result['runtime'].empty
    assert before=={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file()}


@pytest.mark.parametrize('encoder_backend',['spektral_equations_torch_v1','spektral_equations_torch_scaled_v2'])
def test_explicit_scgae_encoder_backend_routes_without_legacy_tensorflow(tmp_path, monkeypatch, encoder_backend):
    import json
    import sys
    import types
    from asd_ndd.gnn_benchmark.loaders import load_run_predictor
    calls=[]
    port=types.ModuleType('gnn_p2.scgae_torch_training')
    port.load_predictor=lambda run,prepared,device: calls.append((run,prepared,device)) or 'port'
    monkeypatch.setitem(sys.modules,'gnn_p2.scgae_torch_training',port)
    monkeypatch.setitem(sys.modules,'tensorflow',None)
    run=tmp_path/'run';run.mkdir()
    manifest={'pipeline':'P2','model':'scgae','encoder_backend':encoder_backend,
              'backend':'bounded_cuda'}
    (run/'manifest.json').write_text(json.dumps(manifest))
    assert load_run_predictor(run,tmp_path/'data','P2',device='cpu')=='port'
    assert calls==[(run,tmp_path/'data','cpu')]
    # A hardware wrapper or a checkpoint suffix cannot silently select a new
    # encoder. The explicit mathematical-backend declaration is required.
    manifest['encoder_backend']='native_source_encoder'
    (run/'manifest.json').write_text(json.dumps(manifest))
    native=types.ModuleType('gnn_p2.training')
    native.load_predictor=lambda run,prepared,device:'native'
    monkeypatch.setitem(sys.modules,'gnn_p2.training',native)
    assert load_run_predictor(run,tmp_path/'data','P2')=='native'
    with pytest.raises(ValueError,match='pipeline'):
        load_run_predictor(run,tmp_path/'data','P1')


def test_scgae_port_manifest_cannot_relabel_a_different_model(tmp_path):
    from asd_ndd.gnn_benchmark.loaders import is_torch_scgae_run
    with pytest.raises(ValueError,match='only declared for P2 scGAE'):
        is_torch_scgae_run(tmp_path,{'pipeline':'P2','model':'scnet',
                                  'encoder_backend':'spektral_equations_torch_v1'})


def test_p1_explicit_scaled_preprocessing_selects_its_frozen_runtime(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from asd_ndd.gnn_benchmark.loaders import load_p1_runtime,load_run_predictor
    calls=[]
    runtime=types.SimpleNamespace(reencode=lambda *_:'scaled')
    module=types.ModuleType('gnn_p1.scgae_scaled')
    module.load_runtime=lambda run,prepared,device:calls.append((run,prepared,device)) or runtime
    monkeypatch.setitem(sys.modules,'gnn_p1.scgae_scaled',module)
    manifest={'pipeline':'P1','model':'scgae','preprocessing_backend':'scgae_global_zscore_v1'}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    assert load_p1_runtime(tmp_path,tmp_path/'prepared') is runtime
    assert load_run_predictor(tmp_path,tmp_path/'prepared','P1')(0,None,None)=='scaled'
    assert len(calls)==2 and all(call[2]=='cpu' for call in calls)
    manifest['model']='scnet';(tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='only declared for scGAE'):
        load_p1_runtime(tmp_path,tmp_path/'prepared')


def test_float32_roundoff_cannot_hide_an_exactly_collapsed_embedding(tmp_path,monkeypatch):
    from asd_ndd.gnn_benchmark import evaluation
    z=np.full((12608,32),.04,dtype=np.float32)
    assert np.std(z,axis=0).max()>1e-12
    assert np.std(z,axis=0,dtype=np.float64).max()==0
    monkeypatch.setattr(evaluation,'load_dataset',lambda path:{'obs':pd.DataFrame(index=range(len(z)))})
    with pytest.raises(ValueError,match='Constant representation'):
        evaluation.evaluate_embedding(z,tmp_path/'prepared',tmp_path/'output')
    assert not (tmp_path/'output').exists()
