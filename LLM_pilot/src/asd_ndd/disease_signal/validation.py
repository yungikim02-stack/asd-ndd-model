from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from .common import ROOT,load_obs,shared_labels,write_json
from .neighborhoods import masks_for_group,ranked_score
from .axes import axis_scores


def mathematical_checks():
    labels=np.array([[0,0,0,1,1,1],[1,0,0,1,0,1]])
    ds=np.repeat(np.arange(6),4);types=np.tile(['a','a','b','b'],6)
    for heldout in range(6):
        mask=masks_for_group(labels,ds,types,heldout,123)
        assert not mask[:,ds==heldout].any()
        for typ in ['a','b']:
            for i,y in enumerate(labels):
                assert np.sum(mask[i]&(types==typ)&(y[ds]==0))==np.sum(mask[i]&(types==typ)&(y[ds]==1))
    order=np.array([3,2,1,0]);keep=np.array([[1,0,1,1],[0,1,1,0]],bool);good=np.array([1,1,0,1])
    assert np.allclose(ranked_score(order,keep,good,[1,2]),[[1,.5],[0,.5]])
    z=np.array([[0.,1.],[1.,0.],[4.,1.],[5.,0.]])
    y=np.array([[0,0,1,1],[1,1,0,0]])
    s=axis_scores(z,y,[0]);assert np.allclose(s[0],-s[1])
    assert np.allclose(axis_scores(z+100,y,[0]),s)
    a=z[[1]].mean(0);b=z[[2,3]].mean(0)
    manual=(z[0]-(a+b)/2)@(b-a)/np.square(b-a).sum()
    assert np.isclose(s[0,0],manual)
    return True


def validate(cfg,run):
    run=Path(run);checks={'mathematical_exclusion_balance_ranking_and_axis':mathematical_checks()}
    result=pd.read_csv(run/'summary/tables/model_comparison.tsv',sep='\t')
    checks['ten_distinct_analyses']=len(result)==10 and not result[['dataset','model']].duplicated().any()
    figure_count=0;fit_count=0;perturb_count=0
    for dataset,setting in cfg['datasets'].items():
        obs=load_obs(cfg,dataset);groups,labels,exact=shared_labels(run,dataset)
        checks[f'{dataset}_whole_group_assignments']=labels.shape[1]==len(groups) and np.all(labels.sum(1)==labels[0].sum())
        if dataset=='perez':checks['perez_exact_20_assignments']=exact and len(labels)==21
        query_reference=None;perturbation_reference=None
        for model in cfg['models']:
            dest=run/dataset/model;prefix=f'{dataset}_{model}'
            source=json.loads((dest/'metrics/source.json').read_text())
            checks[prefix+'_source_cells']=source['cells']==len(obs) and source['cell_id_sha256']==hashlib.sha256('\n'.join(obs.index).encode()).hexdigest()
            query=pd.read_csv(dest/'tables/query_cells.tsv',sep='\t',dtype={'donor_id':str})
            if query_reference is None:query_reference=query
            checks[prefix+'_same_queries']=query.equals(query_reference)
            n=pd.read_csv(dest/'tables/neighborhood_groups.tsv',sep='\t')
            checks[prefix+'_neighbor_range']=all(n[col].dropna().between(0,1).all() for col in ['within_diagnosis_purity','same_diagnosis_fraction'])
            checks[prefix+'_balanced_null']=n.balanced_reference_null_fraction.eq(.5).all()
            axis=pd.read_csv(dest/'tables/axis_tests_with_fdr.tsv',sep='\t')
            checks[prefix+'_axis_auc_range']=axis.auroc.dropna().between(0,1).all()
            checks[prefix+'_axis_q_range']=axis.q_bh.dropna().between(0,1).all()
            predictions=pd.read_csv(dest/'tables/axis_oof_predictions.tsv',sep='\t',dtype={'donor_id':str})
            idx=pd.read_csv(dest/'tables/axis_index.tsv',sep='\t',dtype={'excluded_groups':str})
            for r in idx.itertuples():
                held=set(r.excluded_groups.split(';'))
                actual=set(predictions.loc[predictions.fold.eq(r.fold)&predictions.context.astype(str).eq(str(r.context))&predictions.cell_type.eq(r.cell_type),'donor_id'])
                assert actual==held
            checks[prefix+'_axis_exclusion_records']=True
            perturb=json.loads((dest/'metrics/perturbation.json').read_text())
            if model=='biolord':checks[prefix+'_unsupported_explicit']=perturb['status']=='not_applicable'
            else:
                perturb_count+=1
                p=pd.read_csv(dest/'tables/perturbation_inputs.tsv',sep='\t',dtype={'donor_id':str})
                matching_keys=['context','cell_type','donor_id','fold','condition_name','factor','normalization']
                matching=p[matching_keys+['genes']].sort_values(matching_keys).reset_index(drop=True)
                if perturbation_reference is None:perturbation_reference=matching
                checks[prefix+'_same_matched_conditions_across_models']=matching.equals(perturbation_reference)
                c=pd.read_csv(dest/'tables/perturbation_adapter_checks.tsv',sep='\t')
                matched=pd.read_csv(dest/'tables/perturbation_matched_comparison.tsv',sep='\t')
                checks[prefix+'_perturbation_complete']=perturb['status']=='completed' and len(p)>0
                checks[prefix+'_no_change_exact']=c.no_change_exact.all() and c.same_group_reference_excluded.all()
                checks[prefix+'_matched_100']=matched.matched_sets.eq(100).all()
                checks[prefix+'_finite_shifts']=np.isfinite(p[['shift_norm','signed_axis_shift','axis_scaled_shift']]).all().all()
                inactive=p.expressed_target_features.eq(0)
                checks[prefix+'_unexpressed_targets_do_not_move']=bool(p.loc[inactive,'shift_norm'].le(1e-12).all())
                if model=='pca':
                    unsupported=p.supported_target_genes.eq(0)&p.normalization.eq(cfg['perturbation']['primary_normalization'])
                    checks[prefix+'_unsupported_hvg_targets_do_not_move']=bool(p.loc[unsupported,'shift_norm'].le(1e-12).all())
                if model=='langcell':
                    unchanged=p.tokens_changed.eq(False)
                    checks[prefix+'_unchanged_tokens_do_not_move']=bool(p.loc[unchanged,'shift_norm'].le(1e-12).all())
                checks[prefix+'_neighbor_delta']=np.allclose(p.disease_neighbor_after-p.disease_neighbor_before,p.disease_neighbor_change)
                checks[prefix+'_heldout_controls']=p.donor_id.isin(groups.loc[groups.condition.eq('control'),'donor_id']).all()
                for genecontrol in (run/'shared'/dataset/'gene_controls').glob('*.json'):
                    j=json.loads(genecontrol.read_text())
                    assert not set(j['training_groups'])&set(j['excluded_groups'])
                checks[prefix+'_gene_matching_train_only']=True
            if model=='pca':
                fits=list((dest/'artifacts/folds').glob('*/fit.json'));fit_count+=len(fits)
                for path in fits:
                    j=json.loads(path.read_text());assert not set(j['training_groups'])&set(j['excluded_groups'])
                checks[prefix+'_pca_train_only']=len(fits)==(31 if dataset=='velmeshev' else 15)
            for path in (dest/'figures').glob('*.png'):
                Image.open(path).verify();figure_count+=1
            checks[prefix+'_report']=bool((dest/'report.md').read_text())
    for dataset in cfg['datasets']:
        for model in ['genept','scelmo']:
            status=json.loads((run/dataset/model/'text_ablation/disease_terms_removed/status.json').read_text())
            checks[f'{dataset}_{model}_no_false_text_completion']=status['status']=='unavailable' and not status['reference_and_axis_recomputed']
    source_integrity={}
    for dataset,setting in cfg['datasets'].items():
        record=json.loads((ROOT/'LLM_pilot/results/analyses'/f"{setting['prefix']}_genept"/'embeddings/genept.run.json').read_text())
        expected=record.get('prepared_input_sha256')
        if expected:
            digest=hashlib.sha256()
            with (ROOT/setting['input']).open('rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
            source_integrity[dataset]=digest.hexdigest()==expected
            checks[f'{dataset}_original_input_hash_unchanged']=source_integrity[dataset]
    checks={k:bool(v) for k,v in checks.items()}
    report=dict(status='passed' if all(checks.values()) else 'failed',passed=sum(checks.values()),total=len(checks),checks=checks,
                verified_figures=figure_count,pca_train_only_fits=fit_count,perturbation_analyses=perturb_count,
                text_controls='unavailable_with_redaction_preparation_not_completed_model_ablation',original_input_integrity=source_integrity)
    write_json(run/'validation.json',report)
    for name in ['manifest.json','execution_metadata.json']:
        path=run/name;metadata=json.loads(path.read_text())
        metadata['status']='completed_with_unavailable_text_controls' if all(checks.values()) else 'validation_failed'
        metadata['validation_passed']=all(checks.values())
        write_json(path,metadata)
    print(json.dumps({k:report[k] for k in ['status','passed','total','verified_figures','pca_train_only_fits','perturbation_analyses']}))
    if not all(checks.values()):raise RuntimeError([k for k,v in checks.items() if not v])
