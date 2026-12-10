"""Small paired input interventions; no downstream biological response is simulated."""
import hashlib
import fcntl
import json
import os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from asd_ndd.model_io import CountReader
from asd_ndd.representations import aggregation,gene_values
from .common import (ROOT,folder,load_obs,load_representation,shared_labels,save_table,write_json,stable_seed)
from .adapters import ProjectionAdapter,PCAAdapter,LangCellAdapter


def common_supported_symbols(cfg,dataset,var):
    sets=[]
    for model in ['genept','scelmo']:
        p=ROOT/'LLM_pilot/results/analyses'/f"{cfg['datasets'][dataset]['prefix']}_{model}"/'embeddings'/f'{model}.genes.tsv'
        data=pd.read_csv(p,sep='\t')
        sets.append(set(data.loc[data.supported_by_asset,'gene_key'].astype(str)))
    p=ROOT/'LLM_pilot/results/analyses'/f"{cfg['datasets'][dataset]['prefix']}_langcell"/'embeddings/langcell.genes.tsv'
    data=pd.read_csv(p,sep='\t')
    ensembl=set(data.loc[data.in_vocabulary,'ensembl_id'].astype(str))
    sets.append(set(var.loc[var.ensembl_id.astype(str).isin(ensembl),'gene_symbol'].astype(str)))
    return set.intersection(*sets)


def matched_conditions(cfg,run,dataset,obs,var,typ,excluded,fold):
    group_conditions=obs[['donor_id','condition']].drop_duplicates().set_index('donor_id').condition
    controls=sorted(d for d in excluded if group_conditions[d]=='control')
    key=hashlib.sha256(f'{typ}/{";".join(controls)}'.encode()).hexdigest()[:16]
    base=run/'shared'/dataset/'gene_controls';base.mkdir(exist_ok=True)
    with (base/f'{key}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _matched_conditions(cfg,run,dataset,obs,var,typ,excluded,fold)


def _matched_conditions(cfg,run,dataset,obs,var,typ,excluded,fold):
    group_conditions=obs[['donor_id','condition']].drop_duplicates().set_index('donor_id').condition
    excluded_controls=sorted(d for d in excluded if group_conditions[d]=='control')
    excluded_for_matching=sorted(set(excluded_controls)|set(group_conditions.index[group_conditions.ne('control')]))
    # The intervention starts in controls; healthy training expression defines
    # matching. It is independent of which disease line is held out in LPO.
    key=hashlib.sha256(f'{typ}/{";".join(excluded_controls)}'.encode()).hexdigest()[:16]
    base=run/'shared'/dataset/'gene_controls';base.mkdir(exist_ok=True)
    path=base/f'{key}.json'
    if path.exists():return json.loads(path.read_text())
    shared=run/'shared'/dataset
    raw=sparse.load_npz(shared/'training_counts.npz')
    rows=np.load(shared/'training_rows.npy');meta=obs.iloc[rows]
    select=meta.cell_type.eq(typ)&meta.context.eq(cfg['datasets'][dataset]['primary_context'])&meta.condition.eq('control')&~meta.donor_id.isin(excluded_controls)
    assert not set(meta.loc[select,'donor_id'])&set(excluded)
    counts=raw[select.to_numpy()]
    keys,mapping=aggregation(gene_values(var,'gene_symbol'))
    x=(counts@mapping).tocsr()
    totals=np.asarray(x.sum(1)).ravel()
    normalized=sparse.diags(10000/totals)@x
    # Training panel has the same cap per eligible group/type/context.
    mean=np.asarray(normalized.mean(0)).ravel();detected=np.asarray((x>0).mean(0)).ravel()
    features=np.c_[np.log1p(mean),np.log((detected+.01)/(1.01-detected))]
    common=common_supported_symbols(cfg,dataset,var)
    targets=cfg['perturbation'][dataset]['genes']
    excluded_genes=set(sum([cfg['perturbation'][d]['genes'] for d in cfg['datasets']],[]))|set(cfg['perturbation']['exclude_unverified_extended_region'])
    candidate=np.array([i for i,k in enumerate(keys) if k in common and k not in excluded_genes and detected[i]>0])
    scale=features[candidate].std(0);scale[scale==0]=1
    pools={};diagnostics=[]
    for gene in targets:
        if gene not in keys:continue
        i=list(keys).index(gene)
        distance=np.square((features[candidate]-features[i])/scale).sum(1)
        pool=candidate[np.argsort(distance)[:30]]
        pools[gene]=[str(keys[j]) for j in pool]
        diagnostics.extend(dict(target=gene,control=str(keys[j]),target_mean=float(mean[i]),control_mean=float(mean[j]),
                                target_detected=float(detected[i]),control_detected=float(detected[j]),distance=float(distance[np.where(candidate==j)[0][0]])) for j in pool)
    rng=np.random.default_rng(stable_seed(cfg['seed'],f'{dataset}/{key}'))
    conditions=[dict(name='target_bundle',kind='target_bundle',genes=list(pools))]
    conditions.extend(dict(name=gene,kind='target_single',genes=[gene]) for gene in pools)
    for repeat in range(cfg['perturbation']['matched_sets']):
        genes=[]
        for gene,pool in pools.items():
            choices=[g for g in pool if g not in genes]
            genes.append(str(rng.choice(choices)))
        conditions.append(dict(name=f'matched_set_{repeat:03d}',kind='matched_bundle',genes=genes))
    singles=[]
    for gene,pool in pools.items():
        for control in rng.choice(pool,cfg['perturbation']['single_controls_per_gene'],replace=False):
            if str(control) not in singles:singles.append(str(control))
    conditions.extend(dict(name=f'control_{gene}',kind='matched_single',genes=[gene]) for gene in singles)
    out=dict(conditions=conditions,targets=list(pools),training_groups=sorted(set(meta.loc[select,'donor_id'])),
             excluded_groups=excluded_for_matching,excluded_control_groups=excluded_controls,matching_population='training_control_groups_only',
             mean_and_detection_matched=True,common_support='GenePT_scELMo_LangCell; PCA support recorded separately',
             matched_sets=cfg['perturbation']['matched_sets'],biological_response_ground_truth=False)
    temporary=path.with_suffix(f'.{os.getpid()}.tmp')
    write_json(temporary,out)
    temporary.replace(path)
    save_table(pd.DataFrame(diagnostics),base/f'{key}.tsv')
    return out


def intervention(counts,var,genes,factor):
    x=counts.astype(np.float64).copy().tocsr()
    columns=np.flatnonzero(var.gene_symbol.astype(str).isin(genes).to_numpy())
    # Scaling all rows with the same symbol preserves the declared duplicate-ID policy.
    mask=np.isin(x.indices,columns);x.data[mask]*=factor
    return x


def balanced_reference(cfg,obs,excluded,typ,context,run,dataset):
    ids=pd.read_csv(run/'shared'/dataset/'reference_cells.tsv',sep='\t').row.to_numpy()
    meta=obs.iloc[ids]
    select=meta.cell_type.eq(typ)&meta.context.eq(context)&~meta.donor_id.isin(excluded)
    meta=meta.loc[select];ids=ids[select.to_numpy()]
    names=meta[['donor_id','condition']].drop_duplicates()
    c=sorted(names.loc[names.condition.eq('control'),'donor_id'])
    d=sorted(names.loc[~names.condition.eq('control'),'donor_id'])
    n=min(len(c),len(d));chosen=set(c[:n]+d[:n])
    use=meta.donor_id.isin(chosen).to_numpy()
    assert not set(meta.loc[use,'donor_id'])&set(excluded)
    return ids[use],meta.loc[use].condition.ne('control').to_numpy(int)


def evaluate(cfg,run,dataset,model):
    dest=folder(run,dataset,model)
    if (dest/'metrics/perturbation.json').exists():return
    if model=='biolord':
        write_json(dest/'metrics/perturbation.json',dict(status='not_applicable',reason='unknown latent is indexed by cell ID; no expression-to-unknown-latent encoder'))
        return
    obs=load_obs(cfg,dataset);setting=cfg['datasets'][dataset]
    reader=CountReader(ROOT/setting['input']);var=reader.var
    symbol_columns={}
    for i,gene in enumerate(var.gene_symbol.astype(str)):
        symbol_columns.setdefault(gene,[]).append(i)
    indices=pd.read_csv(dest/'tables/axis_index.tsv',sep='\t',dtype={'excluded_groups':str,'context':str})
    source_z,_=load_representation(cfg,dataset,model,obs)
    rng=np.random.default_rng(cfg['seed']);queries=[]
    eligible=pd.read_csv(run/'shared'/dataset/'cohort.tsv',sep='\t',dtype={'donor_id':str,'context':str})
    for typ in setting['primary_types']:
        part=eligible.loc[eligible.context.eq(setting['primary_context'])&eligible.cell_type.eq(typ)&eligible.eligible&eligible.condition.eq('control')]
        for donor in sorted(part.donor_id):
            rows=np.flatnonzero(obs.cell_type.eq(typ)&obs.context.eq(setting['primary_context'])&obs.donor_id.eq(donor))
            queries.append((typ,donor,int(rng.choice(rows))))
    out=[];checks=[];axis_coverage=[]
    adapter=None if model=='pca' else (LangCellAdapter(var) if model=='langcell' else ProjectionAdapter(var,model))
    try:
        shard_count=int(os.environ.get('ASD_PERT_SHARDS','1'))
        shard_index=int(os.environ.get('ASD_PERT_SHARD_INDEX','0'))
        for query_number,(typ,donor,row) in enumerate(queries):
            if query_number%shard_count!=shard_index:continue
            local=indices.loc[indices.context.astype(str).eq(setting['primary_context'])&indices.cell_type.eq(typ)]
            local=local.loc[local.excluded_groups.str.split(';').map(lambda a:donor in a)]
            if local.empty:
                axis_coverage.append(dict(cell_type=typ,donor_id=donor,status='no_eligible_axis'));continue
            raw=reader.block([row]);library=np.asarray(raw.sum(1)).ravel()
            for axisrow in local.itertuples():
                chunk=dest/'artifacts/perturbation_chunks'/f'{row}_{axisrow.fold}.tsv.gz'
                chunk_check=chunk.with_suffix('.check.json')
                if chunk.exists() and chunk_check.exists():
                    out.extend(pd.read_csv(chunk,sep='\t',dtype={'donor_id':str}).to_dict('records'))
                    checks.append(json.loads(chunk_check.read_text()))
                    continue
                first_row=len(out)
                excluded=axisrow.excluded_groups.split(';')
                axis=np.load(run/axisrow.axis_file)
                if model=='pca':adapter=PCAAdapter(dest/'artifacts/folds'/axisrow.fold/'transform.npz',var)
                baseline=adapter.encode(raw)
                assert np.array_equal(adapter.encode(raw.astype(np.float64)),baseline),'A dtype-only simulated input must not change the representation'
                if model!='pca':
                    assert np.allclose(baseline[0],source_z[row],rtol=2e-3,atol=2e-5),'No-change extraction differs from original embedding'
                assert np.array_equal(adapter.encode(raw),baseline),'No-change reconstruction is nondeterministic'
                spec=matched_conditions(cfg,run,dataset,obs,var,typ,excluded,axisrow.fold)
                conditions=spec['conditions']
                diagnostics=[]
                changed=[]
                for s in conditions:
                    cols=np.array(sum([symbol_columns.get(g,[]) for g in s['genes']],[]),dtype=int)
                    expressed=int(np.count_nonzero(np.asarray(raw[:,cols].sum(0)).ravel()))
                    supported=sum(g in adapter.supported_symbols for g in s['genes'])
                    diagnostics.append((expressed,supported))
                    changed.append(cols)
                ref_rows,ref_y=balanced_reference(cfg,obs,excluded,typ,setting['primary_context'],run,dataset)
                reference=adapter.encode(reader.block(ref_rows)) if model=='pca' else source_z[ref_rows]
                reference=np.asarray(reference,float);reference/=np.linalg.norm(reference,axis=1,keepdims=True)
                k=min(cfg['perturbation']['neighbor_k'],len(reference))
                before=baseline[0]/np.linalg.norm(baseline[0]);p_before=float(ref_y[np.argsort(-(reference@before),kind='stable')[:k]].mean())
                baseline_tokens=adapter.sequences(raw)[0] if model=='langcell' else None
                for factor in cfg['perturbation'][dataset]['factors']:
                    altered=[]
                    for cols in changed:
                        simulated=raw.astype(np.float64).copy()
                        simulated.data[np.isin(simulated.indices,cols)]*=factor
                        altered.append(simulated)
                    batch=sparse.vstack(altered).tocsr()
                    for normalization in ['original_cell_library_size_fixed','recompute_cell_library_size']:
                        totals=np.repeat(library,len(conditions)) if normalization=='original_cell_library_size_fixed' else None
                        z=adapter.encode(batch,totals)
                        token_change=[s!=baseline_tokens for s in adapter.sequences(batch,totals)] if model=='langcell' else [None]*len(z)
                        delta=np.asarray(z,float)-baseline
                        norm=np.linalg.norm(delta,axis=1)
                        signed=delta@axis['unit']
                        cosine=np.divide(signed,norm,out=np.full(len(norm),np.nan),where=norm>1e-12)
                        normalized=z/np.linalg.norm(z,axis=1,keepdims=True)
                        p_after=np.array([ref_y[np.argsort(-(reference@v),kind='stable')[:k]].mean() for v in normalized])
                        for j,s in enumerate(conditions):
                            expressed,supported=diagnostics[j]
                            out.append(dict(context=setting['primary_context'],cell_type=typ,donor_id=donor,cell_id=obs.index[row],fold=axisrow.fold,
                                            condition_name=s['name'],kind=s['kind'],genes=';'.join(s['genes']),factor=factor,normalization=normalization,
                                            shift_norm=norm[j],signed_axis_shift=signed[j],axis_scaled_shift=signed[j]/float(axis['length']) if axis['length']>0 else np.nan,
                                            disease_axis_cosine=cosine[j],disease_neighbor_before=p_before,disease_neighbor_after=p_after[j],
                                            disease_neighbor_change=p_after[j]-p_before,neighbor_k=k,expressed_target_features=expressed,
                                            supported_target_genes=supported,target_genes=len(s['genes']),tokens_changed=token_change[j]))
                check=dict(cell_type=typ,donor_id=donor,fold=axisrow.fold,no_change_exact=True,
                           same_group_reference_excluded=True,reference_cells=len(ref_rows),new_sequences=getattr(adapter,'new_sequences',None),
                           inference_backend=getattr(adapter,'backend','numpy_float64_projection_float32_output'))
                checks.append(check)
                save_table(pd.DataFrame(out[first_row:]),chunk)
                write_json(chunk_check,check)
            print('PERTURBATION',dataset,model,typ,donor,'folds',len(local),flush=True)
        if shard_count>1:
            write_json(dest/f'logs/perturbation_shard_{shard_index}.json',dict(status='completed',shards=shard_count,shard=shard_index,
                       group_folds=len(checks),new_sequences=getattr(adapter,'new_sequences',None)))
            return
        frame=pd.DataFrame(out);save_table(frame,dest/'tables/perturbation_inputs.tsv')
        ranks=[]
        for key,part in frame.groupby(['cell_type','donor_id','fold','factor','normalization'],observed=True,sort=True):
            target=part.loc[part.kind.eq('target_bundle'),'axis_scaled_shift'].iloc[0]
            null=part.loc[part.kind.eq('matched_bundle'),'axis_scaled_shift'].to_numpy()
            singles=part.loc[part.kind.isin(['target_single','matched_single'])]
            labels=singles.kind.eq('target_single').astype(int)
            auc=roc_auc_score(labels,singles.axis_scaled_shift) if labels.nunique()==2 else np.nan
            ranks.append(dict(zip(['cell_type','donor_id','fold','factor','normalization'],key),
                              target_bundle_axis_shift=target,matched_sets=len(null),
                              bundle_percentile=float(np.mean(null<target)+.5*np.mean(null==target)),
                              matched_gene_set_empirical_p=(1+np.count_nonzero(null>=target-1e-12))/(len(null)+1),
                              donor_gene_ranking_auc=auc,
                              target_bundle_direction_positive=bool(target>0)))
        save_table(pd.DataFrame(ranks),dest/'tables/perturbation_matched_comparison.tsv')
        save_table(pd.DataFrame(checks),dest/'tables/perturbation_adapter_checks.tsv')
        save_table(pd.DataFrame(axis_coverage,columns=['cell_type','donor_id','status']),dest/'tables/perturbation_unavailable.tsv')
        write_json(dest/'metrics/perturbation.json',dict(status='completed',scope='small input-sensitivity experiment; one cell per control donor and primary anchor',
                   queries=len(queries),evaluated_group_folds=len(checks),input_conditions=len(frame),matched_sets=cfg['perturbation']['matched_sets'],
                   factors=cfg['perturbation'][dataset]['factors'],normalizations=['original_cell_library_size_fixed','recompute_cell_library_size'],
                   targets=cfg['perturbation'][dataset]['genes'],matching_population='training_control_groups_only',line_specific_dosage_verified=False if dataset=='perez' else None,
                   gene_ranking_auc='within-heldout-donor target single genes vs expression/detection-matched single controls; average repeated LPO folds first',
                   inference='gene-set empirical p is not donor-label p; disease axis donor-label test is separate; no confirmatory perturbation p',
                   limitations=['No downstream biological gene response is modeled.','Disease axis may be weak or confounded.','Only one cell per group/anchor; donor-level cell-state variability is incompletely sampled.',
                                'PCA genes outside fold HVGs can be unchanged; unsupported targets are explicitly counted.','No confirmed line-specific CNV dosage or RNA-dose calibration.'],
                   inference_backends=sorted(set(c.get('inference_backend','legacy_numpy_or_eager') for c in checks)),
                   langcell_cache_counter_scope='per process; not added across resumptions' if model=='langcell' else None))
    finally:reader.close()
