"""Exact balanced candidate masks for observed and whole-group permuted labels."""
import numpy as np
import pandas as pd
from .common import (folder,load_obs,load_representation,shared_labels,save_table,randomization,write_json)


def masks_for_group(labels, donor_of_ref, types, heldout, seed):
    rng=np.random.default_rng(seed)
    selected=np.zeros((len(labels),len(types)),bool)
    for typ in sorted(set(types)):
        ds=np.unique(donor_of_ref[types==typ]);ds=ds[ds!=heldout]
        rng.shuffle(ds)
        if not len(ds):continue
        y=labels[:,ds]
        quota=np.minimum(y.sum(1),(1-y).sum(1))[:,None]
        pick=((y==1)&(np.cumsum(y,axis=1)<=quota))|((y==0)&(np.cumsum(1-y,axis=1)<=quota))
        columns=np.flatnonzero((types==typ)&(donor_of_ref!=heldout))
        indices=np.searchsorted(np.sort(ds),donor_of_ref[columns])
        order=np.argsort(ds)
        selected[:,columns]=pick[:,order[indices]]
    assert not selected[:,donor_of_ref==heldout].any()
    return selected


def ranked_score(order, keep, success, ks):
    n=len(keep);result=np.full((n,len(ks)),np.nan)
    available=keep.sum(1)
    width=min(len(order),max(128,4*max(ks)))
    while True:
        chosen=keep[:,order[:width]]
        cumulative=np.cumsum(chosen,axis=1)
        if width==len(order) or np.all((cumulative[:,-1]>=max(ks))|(available<max(ks))):break
        width=min(len(order),width*2)
    success=np.broadcast_to(success,(n,len(order)))[:,order[:width]]
    for j,k in enumerate(ks):
        use=chosen&(cumulative<=k)
        score=(use*success).sum(1)/k
        result[available>=k,j]=score[available>=k]
    return result


def evaluate(cfg,run,dataset,model):
    dest=folder(run,dataset,model)
    if (dest/'metrics/neighborhood.json').exists():return
    obs=load_obs(cfg,dataset);z,_=load_representation(cfg,dataset,model,obs)
    groups,labels,exact=shared_labels(run,dataset)
    donor_lookup={d:i for i,d in enumerate(groups.donor_id)}
    ref=pd.read_csv(run/'shared'/dataset/'reference_cells.tsv',sep='\t').row.to_numpy()
    p=obs.iloc[ref].copy();p['row']=ref
    ks=cfg['neighborhood']['ks'];rng=np.random.default_rng(cfg['seed'])
    rows=[];null_rows=[];query_audit=[]
    for ctx,part in p.groupby('context',observed=True,sort=True):
        ids=part.row.to_numpy();ref_z=np.asarray(z[ids],np.float64)
        ref_z/=np.linalg.norm(ref_z,axis=1,keepdims=True)
        types=part.cell_type.to_numpy();ds=np.array([donor_lookup[d] for d in part.donor_id])
        # One query from each retained group/type; all models reuse the same RNG stream.
        queries=[]
        for _,pos in part.reset_index(drop=True).groupby(['donor_id','cell_type'],observed=True,sort=True).indices.items():
            queries.extend(rng.choice(pos,min(cfg['neighborhood']['query_cells_per_group_type_context'],len(pos)),replace=False))
        similarities=ref_z[queries]@ref_z.T
        values=[]
        for heldout in sorted(set(ds[queries])):
            balanced=masks_for_group(labels,ds,types,heldout,cfg['seed'])
            same=labels[:,ds]==labels[:,heldout,None]
            for qi,q in enumerate(queries):
                if ds[q]!=heldout:continue
                order=np.argsort(-similarities[qi],kind='stable')
                purity=ranked_score(order,balanced&same,types==types[q],ks)
                proximity=ranked_score(order,balanced&(types==types[q]),same,ks)
                for j,k in enumerate(ks):
                    values.append((types[q],heldout,k,purity[:,j],proximity[:,j]))
                query_audit.append(dict(context=ctx,cell_type=types[q],donor_id=groups.donor_id.iloc[heldout],cell_id=obs.index[ids[q]]))
        for typ in sorted(set(v[0] for v in values)):
            for k in ks:
                local=[v for v in values if v[0]==typ and v[2]==k]
                donors=np.array([v[1] for v in local]);y=labels[:,donors]
                purity=np.stack([v[3] for v in local],axis=1)
                prox=np.stack([v[4] for v in local],axis=1)
                # NaNs are retained: an unestimable label assignment suppresses the test.
                c=np.divide(np.where(y==0,purity,0).sum(1),(y==0).sum(1),out=np.full(len(labels),np.nan),where=(y==0).sum(1)>0)
                d=np.divide(np.where(y==1,purity,0).sum(1),(y==1).sum(1),out=np.full(len(labels),np.nan),where=(y==1).sum(1)>0)
                contrast=d-c
                closeness=prox.mean(1)-.5
                for i,v in enumerate(local):
                    rows.append(dict(context=ctx,cell_type=typ,donor_id=groups.donor_id.iloc[donors[i]],
                                     condition=groups.condition.iloc[donors[i]],k=k,
                                     within_diagnosis_purity=purity[0,i],same_diagnosis_fraction=prox[0,i],
                                     balanced_reference_null_fraction=.5))
                for metric,value in [('purity_disease_minus_control',contrast),('same_diagnosis_excess_over_half',closeness)]:
                    item=dict(context=ctx,cell_type=typ,k=k,metric=metric,observed=value[0],
                              groups=len(set(donors)),**randomization(value[0],value[1:],exact,two_sided=metric.startswith('purity')))
                    null_rows.append(item)
        print('NEIGHBORHOOD',dataset,model,ctx,'queries',len(queries),flush=True)
    save_table(pd.DataFrame(rows),dest/'tables/neighborhood_groups.tsv')
    save_table(pd.DataFrame(null_rows),dest/'tables/neighborhood_tests.tsv')
    save_table(pd.DataFrame(query_audit),dest/'tables/query_cells.tsv')
    write_json(dest/'metrics/neighborhood.json',dict(status='completed',reference_cells=len(ref),query_cells=len(query_audit),
               cap=cfg['neighborhood']['reference_cells_per_group_type_context'],same_group_excluded=True,
               balance='per_query_group_per_reference_cell_type_equal_donors_and_cells_per_diagnosis',
               permutations=labels.shape[0]-1,exact=exact,metric='cosine',input_representation='native_fixed; PCA/biolord transductive'))
