"""LODO/LPO centroid axes, with every label-dependent operation repeated in the null."""
from itertools import combinations
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .common import (folder,load_obs,load_representation,shared_labels,save_table,write_json,cohort,randomization)
from .adapters import expression_cache,fit_pca_fold


def fold_name(excluded_indices):
    return 'exclude_'+'_'.join(map(str,sorted(excluded_indices)))


def axis_name(context,cell_type,fold):
    return hashlib.sha256(f'{context}/{cell_type}/{fold}'.encode()).hexdigest()[:16]


def axis_scores(z,y,tests):
    """All y rows share a label-free fixed representation; test rows never fit the axis."""
    n=z.shape[0];train=np.ones(n,bool);train[tests]=False
    positives=y*train;negatives=(1-y)*train
    a=positives.sum(1);b=negatives.sum(1)
    wp=np.divide(positives,a[:,None],out=np.zeros_like(positives,dtype=float),where=a[:,None]>0)
    wn=np.divide(negatives,b[:,None],out=np.zeros_like(negatives,dtype=float),where=b[:,None]>0)
    w=wp-wn;mid=(wp+wn)/2
    centered=np.asarray(z,float)-np.asarray(z,float).mean(0)
    gram=centered@centered.T
    wg=w@gram
    norm2=(wg*w).sum(1)
    num=wg[:,tests]-(wg*mid).sum(1)[:,None]
    result=np.divide(num,norm2[:,None],out=np.full_like(num,np.nan),where=norm2[:,None]>1e-24)
    result[(a==0)|(b==0)]=np.nan
    return result


def auc_rows(y,scores):
    ranks=rankdata(scores,axis=1)
    n=y.sum(1);m=(1-y).sum(1)
    return np.divide((ranks*y).sum(1)-n*(n+1)/2,n*m,out=np.full(len(y),np.nan),where=n*m>0)


def evaluate(cfg,run,dataset,model):
    dest=folder(run,dataset,model)
    if (dest/'metrics/axes.json').exists():return
    obs=load_obs(cfg,dataset);table=cohort(obs,cfg,dataset)
    groups,labels,exact=shared_labels(run,dataset)
    gid={d:i for i,d in enumerate(groups.donor_id)}
    keys={(str(r.context),str(r.cell_type),str(r.donor_id)):i for i,r in table.iterrows()}
    if model=='pca':
        expression_cache(cfg,run,dataset,obs)
        original_centers=None
    else:
        z,_=load_representation(cfg,dataset,model,obs)
        original_centers=np.zeros((len(table),z.shape[1]),dtype=np.float64)
        for key,positions in obs.groupby(['context','cell_type','donor_id'],observed=True,sort=True).indices.items():
            original_centers[keys[key]]=np.asarray(z[positions],float).mean(0)
    predictions=[];summaries=[];axis_index=[]
    all_exclusions=[(i,) for i in range(len(groups))] if dataset=='velmeshev' else list(combinations(range(len(groups)),2))
    pca_folds={}
    if model=='pca':
        for excl in all_exclusions:
            name=fold_name(excl)
            pca_folds[name]=fit_pca_fold(cfg,run,dataset,obs,groups.donor_id.iloc[list(excl)].tolist(),name)
    for (ctx,typ),part in table[table.eligible].groupby(['context','cell_type'],observed=True,sort=True):
        if part.condition.value_counts().reindex(['control',cfg['datasets'][dataset]['disease']],fill_value=0).min()<cfg['datasets'][dataset]['min_groups']:continue
        indices=part.index.to_numpy();didx=np.array([gid[d] for d in part.donor_id]);y=labels[:,didx]
        tests=[(i,) for i in range(len(part))] if dataset=='velmeshev' else list(combinations(range(len(part)),2))
        score_totals=np.zeros_like(y,dtype=float);score_counts=np.zeros_like(y,dtype=int)
        pair_aucs=[]
        for test in tests:
            excl=tuple(didx[list(test)]);name=fold_name(excl)
            centers=np.asarray(pca_folds[name][indices],float) if model=='pca' else original_centers[indices]
            scores=axis_scores(centers,y,list(test))
            applicable=np.ones(len(labels),bool) if dataset=='velmeshev' else y[:,test[0]]!=y[:,test[1]]
            score_totals[:,list(test)]+=np.where(applicable[:,None],scores,0)
            score_counts[:,list(test)]+=applicable[:,None]
            if dataset=='perez':
                direction=np.where(y[:,test[0]]==1,1,-1)
                difference=(scores[:,0]-scores[:,1])*direction
                pair_aucs.append(np.where(applicable,(difference>0)+.5*(difference==0),np.nan))
            if not applicable[0]:continue
            train=np.ones(len(part),bool);train[list(test)]=False
            a=centers[train&(y[0]==0)].mean(0);b=centers[train&(y[0]==1)].mean(0)
            delta=b-a;norm=np.linalg.norm(delta)
            key=axis_name(ctx,typ,name)
            path=dest/'artifacts/axes'/f'{key}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,control=a,disease=b,midpoint=(a+b)/2,unit=delta/norm if norm>0 else np.zeros_like(delta),length=norm)
            axis_index.append(dict(context=ctx,cell_type=typ,fold=name,axis_file=str(path.relative_to(run)),
                                   excluded_groups=';'.join(groups.donor_id.iloc[list(excl)])))
            for j,i in enumerate(test):
                predictions.append(dict(context=ctx,cell_type=typ,fold=name,donor_id=part.donor_id.iloc[i],condition=part.condition.iloc[i],
                                        score=scores[0,j],label=int(y[0,i]),train_control=int(np.sum(train&(y[0]==0))),
                                        train_disease=int(np.sum(train&(y[0]==1))),axis_length=norm))
        pooled=np.divide(score_totals,score_counts,out=np.full_like(score_totals,np.nan),where=score_counts>0)
        auc=auc_rows(y,pooled) if dataset=='velmeshev' else np.nanmean(np.stack(pair_aucs),axis=0)
        correct=(pooled>=0)==y
        ba=.5*(np.divide((correct*(1-y)).sum(1),(1-y).sum(1))+np.divide((correct*y).sum(1),y.sum(1)))
        summary=dict(context=ctx,cell_type=typ,groups=len(part),control=int((y[0]==0).sum()),disease=int(y[0].sum()),
                     auroc=auc[0],balanced_sign_accuracy=ba[0],scheme='LODO_pooled_train_normalized_scores' if dataset=='velmeshev' else 'mean_9_within_pair_AUC',
                     fit_scope='train_only_balanced_panel_HVG_PCA' if model=='pca' else ('conditional_transductive_unknown_latent' if model=='biolord' else 'frozen_encoder_no_target_training'),
                     **randomization(auc[0],auc[1:],exact))
        summaries.append(summary)
        save_table(pd.DataFrame({'assignment':np.arange(len(auc)-1),'auroc':auc[1:],'balanced_sign_accuracy':ba[1:]}),
                   dest/'artifacts'/f'axis_null_{axis_name(ctx,typ,"null")}.tsv')
        print('AXIS',dataset,model,ctx,typ,round(float(auc[0]),3),flush=True)
    save_table(pd.DataFrame(predictions),dest/'tables/axis_oof_predictions.tsv')
    save_table(pd.DataFrame(summaries),dest/'tables/axis_tests.tsv')
    save_table(pd.DataFrame(axis_index),dest/'tables/axis_index.tsv')
    write_json(dest/'metrics/axes.json',dict(status='completed',strata=len(summaries),
               score='dot(test-midpoint, disease-control) / squared_axis_length; train-only midpoint/axis/scale',
               phenotype_supervision='axis training only; held-out labels used for evaluation',
               permutations=labels.shape[0]-1,exact=exact,biolord_inductive=model!='biolord',
               pca_training_panel_cap=cfg['pca']['training_cells_per_group_type_context'] if model=='pca' else None,
               purpose='axis reproducibility; not evidence of causal disease direction'))
