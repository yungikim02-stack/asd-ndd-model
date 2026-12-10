"""Final-master-gated, donor-disjoint disease training and held-out evaluation.

All three seeds use the same prepared donor split and train-only standardizer.
Test data are accessed after validation checkpoint selection and never choose
a seed. Only the disease encoder/projection/K-class decoder receive gradients.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score,confusion_matrix,f1_score,roc_auc_score
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/'src'))
from all_brain_model import AllBrainDiseaseModel,load_core
from data_preparation import require_final_master,load_gene_prior

objectives=load_core('objectives')


def write_json(path,value):
    def clean(item):
        if isinstance(item,dict):return {str(k):clean(v) for k,v in item.items()}
        if isinstance(item,(list,tuple)):return [clean(v) for v in item]
        if isinstance(item,np.generic):return clean(item.item())
        if isinstance(item,float) and not math.isfinite(item):return None
        if isinstance(item,Path):return str(item)
        return item
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def bool_column(values,name):
    answer=values.map({True:True,False:False,1:True,0:False,'True':True,'False':False,'true':True,'false':False})
    if answer.isna().any():raise ValueError(f'{name} must contain explicit boolean values')
    return answer.astype(bool)


def validate_readouts_once(readouts, *,chunk_rows=65536):
    if readouts.ndim!=2 or readouts.shape[1]<1 or readouts.dtype!=np.float32:
        raise ValueError('readouts must be a float32 [all master cells, features] array')
    for start in range(0,len(readouts),chunk_rows):
        if not np.isfinite(readouts[start:start+chunk_rows]).all():raise ValueError('nonfinite frozen readouts')


def training_view(metadata,num_classes):
    required={'master_row','cell_id','donor_id','class_index','broad_cell_type','coarse_region',
        'model_split','supervised_eligible','supcon_eligible'}
    if not required<=set(metadata):raise ValueError(f'training metadata lacks {sorted(required-set(metadata))}')
    if not np.array_equal(metadata.master_row.to_numpy(),np.arange(len(metadata))):
        raise ValueError('prepared metadata must retain exact master row order')
    selected=bool_column(metadata.supervised_eligible,'supervised_eligible')
    columns=list(required)+(['dataset'] if 'dataset' in metadata else [])
    view=metadata.loc[selected,columns].copy()
    view['supcon_eligible']=bool_column(view.supcon_eligible,'supcon_eligible')
    view['class_index']=pd.to_numeric(view.class_index,errors='raise').astype(np.int64)
    if not view.class_index.isin(range(num_classes)).all():raise ValueError('supervised class indices outside declared classes')
    if view.donor_id.isna().any() or view.donor_id.astype(str).str.strip().eq('').any():
        raise ValueError('supervised cells require actual donor IDs')
    if view.groupby('donor_id',observed=True).class_index.nunique().gt(1).any():
        raise ValueError('supervised donor has inconsistent clinical diagnosis')
    if view.groupby('donor_id',observed=True).model_split.nunique().gt(1).any():
        raise ValueError('donor appears in multiple model splits')
    if not view.model_split.isin(['train','val','test']).all():raise ValueError('supervised split must be train/val/test')
    if view.cell_id.duplicated().any():raise ValueError('duplicate supervised cell IDs')
    return view.reset_index(drop=True)


class DonorBagSampler:
    """Class-balanced CE queues plus only supported matched-stratum SupCon.

    Only row-index lists are stored. The readout cache is validated once by the
    caller, not each sampling/evaluation operation. No full cache copy occurs.
    """
    def __init__(self,readouts,metadata,*,num_classes,seed,cells_per_bag=32,
                 classification_min_cells=3,contrastive_min_cells=20,donors_per_class=2):
        self.readouts=readouts;self.metadata=metadata;self.num_classes=num_classes
        self.rng=np.random.default_rng(seed);self.cells_per_bag=cells_per_bag
        self.donors_per_class=donors_per_class;self.groups={};self.donor_groups={};self.group_labels={}
        train=metadata.loc[metadata.model_split.eq('train')]
        self.donor_labels=train.groupby('donor_id',observed=True).class_index.first().to_dict()
        for key,frame in train.groupby(['donor_id','broad_cell_type','coarse_region'],observed=True,sort=True):
            if len(frame)<classification_min_cells:continue
            key=tuple(map(str,key));self.groups[key]=frame.master_row.to_numpy(dtype=np.int64)
            self.donor_groups.setdefault(key[0],[]).append(key);self.group_labels[key]=int(frame.class_index.iloc[0])
        missing=sorted(set(self.donor_labels)-set(self.donor_groups))
        if missing:raise ValueError(f'classification would silently omit donors without >= {classification_min_cells} cells/group: {missing}')
        self.class_donors={label:sorted(d for d,v in self.donor_labels.items() if v==label) for label in range(num_classes)}
        if any(len(ds)<donors_per_class for ds in self.class_donors.values()):
            raise ValueError('every clinical class needs at least two distinct training donors')
        self.queues={label:deque() for label in range(num_classes)}
        self.contrastive={}
        supported=train.loc[train.supcon_eligible]
        for key,frame in supported.groupby(['donor_id','broad_cell_type','coarse_region'],observed=True,sort=True):
            if len(frame)<contrastive_min_cells:continue
            donor,kind,region=map(str,key)
            if kind=='Unknown' or region=='Unknown':continue
            self.contrastive.setdefault((kind,region),{}).setdefault(int(frame.class_index.iloc[0]),{})[donor]=frame.master_row.to_numpy(dtype=np.int64)
        self.contrastive={stratum:{label:ds for label,ds in classes.items() if len(ds)>=donors_per_class}
            for stratum,classes in self.contrastive.items()}
        self.contrastive={key:value for key,value in self.contrastive.items() if len(value)>=2}
        self.strata=sorted(self.contrastive)
        self.cycle_updates=max(math.ceil(len(ds)/donors_per_class) for ds in self.class_donors.values())
        self.manifest={'classification_train_donors':len(self.donor_labels),'all_requested_train_donors_represented':True,
            'donors_by_class':{str(k):len(v) for k,v in self.class_donors.items()},
            'initial_full_donor_coverage_within_updates':self.cycle_updates,
            'classification_groups':len(self.groups),'supported_contrastive_strata':len(self.strata),
            'contrastive_strata':[{'broad_cell_type':key[0],'coarse_region':key[1],
                'donors_by_class':{str(label):len(ds) for label,ds in value.items()}}
                for key,value in sorted(self.contrastive.items())],
            'unknown_type_or_region':'classification only; never a SupCon stratum',
            'group_selection':'equal eligible donor type/region groups; equal sampled cells within selected group'}

    def _draw_class(self,label):
        selected=[]
        while len(selected)<self.donors_per_class:
            if not self.queues[label]:
                donors=self.rng.permutation(self.class_donors[label]).tolist()
                self.queues[label].extend([d for d in donors if d not in selected]+[d for d in donors if d in selected])
            donor=self.queues[label].popleft()
            if donor in selected:raise RuntimeError('queue repeated a donor inside a batch')
            selected.append(donor)
        return selected

    def _pack(self,keys,rows,labels):
        bags=np.zeros((len(keys),self.cells_per_bag,self.readouts.shape[1]),dtype=np.float32)
        mask=np.zeros(bags.shape[:2],dtype=bool)
        for i,source in enumerate(rows):
            chosen=self.rng.choice(source,size=min(len(source),self.cells_per_bag),replace=False)
            bags[i,:len(chosen)]=self.readouts[chosen];mask[i,:len(chosen)]=True
        return {'readouts':torch.from_numpy(bags),'cell_mask':torch.from_numpy(mask),
            'labels':torch.tensor(labels,dtype=torch.long),'donor_ids':[key[0] for key in keys],
            'cell_types':[key[1] for key in keys],'contexts':[key[2] for key in keys]}

    def classification_batch(self):
        donors=[d for label in range(self.num_classes) for d in self._draw_class(label)]
        keys=[self.donor_groups[d][int(self.rng.integers(len(self.donor_groups[d])))] for d in donors]
        return self._pack(keys,[self.groups[key] for key in keys],[self.donor_labels[d] for d in donors])

    def contrastive_batch(self):
        if not self.strata:return None
        kind,region=self.strata[int(self.rng.integers(len(self.strata)))];classes=self.contrastive[(kind,region)]
        keys=[];rows=[];labels=[]
        for label,donors in sorted(classes.items()):
            for donor in self.rng.choice(sorted(donors),size=self.donors_per_class,replace=False):
                keys.append((str(donor),kind,region));rows.append(donors[donor]);labels.append(label)
        return self._pack(keys,rows,labels)

    def state_dict(self):
        return {'rng':self.rng.bit_generator.state,'queues':{key:list(value) for key,value in self.queues.items()}}

    def load_state_dict(self,state):
        self.rng.bit_generator.state=state['rng']
        self.queues={int(key):deque(value) for key,value in state['queues'].items()}


def update_budget(sampler):
    return max(2000,min(20000,10*sampler.cycle_updates))


@dataclass
class TrainingSettings:
    max_updates:int
    validation_every:int
    patience:int=5
    learning_rate:float=1e-4
    contrastive_weight:float=.1
    temperature:float=.1


def _forward_bag(model,batch,device):
    return model.forward_readout_bags(batch['readouts'].to(device),batch['cell_mask'].to(device))


def disease_update(model,sampler,optimizer,device,settings):
    model.train();optimizer.zero_grad(set_to_none=True)
    ce_batch=sampler.classification_batch();ce_output=_forward_bag(model,ce_batch,device)
    ce=objectives.balanced_classification_loss(ce_output['logits'],ce_batch['labels'].to(device))
    cl_batch=sampler.contrastive_batch();cl=ce*0;anchors=0
    if cl_batch is not None:
        cl_output=_forward_bag(model,cl_batch,device)
        result=objectives.donor_supcon_loss(cl_output['contrastive_embedding'],cl_batch['labels'].to(device),
            cl_batch['donor_ids'],cl_batch['cell_types'],cl_batch['contexts'],temperature=settings.temperature,
            num_classes=model.num_classes)
        cl=result['loss'];anchors=result['valid_anchors']
    loss=ce+settings.contrastive_weight*cl
    if not torch.isfinite(loss):raise RuntimeError('nonfinite disease training loss')
    loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
    optimizer.step()
    return {'loss':float(loss.detach()),'classification_loss':float(ce.detach()),
        'contrastive_loss':float(cl.detach()),'valid_contrastive_anchors':anchors}


def evaluation_groups(metadata,split,minimum_cells=3):
    frame=metadata.loc[metadata.model_split.eq(split)];groups=[]
    for key,selected in frame.groupby(['donor_id','broad_cell_type','coarse_region'],observed=True,sort=True):
        if len(selected)>=minimum_cells:
            groups.append((tuple(map(str,key)),selected.master_row.to_numpy(dtype=np.int64),int(selected.class_index.iloc[0])))
    missing=set(frame.donor_id.astype(str))-set(key[0] for key,_,_ in groups)
    if missing:raise ValueError(f'{split} donors have no evaluable >= {minimum_cells}-cell group: {sorted(missing)}')
    return groups


def evaluate_groups(model,readouts,groups,*,device,cell_chunk=4096):
    """Full held-out cell groups; equal group probabilities per donor."""
    was_training=model.training;model.eval();records=[]
    try:
        with torch.no_grad():
            for key,rows,label in groups:
                total=torch.zeros(model.disease_dim,device=device)
                for start in range(0,len(rows),cell_chunk):
                    values=torch.from_numpy(np.asarray(readouts[rows[start:start+cell_chunk]],dtype=np.float32)).to(device)
                    total+=model.forward_readout_cells(values)['cell_embedding'].sum(0)
                donor_group=(total/len(rows)).unsqueeze(0)
                probs=torch.softmax(model.diagnosis_decoder(donor_group),dim=-1)[0].cpu().numpy()
                records.append({'donor_id':key[0],'broad_cell_type':key[1],'coarse_region':key[2],
                    'class_index':label,'cells':len(rows),**{f'probability_{i}':float(v) for i,v in enumerate(probs)}})
    finally:model.train(was_training)
    table=pd.DataFrame(records)
    if table.empty:raise ValueError('held-out donor evaluation has no supported groups')
    columns=[f'probability_{i}' for i in range(model.num_classes)]
    donors=table.groupby('donor_id',observed=True,sort=True)[columns].mean()
    donors['class_index']=table.groupby('donor_id',observed=True).class_index.first()
    donors['evaluated_groups']=table.groupby('donor_id',observed=True).size()
    donors['evaluated_cells']=table.groupby('donor_id',observed=True).cells.sum()
    donors=donors.reset_index()
    metrics=classification_metrics(donors,model.num_classes)
    return metrics,donors,table


def classification_metrics(donors,num_classes):
    truth=donors.class_index.to_numpy(dtype=int)
    probabilities=donors[[f'probability_{i}' for i in range(num_classes)]].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1),1,atol=1e-5):
        raise ValueError('donor probabilities must be finite normalized class probabilities')
    predicted=probabilities.argmax(1);nll=-np.log(np.clip(probabilities[np.arange(len(truth)),truth],1e-12,1))
    present=sorted(set(truth));auc={str(label):float(roc_auc_score(truth==label,probabilities[:,label]))
        for label in range(num_classes) if (truth==label).any() and (truth!=label).any()}
    return {'donors':len(truth),'donor_counts_by_class':{str(label):int((truth==label).sum()) for label in range(num_classes)},
        'macro_donor_class_ce':float(np.mean([nll[truth==label].mean() for label in present])),
        'balanced_accuracy':float(balanced_accuracy_score(truth,predicted)),
        'macro_f1':float(f1_score(truth,predicted,labels=list(range(num_classes)),average='macro',zero_division=0)),
        'auroc_ovr_by_class':auc,'auroc_ovr_macro':float(np.mean(list(auc.values()))) if auc else None,
        'confusion_matrix':confusion_matrix(truth,predicted,labels=list(range(num_classes))).tolist(),
        'donor_probability_aggregation':'equal mean of full donor x broad-cell-type x coarse-region group probabilities',
        'donor_count_unit':'canonical/source donor groups; cross-biobank person independence unverified'}


def require_gpu0(device):
    """Prevent accidental CPU fallback or use of another physical GPU."""
    device=torch.device(device)
    if device.type!='cuda' or device.index not in (None,0):
        raise ValueError('real v0 training requires cuda:0 mapped to physical GPU0')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('0','GPU-00000000-0000-4000-8000-000000000001'):
        raise ValueError('set CUDA_VISIBLE_DEVICES=0 before launching v0')
    if not torch.cuda.is_available():raise RuntimeError('GPU0 unavailable; CPU fallback is disabled')
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    physical={int(line.split(',')[0]):line.split(',')[1].strip() for line in listing.splitlines()}
    expected='GPU-00000000-0000-4000-8000-000000000001'
    if physical.get(0)!=expected:raise RuntimeError('physical GPU0 identity changed; refusing an unverified GPU')
    return {'device':'cuda:0','physical_index':0,'uuid':expected,'name':torch.cuda.get_device_name(0)}


def source_only_baseline(metadata,num_classes):
    """Train-only source-composition classifier, with held-out donor scoring.

    This diagnoses study/diagnosis confounding. It does not establish biological
    generalization across independent studies.
    """
    if 'dataset' not in metadata:
        return {'available':False,'reason':'dataset metadata unavailable'}
    frame=metadata[['donor_id','dataset','model_split','class_index']].copy()
    frame['dataset']=frame.dataset.astype(str).fillna('Unknown')
    counts=frame.groupby(['donor_id','dataset'],observed=True).size().unstack(fill_value=0)
    proportions=counts.div(counts.sum(axis=1),axis=0)
    donor_info=frame.groupby('donor_id',observed=True).agg(
        model_split=('model_split','first'),class_index=('class_index','first')).reindex(proportions.index)
    train=donor_info.model_split.eq('train').to_numpy()
    # A dataset observed only in held-out donors must not become a fitted feature.
    features=proportions.loc[:,proportions.iloc[np.flatnonzero(train)].sum(axis=0).gt(0)]
    classifier=LogisticRegression(class_weight='balanced',max_iter=2000,random_state=0)
    classifier.fit(features.to_numpy()[train],donor_info.class_index.to_numpy()[train])
    report={'available':True,'features':'donor cell fractions by source dataset; train-observed sources only',
        'class_weight':'balanced','feature_sources':features.columns.astype(str).tolist(),'splits':{}}
    for split in ['val','test']:
        select=donor_info.model_split.eq(split).to_numpy()
        probabilities=classifier.predict_proba(features.to_numpy()[select])
        ordered=np.zeros((int(select.sum()),num_classes),dtype=float)
        ordered[:,classifier.classes_.astype(int)]=probabilities
        table=pd.DataFrame(ordered,columns=[f'probability_{i}' for i in range(num_classes)])
        table['class_index']=donor_info.class_index.to_numpy()[select]
        report['splits'][split]=classification_metrics(table,num_classes)
    return report


def export_cell_embeddings(model,readouts,path,*,device,chunk_rows=16384,progress=None):
    path=Path(path)
    if path.exists():raise FileExistsError(f'refusing to overwrite cell embeddings: {path}')
    temporary=path.with_name(path.name+'.partial')
    if temporary.exists():temporary.unlink()  # interrupted export is safely recreated
    values=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float32,
        shape=(len(readouts),model.disease_dim))
    was_training=model.training;model.eval()
    try:
        with torch.no_grad():
            for start in range(0,len(readouts),chunk_rows):
                stop=min(start+chunk_rows,len(readouts))
                batch=torch.from_numpy(np.array(readouts[start:stop],dtype=np.float32,copy=True)).to(device)
                values[start:stop]=model.forward_readout_cells(batch)['cell_embedding'].cpu().numpy()
                if progress is not None and (stop==len(readouts) or start%(chunk_rows*64)==0):
                    progress({'stage':'cell_embedding_export','processed_cells':stop,'total_cells':len(readouts)})
        values.flush()
    finally:
        del values;model.train(was_training)
    temporary.replace(path)
    return {'path':str(path),'shape':[len(readouts),model.disease_dim],
        'row_order':'exact prepared metadata / final master order, including supervision-ineligible cells',
        'dtype':'float32','bytes':path.stat().st_size}


def _save_checkpoint(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    torch.save(value,temporary);temporary.replace(path)


def optimize_model(model,readouts,metadata,output_dir,*,device,seed,settings,sampler=None,progress=None):
    """Train on training donors, choose best validation CE, then open test groups.

    This lower-level function is also used by small synthetic regression tests.
    Real-data entry is train_run, which enforces the final-master and GPU guards.
    """
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    sampler=sampler or DonorBagSampler(readouts,metadata,num_classes=model.num_classes,seed=seed)
    validation=evaluation_groups(metadata,'val')
    train_parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(train_parameters,lr=settings.learning_rate,weight_decay=.01)
    if any(p.requires_grad for p in model.prior.parameters()):raise RuntimeError('E1 prior must be frozen')
    prior_snapshot=model.prior.gene_embeddings.detach().clone()
    history=[];validations=[];best=float('inf');best_update=0;stale=0;start_update=1
    last_path=output/'last_state.pt';best_path=output/'best_model.pt'
    if last_path.exists():
        last=torch.load(last_path,map_location=device)
        if last['seed']!=seed or last['settings']!=vars(settings):
            raise ValueError('resume seed/training settings do not match existing output')
        model.load_state_dict(last['state_dict']);optimizer.load_state_dict(last['optimizer'])
        sampler.load_state_dict(last['sampler']);torch.set_rng_state(last['torch_rng'].cpu())
        if torch.device(device).type=='cuda':torch.cuda.set_rng_state_all([state.cpu() for state in last['cuda_rng']])
        best=last['best_validation_ce'];best_update=last['best_update'];stale=last['stale_validations']
        history=last['history'];validations=last['validations'];start_update=last['update']+1
    started=time.monotonic()
    updates=range(start_update,settings.max_updates+1) if stale<settings.patience else []
    for update in updates:
        record={'update':update,**disease_update(model,sampler,optimizer,device,settings)}
        history.append(record)
        if update%settings.validation_every==0 or update==settings.max_updates:
            metrics,donors,groups=evaluate_groups(model,readouts,validation,device=device)
            selected=metrics['macro_donor_class_ce'];improved=selected<best-1e-8
            validations.append({'update':update,'selected':improved,**metrics})
            if improved:
                best=selected;best_update=update;stale=0
                _save_checkpoint(best_path,{'schema_version':1,'model_name':'v0','seed':seed,
                    'update':update,'state_dict':model.state_dict(),'architecture':model.architecture,
                    'gene_ids':getattr(model,'gene_ids',None),
                    'input_preprocessing':'full-gene raw RNA counts -> logCP10K weighted mean of fixed gene vectors -> saved train mean/std',
                    'validation':metrics,'test_used_for_selection':False})
                donors.to_csv(output/'best_validation_donor_predictions.tsv',sep='\t',index=False)
                groups.to_csv(output/'best_validation_group_predictions.tsv',sep='\t',index=False)
            else:stale+=1
            _save_checkpoint(last_path,{'schema_version':1,'seed':seed,'settings':vars(settings),'update':update,
                'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'sampler':sampler.state_dict(),
                'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.device(device).type=='cuda' else [],
                'best_validation_ce':best,'best_update':best_update,'stale_validations':stale,
                'history':history,'validations':validations})
            pd.DataFrame(history).to_csv(output/'training.tsv',sep='\t',index=False)
            write_json(output/'validation_history.json',validations)
            status={'stage':'disease_training','model_name':'v0','seed':seed,'update':update,
                'max_updates':settings.max_updates,'best_update':best_update,'best_validation_ce':best,
                'stale_validations':stale,'elapsed_seconds':time.monotonic()-started,
                'time_utc':datetime.now(timezone.utc).isoformat()}
            write_json(output/'status.json',status)
            if progress is not None:progress(status)
            if stale>=settings.patience:break
        elif progress is not None and update%25==0:
            progress({'stage':'disease_training','seed':seed,'update':update,**record})
    if not best_path.exists():raise RuntimeError('training ended without a validation-selected checkpoint')
    if not torch.equal(prior_snapshot,model.prior.gene_embeddings):raise RuntimeError('frozen E1 gene vectors changed')
    selected=torch.load(best_path,map_location=device)
    model.load_state_dict(selected['state_dict'])
    report={'model_name':'v0','seed':seed,'best_update':best_update,'updates_completed':history[-1]['update'],
        'selection':'lowest macro donor/class validation CE','test_used_for_selection':False,
        'settings':vars(settings),'sampling':sampler.manifest,
        'prior_gene_vectors_unchanged':True,
        'contrastive_learning_performed':any(item['valid_contrastive_anchors']>0 for item in history),
        'updates_with_valid_contrastive_anchors':sum(item['valid_contrastive_anchors']>0 for item in history),
        'splits':{}}
    # Only after checkpoint selection, construct and evaluate held-out test groups.
    for split in ['val','test']:
        groups=evaluation_groups(metadata,split)
        metrics,donors,table=evaluate_groups(model,readouts,groups,device=device)
        donors.to_csv(output/f'{split}_donor_predictions.tsv',sep='\t',index=False)
        table.to_csv(output/f'{split}_group_predictions.tsv',sep='\t',index=False)
        report['splits'][split]=metrics
    report['source_only_baseline']=source_only_baseline(metadata,model.num_classes)
    write_json(output/'evaluation.json',report)
    return report


def read_training_metadata(path):
    columns=['master_row','cell_id','donor_id','class_index','broad_cell_type','coarse_region',
        'model_split','supervised_eligible','supcon_eligible','dataset']
    available=pd.read_csv(path,sep='\t',nrows=0).columns
    selected=[name for name in columns if name in available]
    categories={name:'category' for name in ['donor_id','broad_cell_type','coarse_region','model_split','dataset'] if name in selected}
    return pd.read_csv(path,sep='\t',usecols=selected,dtype=categories,low_memory=False,keep_default_na=False)


def train_run(config_path,readout_manifest_path,output_dir,seed,device='cuda:0',progress=None):
    config_path=Path(config_path).resolve();prepared_path=Path(readout_manifest_path).resolve()
    config=json.loads(config_path.read_text());prepared=json.loads(prepared_path.read_text())
    if config.get('model_name')!='v0' or config.get('physical_gpu')!=0:
        raise ValueError('expected v0 configuration pinned to physical GPU0')
    config_sha256=file_sha(config_path)
    metadata_policy=prepared.get('metadata_policy',{})
    if metadata_policy.get('config_path') is not None or metadata_policy.get('config_sha256') is not None:
        if metadata_policy.get('config_sha256')!=config_sha256:
            raise ValueError('training config differs from the prepared metadata/split configuration')
    require_final_master(config['master_h5ad'],config['master_manifest'])
    if prepared.get('complete') is not True or prepared.get('all_master_cells_encoded') is not True:
        raise ValueError('final-master readout preparation is incomplete')
    if Path(prepared['master']).resolve()!=Path(config['master_h5ad']).resolve():
        raise ValueError('prepared cache belongs to another master')
    if prepared['final_integration_manifest_sha256']!=file_sha(config['master_manifest']):
        raise ValueError('integration manifest changed since readout preparation')
    stat=Path(config['master_h5ad']).stat()
    master_identity={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'inode':stat.st_ino}
    if prepared.get('master_file_identity')!=master_identity:
        raise ValueError('final master changed since readout preparation')
    if seed not in config['seeds']:raise ValueError('seed is not prespecified in the run configuration')
    gpu=require_gpu0(device);set_seed(seed)
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    identity={'config_sha256':config_sha256,'prepared_manifest_sha256':file_sha(prepared_path),'seed':seed}
    run_identity=output/'run_identity.json'
    if run_identity.exists() and json.loads(run_identity.read_text())!=identity:
        raise ValueError('existing output belongs to another config/prepared cache/seed')
    write_json(run_identity,identity)
    if (output/'run_manifest.json').exists():
        previous=json.loads((output/'run_manifest.json').read_text())
        if previous.get('complete') is True:return previous
    base=prepared_path.parent
    for name in ['readouts.npy','metadata.tsv.gz','donor_splits.tsv','class_support.json','train_mean.npy','train_std.npy']:
        if prepared['files'][name]['sha256']!=file_sha(base/name):
            raise ValueError(f'prepared file changed: {name}')
    readouts=np.load(base/'readouts.npy',mmap_mode='r',allow_pickle=False)
    validate_readouts_once(readouts)
    if readouts.shape!=(prepared['cells'],prepared['readout_dim']):raise ValueError('readout shape mismatch')
    metadata=read_training_metadata(base/'metadata.tsv.gz')
    if len(metadata)!=len(readouts):raise ValueError('metadata/readout row count mismatch')
    view=training_view(metadata,prepared['num_classes'])
    sampler=DonorBagSampler(readouts,view,num_classes=prepared['num_classes'],seed=seed,
        cells_per_bag=config['cells_per_bag'],classification_min_cells=config['classification_min_cells'],
        contrastive_min_cells=config['contrastive_min_cells'],donors_per_class=config['donors_per_class_per_batch'])
    prior_path=Path(prepared['prior']['path'])
    genes,prior,provenance=load_gene_prior(prior_path)
    if provenance['sha256']!=prepared['prior']['sha256']:raise ValueError('frozen gene prior changed')
    model=AllBrainDiseaseModel(prior,np.load(base/'train_mean.npy'),np.load(base/'train_std.npy'),
        num_classes=prepared['num_classes']).to(device)
    model.gene_ids=tuple(map(str,genes))
    settings=TrainingSettings(max_updates=update_budget(sampler),validation_every=max(100,sampler.cycle_updates),
        learning_rate=config['learning_rate'],contrastive_weight=config['contrastive_weight'],temperature=config['temperature'])
    report=optimize_model(model,readouts,view,output,device=device,seed=seed,settings=settings,sampler=sampler,progress=progress)
    embedding_path=output/'cell_embeddings.npy'
    if embedding_path.exists():
        cached=np.load(embedding_path,mmap_mode='r',allow_pickle=False)
        if cached.shape!=(len(readouts),model.disease_dim) or cached.dtype!=np.float32:
            raise ValueError('existing final embedding file has the wrong schema')
        embeddings={'path':str(embedding_path),'shape':list(cached.shape),'dtype':'float32',
            'bytes':embedding_path.stat().st_size,'row_order':'exact final master order','resumed_completed_export':True}
        del cached
    else:
        embeddings=export_cell_embeddings(model,readouts,embedding_path,device=device,progress=progress)
    report.update({'schema_version':1,'complete':True,'gpu':gpu,'config':str(config_path),
        'prepared_manifest':str(prepared_path),'class_to_index':prepared['class_to_index'],
        'all_cell_embeddings':embeddings,'same_donor_split_for_all_seeds':True,
        'canonical_donor_identity_limit':'cross-study person independence is unverified where no authoritative link exists',
        'complete_time_utc':datetime.now(timezone.utc).isoformat()})
    stat=Path(config['master_h5ad']).stat()
    if master_identity!={'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns,'inode':stat.st_ino}:
        raise RuntimeError('final master changed during disease training')
    write_json(output/'run_manifest.json',report)
    write_json(output/'status.json',{'stage':'complete','complete':True,'seed':seed,'model_name':'v0'})
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--prepared',type=Path,required=True,help='preparation_manifest.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--all-seeds',action='store_true')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    if (args.seed is None)==(not args.all_seeds):parser.error('choose exactly one of --seed and --all-seeds')
    config=json.loads(args.config.read_text());seeds=config['seeds'] if args.all_seeds else [args.seed]
    summaries=[]
    for seed in seeds:
        destination=args.output/f'seed_{seed}' if args.all_seeds else args.output
        result=train_run(args.config,args.prepared,destination,seed,args.device,
            progress=lambda value:print(json.dumps(value),flush=True))
        summaries.append({'seed':seed,'output':str(destination),'test':result['splits']['test']})
    if args.all_seeds:
        write_json(args.output/'seed_summary.json',{'model_name':'v0','complete':True,
            'primary_seed':config['primary_seed'],'test_selects_seed':False,'runs':summaries})
    print(json.dumps({'complete':True,'model_name':'v0','seeds':seeds}),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
