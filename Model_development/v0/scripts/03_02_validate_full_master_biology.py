#!/usr/bin/env python3
"""Frozen-model, donor-level biological follow-up; never modify the master.

The plan is written before any count aggregation or outcome testing. Raw counts
are streamed once, up to8M nnz/block; donor pseudobulk and fixed-query counts
are cached locally. All execution is CPU-only and uses the existing split.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import sys
import time
import traceback
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(key, '2')
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
import torch

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
sys.path[:0] = [str(HERE/'src'), str(HERE/'scripts')]
from all_brain_model import AllBrainDiseaseModel
from data_preparation import CELL_TYPE_ALIASES, REGION_ALIASES, clinical_label, iter_csr_chunks

OUT = HERE/'results/additional_validation_20261130/biology'
REPORT = HERE/'reports/additional_validation_20261130/biology'
CONFIG = HERE/'configs/run_20261126.json'
SEED = 20261130
ASD = ['CHD8','SHANK3','SYNGAP1','ARID1B']
DUP = ['UBE3A','GABRB3','GABRA5','GABRG3']
# Exact previously approved broad RNA marker panels/subtype markers from
# scripts/atlas_inputs.py:60-69; no test-derived marker selection.
TYPE_MARKERS = {'Excitatory_neuron':['SLC17A6','SLC17A7'],
                'Inhibitory_neuron':['GAD1','GAD2'],
                'Astrocyte':['GFAP','AQP4','SLC1A3','ALDH1L1']}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):value.update(block)
    return value.hexdigest()


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,Path):return str(value)
    if isinstance(value,float) and not math.isfinite(value):return None
    return value


def js(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def status(stage, **values):
    record={'stage':stage,'pid':os.getpid(),'updated_KST':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),**values}
    js(REPORT/'status.json',record);print(json.dumps(clean(record),ensure_ascii=False),flush=True)


def identity(path):
    x=Path(path).stat();return {'bytes':x.st_size,'mtime_ns':x.st_mtime_ns,'inode':x.st_ino}


def bh(p):
    p=np.asarray(p,dtype=float);result=np.full(p.shape,np.nan)
    use=np.flatnonzero(np.isfinite(p));order=use[np.argsort(p[use],kind='stable')]
    if len(order):result[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return result


def write_plan(config):
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    plan={'created_KST':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'seed':SEED,
          'master':config['master_h5ad'],'master_identity':identity(config['master_h5ad']),
          'checkpoint_sha256':sha(HERE/'results/disease_20261126/seed_20261126/best_model.pt'),
          'prepared_manifest_sha256':sha(HERE/'results/prepared_20261126/preparation_manifest.json'),
          'clinical_model_primary_seed':config['primary_seed'],'retrain':False,'GPU_used':False,
          'pseudobulk_group':['dataset','canonical/source donor','known broad_cell_type','known coarse_region'],
          'pseudobulk_minimum_cells':20,'DEG_minimum_donors_each_condition':3,
          'DEG_method':'donor pseudobulk log2(CPM+1) Welch unequal-variance t-test; not DESeq2; no age/sex adjustment',
          'DEG_gene_filter':'source-measured stable ENSG; CPM>=1 in at least3 donor pseudobulks in comparison',
          'DEG_FDR_family':'all tested genes separately per dataset/type/region/disease-vs-Control; BH q<0.05',
          'DEG_scopes':['all_splits_descriptive','train_only_marker_selection'],
          'pathway':'Reactome official human Ensembl mapping; up/down ORA separately, tested measured ENSG background; pathway size10..500, BH per comparison/direction',
          'C3_marker_source':str(HERE/'scripts/atlas_inputs.py'),'C3_type_markers':TYPE_MARKERS,
          'C3_type_design':'test cells outside target type; same dataset/region train-only target centroids >=3 donor groups, add1% original RNA uniformly to panel;20 equal-mass matched panels',
          'query_sampling':'deterministic20 cells maximum per held-out donor/dataset/type/region; no test-derived selection',
          'C3_disease_design':'train-only20gene signature (top10up/top10down logCPM mean directions) if >=3trainControl and >=3traincase donors; increaseup1.5 and decreasedown0.5, held-outControlcells;20 sign/mass-matched controls',
          'C4_targets':{'ASD':{'genes':ASD,'factors':[.25,.5]},'Dup15q':{'genes':DUP,'factors':[1.5,2]}},
          'C4_axis':'unit difference disease-minus-Control train donor mean in same dataset/type/region >=3 percondition; not a disease-response causal axis',
          'C4_controls':'20 training meanCPM/detection matched single genes, actual RNA delta identical percell; skip controls without removal capacity; count/no-op audit',
          'normalizations':['original_library_fixed','library_recomputed'],
          'representations':['E1_readout','E2_disease_embedding'],
          'perturbation_inference':'paired donor summaries; exact two-sided sign-flip if<=16groups else9999seeded draws; minimum3donors; BH across prespecified comparable rows per C3/C3prime/C4 family and representation/normalization; percentile descriptive',
          'limitations':['canonical/source donors not genotype-verified independent humans','no cell-level p-values','held-out results exploratory, not used to choose/retrain model','no wet-lab counterfactual response ground truth','unknown type/region and metadata-ineligible cells retained in master but not assigned biological strata']}
    p=REPORT/'DESIGN.json'
    if p.exists():
        old=json.loads(p.read_text());new={k:v for k,v in plan.items() if k!='created_KST'}
        if {k:v for k,v in old.items() if k!='created_KST'}!=new:raise ValueError('Existing biological design differs; do not overwrite outcomes with a new plan')
        return old
    js(p,plan)
    (REPORT/'DESIGN.md').write_text('# 생물학 검증 사전 고정 설계\n\n'+
        '분석 전 DESIGN.json에 검사 단위·대조·임계값·검정군을 고정했다. 기존 모델·분할·QC·count는 변경하지 않는다.\n\n'+
        '1. 알려진 세포 유형·영역의 동일 source 안에서 donor pseudobulk를 생성한다. 같은 donor/capture의 반복을 독립 세포로 검정하지 않는다.\n'+
        '2. log2(CPM+1)의 donor Welch 검정과 비교별 BH-FDR를 사용한다. 이는 DESeq2·공변량 조정 결과가 아니다. 전체 split의 DEG는 기술적 후속 분석이며, marker 선정은 train만 사용한다.\n'+
        '3. C3는 기존 RNA marker 패널의 추가 방향과 RNA 양을 맞춘 대조 패널을 비교한다. C3prime은 train 질환 방향 signature를 사용한다.\n'+
        '4. C4는 사전 지정 ASD/Dup15q 표적만 실행한다. train 질환 축과 test 대조군 세포를 사용하고 signed delta·대조 차이·percentile·변경량0을 함께 기록한다.\n'+
        '5. 같은 source/type/context의 donor 수가 부족하면 검정 불가로 남긴다. 작은 수를 세포 수로 보충하지 않는다.\n\n'+
        '상세 설정은 [DESIGN.json](DESIGN.json)에 있다.\n')
    return plan


def cat_values(node):
    cats=node['categories'];return cats.asstr()[()] if h5py.check_string_dtype(cats.dtype) else cats[()]


def mapped_codes(node,lookup,default=-1):
    values=cat_values(node);return np.array([lookup.get(str(v),default) for v in values])


def read_codes(node,start,stop,mapping=None):
    codes=np.asarray(node['codes'][start:stop],dtype=np.int64)
    if mapping is None:return codes
    answer=np.full(len(codes),-1,dtype=mapping.dtype);valid=codes>=0;answer[valid]=mapping[codes[valid]]
    return answer


def flag(node,start,stop):
    if isinstance(node,h5py.Dataset):return np.asarray(node[start:stop],bool)
    result=np.asarray(node['values'][start:stop],bool);result[np.asarray(node['mask'][start:stop],bool)]=False;return result


def row_priority(rows,seed=SEED):
    x=np.asarray(rows,dtype=np.uint64)+np.uint64(seed)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return x^(x>>np.uint64(31))


def prepare_groups(config):
    done=OUT/'group_manifest.json'
    if done.exists():return pd.read_csv(OUT/'groups.tsv',sep='\t',keep_default_na=False)
    status('metadata_groups')
    split=pd.read_csv(HERE/'results/prepared_20261126/donor_splits.tsv',sep='\t',keep_default_na=False)
    support=json.loads((HERE/'results/prepared_20261126/class_support.json').read_text())
    labels=support['class_to_index'];inv_labels={v:k for k,v in labels.items()}
    donor_class=dict(zip(split.donor_id,split.class_index));donor_split=dict(zip(split.donor_id,split.split))
    splits=['train','val','test'];split_index={v:i for i,v in enumerate(splits)}
    types=sorted(CELL_TYPE_ALIASES);regions=sorted(REGION_ALIASES)
    type_lookup={s.strip().casefold():types.index(k) for k,v in CELL_TYPE_ALIASES.items() for s in v}
    region_lookup={s.strip().casefold():regions.index(k) for k,v in REGION_ALIASES.items() for s in v}
    dictionary={};records=[];sizes=[];queries={}
    with h5py.File(config['master_h5ad'],'r') as h:
        obs=h['obs'];n=int(h['X'].attrs['shape'][0]);genes=int(h['X'].attrs['shape'][1])
        group_codes=np.lib.format.open_memmap(OUT/'group_codes.npy',mode='w+',dtype=np.int32,shape=(n,));group_codes[:]=-1
        datasets=cat_values(obs['dataset']);donors=cat_values(obs['donor_id'])
        dc=mapped_codes(obs['donor_id'],donor_class)
        ds=mapped_codes(obs['donor_id'],{d:split_index[s] for d,s in donor_split.items()})
        clinical=mapped_codes(obs['diagnosis'],{str(d):labels.get(clinical_label(d)[0],-1) for d in cat_values(obs['diagnosis'])})
        tm=mapped_codes(obs['cell_type_original'],{s:type_lookup.get(str(s).strip().casefold(),-1) for s in cat_values(obs['cell_type_original'])})
        rm=mapped_codes(obs['region'],{s:region_lookup.get(str(s).strip().casefold(),-1) for s in cat_values(obs['region'])})
        uncertain=None
        if 'donor_mapping_status' in obs:
            uncertain=mapped_codes(obs['donor_mapping_status'],{s:int(bool(re.search('unresolved|uncertain|ambiguous|unmapped|unknown|inferred_from_library',str(s),re.I))) for s in cat_values(obs['donor_mapping_status'])},0)
        kept=0
        for start in range(0,n,65536):
            stop=min(n,start+65536)
            d=read_codes(obs['donor_id'],start,stop);cl=read_codes(obs['donor_id'],start,stop,dc)
            sp=read_codes(obs['donor_id'],start,stop,ds);t=read_codes(obs['cell_type_original'],start,stop,tm)
            r=read_codes(obs['region'],start,stop,rm);clinical_cl=read_codes(obs['diagnosis'],start,stop,clinical)
            use=(cl>=0)&(sp>=0)&(t>=0)&(r>=0)&(clinical_cl==cl)&flag(obs['single_diagnosis_donor_eligible'],start,stop)&flag(obs['label_known'],start,stop)
            if uncertain is not None:use&=read_codes(obs['donor_mapping_status'],start,stop,uncertain)==0
            if 'source_cross_assay_donor_link_unresolved' in obs:use&=~flag(obs['source_cross_assay_donor_link_unresolved'],start,stop)
            rows=np.flatnonzero(use)+start
            if not len(rows):continue
            a=read_codes(obs['dataset'],start,stop)
            values=np.c_[a[use],d[use],t[use],r[use],cl[use],sp[use]]
            unique,inverse=np.unique(values,axis=0,return_inverse=True)
            local=[]
            for key in unique:
                key=tuple(map(int,key))
                if key not in dictionary:
                    i=len(records);dictionary[key]=i
                    records.append({'group_id':i,'dataset':str(datasets[key[0]]),'donor_id':str(donors[key[1]]),
                                    'broad_cell_type':types[key[2]],'coarse_region':regions[key[3]],
                                    'class_index':key[4],'class_label':inv_labels[key[4]],'model_split':splits[key[5]]})
                    sizes.append(0)
                local.append(dictionary[key])
            assigned=np.asarray(local,dtype=np.int32)[inverse];group_codes[rows]=assigned;kept+=len(rows)
            order=np.argsort(assigned,kind='stable');groups=assigned[order];bound=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(groups)]
            for lo,hi in zip(bound[:-1],bound[1:]):
                gid=int(groups[lo]);sizes[gid]+=int(hi-lo)
                if records[gid]['model_split']!='test':continue
                candidates=rows[order[lo:hi]]
                if gid in queries:candidates=np.r_[queries[gid],candidates]
                priority=row_priority(candidates);keep=np.argsort(priority,kind='stable')[:20];queries[gid]=candidates[keep]
            if stop%1048576==0:status('metadata_groups',processed_cells=stop,total_cells=n,known_eligible_cells=kept,groups=len(records))
        group_codes.flush();del group_codes
        var=h['var'];gene_ids=var.attrs['_index'];gene_ids=var[gene_ids].asstr()[()]
        symbol_codes=var['symbol/codes'][()];symbols=np.asarray(cat_values(var['symbol'])[symbol_codes],dtype=object);symbols[symbol_codes<0]=''
    groups=pd.DataFrame(records);groups['cells']=sizes
    # The original training rule removes donor/type/region groups with<3cells
    # across sources. Here require>=20 per SOURCE group downstream, stronger.
    original_known=int(support['supcon_eligible_cells'])
    global_sizes=groups.groupby(['donor_id','broad_cell_type','coarse_region']).cells.transform('sum')
    if int(groups.loc[global_sizes>=3,'cells'].sum())!=original_known:
        raise ValueError('Reconstructed known eligible cells differ from frozen prepared metadata; stop before analysis')
    groups.to_csv(OUT/'groups.tsv',sep='\t',index=False)
    query=pd.DataFrame([{'group_id':g,'master_row':int(row)} for g,rows in queries.items() for row in rows]).sort_values('master_row')
    query.to_csv(OUT/'queries.tsv',sep='\t',index=False)
    pd.DataFrame({'gene_id':gene_ids,'symbol':symbols}).to_csv(OUT/'genes.tsv',sep='\t',index=False)
    js(done,{'complete':True,'master_identity':identity(config['master_h5ad']),'cells':n,'genes':genes,'groups':len(groups),'known_eligible_cells':kept,
             'frozen_metadata_known_eligible_cells_matched':original_known,'queries':len(query),'max_query_cells_per_group':20,
             'query_selection':'deterministic hash priority, held-out donors only; all source/type/context groups eligible before minimum_cells filter'})
    return groups


def drop_pages(array):
    array.flush()
    try:array._mmap.madvise(mmap.MADV_DONTNEED)
    except (AttributeError,OSError):pass


def stream_pseudobulk(config,groups):
    done=OUT/'pseudobulk_manifest.json'
    if done.exists():return
    if (OUT/'pseudobulk_counts.npy').exists():raise FileExistsError('Incomplete pseudobulk cache exists; preserve and audit before restart')
    g=len(groups);genes=len(pd.read_csv(OUT/'genes.tsv',sep='\t',usecols=['gene_id']))
    # New truncated mmap backing is zero-filled by the filesystem. Do not touch
    # every page just to zero it: that would transiently occupy >12GiB RAM.
    pb=np.lib.format.open_memmap(OUT/'pseudobulk_counts.npy',mode='w+',dtype=np.uint64,shape=(g,genes))
    detection=np.lib.format.open_memmap(OUT/'pseudobulk_detection.npy',mode='w+',dtype=np.uint32,shape=(g,genes))
    group_codes=np.load(OUT/'group_codes.npy',mmap_mode='r');queries=pd.read_csv(OUT/'queries.tsv',sep='\t')
    queryrows=queries.master_row.to_numpy();queryblocks=[];readouts=np.load(HERE/'results/prepared_20261126/readouts.npy',mmap_mode='r')
    e2=np.load(HERE/'results/disease_20261126/seed_20261126/cell_embeddings.npy',mmap_mode='r')
    sums1=np.zeros((g,128),dtype=np.float64);sums2=np.zeros((g,128),dtype=np.float64)
    rawsum=0;nnz=0;last=0;started=time.monotonic();blocks=0
    status('pseudobulk_stream',processed_cells=0,total_cells=len(group_codes),groups=g)
    with h5py.File(config['master_h5ad'],'r') as h:
        for start,stop,x in iter_csr_chunks(h['X'],max_nnz=8_000_000,max_rows=8192):
            rawsum+=int(x.data.sum(dtype=np.int64));nnz+=x.nnz;last=stop;blocks+=1
            code=np.asarray(group_codes[start:stop]);keep=code>=0
            if keep.any():
                gids,inv=np.unique(code[keep],return_inverse=True)
                reducer=sparse.csr_matrix((np.ones(keep.sum(),dtype=np.int64),(inv,np.arange(keep.sum()))),shape=(len(gids),int(keep.sum())))
                selected=x[keep].astype(np.int64);aggregate=(reducer@selected).tocsr();aggregate.sum_duplicates()
                detected=selected.copy();detected.data[:]=1;detected=(reducer@detected).tocsr();detected.sum_duplicates()
                for i,gid in enumerate(gids):
                    lo,hi=aggregate.indptr[i:i+2];pb[gid,aggregate.indices[lo:hi]]+=aggregate.data[lo:hi].astype(np.uint64)
                    lo,hi=detected.indptr[i:i+2];detection[gid,detected.indices[lo:hi]]+=detected.data[lo:hi].astype(np.uint32)
                sums1[gids]+=reducer@np.asarray(readouts[start:stop][keep],dtype=np.float64)
                sums2[gids]+=reducer@np.asarray(e2[start:stop][keep],dtype=np.float64)
            lo,hi=np.searchsorted(queryrows,[start,stop])
            if hi>lo:queryblocks.append(x[queryrows[lo:hi]-start].copy())
            if blocks%50==0 or stop==len(group_codes):
                drop_pages(pb);drop_pages(detection)
                status('pseudobulk_stream',processed_cells=stop,total_cells=len(group_codes),elapsed_seconds=time.monotonic()-started,
                       raw_nnz_read=nnz,query_rows_cached=sum(a.shape[0] for a in queryblocks))
    if last!=len(group_codes):raise RuntimeError('Raw count stream incomplete')
    manifest=json.loads(Path(config['master_manifest']).read_text())['merge']
    if rawsum!=manifest['raw_count_sum'] or nnz!=manifest['nnz']:raise ValueError('Raw count NNZ/sum differ from completed master')
    query=sparse.vstack(queryblocks,format='csr') if queryblocks else sparse.csr_matrix((0,genes),dtype=np.int32)
    if len(queryrows)!=query.shape[0]:raise ValueError('Query ordering/count mismatch')
    sparse.save_npz(OUT/'query_counts.npz',query)
    np.save(OUT/'group_mean_E1.npy',sums1/groups.cells.to_numpy()[:,None]);np.save(OUT/'group_mean_E2.npy',sums2/groups.cells.to_numpy()[:,None])
    drop_pages(pb);drop_pages(detection)
    js(done,{'complete':True,'raw_count_sum':rawsum,'raw_nnz':nnz,'raw_cells_read':last,'groups':g,'genes':genes,'query_cells':len(queryrows),
             'master_identity_unchanged':identity(config['master_h5ad'])==json.loads((REPORT/'DESIGN.json').read_text())['master_identity'],
             'elapsed_seconds':time.monotonic()-started,'no_source_modified':True,'CPU_only':True})


def availability(config):
    with h5py.File(config['master_h5ad'],'r') as h:
        path=h['uns/integration/gene_availability_sidecar'][()]
        path=Path(path.decode() if isinstance(path,bytes) else str(path))
    matrix=sparse.load_npz(path).tocsr();table=pd.read_csv(path.with_name(path.stem+'.datasets.tsv'),sep='\t')
    column='dataset' if 'dataset' in table else table.columns[-1]
    return {str(row):np.asarray(matrix[i].toarray()).ravel().astype(bool) for i,row in enumerate(table[column])}


def welch_logcpm(case,control):
    case=np.asarray(case,dtype=np.float64);control=np.asarray(control,dtype=np.float64)
    a=case.mean(0);b=control.mean(0);va=case.var(0,ddof=1);vb=control.var(0,ddof=1)
    se=va/len(case)+vb/len(control);stat=np.divide(a-b,np.sqrt(se),out=np.zeros_like(a),where=se>0)
    denominator=(va/len(case))**2/(len(case)-1)+(vb/len(control))**2/(len(control)-1)
    df=np.divide(se**2,denominator,out=np.ones_like(a),where=denominator>0)
    p=2*stats.t.sf(np.abs(stat),df);p[(se==0)&(a==b)]=1;p[(se==0)&(a!=b)]=0
    return a-b,p


def train_signature(table,n=10):
    table=table.loc[table.tested].copy()
    up=table.loc[table.delta_log2CPM>0].sort_values(['p_value','delta_log2CPM','gene_id'],ascending=[True,False,True]).head(n)
    down=table.loc[table.delta_log2CPM<0].sort_values(['p_value','delta_log2CPM','gene_id'],ascending=[True,True,True]).head(n)
    if len(up)<n or len(down)<n:return []
    return [{'gene_id':r.gene_id,'gene_index':int(r.gene_index),'symbol':r.symbol,'direction':direction,'delta_log2CPM':r.delta_log2CPM}
            for frame,direction in [(up,'up'),(down,'down')] for r in frame.itertuples()]


def reactome():
    folder=OUT/'resources';folder.mkdir(exist_ok=True);path=folder/'Ensembl2Reactome_All_Levels.txt'
    provenance=path.with_name(path.name+'.provenance.json')
    if not path.exists():
        errors=[]
        for url in ['https://reactome.org/download/current/Ensembl2Reactome_All_Levels.txt','https://download.reactome.org/current/Ensembl2Reactome_All_Levels.txt']:
            try:
                with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=60) as response,path.with_suffix('.partial').open('wb') as stream:
                    headers=dict(response.headers);resolved=response.url
                    while True:
                        block=response.read(1<<20)
                        if not block:break
                        stream.write(block)
                path.with_suffix('.partial').replace(path)
                js(provenance,{'download_url':url,'resolved_url':resolved,'headers':headers,'sha256':sha(path),
                               'downloaded_UTC':datetime.now(timezone.utc).isoformat(),'official_documentation':'https://reactome.org/download-data'})
                break
            except Exception as e:errors.append(str(e))
        if not path.exists():raise RuntimeError('Official Reactome download failed: '+';'.join(errors))
    if provenance.exists() and sha(path)!=json.loads(provenance.read_text())['sha256']:raise ValueError('Reactome file changed')
    sets={};names={}
    with path.open() as stream:
        for line in stream:
            fields=line.rstrip('\n').split('\t')
            if len(fields)>=6 and fields[-1]=='Homo sapiens' and fields[1].startswith('R-HSA-') and re.fullmatch('ENSG[0-9]+',fields[0]):
                sets.setdefault(fields[1],set()).add(fields[0]);names[fields[1]]=fields[3]
    if len(sets)<100:raise ValueError('Reactome mapping has insufficient recognized human pathways')
    js(folder/'reactome_human_gene_sets.json',{'pathways':{p:sorted(g) for p,g in sets.items()},'names':names,'raw_sha256':sha(path)})
    return sets,names


def pathway_ora(table,sets,names):
    background=set(table.loc[table.tested,'gene_id']);N=len(background);records=[]
    for direction in ['up','down']:
        hits=set(table.loc[table.tested & table.q_value.lt(.05) & (table.delta_log2CPM.gt(0) if direction=='up' else table.delta_log2CPM.lt(0)),'gene_id'])
        for pathway,members in sets.items():
            overlap_set=members&background;K=len(overlap_set)
            if not 10<=K<=500:continue
            overlap=hits&overlap_set;k=len(overlap);p=float(stats.hypergeom.sf(k-1,N,K,len(hits))) if hits else 1.
            records.append({'direction':direction,'pathway_id':pathway,'pathway_name':names[pathway],'background':N,'pathway_measured':K,
                            'DEG_genes':len(hits),'overlap':k,'p_value':p,'overlap_genes':';'.join(sorted(overlap))})
    answer=pd.DataFrame(records)
    if len(answer):answer['q_value']=answer.groupby('direction').p_value.transform(lambda v:bh(v.to_numpy()))
    return answer


def differential(config,groups):
    done=OUT/'deg_manifest.json'
    if done.exists():return json.loads((OUT/'train_signatures.json').read_text())
    status('DEG_testing');(OUT/'DEG').mkdir(exist_ok=True);(OUT/'pathways').mkdir(exist_ok=True)
    genes=pd.read_csv(OUT/'genes.tsv',sep='\t',keep_default_na=False);pb=np.load(OUT/'pseudobulk_counts.npy',mmap_mode='r')
    measured=availability(config);sets,names=reactome();summary=[];signatures=[];excluded=[];target_directions=[]
    for (dataset,kind,region),part in groups.loc[groups.cells.ge(20)].groupby(['dataset','broad_cell_type','coarse_region'],sort=True):
        for label in sorted(set(part.class_label)-{'Control'}):
            for scope in ['all_splits_descriptive','train_only_marker_selection']:
                frame=part if scope=='all_splits_descriptive' else part.loc[part.model_split.eq('train')]
                control=frame.loc[frame.class_label.eq('Control')];case=frame.loc[frame.class_label.eq(label)]
                key={'dataset':dataset,'broad_cell_type':kind,'coarse_region':region,'disease':label,'scope':scope,
                     'n_control':len(control),'n_disease':len(case)}
                if min(len(control),len(case))<3:
                    excluded.append({**key,'status':'insufficient_donor_support'});continue
                ids=np.r_[case.group_id.to_numpy(),control.group_id.to_numpy()]
                raw=np.asarray(pb[ids],dtype=np.float64);totals=raw.sum(1);cpm=raw/totals[:,None]*1e6;log=np.log2(cpm+1)
                valid=measured[dataset] & genes.gene_id.str.match('^ENSG[0-9]+$').to_numpy() & ((cpm>=1).sum(0)>=3)
                delta,p=welch_logcpm(log[:len(case)],log[len(case):]);q=np.full(len(genes),np.nan);q[valid]=bh(p[valid])
                table=genes.copy();table['gene_index']=np.arange(len(genes));table['tested']=valid
                table['delta_log2CPM']=delta;table['p_value']=np.where(valid,p,np.nan);table['q_value']=q
                table['case_mean_CPM']=cpm[:len(case)].mean(0);table['control_mean_CPM']=cpm[len(case):].mean(0)
                token=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:16]
                table.to_csv(OUT/'DEG'/f'{token}.tsv.gz',sep='\t',index=False,compression='gzip')
                ora=pathway_ora(table,sets,names);ora.to_csv(OUT/'pathways'/f'{token}.tsv.gz',sep='\t',index=False,compression='gzip')
                summary.append({**key,'comparison_id':token,'tested_genes':int(valid.sum()),'BH_significant_genes':int((q<.05).sum()),
                                'BH_significant_pathways':int(ora.q_value.lt(.05).sum()) if len(ora) else 0,
                                'genes_file':str(OUT/'DEG'/f'{token}.tsv.gz'),'pathways_file':str(OUT/'pathways'/f'{token}.tsv.gz')})
                if label in ['ASD','Dup15q']:
                    targets=ASD if label=='ASD' else DUP
                    target_directions.extend({**key,'comparison_id':token,**record} for record in table.loc[table.symbol.isin(targets)].to_dict('records'))
                if scope=='train_only_marker_selection':
                    selected=train_signature(table)
                    signatures.append({**key,'comparison_id':token,'markers':selected,'train_control_groups':control.group_id.tolist(),
                                       'train_disease_groups':case.group_id.tolist(),'train_donors':sorted(set(frame.donor_id))})
                if len(summary)%10==0:status('DEG_testing',completed_comparisons=len(summary))
    pd.DataFrame(summary).to_csv(OUT/'DEG_summary.tsv',sep='\t',index=False)
    pd.DataFrame(excluded).to_csv(OUT/'DEG_excluded.tsv',sep='\t',index=False)
    pd.DataFrame(target_directions).to_csv(OUT/'target_expression_directions.tsv',sep='\t',index=False)
    js(OUT/'train_signatures.json',signatures);js(done,{'complete':True,'comparisons':len(summary),'excluded':len(excluded),'Reactome_pathways':len(sets)})
    return signatures


def coverage_by_RNA(groups):
    """Count-mass coverage from completed pseudobulk, no original X reread."""
    path=OUT/'RNA_coverage_manifest.json'
    if path.exists():return json.loads(path.read_text())
    genes=pd.read_csv(OUT/'genes.tsv',sep='\t',keep_default_na=False)
    nodes=pd.read_csv(HERE/'assets/full_master_prior_20261126/nodes.tsv',sep='\t',usecols=['gene_id','description_available'])
    if not np.array_equal(genes.gene_id,nodes.gene_id):raise ValueError('Coverage prior node order differs from pseudobulk genes')
    functional=nodes.description_available.isin([True,'True','true',1]).to_numpy()
    edges=pd.read_csv(HERE/'assets/full_master_prior_20261126/edges.tsv',sep='\t',usecols=['source','target'])
    connected=genes.gene_id.isin(set(edges.source)|set(edges.target)).to_numpy()
    masks={'functional_and_connected':functional&connected,'functional_and_isolated':functional&~connected,
           'identifier_only_and_connected':~functional&connected,'identifier_only_and_isolated':~functional&~connected}
    group_size=groups.groupby(['donor_id','broad_cell_type','coarse_region']).cells.transform('sum')
    selected=group_size.ge(3).to_numpy();ids=np.flatnonzero(selected)
    pb=np.load(OUT/'pseudobulk_counts.npy',mmap_mode='r');mass=np.zeros(len(genes),dtype=np.float64);source={}
    for start in range(0,len(ids),32):
        chosen=ids[start:start+32];values=np.asarray(pb[chosen],dtype=np.float64);mass+=values.sum(0)
        for dataset in set(groups.dataset.iloc[chosen]):
            if dataset not in source:source[dataset]=np.zeros(len(genes),dtype=np.float64)
            source[dataset]+=values[groups.dataset.iloc[chosen].eq(dataset).to_numpy()].sum(0)
    rows=[]
    for dataset,values in [('all_known_eligible_contexts',mass)]+sorted(source.items()):
        total=float(values.sum())
        for category,mask in masks.items():
            rows.append({'dataset':dataset,'category':category,'genes':int(mask.sum()),'gene_fraction':float(mask.mean()),
                         'gene_fraction_universe':'all frozen master gene nodes',
                         'raw_RNA_count':float(values[mask].sum()),'raw_RNA_fraction':float(values[mask].sum()/total) if total else np.nan,
                         'raw_RNA_total_scope':total})
    pd.DataFrame(rows).to_csv(OUT/'RNA_gene_prior_coverage.tsv',sep='\t',index=False)
    result={'complete':True,'scope':'frozen supervised-eligible known broad type and coarse region cells only; not the full20,610,023 cells',
            'gene_fraction_denominator':len(genes),
            'cells':int(groups.loc[selected,'cells'].sum()),'raw_RNA_total':float(mass.sum()),'groups':int(selected.sum()),
            'raw_RNA_mass_only':True,'logCP10K_readout_contribution_computed':False,'source_master_reread':False,
            'table':str(OUT/'RNA_gene_prior_coverage.tsv'),'all_scope_rows':rows[:4]}
    js(path,result);return result


def mass_matched_control(counts,delta,candidates,*,exclude=(),n=20):
    """Choose distinct controls with exact signed count delta, never go negative."""
    counts=np.asarray(counts,dtype=float);exclude=set(map(int,exclude));chosen=[]
    for gene in candidates:
        gene=int(gene)
        if gene in exclude or gene in chosen:continue
        if counts[gene]+delta < -1e-12:continue
        chosen.append(gene)
        if len(chosen)==n:break
    return chosen


def numeric_policy():
    policy={'primary':'paired CPU float64 expression weighting, existing float32 E2 checkpoint; same recomputed CPU baseline for every comparison',
            'GPU_saved_drift':'separate audit only; never subtract a GPU stored baseline from a CPU perturbed value',
            'exact_noop_max_abs_tolerance_E1':1e-12,'exact_noop_max_abs_tolerance_E2':2e-6,
            'precision_floor_projection':'64*float32_epsilon*max(1,baseline_embedding_L2norm)',
            'precision_floor_cosine_gain':'64*float32_epsilon',
            'precision_floor_use':'flag descriptive numerical fragility; does not alter p-values or family membership',
            'sensitivity':'first deterministic held-out query per donor/source/type/context; original sparse float32 recipe on target and exact-mass controls, CPU-only, both normalizations',
            'reason':'initial fixed-input audit found GPU-vs-CPU arithmetic drift amplified by frozen train scaling; policy fixed before any perturbation outcomes'}
    path=REPORT/'NUMERICS.json'
    if path.exists() and json.loads(path.read_text())!=policy:raise ValueError('Numerical policy changed after it was fixed')
    js(path,policy);return policy


class Encoder:
    def __init__(self):
        checkpoint=torch.load(HERE/'results/disease_20261126/seed_20261126/best_model.pt',map_location='cpu',weights_only=True)
        self.model=AllBrainDiseaseModel.from_checkpoint(checkpoint).eval();torch.set_num_threads(2)
        self.prior=self.model.prior.gene_embeddings.detach().cpu().numpy().astype(np.float64)
        self.prior32=self.model.prior.gene_embeddings.detach()
        self.noop=[]

    def encode_readouts(self,values):
        """Keep CPU GEMM shape fixed so a noop cannot change batch kernels."""
        values=np.asarray(values,dtype=np.float32);output=[]
        for start in range(0,len(values),32):
            part=values[start:start+32]
            padded=np.tile(part[0],(32,1));padded[:len(part)]=part
            with torch.no_grad():encoded=self.model.forward_readout_cells(torch.from_numpy(padded))['cell_embedding'].numpy()
            output.append(encoded[:len(part)])
        return np.vstack(output)

    def from_dense(self,counts,original_totals=None):
        x=np.asarray(counts,dtype=np.float64);totals=x.sum(1) if original_totals is None else np.asarray(original_totals)
        weights=np.log1p(x*(10000/totals[:,None]));values=weights@self.prior/weights.sum(1)[:,None]
        h=self.encode_readouts(values)
        return {'E1_readout':values,'E2_disease_embedding':h}

    def cpu32_interventions(self,row,changes,normalization):
        """Original sparse float32 math; fractional in-silico counts permitted."""
        original=sparse.csr_matrix(np.asarray(row,dtype=float)[None,:])
        batch=sparse.vstack([original]*(len(changes)+1),format='lil')
        for i,change in enumerate(changes,1):
            for gene,delta in change.items():batch[i,gene]=float(row[gene]+delta)
        batch=batch.tocsr();batch.eliminate_zeros()
        if (batch.data<0).any():raise ValueError('Negative sensitivity count')
        total=np.full(batch.shape[0],np.sum(row)) if normalization=='original_library_fixed' else np.asarray(batch.sum(1,dtype=np.float64)).ravel()
        lengths=torch.as_tensor(np.diff(batch.indptr),dtype=torch.long)
        values=torch.as_tensor(batch.data,dtype=torch.float32);lib=torch.as_tensor(total,dtype=torch.float32)
        weights=torch.log1p(values*torch.repeat_interleave(10000/lib,lengths))
        matrix=torch.sparse_csr_tensor(torch.as_tensor(batch.indptr,dtype=torch.int64),torch.as_tensor(batch.indices,dtype=torch.int64),weights,size=batch.shape)
        prior32=getattr(self,'prior32',None)
        if prior32 is None:self.prior32=prior32=torch.as_tensor(self.prior,dtype=torch.float32)
        numerator=torch.sparse.mm(matrix,prior32)
        denominator=torch.zeros(batch.shape[0]);denominator.scatter_add_(0,torch.repeat_interleave(torch.arange(batch.shape[0]),lengths),weights)
        readout=numerator/denominator[:,None]
        z=self.encode_readouts(readout.numpy())
        values={'E1_readout':readout.numpy(),'E2_disease_embedding':z}
        return {k:v[0] for k,v in values.items()},{k:v[1:] for k,v in values.items()}

    def from_sparse(self,x,original_totals=None):
        x=sparse.csr_matrix(x,dtype=np.float64);totals=np.asarray(x.sum(1)).ravel() if original_totals is None else np.asarray(original_totals)
        w=x.copy();w.data=np.log1p(w.data*np.repeat(10000/totals,np.diff(w.indptr)))
        values=np.asarray(w@self.prior)/np.asarray(w.sum(1))
        h=self.encode_readouts(values)
        return {'E1_readout':values,'E2_disease_embedding':h}

    def interventions(self,row,changes,normalization):
        """Exact sparse local weight updates, sharing equal-mass normalization.

        Matched conditions have the same total RNA delta. A shared baseline
        sum is sufficient even for recomputed normalization, then only changed
        gene weights need adding/subtracting. No dense cell×all-gene batch.
        """
        x=np.asarray(row,dtype=np.float64);base_indices=np.flatnonzero(x)
        indices=np.array(sorted(set(j for item in changes for j in item)),dtype=int)
        lookup={g:i for i,g in enumerate(indices)};batch=np.tile(x[indices],(len(changes),1))
        signed=np.array([sum(item.values()) for item in changes],dtype=float)
        for i,item in enumerate(changes):
            for gene,delta in item.items():batch[i,lookup[gene]]+=delta
        if (batch < -1e-9).any():raise ValueError('perturbation generated negative count')
        batch=np.maximum(batch,0);totals=np.full(len(batch),x.sum()) if normalization=='original_library_fixed' else x.sum()+signed
        numerators=np.zeros((len(changes),self.prior.shape[1]),dtype=float);denominators=np.zeros(len(changes))
        for total in np.unique(totals):
            use=totals==total;base_weights=np.log1p(x[base_indices]*10000/total)
            numerators[use]=base_weights@self.prior[base_indices];denominators[use]=base_weights.sum()
        if len(indices):
            difference=np.log1p(batch*10000/totals[:,None])-np.log1p(x[indices][None,:]*10000/totals[:,None])
            numerators+=difference@self.prior[indices];denominators+=difference.sum(1)
        values=numerators/denominators[:,None]
        h=self.encode_readouts(values)
        return {'E1_readout':values,'E2_disease_embedding':h}


def cosine_distance(a,b):
    a=np.asarray(a);b=np.asarray(b)
    return 1-np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))


def paired_signflip(values):
    values=np.asarray(values,dtype=float);values=values[np.isfinite(values)]
    if len(values)<3:return np.nan
    observed=abs(values.mean())
    if len(values)<=16:
        masks=((np.arange(2**len(values))[:,None]>>np.arange(len(values)))&1)*2-1
        means=np.abs((masks*values).mean(1));return float(np.mean(means>=observed-1e-15))
    rng=np.random.default_rng(SEED);means=np.abs((rng.choice([-1,1],size=(9999,len(values)))*values).mean(1))
    return float((1+(means>=observed-1e-15).sum())/10000)


def native_region_directions(config,groups):
    """Revisit only ASD-source row blocks for8 fixed targets, preserving region.

    This complements the full-cohort coarse-region DEG; it is NOT presented as
    an all-gene native-region reanalysis. Original author region strings remain
    distinct (e.g.ACC/PFC). No new region or cell-type annotation is inferred.
    """
    manifest=OUT/'native_region_manifest.json'
    if manifest.exists():return json.loads(manifest.read_text())
    design={'sources':['velmeshev2019','wamsley2024_ucsc'],'target_symbols':ASD+DUP,
            'feature_policy':'all original gene-ID features with one of8 fixed symbols, ambiguous symbols flagged; unresolved SYMBOL features descriptive only',
            'group':['source','canonical/source donor','known broad type','original author region'],
            'minimum_cells':20,'contrast':'ASD versus Control within source/type/original region',
            'method':'Welch donor log2(CPM+1);>=3donors each condition; otherwise descriptive only',
            'BH_family':'all measured stable ENSG features of8 prespecified symbols per source/type/native-region/scope',
            'scopes':['all_splits_descriptive','train_only'],'row_read_scope':'only known eligible Control/ASD row blocks in these2 sources; no full master expression rescan'}
    design_path=REPORT/'NATIVE_REGION_DESIGN.json'
    if design_path.exists() and json.loads(design_path.read_text())!=design:raise ValueError('Native-region target design changed')
    js(design_path,design);status('native_region_target_directions')
    genes=pd.read_csv(OUT/'genes.tsv',sep='\t',keep_default_na=False);columns=np.flatnonzero(genes.symbol.isin(ASD+DUP))
    fixed=genes.iloc[columns].copy();fixed['symbol_ambiguous']=fixed.symbol.map(genes.symbol.value_counts()).gt(1).to_numpy()
    source_group=groups.dataset.isin(design['sources'])&groups.class_label.isin(['ASD','Control'])
    group_codes=np.load(OUT/'group_codes.npy',mmap_mode='r');code=np.asarray(group_codes)
    wanted=(code>=0)&source_group.to_numpy()[np.maximum(code,0)]
    rows=np.flatnonzero(wanted);native_groups={};rawcounts=[];totals=[];cells=[];records=[];read_cells=0;read_nnz=0
    with h5py.File(config['master_h5ad'],'r') as h:
        node=h['X'];region=h['obs/region'];names=cat_values(region);position=0
        while position<len(rows):
            start=int(rows[position]);stop=min(len(group_codes),start+8192)
            pointers=np.asarray(node['indptr'][start:stop+1],dtype=np.int64)
            fit=int(np.searchsorted(pointers-pointers[0],8_000_000,side='right')-1)
            if fit<1:raise ValueError('One native-region query exceeds bounded nnz limit')
            stop=start+fit;pointers=pointers[:fit+1];lo,hi=map(int,[pointers[0],pointers[-1]])
            x=sparse.csr_matrix((node['data'][lo:hi],node['indices'][lo:hi],pointers-lo),shape=(fit,len(genes)))
            end=int(np.searchsorted(rows,stop));selected=rows[position:end]-start
            original_regions=read_codes(region,start,stop)[selected];gids=code[rows[position:end]]
            values=x[selected][:,columns].toarray().astype(np.float64);sizes=np.asarray(x[selected].sum(1,dtype=np.float64)).ravel()
            keys,inverse=np.unique(np.c_[gids,original_regions],axis=0,return_inverse=True)
            for i,key in enumerate(keys):
                key=tuple(map(int,key));mask=inverse==i
                if key[1]<0:continue
                if key not in native_groups:
                    j=len(records);native_groups[key]=j;source=groups.set_index('group_id').loc[key[0]]
                    records.append({'native_group':j,'source_group_id':key[0],'dataset':source.dataset,'donor_id':source.donor_id,
                                    'broad_cell_type':source.broad_cell_type,'native_region':str(names[key[1]]),
                                    'class_label':source.class_label,'model_split':source.model_split})
                    rawcounts.append(np.zeros(len(columns)));totals.append(0.);cells.append(0)
                j=native_groups[key];rawcounts[j]+=values[mask].sum(0);totals[j]+=float(sizes[mask].sum());cells[j]+=int(mask.sum())
            read_cells+=len(selected);read_nnz+=x.nnz;position=end
            if position%20000<len(selected):status('native_region_target_directions',selected_cells_read=read_cells,selected_cells_total=len(rows),raw_nnz_read=read_nnz)
    native=pd.DataFrame(records);native['cells']=cells;native['full_gene_RNA']=totals
    native.to_csv(OUT/'native_region_donor_groups.tsv',sep='\t',index=False)
    counts=np.asarray(rawcounts);np.save(OUT/'native_region_target_counts.npy',counts);fixed.to_csv(OUT/'native_region_target_features.tsv',sep='\t',index=False)
    measured=availability(config);results=[]
    for (dataset,kind,region),part in native.loc[native.cells.ge(20)].groupby(['dataset','broad_cell_type','native_region']):
        for scope in design['scopes']:
            use=part if scope=='all_splits_descriptive' else part.loc[part.model_split.eq('train')]
            case=use.loc[use.class_label.eq('ASD')];control=use.loc[use.class_label.eq('Control')]
            if min(len(case),len(control))<1:continue
            a=np.log2(counts[case.native_group.to_numpy()]/case.full_gene_RNA.to_numpy()[:,None]*1e6+1)
            b=np.log2(counts[control.native_group.to_numpy()]/control.full_gene_RNA.to_numpy()[:,None]*1e6+1)
            enough=min(case.donor_id.nunique(),control.donor_id.nunique())>=3
            delta,p=welch_logcpm(a,b) if enough else (a.mean(0)-b.mean(0),np.full(len(columns),np.nan))
            valid=measured[dataset][columns]&fixed.gene_id.str.match('^ENSG[0-9]+$').to_numpy()
            q=np.full(len(columns),np.nan);q[valid]=bh(p[valid])
            for j,feature in enumerate(fixed.to_dict('records')):
                results.append({'dataset':dataset,'broad_cell_type':kind,'native_region':region,'scope':scope,
                                'comparison':'ASD_vs_Control','n_ASD':len(case),'n_Control':len(control),**feature,
                                'measured_in_source':bool(measured[dataset][columns[j]]),
                                'ASD_mean_log2CPM':a[:,j].mean(),'Control_mean_log2CPM':b[:,j].mean(),
                                'delta_log2CPM':delta[j],'p_value':p[j] if valid[j] else np.nan,'q_value':q[j],
                                'status':'tested' if enough and valid[j] else 'descriptive_insufficient_donors_or_unresolved_feature'})
    pd.DataFrame(results).to_csv(OUT/'native_region_target_directions.tsv',sep='\t',index=False)
    answer={'complete':True,'native_groups':len(native),'target_features':len(columns),'selected_cells_read':read_cells,'raw_nnz_read':read_nnz,
            'rows':len(results),'source_scope':design['sources'],'master_full_expression_rescanned':False,
            'native_regions':sorted(set(native.native_region)),'direction_table':str(OUT/'native_region_target_directions.tsv'),
            'Dup15q_limitation':'Dup15q had no frozen known-type/region groups; no Dup15q native-region disease contrast invented'}
    js(manifest,answer);return answer


def matched_candidates(profile,detection,target,available,excluded):
    pool=np.flatnonzero(available & (detection>0));pool=pool[~np.isin(pool,list(excluded))]
    features=np.c_[np.log1p(profile),detection];scale=np.maximum(features[pool].std(0),[.01,.01])
    distance=np.square((features[pool]-features[target])/scale).sum(1)
    return pool[np.argsort(distance,kind='stable')[:1000]]


def training_axis(groups,values,case_ids,control_ids):
    """Reject held-out/mismatched contexts before constructing a disease axis."""
    selected=groups.set_index('group_id').loc[list(case_ids)+list(control_ids)]
    if not selected.model_split.eq('train').all():raise ValueError('Axis reference contains a held-out donor')
    for column in ['dataset','broad_cell_type','coarse_region']:
        if selected[column].nunique()!=1:raise ValueError('Axis mixes source/type/context')
    case=groups.set_index('group_id').loc[case_ids];control=groups.set_index('group_id').loc[control_ids]
    if min(case.donor_id.nunique(),control.donor_id.nunique())<3:raise ValueError('Axis needs >=3 donors per condition')
    if set(case.donor_id)&set(control.donor_id):raise ValueError('Axis conditions share donor IDs')
    vector=values[case_ids].mean(0)-values[control_ids].mean(0);length=np.linalg.norm(vector)
    return vector/length if length>1e-12 else None


def perturb(config,groups,signatures):
    done=OUT/'perturbation_manifest.json'
    if done.exists():return
    status('C3_C4_perturbations');enc=Encoder();genes=pd.read_csv(OUT/'genes.tsv',sep='\t',keep_default_na=False)
    if tuple(genes.gene_id)!=enc.model.gene_ids:raise ValueError('Perturbation gene order differs from frozen checkpoint')
    query=pd.read_csv(OUT/'queries.tsv',sep='\t');raw=sparse.load_npz(OUT/'query_counts.npz').tocsr()
    pb=np.load(OUT/'pseudobulk_counts.npy',mmap_mode='r');det=np.load(OUT/'pseudobulk_detection.npy',mmap_mode='r')
    means={'E1_readout':np.load(OUT/'group_mean_E1.npy'),'E2_disease_embedding':np.load(OUT/'group_mean_E2.npy')}
    measured=availability(config);symbol_counts=genes.symbol.value_counts();symbol={s:int(i) for i,s in enumerate(genes.symbol) if s and symbol_counts[s]==1}
    all_target_symbols=set(ASD+DUP+sum(TYPE_MARKERS.values(),[]))
    excluded=set(np.flatnonzero(genes.symbol.isin(all_target_symbols).to_numpy()))
    group_index=groups.set_index('group_id');train=groups.loc[groups.model_split.eq('train')&groups.cells.ge(20)]
    signatures_by_key={(s['dataset'],s['broad_cell_type'],s['coarse_region'],s['disease']):s for s in signatures}
    profiles={};centroids={};axes={};pool_cache={};c3=[];c4=[];c3prime=[];coverage=[];noops=[];target_direction=[];sensitivity=[];control_catalog=[]
    for disease in ['ASD','Dup15q']:
        if not (groups.class_label.eq(disease)&groups.cells.ge(20)).any():
            coverage.append({'group_id':-1,'stage':'C4','target':disease,'status':'no_frozen_known_type_and_region_groups_for_disease'})
    rng=np.random.default_rng(SEED)
    for signature in signatures:
        if signature['disease'] in ['ASD','Dup15q']:
            table=pd.read_csv(OUT/'DEG'/f"{signature['comparison_id']}.tsv.gz",sep='\t')
            for record in table.loc[table.symbol.isin(ASD if signature['disease']=='ASD' else DUP)].to_dict('records'):
                target_direction.append({k:v for k,v in signature.items() if k not in ['markers','train_control_groups','train_disease_groups','train_donors']}|record)

    def profile_for(dataset,kind,region,controls_only=False):
        key=(dataset,kind,region,controls_only)
        if key not in profiles:
            selected=train.loc[train.dataset.eq(dataset)&train.broad_cell_type.eq(kind)&train.coarse_region.eq(region)]
            if controls_only:selected=selected.loc[selected.class_label.eq('Control')]
            if len(selected)<3:profiles[key]=None
            else:
                ids=selected.group_id.to_numpy();counts=np.asarray(pb[ids],dtype=np.float64);totals=counts.sum(1)
                mean=(counts/totals[:,None]*1e6).mean(0);detection=(np.asarray(det[ids],dtype=float)/selected.cells.to_numpy()[:,None]).mean(0)
                profiles[key]=(mean,detection,selected.donor_id.tolist())
        return profiles[key]

    def centroid(dataset,region,kind):
        key=(dataset,region,kind)
        if key not in centroids:
            target=train.loc[train.dataset.eq(dataset)&train.coarse_region.eq(region)&train.broad_cell_type.eq(kind)]
            # One canonical donor contributes one mean even if multiple rows occur.
            centroids[key]=None if target.donor_id.nunique()<3 else {rep:means[rep][target.group_id].mean(0) for rep in means}
        return centroids[key]

    def axis_for(signature):
        key=signature['comparison_id']
        if key not in axes:
            answer={}
            for rep,z in means.items():
                vector=training_axis(groups,z,signature['train_disease_groups'],signature['train_control_groups'])
                if vector is not None:answer[rep]=vector
            axes[key]=answer
        return axes[key]

    def catalog_controls(stage,common,target,changes):
        masses=np.array([sum(change.values()) for change in changes],dtype=float)
        error=float(np.max(np.abs(masses-masses[0])))
        if error>1e-9:raise ValueError('Target and matched controls changed different RNA mass')
        for index,change in enumerate(changes):
            control_catalog.append({**common,'stage':stage,'target':target,'condition':'target' if index==0 else 'matched_control',
                                    'repeat':index,'signed_RNA_delta':float(masses[index]),'RNA_mass_error_vs_target':float(masses[index]-masses[0]),
                                    'gene_ids':';'.join(genes.gene_id.iloc[list(change)]),'signed_gene_deltas':';'.join(str(float(v)) for v in change.values())})
        return error

    frozen=np.load(HERE/'results/disease_20261126/seed_20261126/cell_embeddings.npy',mmap_mode='r')
    fixedread=np.load(HERE/'results/prepared_20261126/readouts.npy',mmap_mode='r')
    for qid,part in query.groupby('group_id',sort=True):
        group=group_index.loc[qid]
        if group.cells<20:continue
        dataset,kind,region=group.dataset,group.broad_cell_type,group.coarse_region
        profile=profile_for(dataset,kind,region)
        if profile is None:
            coverage.append({'group_id':qid,'stage':'C3','status':'fewer_than_3_training_donors_for_source_type_context'});continue
        mean,detection,train_donors=profile
        if group.donor_id in train_donors:raise ValueError('Test donor leaked into training profile')
        targets=[]
        for target_type,markers in TYPE_MARKERS.items():
            if kind==target_type:continue
            center=centroid(dataset,region,target_type);columns=[symbol[s] for s in markers if s in symbol and measured[dataset][symbol[s]]]
            if center is None or len(columns)<2:
                coverage.append({'group_id':qid,'stage':'C3','target':target_type,'status':'insufficient_train_centroid_or_measured_unique_markers'});continue
            poolkey=('C3',dataset,kind,region,target_type)
            if poolkey not in pool_cache:pool_cache[poolkey]=[matched_candidates(mean,detection,j,measured[dataset],excluded) for j in columns]
            pools=pool_cache[poolkey]
            if any(len(p)<20 for p in pools):continue
            targets.append((target_type,columns,pools,center))
        eligible_signatures=[s for key,s in signatures_by_key.items() if key[:3]==(dataset,kind,region)] if group.class_label=='Control' else []
        if group.class_label=='Control':
            for disease in ['ASD','Dup15q']:
                if not any(s['disease']==disease for s in eligible_signatures):
                    coverage.append({'group_id':qid,'stage':'C4','target':disease,'status':'insufficient_same_source_train_axis_donors'})
        for qi in part.index:
            x=raw[qi].toarray()[0].astype(float);totals=x.sum()
            base=enc.interventions(x,[{}],'original_library_fixed')
            rowid=int(query.loc[qi,'master_row']);error=float(np.max(np.abs(base['E2_disease_embedding'][0]-frozen[rowid])))
            error1=float(np.max(np.abs(base['E1_readout'][0]-fixedread[rowid])))
            repeated=enc.interventions(x,[{},{}],'original_library_fixed')
            repeat1=float(np.max(np.abs(repeated['E1_readout']-base['E1_readout'][0])))
            repeat2=float(np.max(np.abs(repeated['E2_disease_embedding']-base['E2_disease_embedding'][0])))
            noops.append({'master_row':rowid,'GPU_saved_vs_CPU_E1_max_abs_drift':error1,'GPU_saved_vs_CPU_E2_max_abs_drift':error,
                          'same_CPU_path_noop_E1_max_abs_error':repeat1,'same_CPU_path_noop_E2_max_abs_error':repeat2})
            if repeat1>1e-12 or repeat2>2e-6:raise ValueError(f'Same CPU no-change path is inconsistent: E1{repeat1} E2{repeat2}')
            common={'group_id':int(qid),'donor_id':group.donor_id,'dataset':dataset,'broad_cell_type':kind,'coarse_region':region,'master_row':rowid}
            precision={rep:64*np.finfo(np.float32).eps*max(1,float(np.linalg.norm(z[0]))) for rep,z in base.items()}
            sensitivity_query=qi==part.index[0]
            for target_type,columns,pools,center in targets:
                delta=totals*.01/len(columns);target={j:delta for j in columns};changes=[target]
                for repeat in range(20):
                    chosen=[]
                    for pool in pools:
                        pick=next(int(j) for j in rng.permutation(pool[:100]) if int(j) not in chosen);chosen.append(pick)
                    changes.append({j:delta for j in chosen})
                catalog_controls('C3',common,target_type,changes)
                for norm in ['original_library_fixed','library_recomputed']:
                    encoded=enc.interventions(x,changes,norm)
                    if sensitivity_query:base32,encoded32=enc.cpu32_interventions(x,changes,norm)
                    for rep,z in encoded.items():
                        gain=cosine_distance(base[rep][0],center[rep])-cosine_distance(z,center[rep])
                        effect=float(gain[0]-gain[1:].mean())
                        c3.append({**common,'target_type':target_type,'normalization':norm,'representation':rep,'marker_genes':';'.join(genes.gene_id.iloc[columns]),
                                   'expected_marker_genes':len(TYPE_MARKERS[target_type]),'measured_unique_markers':len(columns),
                                   'rna_added':totals*.01,'marker_gain':float(gain[0]),'control_mean_gain':float(gain[1:].mean()),
                                   'target_minus_control':effect,'movement_norm':float(np.linalg.norm(z[0]-base[rep][0])),
                                   'effect_precision_floor':64*np.finfo(np.float32).eps,'effect_below_precision_floor':abs(effect)<=64*np.finfo(np.float32).eps,
                                   'matched_controls':20})
                        if sensitivity_query:
                            gain32=cosine_distance(base32[rep],center[rep])-cosine_distance(encoded32[rep],center[rep]);effect32=float(gain32[0]-gain32[1:].mean())
                            sensitivity.append({**common,'stage':'C3','target':target_type,'normalization':norm,'representation':rep,
                                                'CPU64_target_minus_control':effect,'CPU32_target_minus_control':effect32,'absolute_difference':abs(effect-effect32),
                                                'same_sign':bool(np.sign(effect)==np.sign(effect32))})
            for signature in eligible_signatures:
                axis=axis_for(signature);disease=signature['disease'];markers=signature['markers']
                control_profile=profile_for(dataset,kind,region,True)
                if control_profile is None:continue
                control_mean,control_detection,_=control_profile
                # C3prime training-only disease signature, separate from C3 type.
                if len(markers)==20:
                    changes0={m['gene_index']:x[m['gene_index']]*(.5 if m['direction']=='up' else -.5) for m in markers}
                    changes=[changes0];success=True
                    for repeat in range(20):
                        control_change={}
                        for gene,delta in changes0.items():
                            poolkey=('C3prime',signature['comparison_id'],gene)
                            if poolkey not in pool_cache:pool_cache[poolkey]=matched_candidates(control_mean,control_detection,gene,measured[dataset],excluded|set(changes0))
                            pool=pool_cache[poolkey]
                            candidates=mass_matched_control(x,delta,rng.permutation(pool[:100]),exclude=control_change,n=1)
                            if not candidates:success=False;break
                            control_change[candidates[0]]=delta
                        if not success:break
                        changes.append(control_change)
                    if success:
                        catalog_controls('C3prime',common,disease,changes)
                        for norm in ['original_library_fixed','library_recomputed']:
                            encoded=enc.interventions(x,changes,norm)
                            if sensitivity_query:base32,encoded32=enc.cpu32_interventions(x,changes,norm)
                            for rep,u in axis.items():
                                shift=(encoded[rep]-base[rep][0])@u
                                if not any(changes0.values()):shift[:]=0
                                effect=float(shift[0]-shift[1:].mean())
                                c3prime.append({**common,'disease':disease,'normalization':norm,'representation':rep,
                                                'signed_projection_delta':float(shift[0]),'control_mean_projection':float(shift[1:].mean()),
                                                'target_minus_control':effect,'rna_abs_changed':float(sum(abs(v) for v in changes0.values())),
                                                'no_change':not any(changes0.values()),
                                                'effect_precision_floor':precision[rep],'effect_below_precision_floor':abs(effect)<=precision[rep],
                                                'changed_genes':sum(v!=0 for v in changes0.values()),'train_marker_comparison':signature['comparison_id']})
                                if sensitivity_query:
                                    shift32=(encoded32[rep]-base32[rep])@u;effect32=float(shift32[0]-shift32[1:].mean()) if any(changes0.values()) else 0.
                                    sensitivity.append({**common,'stage':'C3prime','target':disease,'normalization':norm,'representation':rep,
                                                        'CPU64_target_minus_control':effect,'CPU32_target_minus_control':effect32,'absolute_difference':abs(effect-effect32),
                                                        'same_sign':bool(np.sign(effect)==np.sign(effect32))})
                    else:
                        coverage.append({**common,'stage':'C3prime','target':disease,'status':'fewer_than_20_complete_exact_signed_mass_control_panels'})
                else:
                    coverage.append({**common,'stage':'C3prime','target':disease,'status':'insufficient_train_10up_10down_signature'})
                if disease not in ['ASD','Dup15q']:continue
                for target in ASD if disease=='ASD' else DUP:
                    if target not in symbol or not measured[dataset][symbol[target]]:
                        coverage.append({'group_id':qid,'stage':'C4','target':target,'status':'unmeasured_or_ambiguous_symbol'});continue
                    gene=symbol[target];poolkey=('C4',signature['comparison_id'],gene)
                    if poolkey not in pool_cache:pool_cache[poolkey]=matched_candidates(control_mean,control_detection,gene,measured[dataset],excluded)
                    pool=pool_cache[poolkey]
                    for factor in ([.25,.5] if disease=='ASD' else [1.5,2.]):
                        delta=x[gene]*(factor-1);controls=mass_matched_control(x,delta,pool,n=20)
                        if len(controls)<20:
                            coverage.append({'group_id':qid,'stage':'C4','target':target,'factor':factor,'status':'fewer_than_20_exact_mass_controls'});continue
                        changes=[{gene:delta}]+[{j:delta} for j in controls]
                        catalog_controls('C4',common,f'{disease}:{target}:{factor}',changes)
                        for norm in ['original_library_fixed','library_recomputed']:
                            encoded=enc.interventions(x,changes,norm)
                            if sensitivity_query:base32,encoded32=enc.cpu32_interventions(x,changes,norm)
                            for rep,u in axis.items():
                                shift=(encoded[rep]-base[rep][0])@u;ctrl=shift[1:]
                                if delta==0:shift[:]=0
                                percentile=float(((ctrl<shift[0]).sum()+.5*(ctrl==shift[0]).sum())/len(ctrl))
                                c4.append({**common,'disease':disease,'target':target,'factor':factor,'normalization':norm,'representation':rep,
                                           'target_gene_id':genes.gene_id.iloc[gene],
                                           'original_target_count':x[gene],'actual_signed_count_delta':delta,'no_change':bool(delta==0),
                                           'signed_projection_delta':float(shift[0]),'control_mean_projection':float(ctrl.mean()),
                                           'target_minus_control':float(shift[0]-ctrl.mean()),'matched_control_percentile':percentile,
                                           'effect_precision_floor':precision[rep],'effect_below_precision_floor':abs(float(shift[0]-ctrl.mean()))<=precision[rep],
                                           'movement_norm':float(np.linalg.norm(encoded[rep][0]-base[rep][0])) if delta else 0.,'matched_controls':len(controls)})
                                if sensitivity_query:
                                    shift32=(encoded32[rep]-base32[rep])@u;effect32=float(shift32[0]-shift32[1:].mean()) if delta else 0.
                                    sensitivity.append({**common,'stage':'C4','target':target,'factor':factor,'normalization':norm,'representation':rep,
                                                        'CPU64_target_minus_control':float(shift[0]-ctrl.mean()),'CPU32_target_minus_control':effect32,
                                                        'absolute_difference':abs(float(shift[0]-ctrl.mean())-effect32),'same_sign':bool(np.sign(float(shift[0]-ctrl.mean()))==np.sign(effect32))})
        if len(noops)%200<20:status('C3_C4_perturbations',query_cells_processed=len(noops),C3_rows=len(c3),C3prime_rows=len(c3prime),C4_rows=len(c4))
    for name,data in [('C3',c3),('C3prime',c3prime),('C4',c4),('perturbation_coverage',coverage),('noop_audit',noops),('target_expression_train_directions',target_direction)]:
        frame=pd.DataFrame(data);frame.to_csv(OUT/f'{name}.tsv.gz',sep='\t',index=False,compression='gzip')
        if name in ['C3','C3prime','C4'] and len(frame):summarize_perturbation(frame,name)
    pd.DataFrame(sensitivity).to_csv(OUT/'numeric_float32_sensitivity.tsv',sep='\t',index=False)
    pd.DataFrame(control_catalog).to_csv(OUT/'matched_control_gene_sets.tsv.gz',sep='\t',index=False,compression='gzip')
    js(done,{'complete':True,'C3_rows':len(c3),'C3prime_rows':len(c3prime),'C4_rows':len(c4),'query_cells_reencoded':len(noops),
             'unavailable_scope_rows':len(coverage),'no_test_donors_in_axes_or_profiles':True,'no_retraining':True,'GPU_used':False,
             'numeric_float32_sensitivity_rows':len(sensitivity),'numeric_policy':str(REPORT/'NUMERICS.json'),
             'matched_control_gene_set_rows':len(control_catalog),'matched_gene_sets_file':str(OUT/'matched_control_gene_sets.tsv.gz'),
             'C4_scope':'ASD and Dup15q only; supported same-source training axis; missing contexts explicitly unavailable'})


def summarize_perturbation(frame,name):
    keys=['dataset','broad_cell_type','coarse_region','normalization','representation']
    keys+=['target_type'] if name=='C3' else (['disease','target','factor'] if name=='C4' else ['disease'])
    measures=[c for c in ['target_minus_control','signed_projection_delta','matched_control_percentile','movement_norm','no_change'] if c in frame]
    donor=frame.groupby(keys+['donor_id'],dropna=False)[measures].mean().reset_index();summary=[]
    for key,part in donor.groupby(keys,dropna=False):
        values=part.target_minus_control.to_numpy();summary.append(dict(zip(keys,key))|{'donors':len(part),'mean_target_minus_control':float(values.mean()),
                        'p_value':paired_signflip(values),'positive_donors':int((values>0).sum()),
                        **{f'mean_{c}':float(part[c].mean()) for c in measures if c!='target_minus_control'}})
    answer=pd.DataFrame(summary);answer['q_value']=np.nan
    for _,indices in answer.groupby(['normalization','representation']).groups.items():answer.loc[indices,'q_value']=bh(answer.loc[indices,'p_value'])
    donor.to_csv(OUT/f'{name}_donor_effects.tsv',sep='\t',index=False);answer.to_csv(OUT/f'{name}_summary.tsv',sep='\t',index=False)


def report(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=REPORT/'figures';figures.mkdir(exist_ok=True);paths=[]
    deg=pd.read_csv(OUT/'DEG_summary.tsv',sep='\t');descriptive=deg.loc[deg.scope.eq('all_splits_descriptive')]
    top=descriptive.sort_values('BH_significant_genes',ascending=False).head(25)
    fig,ax=plt.subplots(figsize=(11,max(4,len(top)*.25)))
    ax.barh(np.arange(len(top)),top.BH_significant_genes,color='#277f8e');ax.set_yticks(np.arange(len(top)),[f'{r.dataset} | {r.broad_cell_type} | {r.disease}' for r in top.itertuples()],fontsize=7)
    ax.invert_yaxis();ax.set(xlabel='BH q<0.05 genes',title='Within-source donor pseudobulk Welch tests (descriptive all splits)')
    fig.tight_layout();fig.savefig(figures/'pseudobulk_DEG.png',dpi=170);plt.close(fig);paths.append(figures/'pseudobulk_DEG.png')
    native_table=pd.read_csv(OUT/'native_region_target_directions.tsv',sep='\t')
    native_table=native_table.loc[native_table.scope.eq('all_splits_descriptive')]
    if len(native_table):
        native_table.loc[~native_table.measured_in_source.astype(bool),'delta_log2CPM']=np.nan
        native_table['context']=native_table.dataset+' | '+native_table.broad_cell_type+' | '+native_table.native_region
        native_table['feature']=native_table.symbol+' ['+native_table.gene_id+']'
        values=native_table.pivot_table(index='context',columns='feature',values='delta_log2CPM',aggfunc='first')
        fig,ax=plt.subplots(figsize=(max(10,len(values.columns)*1.1),max(5,len(values)*.25)))
        vmax=max(.1,min(3,float(np.nanmax(np.abs(values.to_numpy())))))
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#cfcfcf')
        image=ax.imshow(values.to_numpy(),cmap=cmap,vmin=-vmax,vmax=vmax,aspect='auto')
        ax.set_xticks(np.arange(len(values.columns)),values.columns,rotation=70,ha='right',fontsize=7)
        ax.set_yticks(np.arange(len(values)),values.index,fontsize=6)
        ax.set(title='Fixed8 target symbols | ASD minusControl donor log2(CPM+1) | native author regions')
        fig.colorbar(image,ax=ax,label='Mean log2CPM difference');fig.tight_layout()
        fig.savefig(figures/'native_region_target_directions.png',dpi=170);plt.close(fig);paths.append(figures/'native_region_target_directions.png')
    for name in ['C3','C3prime','C4']:
        p=OUT/f'{name}_summary.tsv'
        if not p.exists():continue
        frame=pd.read_csv(p,sep='\t');part=frame.loc[frame.normalization.eq('original_library_fixed')]
        if not len(part):continue
        fig,axes=plt.subplots(1,2,figsize=(12,4),squeeze=False)
        for ax,(rep,rows) in zip(axes[0],part.groupby('representation')):
            values=rows.mean_target_minus_control.to_numpy();ax.scatter(np.arange(len(values)),values,s=15)
            ax.axhline(0,color='gray',lw=.8);ax.set(title=f'{name} | {rep}',xlabel='Prespecified source/type/context tests',ylabel='Mean donor target-minus-control gain / projection')
        fig.tight_layout();fig.savefig(figures/f'{name}_effects.png',dpi=170);plt.close(fig);paths.append(figures/f'{name}_effects.png')
    sensitivity_path=OUT/'numeric_float32_sensitivity.tsv'
    numeric_summary=[]
    if sensitivity_path.exists():
        sensitivity=pd.read_csv(sensitivity_path,sep='\t')
        if len(sensitivity):
            fig,axes=plt.subplots(2,3,figsize=(15,8),squeeze=False)
            for row,rep in enumerate(['E1_readout','E2_disease_embedding']):
                for col,stage in enumerate(['C3','C3prime','C4']):
                    ax=axes[row,col];part=sensitivity.loc[sensitivity.representation.eq(rep)&sensitivity.stage.eq(stage)]
                    if not len(part):ax.text(.5,.5,'Not estimable',ha='center',va='center',transform=ax.transAxes);continue
                    same=part.same_sign.astype(bool);ax.scatter(part.CPU64_target_minus_control,part.CPU32_target_minus_control,
                        c=np.where(same,'#277f8e','#d1495b'),s=8,alpha=.6)
                    bound=max(1e-9,float(np.nanmax(np.abs(part[['CPU64_target_minus_control','CPU32_target_minus_control']].to_numpy()))))
                    ax.plot([-bound,bound],[-bound,bound],ls='--',lw=.7,color='gray')
                    ax.set(title=f'{stage} | {rep}',xlabel='Paired CPU64 effect',ylabel='Paired CPU32 effect')
                    numeric_summary.append({'stage':stage,'representation':rep,'checks':len(part),'same_sign':int(same.sum()),
                                            'different_sign':int((~same).sum()),'maximum_absolute_difference':float(part.absolute_difference.max())})
            fig.tight_layout();fig.savefig(figures/'numeric_precision_sensitivity.png',dpi=170);plt.close(fig);paths.append(figures/'numeric_precision_sensitivity.png')
    pm=json.loads((OUT/'perturbation_manifest.json').read_text());dm=json.loads((OUT/'deg_manifest.json').read_text());pb=json.loads((OUT/'pseudobulk_manifest.json').read_text())
    native=json.loads((OUT/'native_region_manifest.json').read_text())
    rna=json.loads((OUT/'RNA_coverage_manifest.json').read_text()) if (OUT/'RNA_coverage_manifest.json').exists() else None
    lines=['# v0 생물학 검증: donor pseudobulk · marker · input perturbation','',
           f"작성: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='minutes')} · 학습 서버 · CPU · 기존 primary checkpoint 고정",'',
           '## 분석 범위와 해석','',
           '기존 전체 master를 다시 QC하거나 모델을 재학습하지 않았다. 동일 source·알려진 cell type·영역의 canonical/source donor를 독립 분석 단위로 사용했다. '
           '다른 연구 사이의 실제 개인 일치 여부는 유전자형으로 검증되지 않았다. 모든 결과는 기존 test를 본 이후의 탐색적 후속 검증이며 새로운 확증 cohort의 결과가 아니다.','',
           f"전체 raw {pb['raw_cells_read']:,}세포·{pb['raw_nnz']:,} NNZ를 bounded stream으로 읽고 합계 {pb['raw_count_sum']:,}가 원 manifest와 일치함을 확인했다. "
           '알려진 type·region과 감독학습 metadata 적격 그룹만 pseudobulk로 집계하며 unknown을 새로 주석하지 않았다.','']
    lines += ['## Donor pseudobulk DEG와 pathway','',
              '각 비교는 동일 dataset×type×region 안의 질환군과 Control donor를 비교한다. 그룹당20세포·조건당3 donor 이상을 요구했다. '
              'raw count를 donor별 합산하고 log2(CPM+1) Welch 검정을 수행했다. DESeq2 음이항 모형이나 age·sex·PMI 조정으로 표현하지 않는다. '
              '각 비교의 측정·검정 유전자 전체에 BH-FDR를 적용했다. 전체 split DEG는 기술적 비교이며 C3prime marker는 train-only 비교에서만 선정했다.','',
              f"DEG 비교 {dm['comparisons']:,}개(전체 split와 train-only 포함), 지원 부족 {dm['excluded']:,}개. 아래 그림은 전체 split의 비교별 유의 유전자 수다.",'',
              '![Donor pseudobulk DEG](figures/pseudobulk_DEG.png)','',
              '그림: 동일 source·넓은 cell type·coarse region 안의 질환/Control donor 비교별로 BH-FDR를 통과한 유전자 수를 표시했다. '
              '막대가 길다는 것은 해당 비교의 발현 차이가 많다는 뜻이며 모델 embedding이나 word vector가 그 차이를 정확히 설명했다는 뜻은 아니다. '
              '나이·성별·PMI 등의 차이는 조정하지 않았고, 비교마다 donor 수가 다르므로 막대 크기만으로 질환 강도를 순위 매기지 않는다.','',
              '[Reactome 공식 다운로드](https://reactome.org/download-data)의 human Ensembl-to-pathway를 고정 다운로드·SHA256 기록했다. '
              '각 비교에서 실제 측정되고 검정된 stable ENSG만 background로 사용하고, 증가·감소 유전자의 ORA를 따로 수행했다. '
              '경로당 background 교집합10–500개를 검사하고 비교·방향별 BH를 적용했다. 유의 DEG가 없으면 경로 p=1로 남기며 유의 경로를 강제로 만들지 않는다.','',
              f"DEG·pathway 전체 표: `{OUT/'DEG_summary.tsv'}` 및 `DEG/`, `pathways/`.",'',
              '### 원래 뇌 영역별 표적 발현 방향','',
              '전체 DEG는 모델과 같은 coarse_region을 사용하므로 ACC/PFC를 분리한 결과가 아니다. 이를 보완하기 위해 '
              'Velmeshev·Wamsley의 적격 ASD/Control 행만 다시 읽고 기존8개 표적의 donor pseudobulk를 원래 저자 region 문자열별로 따로 만들었다. '
              '원 region을 새로 추정하거나 알려지지 않은 cell type을 배정하지 않았다. 조건별3 donor 이상만 Welch/BH를 계산하고 그 미만은 기술적 방향만 남겼다. '
              'SYNGAP1처럼 symbol 대응이 여러 ID인 경우 feature별로 보존·ambiguity를 표시하며 하나의 확인된 표적으로 합치지 않았다.','',
              f"원 region {', '.join(native['native_regions'])}; {native['native_groups']:,} donor/type/native-region 그룹. "
              f"표: `{OUT/'native_region_target_directions.tsv'}`. 이는8개 표적의 별도 분석이며 전체 유전자의 native-region DEG를 완료했다는 뜻은 아니다.",'',
              '![원래 영역별 표적 방향](figures/native_region_target_directions.png)','',
              '그림: 행은 원래 source·넓은 cell type·저자 region이고, 열은 고정8개 symbol에 대응하는 실제 gene-ID feature다. '
              '빨강은 ASD 쪽의 평균 log2(CPM+1)가 더 높고 파랑은 더 낮다는 뜻이다. 서로 다른 ID에 같은 symbol이 붙은 경우 합치지 않았다. '
              '실제 측정하지 않은 feature는 회색 결측으로 처리하며, 정확한 donor 수·검정 가능 여부·p/q는 표에서 확인한다. '
              '이는 실제 발현 방향을 확인하는 그림으로, 그 유전자를 바꾸면 질환이 생긴다는 의미는 아니다.','',
              '## C3: 세포 유형 marker 양성 대조','',
              '기존 승인 RNA marker의 고유 유전자 대응을 사용했다. 다른 유형의 test 세포에서 marker에 원래 RNA의1%를 더하고 '
              '같은 RNA 양을 더한20개 train meanCPM·detection matched gene panel과 비교했다. 목표 유형 중심은 동일 source·영역의 train donor3개 이상에서만 만들었다. '
              'Cosine 거리 감소의 marker-minus-control 차이가 양수면 목표 유형 방향의 입력 민감도가 대조보다 큰 것이다. 실제 세포 전환의 증거는 아니다.','',
              '## C3prime: train 질환 방향 marker','',
              '동일 source/type/context의 train 조건별 donor3개 이상에서 선정한 증가10·감소10개 signature를 사용했다. '
              'test Control 세포에서 증가 marker1.5배·감소 marker0.5배로 바꾸고, 각 유전자 실제 signed RNA 변경량을 맞춘20개 대조와 비교했다. '
              'marker 선택과 질환 축에 test donor는 사용하지 않았다. signature 부재·대조 부족은 지원 불가로 기록했다.','',
              '## C4: 단일 유전자 input perturbation','',
              'ASD CHD8·SHANK3·SYNGAP1·ARID1B 감소0.25/0.5배, Dup15q UBE3A·GABRB3·GABRA5·GABRG3 증가1.5/2배만 사전 지정했다. '
              'train 질환-minus-Control 평균 방향을 unit axis로 만들고 test Control 세포의 이동을 투영했다. '
              'Signed projection delta, 대조 평균과의 차이, 대조 대비 percentile, 이동 norm, 실제 RNA 변경량과 no-op 비율을 함께 저장했다. '
              '50백분위는 대조 중앙 수준이다. 양의 투영은 학습된 질환 축 방향일 뿐 질환 인과나 실제 knockdown 반응을 입증하지 않는다.','',
              f"C3 {pm['C3_rows']:,}행, C3prime {pm['C3prime_rows']:,}행, C4 {pm['C4_rows']:,}행. "
              f"원래 입력 {pm['query_cells_reencoded']:,}개를 동일 CPU 경로로 재인코딩·no-op 검증했다. "
              'CPU의 원래 입력과 CPU 교란 입력끼리만 비교했다. GPU 저장 표현과의 backend drift는 별도 noop 표에 기록했고 교란 효과로 빼지 않았다. '
              '각 held-out 그룹의 첫 고정 query는 원래 float32 sparse 계산으로 재검산해 방향·크기 민감도를 저장했다. '
              '64×float32 epsilon×baseline norm 이하의 투영 차이는 정밀도 한계 flag로 남겼다. 지원 불가 범위는 coverage 표에 있다.','']
    captions={
        'C3_effects.png':'그림: 각 점은 사전 정의된 source·원래 query 유형·목표 유형·coarse context 비교에서 donor별 효과를 평균한 값이다. '
                         'y축은 marker를 더했을 때 목표 유형 centroid까지의 cosine 거리 감소에서 같은 RNA 양의 대조 유전자 효과를 뺀 값이다. '
                         '0보다 크면 marker의 목표 유형 방향 반응이 대조보다 크다. 오차막대나 cell 단위 유의성을 그린 것이 아니며 donor 검정/FDR 표와 함께 해석한다.',
        'C3prime_effects.png':'그림: train donor에서만 얻은 질환 증가·감소 signature를 test Control 세포에 적용한 결과다. '
                              'y축이 양수면 질환 축 투영 이동이 RNA 변경량을 맞춘 대조 signature보다 컸다. '
                              'E1·E2는 각각의 train 질환 축을 사용하므로 절대 투영 크기를 두 공간 사이에서 직접 우열로 해석하지 않는다. '
                              '질환 라벨로 학습한 표현의 입력 민감도이며 실제 세포의 질환 유도 실험은 아니다.',
        'C4_effects.png':'그림: 사전 지정 단일 유전자를 줄이거나 늘린 결과의 signed projection delta에서 실제 RNA 변경량을 맞춘 대조의 평균을 뺀 값이다. '
                         'ASD의 Velmeshev·Wamsley에서는 현재 split의 test Control이 source별1 donor뿐이므로 효과·percentile은 기술적 결과이고 정식 donor p/FDR는 추정할 수 없다. '
                         'Dup15q는 고정 metadata에서 알려진 type·region을 동시에 충족하는 그룹이 없어 C4를 추정하지 않았다. '
                         '여러 세포나 유전자·농도를 서로 독립 donor로 세지 않는다.',
        'numeric_precision_sensitivity.png':'그림: 각 held-out donor/source/type/context의 첫 고정 query에서 같은 target·대조를 CPU64와 원래 sparse CPU32 방식으로 각각 계산했다. '
                                            '점선은 두 방식의 효과가 같은 위치다. 빨간 점은 효과의 부호가 달라진 경우다. '
                                            '작은 값의 부호 변화는 생물학적 방향 반전의 근거가 될 수 없으며 정밀도 flag·no-op와 함께 본다. '
                                            '이는 GPU 저장값에서 CPU 교란값을 뺀 비교가 아니다.'}
    for path in paths[1:]:
        if path.name!='native_region_target_directions.png':lines += [f'![{path.stem}](figures/{path.name})','',captions.get(path.name,''),'']
    lines += ['**추정할 수 없는 범위:** 현재 고정 annotation과 split에서는 Dup15q의 known type/region C4는 불가하고, '
              'ASD C4는 두 source 각각 test Control1 donor여서 정식 donor 검정이 불가하다. 이를 해결하려고 unknown을 새로 유형 배정하거나 '
              '여러 세포를 독립 반복으로 바꾸지 않았다. 관측된 RNA 변경량이0인 세포도 반응 성공으로 세지 않는다.','']
    lines += ['## 산출 결과 요약','',
              '| 실험 | 표현 | 비교 수 | donor≥3 검정 가능 | BH q<0.05 양의 효과 | BH q<0.05 음의 효과 |',
              '|---|---|---:|---:|---:|---:|']
    perturbation_summary=[]
    for name in ['C3','C3prime','C4']:
        table=OUT/f'{name}_summary.tsv'
        if not table.exists():
            lines.append(f'| {name} | 미지원 | 0 | 0 | 0 | 0 |');continue
        frame=pd.read_csv(table,sep='\t');frame=frame.loc[frame.normalization.eq('original_library_fixed')]
        for rep,part in frame.groupby('representation'):
            record={'stage':name,'representation':rep,'comparisons':len(part),'estimable':int(part.p_value.notna().sum()),
                    'positive_BH':int((part.q_value.lt(.05)&part.mean_target_minus_control.gt(0)).sum()),
                    'negative_BH':int((part.q_value.lt(.05)&part.mean_target_minus_control.lt(0)).sum())}
            perturbation_summary.append(record)
            lines.append(f"| {name} | {rep} | {record['comparisons']} | {record['estimable']} | {record['positive_BH']} | {record['negative_BH']} |")
    lines += ['', '주 표는 원래 library size를 고정한 조건이다. 재정규화 결과는 같은 이름의 전체 summary 표에 모두 보존했다. '
              '이 표의 양의 효과는 marker/질환 축에서 target-minus-mass-matched-control이 양수라는 뜻이다. '
              '정밀도 한계 flag와 실제 변경 RNA0을 따로 확인해야 하며 BH 통과만으로 실제 질환 반응을 주장하지 않는다.','',
              '| Source | 세포 유형 | 질환 | 질환 donor | Control donor | 검정 유전자 | BH 유의 유전자 | BH 유의 경로 |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for row in top.head(15).itertuples():
        lines.append(f'| {row.dataset} | {row.broad_cell_type} | {row.disease} | {row.n_disease} | {row.n_control} | {row.tested_genes} | {row.BH_significant_genes} | {row.BH_significant_pathways} |')
    lines += ['', '이 DEG 표는 전체 split의 비교 중 BH 유의 유전자가 많은 순서15개를 표시한 기술적 요약이다. '
              '그림·표의 정렬은 모델이나 marker의 선택 기준이 아니며 전체 비교는 DEG_summary.tsv에 있다.','']
    if rna is not None:
        lines += ['## 유전자 수와 실제 RNA 비중으로 본 prior coverage','',
                  f"알려진 cell type·region과 기존 감독학습 적격 기준을 만족하는 {rna['cells']:,}세포의 완성된 pseudobulk에서만 RNA count 비중을 계산했다. "
                  '원래 발현 행렬을 다시 스캔하지 않았다. 전체2061만 세포의 coverage로 확장해 해석하지 않는다.','',
                  '| 유전자 범주 | 유전자 수 비중 | 해당 범주의 raw RNA count 비중 |',
                  '|---|---:|---:|']
        category_names={'functional_and_connected':'기능 설명 있음·graph 연결 있음','functional_and_isolated':'기능 설명 있음·고립 노드',
                        'identifier_only_and_connected':'이름/ID만 있음·graph 연결 있음','identifier_only_and_isolated':'이름/ID만 있음·고립 노드'}
        for row in rna['all_scope_rows']:
            lines.append(f"| {category_names[row['category']]} | {100*row['gene_fraction']:.2f}% | {100*row['raw_RNA_fraction']:.2f}% |")
        lines += ['', '유전자 수가 적게 연결돼 있어도 연결된 유전자가 실제 RNA의 큰 부분을 차지할 수 있다. '
                  '이 표는 raw count의 비중이며 logCP10K 가중 readout에서의 기여도나 모델의 중요도를 직접 측정한 값은 아니다. '
                  '자료별 결과도 RNA_gene_prior_coverage.tsv에 함께 저장했다.','']
    lines += ['## 검정과 한계','',
              '세포 효과를 먼저 donor별 평균했다. target-minus-control donor 효과의 양측 paired sign-flip 검정은3 donor 이상에서만 수행하며, '
              '16 donor 이하에서는 모든 부호 조합을 계산하고 그 이상은seed 고정9999회와+1 보정을 사용했다. '
              'C3·C3prime·C4 각각의 representation×normalization 검정군에 BH를 적용했다. 작은 donor 수에서 p값은 매우 이산적이다. '
              '특히 test Control2명인 질환/source는 유효한 donor p값을 만들 수 없으며 세포 수를 늘려 대체하지 않았다.','',
              '원래 library size 고정·교란 후 재계산을 둘 다 저장했다. 변경 count가0이면 효과·percentile을 유전자 반응으로 해석하지 않는다. '
              '세포 유형/영역 annotation 누락·드문 진단·source와 진단의 연관·공변량 미조정은 남아 있다. '
              '이 검증은 word vector/graph ablation의 독립 비교를 대체하지 않는다.','',
              f"[사전 설계](DESIGN.md) · 상세 결과 `{OUT}` · [상태](status.json)",'']
    # User requires every human-readable result in the EXISTING canonical
    # report; hand the parent machine-readable section text without publishing
    # a separate component report or concurrently editing the canonical file.
    path=HERE/'reports/full_master_20261126/report.md';section=REPORT/'component_section.json'
    js(section,{'title':'생물학 검증: donor pseudobulk · marker · input perturbation','markdown':'\n'.join(lines),
                'source_base':str(REPORT),'figures':list(map(str,paths)),'intended_report':str(path),
                'perturbation_summary':perturbation_summary,'numeric_sensitivity_summary':numeric_summary,
                'relative_image_base':str(REPORT),'primary_sources':['https://reactome.org/download-data']})
    manifest={'complete':True,'report':str(path),'component_section':str(section),'component_section_sha256':sha(section),'figures':list(map(str,paths)),
              'results':str(OUT),'pseudobulk':pb,'DEG':dm,'perturbation':pm,'native_region_targets':native,'RNA_coverage':rna,
              'completed_KST':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'source_originals_modified':False,'models_retrained':False}
    js(REPORT/'manifest.json',manifest);status('complete',complete=True,report=str(path))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=['all','prepare','pseudobulk','deg','perturb','report'],default='all')
    args=parser.parse_args();config=json.loads(CONFIG.read_text());write_plan(config);numeric_policy()
    try:
        groups=prepare_groups(config)
        if args.phase=='prepare':return
        if args.phase in ['all','pseudobulk']:stream_pseudobulk(config,groups)
        if args.phase=='pseudobulk':return
        coverage_by_RNA(groups)
        signatures=differential(config,groups) if args.phase in ['all','deg'] else json.loads((OUT/'train_signatures.json').read_text())
        if args.phase=='deg':return
        native_region_directions(config,groups)
        if args.phase in ['all','perturb']:perturb(config,groups,signatures)
        if args.phase=='perturb':return
        report(config)
    except BaseException as error:
        status('failed',complete=False,error=repr(error),traceback=traceback.format_exc());raise


if __name__=='__main__':main()
