"""Frozen full-master representation validation using saved arrays and metadata.

CPU only. The master H5AD, models, split and original outputs are never modified.
All cell metadata/arrays are streamed once into donor/context summaries; neighbor
metrics explicitly use a balanced reference/query sample, not all cell pairs.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
from datetime import datetime
import hashlib
import json
import mmap
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, silhouette_samples
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parents[1]
GROUP_KEYS=["dataset","donor_id","class_label","broad_cell_type","coarse_region","model_split"]
SEED=20261126
UNKNOWN={"", "Unknown", "unknown", "nan", "NA", "None"}


def read_json(path):return json.loads(Path(path).read_text())


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".partial")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def sha_small(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat_identity(path):
    stat=Path(path).stat()
    return {"path":str(Path(path).resolve()),"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns,"inode":stat.st_ino}


def stable_seed(*items):
    return int.from_bytes(hashlib.sha256(json.dumps([SEED,*items],sort_keys=True).encode()).digest()[:8],"little")


def row_priority(rows):
    values=np.asarray(rows,dtype=np.uint64)+np.uint64(SEED)
    values=(values ^ (values>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    values=(values ^ (values>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return values ^ (values>>np.uint64(31))


def bh_fdr(pvalues):
    """BH over finite, declared hypotheses; skipped hypotheses remain NaN."""
    values=np.asarray(pvalues,float);q=np.full(values.shape,np.nan)
    valid=np.flatnonzero(np.isfinite(values))
    if not len(valid):return q
    order=valid[np.argsort(values[valid],kind="stable")]
    ranked=values[order]*len(order)/np.arange(1,len(order)+1)
    q[order]=np.clip(np.minimum.accumulate(ranked[::-1])[::-1],0,1)
    return q


def permutation_memberships(donor_ids,labels,*,permutations,seed):
    """One vector per donor; duplicates cannot be treated as independent cells."""
    donor_ids=np.asarray(donor_ids,str);labels=np.asarray(labels,int)
    if len(set(donor_ids))!=len(donor_ids):raise ValueError("permutation requires one row per unique donor group")
    if len(donor_ids)!=len(labels) or set(labels)!={0,1}:raise ValueError("binary labels and donor lengths required")
    rng=np.random.default_rng(seed);positive=int(labels.sum())
    values=np.zeros((permutations+1,len(labels)),dtype=np.float64);values[0]=labels
    for index in range(1,permutations+1):values[index,rng.choice(len(labels),positive,replace=False)]=1
    return values


def distance_statistics(values,memberships,*,bandwidth2,directions,batch_size=128):
    """Biased V-statistic E-distance/MMD and exact 1D-W1 averaged over slices.

    Null memberships permute whole donor rows, preserving condition counts.
    Includes diagonal terms in E-distance/MMD; permutation calibration matches
    the chosen finite-sample statistic. Slices and RBF bandwidth are frozen.
    """
    values=np.asarray(values,float);memberships=np.asarray(memberships,float)
    n=values.shape[0];na=memberships[0].sum();nb=n-na
    if np.any(memberships.sum(1)!=na) or not(na>0 and nb>0):raise ValueError("permutations must preserve group counts")
    distances=cdist(values,values,metric="euclidean")
    kernels=np.exp(-distances**2/(2*max(float(bandwidth2),1e-12)))
    results={}
    for name,matrix,sign in (("energy_distance",distances,-1),("rbf_mmd2",kernels,1)):
        row_sums=matrix.sum(1);total=matrix.sum();out=np.empty(len(memberships))
        for start in range(0,len(memberships),batch_size):
            a=memberships[start:start+batch_size];aa=np.sum((a@matrix)*a,axis=1);ar=a@row_sums
            raw=aa*(1/na**2+1/nb**2+2/(na*nb))+ar*(-2/nb**2-2/(na*nb))+total/nb**2
            out[start:start+len(a)]=sign*raw
        results[name]=np.maximum(out,0)
    slices=values@directions.T;wasserstein=np.zeros(len(memberships))
    for dimension in range(slices.shape[1]):
        order=np.argsort(slices[:,dimension],kind="stable");steps=np.diff(slices[order,dimension])
        for start in range(0,len(memberships),batch_size):
            a=memberships[start:start+batch_size,order]
            positive_cdf=np.cumsum(a,axis=1)[:,:-1]/na
            negative_cdf=(np.arange(1,n)[None,:]-np.cumsum(a,axis=1)[:,:-1])/nb
            wasserstein[start:start+len(a)]+=np.abs(positive_cdf-negative_cdf)@steps/slices.shape[1]
    results["sliced_wasserstein1"]=wasserstein
    return results


def permutation_pvalue(values):
    values=np.asarray(values,float)
    # Include the observed ordering once; ties count against a positive claim.
    return float((1+np.sum(values[1:]>=values[0]-1e-12))/(len(values)))


def cross_donor_knn(reference,query,reference_donors,query_donors,k_values=(10,30,50),*,block_size=256):
    """Cosine neighbors with every same-canonical-donor candidate excluded."""
    reference=np.asarray(reference,float);query=np.asarray(query,float)
    rd=np.asarray(reference_donors,str);qd=np.asarray(query_donors,str)
    if len(reference)!=len(rd) or len(query)!=len(qd):raise ValueError("donor/embedding length mismatch")
    rn=np.linalg.norm(reference,axis=1);qn=np.linalg.norm(query,axis=1)
    r=reference/np.maximum(rn[:,None],1e-15);q=query/np.maximum(qn[:,None],1e-15)
    maxk=min(max(k_values),len(reference));neighbors=np.full((len(query),max(k_values)),-1,dtype=np.int64)
    counts=np.zeros(len(query),dtype=int)
    for start in range(0,len(query),block_size):
        stop=min(start+block_size,len(query));similarity=q[start:stop]@r.T
        allowed=(qd[start:stop,None]!=rd[None,:])&(rn[None,:]>1e-15)&(qn[start:stop,None]>1e-15)
        counts[start:stop]=allowed.sum(1);similarity[~allowed]=-np.inf
        top=np.argpartition(-similarity,maxk-1,axis=1)[:,:maxk]
        top=np.take_along_axis(top,np.argsort(-np.take_along_axis(similarity,top,axis=1),axis=1,kind="stable"),axis=1)
        top[np.arange(maxk)[None,:]>=np.minimum(counts[start:stop,None],maxk)]=-1
        neighbors[start:stop,:maxk]=top
    return neighbors,counts


def fit_group_balanced_scaler(groups,sums,squares):
    """Fit cell moments with equal train donors and equal type/region contexts.

    Multiple sources for a donor/context are combined by cell count first;
    source duplication therefore does not give that context extra weight.
    """
    select=groups.model_split.eq("train").to_numpy()
    frame=groups.loc[select,["donor_id","broad_cell_type","coarse_region","cells"]].copy()
    keys=pd.MultiIndex.from_frame(frame[["donor_id","broad_cell_type","coarse_region"]])
    codes,unique=pd.factorize(keys,sort=True)
    counts=np.bincount(codes,weights=frame.cells.to_numpy(float))
    means=np.zeros((len(unique),sums.shape[1]),float);second=np.zeros_like(means)
    np.add.at(means,codes,sums[select]);np.add.at(second,codes,squares[select])
    means/=counts[:,None];second/=counts[:,None]
    donors=np.asarray([key[0] for key in unique],str);donor_count=pd.Series(donors).value_counts()
    weight=np.array([1/len(donor_count)/donor_count[d] for d in donors])
    mean=np.sum(weight[:,None]*means,axis=0);variance=np.sum(weight[:,None]*second,axis=0)-mean**2
    std=np.maximum(np.sqrt(np.maximum(variance,0)),1e-3)
    return mean,std,{"fitted_split":"train","donors":len(donor_count),"contexts":len(unique),
                     "weighting":"equal canonical/source donors, equal type x region within donor, equal cells within context",
                     "test_or_validation_used":False,"minimum_std":.001}


def create_design(root,output,report,*,permutations=1999):
    config=root/"configs/run_20261126.json";prepared=root/"results/prepared_20261126"
    prep=read_json(prepared/"preparation_manifest.json");run=read_json(root/"results/disease_20261126/seed_20261126/run_manifest.json")
    paths=[prepared/"metadata.tsv.gz",prepared/"readouts.npy",Path(run["all_cell_embeddings"]["path"]),prepared/"train_mean.npy",prepared/"train_std.npy"]
    design={"schema_version":1,"analysis":"frozen_representation_validation","primary_seed":SEED,
            "implementation_sha256":sha_small(__file__),
            "created_at_KST":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "config_path":str(config),"config_sha256":sha_small(config),"preparation_manifest_sha256":sha_small(prepared/"preparation_manifest.json"),
            "run_manifest_sha256":sha_small(root/"results/disease_20261126/seed_20261126/run_manifest.json"),
            "cells":prep["cells"],"dimensions":128,"representations":["E1","E2"],
            "input_files":[stat_identity(path) for path in paths],"input_sha256_reuse":"Previously completed manifests; no new 10GB array hashing.",
            "representations_definition":{"E1":"saved frozen expression-weighted gene-graph readouts (native)","E2":"saved primary-seed second-encoder latent (native)",
                "scaled_E1":"original saved train-only model-input mean/std", "scaled_E2":"train-only equal-donor/context cell moments; fixed before tests"},
            "aggregation":{"rows":"all supervised-eligible cells; original cell/donor/split labels unchanged", "group_keys":GROUP_KEYS,
                           "minimum_group_cells":3,"donor_point":"one full-cell arithmetic mean per source/donor/type/region", "donor_weight":"equal within each tested stratum"},
            "neighbor_panel":{"reservoir_cells_per_source_type_donor":8,"max_reference_cells":16000,"max_query_cells":4000,
                              "selection":"fixed row-hash reservoir, round robin source/type then donors; label-independent within eligible rows",
                              "known_type_required":True,"known_region_required":False,"same_canonical_donor_candidates_excluded":True,
                              "distance":"cosine","k_values":[10,30,50],"scopes":["all_sources","within_source"],
                              "scalings":["native","train_scaled"],"query_splits_reported":["all","train","val","test"],
                              "inference":"sampled local geometry, not every cell pair or independent-person verification"},
            "batch_asw":{"stratum":["broad_cell_type","class_label","coarse_region"],"batch_labels":["dataset","library_id"],
                         "max_cells_per_stratum":1200,"minimum_cells_per_label":3,"minimum_donors_per_label":2,
                         "distance":"native cosine","interpretation":"raw ASW only; high separation can reflect source/donor biology, no forced mixing across clinical labels"},
            "distance_tests":{"populations":["test_primary","all_supervised_descriptive"],"comparisons":"each of 13 diagnoses vs Control, within SAME source, broad type and coarse region",
                              "known_type_and_region_required":True,"minimum_distinct_donors_per_condition":3,
                              "metrics":["energy_distance","rbf_mmd2","sliced_wasserstein1"],"scaling":"train_scaled",
                              "rbf_bandwidth":"median positive squared distance of training donor points in same source/type/region, target+Control only",
                              "wasserstein_slices":32,"permutations":permutations,"permutation_unit":"unique donor groups, never cells; fixed condition counts",
                              "alternative":"larger distance","pvalue":"(1 + null >= observed)/(1 + permutations)",
                              "BH_family":"all tested disease x source x type x region hypotheses, separately by representation x population x metric",
                              "q_threshold":.05,"all_supervised_caveat":"Includes training labels seen by E2: descriptive, not independent generalization."},
            "shift_reproducibility":{"axis":"training disease mean minus training Control mean, matched source/type/region; no test fit",
                                    "heldout":"test donor projections, projection difference and train/test direction cosine; >=3 donors/condition in train and test",
                                    "axis_transfer":"train axes from other sources with both groups >=3, equal source effects, exclude all held-out-source identities; test target source both groups>=3",
                                    "caveat":"Source-out AXIS transfer with fixed encoder, NOT encoder-retrained leave-source-out validation",
                                    "pvalue":"one-sided test-donor-label permutation of fixed-axis projection difference",
                                    "BH_family":"all disease/source/type/region hypotheses, separately by representation x axis_scope"},
            "pairwise_auroc":{"population":"saved test donor probabilities; retain only target diagnosis and Control",
                              "primary_score":"P(target)/(P(target)+P(Control))","secondary_score":"raw P(target)",
                              "bootstrap":"1999 stratified donor-group resamples; percentile 95% interval, same counts per class",
                              "calibration_caveat":"Balanced-class-trained multiclass conditional score is a ranking score, not calibrated clinical risk; no classifier or threshold refit"},
            "cpu_threads":2,"master_H5AD_opened":False,"model_training":False,"model_selection":False,
            "count_unit":"canonical/source donor groups; cross-study independent-person identity unverified",
            "output":str(output),"report":str(report)}
    path=output/"design.json"
    if path.exists():
        existing=read_json(path)
        comparable=lambda value:{k:v for k,v in value.items() if k!="created_at_KST"}
        if comparable(existing)!=comparable(design):raise ValueError("frozen design/input identity mismatch; do not silently reuse")
        return existing
    write_json(path,design)
    return design


class Progress:
    def __init__(self,path,report_path=None):self.path=path;self.report_path=report_path;self.started=time.monotonic()
    def __call__(self,stage,**fields):
        state={"stage":stage,"pid":os.getpid(),"elapsed_seconds":time.monotonic()-self.started,
               "updated_at_KST":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),**fields}
        write_json(self.path,state)
        if self.report_path is not None:write_json(self.report_path,state)
        print(json.dumps(state,ensure_ascii=False),flush=True)


def aggregate(root,output,design,progress,*,chunk_rows=100000):
    complete=output/"aggregation_manifest.json"
    if complete.exists():
        manifest=read_json(complete)
        if manifest["design_sha256"]!=sha_small(output/"design.json"):raise ValueError("cached aggregation design differs")
        return manifest
    prepared=root/"results/prepared_20261126"
    e1=np.load(prepared/"readouts.npy",mmap_mode="r",allow_pickle=False)
    e2=np.load(root/"results/disease_20261126/seed_20261126/cell_embeddings.npy",mmap_mode="r",allow_pickle=False)
    if e1.shape!=e2.shape or e1.shape!=(design["cells"],128):raise ValueError("embedding/header alignment mismatch")
    columns=list(dict.fromkeys(GROUP_KEYS+["master_row","cell_id","library_id","supervised_eligible"]))
    aggregates={};reservoir={};offset=0;cell_hasher=hashlib.sha256();eligible_cells=0
    maximum_reservoir=design["neighbor_panel"]["reservoir_cells_per_source_type_donor"]
    for chunk in pd.read_csv(prepared/"metadata.tsv.gz",sep="\t",usecols=columns,chunksize=chunk_rows,
                             keep_default_na=False,dtype={name:str for name in columns if name not in ("master_row","supervised_eligible")}):
        n=len(chunk)
        if not np.array_equal(chunk.master_row.to_numpy(int),np.arange(offset,offset+n)):raise ValueError("metadata row order differs from NPY row order")
        if offset:cell_hasher.update(b"\n")
        cell_hasher.update("\n".join(chunk.cell_id).encode())
        eligible=chunk.supervised_eligible.astype(str).str.lower().eq("true").to_numpy()
        selected=np.flatnonzero(eligible);eligible_cells+=len(selected)
        if len(selected):
            frame=chunk.iloc[selected].copy();keys=pd.MultiIndex.from_frame(frame[GROUP_KEYS]);codes,unique=pd.factorize(keys,sort=True)
            order=np.argsort(codes,kind="stable");sorted_codes=codes[order]
            starts=np.r_[0,np.flatnonzero(np.diff(sorted_codes))+1];counts=np.diff(np.r_[starts,len(order)])
            first=np.asarray(e1[offset:offset+n][selected],dtype=np.float64)
            second=np.asarray(e2[offset:offset+n][selected],dtype=np.float64)
            if not np.isfinite(first).all() or not np.isfinite(second).all():raise ValueError("nonfinite frozen embeddings")
            sums1=np.add.reduceat(first[order],starts,axis=0);sums2=np.add.reduceat(second[order],starts,axis=0)
            squares2=np.add.reduceat((second*second)[order],starts,axis=0)
            for local,key in enumerate(unique):
                if key in aggregates:
                    entry=aggregates[key];entry[0]+=int(counts[local]);entry[1]+=sums1[local];entry[2]+=sums2[local];entry[3]+=squares2[local]
                else:aggregates[key]=[int(counts[local]),sums1[local].copy(),sums2[local].copy(),squares2[local].copy()]
            known=~frame.broad_cell_type.isin(UNKNOWN).to_numpy();panel_frame=frame.loc[known]
            panel_codes,panel_unique=pd.factorize(pd.MultiIndex.from_frame(panel_frame[["dataset","broad_cell_type","donor_id"]]),sort=False)
            panel_rows=panel_frame.master_row.to_numpy(np.int64);priorities=row_priority(panel_rows)
            grouped=pd.Series(np.arange(len(panel_frame))).groupby(panel_codes,sort=False)
            for code,positions in grouped:
                positions=positions.to_numpy()
                if len(positions)>maximum_reservoir:positions=positions[np.argpartition(priorities[positions],maximum_reservoir-1)[:maximum_reservoir]]
                key=panel_unique[code];records=panel_frame.iloc[positions].to_dict("records")
                candidates=reservoir.get(key,[])+[{**record,"priority":int(priorities[position])} for position,record in zip(positions,records)]
                reservoir[key]=sorted(candidates,key=lambda record:record["priority"])[:maximum_reservoir]
            del first,second,sums1,sums2,squares2,frame
        offset+=n
        # Sequential file-backed pages should not accumulate as a 20GB RSS
        # while other independent validations run on this host.
        for mapped in (e1,e2):
            if hasattr(mapped._mmap,"madvise"):mapped._mmap.madvise(mmap.MADV_DONTNEED)
        if offset%500000==0 or offset==design["cells"]:
            progress("streaming_full_metadata",processed_cells=offset,total_cells=design["cells"],eligible_cells=eligible_cells,donor_context_source_groups=len(aggregates))
    prep=read_json(prepared/"preparation_manifest.json")
    if offset!=design["cells"] or cell_hasher.hexdigest()!=prep["cell_order_sha256"]:raise ValueError("full metadata cell count/order hash differs from frozen preparation")
    keys=sorted(aggregates);groups=pd.DataFrame(keys,columns=GROUP_KEYS)
    groups["cells"]=[aggregates[key][0] for key in keys]
    sums1=np.stack([aggregates[key][1] for key in keys]);sums2=np.stack([aggregates[key][2] for key in keys]);squares2=np.stack([aggregates[key][3] for key in keys])
    e2_mean,e2_std,scaling=fit_group_balanced_scaler(groups,sums2,squares2)
    e1_mean=np.load(prepared/"train_mean.npy",allow_pickle=False);e1_std=np.load(prepared/"train_std.npy",allow_pickle=False)
    mean1=sums1/groups.cells.to_numpy()[:,None];mean2=sums2/groups.cells.to_numpy()[:,None]
    np.savez_compressed(output/"donor_context_embeddings.npz",E1_native=mean1,E2_native=mean2,
                        E1_train_scaled=(mean1-e1_mean)/e1_std,E2_train_scaled=(mean2-e2_mean)/e2_std,
                        E1_mean=e1_mean,E1_std=e1_std,E2_mean=e2_mean,E2_std=e2_std)
    groups.to_csv(output/"donor_context_groups.tsv.gz",sep="\t",index=False)
    candidates=pd.DataFrame([record for records in reservoir.values() for record in records])
    panel=balanced_panel(candidates,design["neighbor_panel"]["max_reference_cells"])
    queries=balanced_panel(panel,design["neighbor_panel"]["max_query_cells"])
    panel["is_query"]=panel.master_row.isin(queries.master_row);panel=panel.sort_values("master_row").reset_index(drop=True)
    panel.to_csv(output/"sampled_cell_panel.tsv.gz",sep="\t",index=False)
    rows=panel.master_row.to_numpy(int)
    panel1=np.asarray(e1[rows],float);panel2=np.asarray(e2[rows],float)
    np.savez_compressed(output/"sampled_cell_embeddings.npz",E1_native=panel1,E2_native=panel2,
                        E1_train_scaled=(panel1-e1_mean)/e1_std,E2_train_scaled=(panel2-e2_mean)/e2_std)
    manifest={"complete":True,"design_sha256":sha_small(output/"design.json"),"cells_streamed":offset,
              "supervised_cells_aggregated":eligible_cells,"groups":len(groups),"reference_cells":len(panel),
              "query_cells":int(panel.is_query.sum()),"full_cell_order_sha256_verified":True,
              "E2_train_scaler":scaling,"master_H5AD_opened":False,"rows_sampled":True}
    write_json(complete,manifest);del e1,e2
    progress("aggregation_complete",**manifest)
    return manifest


def balanced_panel(candidates,limit):
    """Round robin source/type, then identities, then cells within identities."""
    buckets={}
    for (source,kind),frame in candidates.groupby(["dataset","broad_cell_type"],sort=True):
        frame=frame.sort_values(["priority","master_row"]).copy()
        frame["within_donor_rank"]=frame.groupby("donor_id",sort=False).cumcount()
        frame=frame.sort_values(["within_donor_rank","priority","master_row"])
        buckets[(source,kind)]=frame.index.to_list()
    selected=[];position=0;ordered=sorted(buckets,key=lambda key:stable_seed(*key))
    while len(selected)<min(limit,len(candidates)):
        changed=False
        for key in ordered:
            if position<len(buckets[key]):selected.append(buckets[key][position]);changed=True
            if len(selected)>=limit:break
        if not changed:break
        position+=1
    return candidates.loc[selected].drop(columns=["within_donor_rank"],errors="ignore").copy()


def neighbor_metrics(output,report,design,progress):
    cells=pd.read_csv(output/"sampled_cell_panel.tsv.gz",sep="\t",keep_default_na=False)
    values=np.load(output/"sampled_cell_embeddings.npz",allow_pickle=False);rows=[]
    query_indices=np.flatnonzero(cells.is_query.astype(str).str.lower().eq("true"))
    for representation in design["representations"]:
        for scaling in ("native","train_scaled"):
            vectors=values[f"{representation}_{scaling}"]
            for scope in design["neighbor_panel"]["scopes"]:
                sources=[None] if scope=="all_sources" else sorted(cells.dataset.unique())
                for source in sources:
                    reference_indices=np.arange(len(cells)) if source is None else np.flatnonzero(cells.dataset.eq(source))
                    query=query_indices if source is None else query_indices[cells.dataset.iloc[query_indices].eq(source).to_numpy()]
                    if not len(query) or not len(reference_indices):continue
                    neighbor_ids,available=cross_donor_knn(vectors[reference_indices],vectors[query],cells.donor_id.iloc[reference_indices],cells.donor_id.iloc[query])
                    for position,global_query in enumerate(query):
                        cell=cells.iloc[global_query]
                        for k in design["neighbor_panel"]["k_values"]:
                            eligible=available[position]>=k
                            purity=float(np.mean(cells.broad_cell_type.iloc[reference_indices[neighbor_ids[position,:k]]].to_numpy()==cell.broad_cell_type)) if eligible else np.nan
                            rows.append({"representation":representation,"preprocessing":scaling,"scope":scope,"k":k,
                                         "master_row":int(cell.master_row),"dataset":cell.dataset,"donor_id":cell.donor_id,
                                         "broad_cell_type":cell.broad_cell_type,"model_split":cell.model_split,
                                         "available_cross_donor_neighbors":int(available[position]),"purity":purity,
                                         "status":"evaluated" if eligible else "insufficient_cross_donor_candidates"})
                progress("knn",representation=representation,preprocessing=scaling,scope=scope)
    detail=pd.DataFrame(rows);detail.to_csv(output/"knn_query_metrics.tsv.gz",sep="\t",index=False,na_rep="NA")
    summaries=[]
    for split in ["all","train","val","test"]:
        subset=detail if split=="all" else detail[detail.model_split.eq(split)]
        valid=subset[subset.status.eq("evaluated")]
        donor=valid.groupby(["representation","preprocessing","scope","k","dataset","broad_cell_type","donor_id"],observed=True).purity.mean().reset_index()
        strata=donor.groupby(["representation","preprocessing","scope","k","dataset","broad_cell_type"],observed=True).purity.mean().reset_index()
        for key,frame in strata.groupby(["representation","preprocessing","scope","k"],observed=True):
            selected=valid
            for name,value in zip(["representation","preprocessing","scope","k"],key):selected=selected[selected[name].eq(value)]
            summaries.append(dict(zip(["representation","preprocessing","scope","k"],key),query_split=split,
                                  balanced_purity=float(frame.purity.mean()),source_type_strata=len(frame),query_cells=len(selected),
                                  canonical_donor_groups=int(selected.donor_id.nunique())))
    summary=pd.DataFrame(summaries);summary.to_csv(output/"knn_summary.tsv",sep="\t",index=False)
    asw=[]
    for key,frame in cells.groupby(["broad_cell_type","class_label","coarse_region"],sort=True):
        if key[2] in UNKNOWN:continue
        for batch_label in design["batch_asw"]["batch_labels"]:
            support=frame.groupby(batch_label).agg(cells=("donor_id","size"),donors=("donor_id","nunique"))
            allowed=support[(support.cells>=3)&(support.donors>=2)].index
            selected=frame[frame[batch_label].isin(allowed)]
            if len(allowed)<2:
                asw.append(dict(zip(["broad_cell_type","class_label","coarse_region"],key),batch_label=batch_label,status="fewer_than_two_batches_with_3_cells_and_2_donors"));continue
            if len(selected)>design["batch_asw"]["max_cells_per_stratum"]:
                selected=selected.sort_values("priority").groupby(batch_label,group_keys=False).head(max(3,design["batch_asw"]["max_cells_per_stratum"]//len(allowed)))
            for representation in design["representations"]:
                vectors=values[f"{representation}_native"][selected.index.to_numpy()]
                scores=silhouette_samples(vectors,selected[batch_label],metric="cosine")
                table=selected[[batch_label,"donor_id"]].assign(asw=scores)
                donor_mean=table.groupby([batch_label,"donor_id"]).asw.mean().reset_index()
                balanced=float(donor_mean.groupby(batch_label).asw.mean().mean())
                asw.append(dict(zip(["broad_cell_type","class_label","coarse_region"],key),batch_label=batch_label,
                                representation=representation,preprocessing="native_cosine",status="evaluated",sampled_cells=len(selected),
                                batches=selected[batch_label].nunique(),donor_groups=selected.donor_id.nunique(),
                                raw_cell_mean_asw=float(np.mean(scores)),equal_batch_donor_mean_asw=balanced))
    pd.DataFrame(asw).to_csv(output/"conditioned_batch_asw.tsv",sep="\t",index=False,na_rep="NA")
    report.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,scope in zip(axes,("all_sources","within_source")):
        for representation,color in (("E1","#008895"),("E2","#D99000")):
            subset=summary[(summary.scope==scope)&(summary.preprocessing=="native")&(summary.representation==representation)&(summary.query_split=="test")].sort_values("k")
            ax.plot(subset.k,subset.balanced_purity,marker="o",label=representation,color=color)
        ax.set(title=f"Test queries | {scope}",xlabel="Cross-donor neighbors (k)",ylim=(0,1.02));ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Equal source/type/donor-weighted kNN purity")
    fig.suptitle("Balanced sampled cell panel; same canonical donor excluded")
    fig.tight_layout();save_figure(fig,report/"knn_purity")
    progress("neighbor_and_batch_metrics_complete",knn_rows=len(detail),asw_rows=len(asw))


def save_figure(fig,path):
    for suffix in (".png",".pdf"):fig.savefig(path.with_suffix(suffix),dpi=180,bbox_inches="tight")
    plt.close(fig)


def apply_families(frame,columns,pvalue="p_value"):
    frame=frame.copy();frame["q_value"]=np.nan;frame["family_size"]=0
    if not len(frame):return frame
    for _,positions in frame.groupby(columns,dropna=False,sort=False).groups.items():
        frame.loc[positions,"q_value"]=bh_fdr(frame.loc[positions,pvalue])
        frame.loc[positions,"family_size"]=int(frame.loc[positions,pvalue].notna().sum())
    return frame


def _unique_donor_points(groups,positions,vectors):
    selected=groups.iloc[positions]
    if selected.donor_id.duplicated().any():raise ValueError("matched stratum has multiple points per donor; aggregate before permutation")
    if selected.groupby("donor_id").class_label.nunique().gt(1).any():raise ValueError("donor diagnosis conflict")
    return selected,vectors[positions]


def _fixed_projection_test(x,labels,memberships,axis):
    axis=np.asarray(axis,float);norm=float(np.linalg.norm(axis))
    if norm<=1e-12:return None
    projections=x@(axis/norm);na=labels.sum();nb=len(labels)-na
    values=memberships@projections*(1/na+1/nb)-projections.sum()/nb
    difference=x[labels==1].mean(0)-x[labels==0].mean(0)
    cosine=float(np.dot(difference,axis)/(np.linalg.norm(difference)*norm)) if np.linalg.norm(difference)>1e-12 else np.nan
    return {"projection_difference":float(values[0]),"direction_cosine":cosine,"p_value":permutation_pvalue(values),
            "axis_norm":norm},projections


def matched_distance_and_shift(output,report,design,progress):
    groups=pd.read_csv(output/"donor_context_groups.tsv.gz",sep="\t",keep_default_na=False)
    arrays=np.load(output/"donor_context_embeddings.npz",allow_pickle=False)
    valid=(groups.cells>=3)&~groups.broad_cell_type.isin(UNKNOWN)&~groups.coarse_region.isin(UNKNOWN)
    selected=groups[valid];results=[];eligibility=[];shifts=[];projection_rows=[];done=0
    types=["dataset","broad_cell_type","coarse_region"]
    slices_rng=np.random.default_rng(SEED+19);directions=slices_rng.normal(size=(32,128));directions/=np.linalg.norm(directions,axis=1)[:,None]
    np.save(output/"wasserstein_directions.npy",directions,allow_pickle=False)
    diseases=[name for name in read_json(HERE/"results/prepared_20261126/preparation_manifest.json")["class_to_index"] if name!="Control"]
    for stratum,frame in selected.groupby(types,sort=True):
        for disease in diseases:
            pair=frame[frame.class_label.isin(["Control",disease])]
            train=pair[pair.model_split.eq("train")]
            training_counts=train.class_label.value_counts()
            for population in design["distance_tests"]["populations"]:
                subset=pair[pair.model_split.eq("test")] if population=="test_primary" else pair
                counts=subset.class_label.value_counts();n_case=int(counts.get(disease,0));n_control=int(counts.get("Control",0))
                base=dict(zip(types,stratum),disease=disease,population=population,case_donors=n_case,control_donors=n_control)
                if n_case<3 or n_control<3:
                    eligibility.append({**base,"status":"insufficient_matched_donor_support"});continue
                if len(train)<2:
                    eligibility.append({**base,"status":"insufficient_training_bandwidth_support"});continue
                positions=subset.index.to_numpy();train_positions=train.index.to_numpy();labels=subset.class_label.eq(disease).to_numpy(int)
                memberships=permutation_memberships(subset.donor_id,labels,permutations=design["distance_tests"]["permutations"],seed=stable_seed(stratum,disease,population))
                eligibility.append({**base,"status":"tested","training_case_donors":int(training_counts.get(disease,0)),"training_control_donors":int(training_counts.get("Control",0))})
                for representation in design["representations"]:
                    vectors=arrays[f"{representation}_train_scaled"]
                    _,x=_unique_donor_points(groups,positions,vectors)
                    training_x=vectors[train_positions]
                    training_dist=cdist(training_x,training_x,"sqeuclidean");positive=training_dist[np.triu_indices(len(training_x),1)];positive=positive[positive>0]
                    if not len(positive):
                        eligibility.append({**base,"representation":representation,"status":"zero_training_bandwidth"});continue
                    bandwidth=float(np.median(positive))
                    statistics=distance_statistics(x,memberships,bandwidth2=bandwidth,directions=directions)
                    for metric,values in statistics.items():
                        results.append({**base,"representation":representation,"metric":metric,"observed":float(values[0]),
                                        "p_value":permutation_pvalue(values),"permutations":len(values)-1,
                                        "null_q50":float(np.quantile(values[1:],.5)),"null_q95":float(np.quantile(values[1:],.95)),
                                        "rbf_bandwidth_squared_train_only":bandwidth,"preprocessing":"train_scaled",
                                        "donor_permutation_seed":stable_seed(stratum,disease,population),"status":"tested"})
                    if population=="test_primary" and min(training_counts.get(disease,0),training_counts.get("Control",0))>=3:
                        train_labels=train.class_label.eq(disease).to_numpy()
                        axis=training_x[train_labels].mean(0)-training_x[~train_labels].mean(0)
                        tested=_fixed_projection_test(x,labels,memberships,axis)
                        if tested is not None:
                            facts,projections=tested
                            shifts.append({**base,"representation":representation,"axis_scope":"same_source_train_axis",
                                           "training_case_donors":int(train_labels.sum()),"training_control_donors":int((~train_labels).sum()),**facts})
                            for donor,label,projection in zip(subset.donor_id,labels,projections):
                                projection_rows.append({**dict(zip(types,stratum)),"disease":disease,"representation":representation,
                                                        "axis_scope":"same_source_train_axis","donor_id":donor,"condition":disease if label else "Control",
                                                        "projection_on_fixed_train_axis":float(projection)})
                done+=1
                if done%10==0:
                    progress("matched_donor_permutations",tested_strata=done,distance_hypotheses=len(results),projection_hypotheses=len(shifts))
                    pd.DataFrame(results).to_csv(output/"distance_metrics.partial.tsv",sep="\t",index=False)
    # Hold out SOURCE only when constructing the axis. The frozen encoder was
    # trained on the original full train split, so this is not an encoder LOSO.
    for context,frame in selected.groupby(["broad_cell_type","coarse_region"],sort=True):
        for disease in diseases:
            pair=frame[frame.class_label.isin([disease,"Control"])]
            for source,heldout in pair[pair.model_split.eq("test")].groupby("dataset",sort=True):
                counts=heldout.class_label.value_counts()
                if min(counts.get(disease,0),counts.get("Control",0))<3:continue
                source_identities=set(pair.loc[pair.dataset.eq(source),"donor_id"])
                training=pair[pair.model_split.eq("train")&pair.dataset.ne(source)&~pair.donor_id.isin(source_identities)]
                axes_sources=[]
                for training_source,source_frame in training.groupby("dataset",sort=True):
                    support=source_frame.class_label.value_counts()
                    if min(support.get(disease,0),support.get("Control",0))>=3:axes_sources.append((training_source,source_frame))
                if not axes_sources:continue
                labels=heldout.class_label.eq(disease).to_numpy(int)
                if heldout.donor_id.duplicated().any():raise ValueError("held-out source axis-transfer donor duplicate")
                membership=permutation_memberships(heldout.donor_id,labels,permutations=design["distance_tests"]["permutations"],seed=stable_seed("axis_transfer",context,source,disease))
                for representation in design["representations"]:
                    vectors=arrays[f"{representation}_train_scaled"];source_effects=[]
                    for _,source_frame in axes_sources:
                        is_case=source_frame.class_label.eq(disease).to_numpy();v=vectors[source_frame.index]
                        source_effects.append(v[is_case].mean(0)-v[~is_case].mean(0))
                    axis=np.mean(source_effects,axis=0)
                    tested=_fixed_projection_test(vectors[heldout.index],labels,membership,axis)
                    if tested is None:continue
                    facts,projections=tested
                    shifts.append({"dataset":source,"broad_cell_type":context[0],"coarse_region":context[1],"disease":disease,
                                   "population":"test_primary","case_donors":int(labels.sum()),"control_donors":int((1-labels).sum()),
                                   "representation":representation,"axis_scope":"other_sources_train_axis",
                                   "axis_training_sources":json.dumps([s for s,_ in axes_sources]),"axis_training_sources_count":len(axes_sources),
                                   "encoder_leave_source_out":False,**facts})
                    for donor,label,projection in zip(heldout.donor_id,labels,projections):
                        projection_rows.append({"dataset":source,"broad_cell_type":context[0],"coarse_region":context[1],"disease":disease,
                                                "representation":representation,"axis_scope":"other_sources_train_axis","donor_id":donor,
                                                "condition":disease if label else "Control","projection_on_fixed_train_axis":float(projection)})
    distance=pd.DataFrame(results)
    if len(distance):distance=apply_families(distance,["representation","population","metric"])
    distance.to_csv(output/"matched_distance_tests.tsv",sep="\t",index=False,na_rep="NA")
    shift=pd.DataFrame(shifts)
    if len(shift):shift=apply_families(shift,["representation","axis_scope"])
    shift.to_csv(output/"shift_reproducibility.tsv",sep="\t",index=False,na_rep="NA")
    pd.DataFrame(projection_rows).to_csv(output/"heldout_donor_projections.tsv.gz",sep="\t",index=False,na_rep="NA")
    pd.DataFrame(eligibility).to_csv(output/"distance_eligibility.tsv",sep="\t",index=False,na_rep="NA")
    if len(distance):
        primary=distance[distance.population.eq("test_primary")]
        overview=distance.groupby(["representation","population","metric"]).agg(tests=("p_value","size"),nominal_p_lt_05=("p_value",lambda x:int((x<.05).sum())),BH_q_lt_05=("q_value",lambda x:int((x<.05).sum()))).reset_index()
        overview.to_csv(output/"distance_family_summary.tsv",sep="\t",index=False)
        fig,axes=plt.subplots(1,3,figsize=(14,4.5))
        for ax,metric in zip(axes,design["distance_tests"]["metrics"]):
            for representation,color in (("E1","#008895"),("E2","#D99000")):
                values=primary[(primary.metric==metric)&(primary.representation==representation)].sort_values("q_value")
                if len(values):ax.plot(np.arange(1,len(values)+1),-np.log10(np.maximum(values.q_value,1e-12)),marker=".",lw=1,label=representation,color=color)
            ax.axhline(-np.log10(.05),ls="--",color="#777777");ax.set(title=metric,xlabel="Matched test hypothesis (ranked independently)",ylabel="-log10 BH q");ax.legend()
        fig.suptitle("Held-out matched donor-distance tests | donor permutations, fixed BH families")
        fig.tight_layout();save_figure(fig,report/"matched_distance_fdr")
    progress("distance_and_shift_complete",distance_hypotheses=len(distance),shift_hypotheses=len(shift))


def pairwise_aurocs(root,output,report,*,bootstraps=1999):
    folder=root/"results/disease_20261126/seed_20261126"
    frame=pd.read_csv(folder/"test_donor_predictions.tsv",sep="\t",dtype={"donor_id":str})
    mapping=read_json(folder/"run_manifest.json")["class_to_index"];rows=[];scores=[]
    if frame.donor_id.duplicated().any():raise ValueError("AUROC bootstrap requires one donor-group row")
    for disease,index in mapping.items():
        if disease=="Control":continue
        subset=frame[frame.class_index.isin([index,mapping["Control"]])]
        y=subset.class_index.eq(index).to_numpy();raw=subset[f"probability_{index}"].to_numpy(float)
        control=subset[f"probability_{mapping['Control']}"].to_numpy(float)
        conditional=raw/(raw+control)
        positive=np.flatnonzero(y);negative=np.flatnonzero(~y)
        rng=np.random.default_rng(stable_seed("pairwise_auc",disease));a=rng.choice(positive,size=(bootstraps,len(positive)),replace=True);b=rng.choice(negative,size=(bootstraps,len(negative)),replace=True)
        for definition,values in (("conditional_two_class_primary",conditional),("raw_disease_probability_secondary",raw)):
            delta=values[a][:,:,None]-values[b][:,None,:]
            distribution=np.mean((delta>0)+.5*(delta==0),axis=(1,2))
            rows.append({"disease":disease,"score_definition":definition,"case_donor_groups":len(positive),"control_donor_groups":len(negative),
                         "auroc":float(roc_auc_score(y,values)),"bootstrap_lower95":float(np.quantile(distribution,.025)),
                         "bootstrap_upper95":float(np.quantile(distribution,.975)),"bootstrap_samples":bootstraps,
                         "interval_method":"stratified donor-group percentile bootstrap; fixed class counts",
                         "clinical_risk_calibrated":False,"threshold_fitted":False})
            scores.extend({"disease":disease,"score_definition":definition,"donor_id":donor,"is_case":bool(case),"score":float(score)}
                          for donor,case,score in zip(subset.donor_id,y,values))
    summary=pd.DataFrame(rows);summary.to_csv(output/"pairwise_disease_control_auroc.tsv",sep="\t",index=False)
    pd.DataFrame(scores).to_csv(output/"pairwise_donor_scores.tsv.gz",sep="\t",index=False)
    fig,ax=plt.subplots(figsize=(9.7,6.8));primary=summary[summary.score_definition.eq("conditional_two_class_primary")]
    x=primary.auroc.to_numpy();lower=primary.bootstrap_lower95.to_numpy();upper=primary.bootstrap_upper95.to_numpy()
    ax.errorbar(x,np.arange(len(primary)),xerr=np.vstack([x-lower,upper-x]),fmt="o",color="#008895",capsize=3)
    ax.set(yticks=np.arange(len(primary)),yticklabels=[f"{r.disease} (n={r.case_donor_groups} vs {r.control_donor_groups})" for r in primary.itertuples()],
           xlim=(0,1.02),xlabel="Pairwise AUROC: P(disease) / [P(disease) + P(Control)]",title="Held-out donor groups | fixed primary model, 95% stratified bootstrap intervals")
    ax.axvline(.5,color="#777777",ls="--");ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
    fig.tight_layout();save_figure(fig,report/"pairwise_disease_control_auroc")


def run(root,output,report,*,permutations=1999,chunk_rows=100000):
    root=Path(root).resolve();output=Path(output).resolve();report=Path(report).resolve()
    output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    design=create_design(root,output,report,permutations=permutations)
    progress=Progress(output/"status.json",report/"status.json");progress("starting",frozen_design=str(output/"design.json"))
    with threadpool_limits(limits=2):
        aggregation=aggregate(root,output,design,progress,chunk_rows=chunk_rows)
        neighbor_metrics(output,report,design,progress)
        matched_distance_and_shift(output,report,design,progress)
        pairwise_aurocs(root,output,report)
    tables=[str(p.resolve()) for p in sorted(output.glob("*.tsv*")) if ".partial." not in p.name]
    figures=[str(p.resolve()) for p in sorted(report.glob("*.png"))]
    metric_counts={}
    for name in ("matched_distance_tests.tsv","shift_reproducibility.tsv","conditioned_batch_asw.tsv","pairwise_disease_control_auroc.tsv"):
        path=output/name
        try:table=pd.read_csv(path,sep="\t")
        except pd.errors.EmptyDataError:table=pd.DataFrame()
        metric_counts[name]={"rows":len(table)}
        if "q_value" in table:metric_counts[name]["BH_q_lt_05"]=int(table.q_value.lt(.05).sum())
    manifest={"complete":True,"design":str(output/"design.json"),"design_sha256":sha_small(output/"design.json"),"script_sha256":sha_small(__file__),
              "aggregation":aggregation,"tables":tables,"figures":figures,"metric_counts":metric_counts,
              "master_H5AD_opened":False,"model_training_performed":False,"primary_seed":SEED,
              "limitations":["Cell geometry uses balanced sampled panels; it does not evaluate every cell pair.",
                             "Canonical/source donor groups are not verified independent people across studies.",
                             "Full-cohort E2 distance results include training diagnoses; held-out tests are reported separately.",
                             "Source-out axis transfer keeps the existing encoder; it is not retrained encoder leave-source-out validation.",
                             "Donor-label permutations assume exchangeability within matched source/type/region; age, sex and other unmodeled factors may remain.",
                             "Pairwise scores were not recalibrated; bootstrap intervals are conditional on one fixed trained model and test cohort."]}
    lines=["# Full-master v0: frozen representation validation","",
           f"Completed: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')}","",
           f"Source metadata rows streamed: {aggregation['cells_streamed']:,}; supervised cells aggregated: {aggregation['supervised_cells_aggregated']:,}.",
           f"Balanced reference/query panel: {aggregation['reference_cells']:,}/{aggregation['query_cells']:,} cells; all same-canonical-donor neighbors are excluded.","",
           "Primary testing uses held-out donor groups. Full-supervised-cohort E2 distances are descriptive because training diagnoses were seen by the encoder.",
           "Distances compare each diagnosis with Control within the same source, broad cell type and region. Equal donor means, train-only scaling, 1,999 donor permutations and declared BH families are retained.","",
           "## Outputs","","| Table | Rows | BH q < 0.05 |","|---|---:|---:|"]
    for name,record in metric_counts.items():lines.append(f"| {name} | {record['rows']} | {record.get('BH_q_lt_05','NA')} |")
    lines.extend(["","## Figures",""])
    for path in figures:lines.extend([f"![{Path(path).stem}]({Path(path).name})",""])
    lines.extend(["## Interpretation limits",""]+[f"- {text}" for text in manifest["limitations"]]+["","## Data and design","",
                 f"Frozen design: `{output/'design.json'}`",f"Tables and donor summaries: `{output}`",""])
    (report/"report.md").write_text("\n".join(lines))
    manifest["report"]=str(report/"report.md")
    write_json(output/"validation_manifest.json",manifest)
    write_json(report/"manifest.json",manifest)
    progress("complete",complete=True,manifest=str(report/"manifest.json"))
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--output",type=Path,default=HERE/"results/additional_validation_20261130/representation")
    parser.add_argument("--report",type=Path,default=HERE/"reports/additional_validation_20261130/representation")
    parser.add_argument("--permutations",type=int,default=1999)
    parser.add_argument("--chunk-rows",type=int,default=100000)
    args=parser.parse_args()
    try:run(args.root,args.output,args.report,permutations=args.permutations,chunk_rows=args.chunk_rows)
    except BaseException as error:
        failure={"stage":"failed","complete":False,"error":repr(error),"pid":os.getpid(),"time_KST":datetime.now(ZoneInfo("Asia/Seoul")).isoformat()}
        write_json(args.output/"error.json",failure);write_json(args.output/"status.json",failure);write_json(args.report/"status.json",failure)
        raise


if __name__=="__main__":main()
