#!/usr/bin/env python3
"""Independent final audit before publishing both full-cohort P2 reports.

Missing outputs are failures. This script has no partial-pass or training mode.
It only reads scientific inputs/results and writes its own two audit records.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"Common/src"))
from asd_ndd.gnn_benchmark.data import write_json

DEFAULT_PROTOCOL = ROOT/"GNN_pilot/P2/configs/p2_full_followup_20261112.json"
EXPECTED_PROTOCOL_CORE = "ec6b1cec1781ac8452be8b41f6b18a460bf6562002fb7a57c7771747654ef926"
EXPECTED_PROTOCOL_FILE = "b8be3a1d37d6d6c0301dbe517a391c4d9715c6f243fc6e06986448b4f7629e4a"
MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
SEEDS = (20261111, 20261112, 20261113)
FAMILIES = {"velmeshev": {"target_nb_primary":136,"target_nb_adjusted_secondary":136,
                          "heldout_macro_AUROC_primary":21,"heldout_type_AUROC_secondary":357},
            "perez": {"target_nb_primary":132,"target_nb_adjusted_secondary":132,
                      "heldout_macro_AUROC_primary":28,"heldout_type_AUROC_secondary":308}}


def read(path):
    def invalid(token):
        raise ValueError(f"Nonfinite JSON token {token}: {path}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def planned_fdr(pvalues, method):
    p = np.asarray(pvalues, float)
    finite = np.isfinite(p)
    if np.any((p[finite] < 0) | (p[finite] > 1)):
        raise ValueError("p outside [0,1]")
    q = false_discovery_control(np.where(finite,p,1.),method=method.lower())
    q[~finite] = np.nan
    return q


def ids(value):
    return set() if pd.isna(value) or str(value)=="" else set(str(value).split("|"))


class Audit:
    def __init__(self):
        self.checks = 0
        self.failures = []
        self.hash_cache = {}
        self.stage_counts = Counter()

    def check(self,value,context):
        self.checks += 1
        if not bool(value):
            self.failures.append(str(context))
        return bool(value)

    def stage(self,name,function,*args):
        try:
            result = function(*args)
            self.stage_counts[name] += 1
            return result
        except Exception as error:
            self.check(False,f"{name}: {type(error).__name__}: {error}")
            return None

    def sha(self,path):
        path=Path(path).resolve();before=path.stat()
        key=(str(path),before.st_size,before.st_mtime_ns)
        if key not in self.hash_cache:
            digest=hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda:handle.read(8*1024*1024),b""):
                    digest.update(block)
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise ValueError(f"File changed while hashing: {path}")
            self.hash_cache[key]=digest.hexdigest()
        return self.hash_cache[key]

    def artifacts(self,folder,record,key="artifact_sha256",required=True):
        mapping=record.get(key,{})
        self.check(bool(mapping) or not required,f"{folder}: nonempty {key}")
        for name,digest in mapping.items():
            self.check(self.sha(Path(folder)/name)==digest,f"{folder}: artifact {name}")


def prepared_check(audit,dataset,setting):
    import anndata
    prepared=ROOT/setting["prepared"];meta=read(prepared/"manifest.json")
    for name in ["manifest.json","execution_manifest.json","prior_manifest.json"]:
        audit.artifacts(prepared,read(prepared/name))
    source=ROOT/setting["source"]
    audit.check(source.resolve()==Path(meta["source_input"]).resolve(),dataset+" source path")
    audit.check(audit.sha(source)==meta["source_sha256"],dataset+" original H5AD checksum")
    obs=pd.read_csv(prepared/"obs.tsv",sep="\t",dtype={"cell_id":str,"donor_id":str,"context":str},low_memory=False)
    n,p=setting["source_shape"]
    audit.check(len(obs)==n and obs.cell_id.nunique()==n,dataset+" all unique cells")
    audit.check(obs.cell_type.nunique()==setting["original_cell_types"],dataset+" original cell types")
    audit.check(obs.donor_id.nunique()==setting["groups"],dataset+" all independent groups")
    audit.check(set(obs.context)==set(setting["contexts"]),dataset+" all regions/DIV")
    audit.check(obs.groupby("donor_id",observed=True).y.nunique().max()==1,dataset+" one label per donor")
    rows=np.load(prepared/"source_rows.npy",mmap_mode="r",allow_pickle=False)
    audit.check(np.array_equal(rows,np.arange(n)),dataset+" exact source row order")
    source_data=anndata.read_h5ad(source,backed="r")
    try:
        audit.check(source_data.shape==(n,p),dataset+" original H5AD shape")
        audit.check(obs.cell_id.tolist()==source_data.obs_names.astype(str).tolist(),dataset+" exact original cell IDs")
        for key in ["donor_id","cell_type","condition"]:
            audit.check(obs[key].astype(str).tolist()==source_data.obs[key].astype(str).tolist(),dataset+" original "+key)
        source_context=source_data.obs[setting["context_key"]].astype(str).tolist()
        audit.check(obs.context.tolist()==source_context,dataset+" original context per cell")
    finally:
        source_data.file.close()
    splits=read(prepared/"splits.json")["splits"]
    donor_set=set(obs.donor_id)
    audit.check(len(splits)==(3 if dataset=="velmeshev" else 9),dataset+" split count")
    for split in splits:
        train,test=set(map(str,split["train"])),set(map(str,split["test"]))
        audit.check(not train&test and train|test==donor_set,dataset+" disjoint full donor partition "+split["id"])
    ordered=hashlib.sha256(("\n".join(obs.cell_id)+"\n").encode()).hexdigest()
    return {"root":prepared,"meta":meta,"obs":obs,"splits":splits,"ordered_cell_id_sha256":ordered}


def source_check(audit,dataset,setting,prepared,model,split_id,seed):
    folder=ROOT/setting["run_root"]/dataset/model/split_id/f"seed_{seed}"
    m,done=read(folder/"manifest.json"),read(folder/"completion.json")
    n=setting["source_shape"][0]
    audit.check(m.get("status") in {"complete","completed"} and done.get("status")=="complete",str(folder)+" finalized")
    audit.check(m.get("dataset")==dataset and m.get("pipeline")=="P2" and m.get("model")==model,str(folder)+" P2 source identity")
    audit.check(m.get("cells")==n and m.get("cpu_canonical_embedding") is True,str(folder)+" all-cell CPU canonical source")
    z=np.load(folder/"embedding.npy",mmap_mode="r",allow_pickle=False)
    dim=50 if model=="pca50" else 64 if model=="cgc" else 32
    audit.check(z.shape==(n,dim) and np.isfinite(z).all(),str(folder)+" full finite embedding shape")
    audit.artifacts(folder,m,key="artifact_sha256" if model=="pca50" else "final_artifact_sha256")
    embedding_sha=audit.sha(folder/"embedding.npy")
    audit.check(done.get("embedding_sha256")==embedding_sha,str(folder)+" evaluated final embedding")
    audit.check(done.get("extras_complete") is True,str(folder)+" existing extras complete")
    for name,digest in m.get("source_sha256",{}).items():
        audit.check(audit.sha(ROOT/name)==digest,str(folder)+" frozen source "+name)
    for name,key in [("manifest.json","source_manifest_sha256" if model=="pca50" else "prepared_manifest_sha256"),
                     ("execution_manifest.json","execution_manifest_sha256"),("prior_manifest.json","prior_manifest_sha256")]:
        if model!="pca50" or name=="manifest.json":
            audit.check(m.get(key)==audit.sha(prepared["root"]/name),str(folder)+" prepared identity "+name)
    selected=prepared["splits"] if model=="pca50" else [s for s in prepared["splits"] if s["id"]==split_id]
    if model!="pca50":
        audit.check(m.get("completed_updates")==3000 and m.get("requested_updates")==3000,str(folder)+" exactly 3000 updates")
        audit.check(m.get("diagnosis_feature") is False and m.get("evaluation_diagnosis_in_training_loss") is False,str(folder)+" heldout labels absent from features/loss")
        audit.check(m.get("graph_topology_changed_during_training") is False,str(folder)+" frozen graph")
        split=selected[0]
        audit.check(set(m["train_donors"])==set(split["train"]) and set(m["test_donors"])==set(split["test"]),str(folder)+" exact training/test labels")
        audit.check(set(m["all_cell_types"])==set(prepared["meta"]["cell_types"]),str(folder)+" all original types retained")
        expected=17 if dataset=="velmeshev" else 10
        audit.check(m.get("diagnosis_training_type_denominator")==expected and len(m["diagnosis_cell_types"])==expected,str(folder)+" fixed training type denominator")
        validation=read(folder/"frozen_reencoding_validation.json")
        audit.check(validation.get("passed") is True and validation.get("unchanged_row_cache_bypassed") is True,str(folder)+" actual forced CPU callback")
        queries=validation.get("queries",[])
        audit.check(bool(queries) and all(q.get("passed") is True for q in queries),str(folder)+" callback query checks")
        checked={int(q["query_index"]) for q in queries}
        audit.check(n-1 in checked and set(prepared["obs"].iloc[list(checked)].cell_type)==set(prepared["obs"].cell_type),str(folder)+" callback covers original types/final row")
        if dataset=="velmeshev":
            audit.check(m.get("max_donors_per_class_per_type_per_update")==2,str(folder)+" prescribed two-donor/class sampler cap")
            exposure=pd.read_csv(folder/"donor_type_training_exposure.tsv",sep="\t",dtype={"donor_id":str})
            audit.check(set(exposure.donor_id)<=set(split["train"]) and exposure.sampled_updates.between(1,3000).all(),str(folder)+" every eligible training donor exposed")
            audit.check(not exposure.duplicated(["cell_type","donor_id"]).any(),str(folder)+" unique donor/type exposure")
            for (typ,condition),part in exposure.groupby(["cell_type","condition"],observed=True):
                audit.check(part.sampled_updates.sum()==min(2,len(part))*3000,str(folder)+" exact donor sampler budget "+typ+"/"+condition)
            audit.check(m.get("training_exposure",{}).get("zero_exposure_groups")==0,str(folder)+" no hidden zero exposure")
        bags=pd.read_csv(folder/"loss_bag_eligibility.tsv",sep="\t",dtype={"donor_id":str})
        used=bags.loc[bags.used_in_loss.astype(str).str.lower().eq("true")]
        audit.check(set(used.donor_id)<=set(split["train"]),str(folder)+" no heldout loss bag")
    else:
        audit.check(m.get("completed_updates")==0 and m.get("pca_artifacts_complete") is True,str(folder)+" label-free fixed PCA")
        projection=np.load(folder/"pca_projection.npz",allow_pickle=False)
        x=np.load(prepared["root"]/"x512.npy",mmap_mode="r",allow_pickle=False)
        idx=np.unique(np.r_[np.arange(min(10,n)),n-1]).astype(int)
        replay=(np.asarray(x[idx],np.float64)-projection["mean"])@projection["components"].T
        audit.check(np.allclose(replay,z[idx],atol=2e-4,rtol=2e-4),str(folder)+" PCA projection replay")
    return {"folder":folder,"manifest":m,"done":done,"embedding_sha256":embedding_sha,"selected_splits":selected,"model":model,"seed":seed}


def prediction_check(audit,source,prepared):
    tables=[]
    for name in ["donor_predictions.tsv","per_context_predictions.tsv","per_region_predictions.tsv","per_div_predictions.tsv"]:
        path=source["folder"]/"evaluation/tables"/name
        if not path.exists():continue
        frame=pd.read_csv(path,sep="\t",dtype={"donor_id":str,"context":str})
        frame=frame.loc[frame.predictor.eq("embedding")].copy()
        if "context" not in frame:frame["context"]="all"
        tables.append(frame)
    if not tables:raise ValueError("Missing heldout prediction tables")
    predictions=pd.concat(tables,ignore_index=True)
    y=prepared["obs"][["donor_id","y"]].drop_duplicates().set_index("donor_id").y
    for split in source["selected_splits"]:
        local=predictions.loc[predictions.split.eq(split["id"])]
        audit.check(len(local)>0 and set(local.donor_id)<=set(split["test"]),str(source["folder"])+" heldout prediction groups "+split["id"])
        audit.check(np.array_equal(local.y.to_numpy(int),y.loc[local.donor_id].to_numpy(int)),str(source["folder"])+" immutable diagnosis labels")
        audit.check(np.isfinite(local.probability).all() and local.probability.between(0,1).all(),str(source["folder"])+" finite heldout probabilities")


def followup_check(audit,dataset,setting,prepared,source,kind,protocol_path,protocol):
    key="02_perturbation" if kind=="perturbation" else "03_decomposition"
    label="all_splits" if source["model"]=="pca50" else source["manifest"]["split_id"]
    folder=ROOT/setting["followup_directory"]/key/source["model"]/label/f"seed_{source['seed']}"
    done=read(folder/"completion.json");identity=done["identity"]
    audit.check(done.get("status")=="complete",str(folder)+" complete")
    audit.check(identity==read(folder/"identity.json"),str(folder)+" stable identity")
    audit.check(identity["embedding_sha256"]==source["embedding_sha256"] and identity["manifest_sha256"]==audit.sha(source["folder"]/"manifest.json"),str(folder)+" source embedding/manifest")
    audit.check(identity.get("run_dir")==str(source["folder"].resolve()) and identity.get("cells")==len(prepared["obs"]),str(folder)+" exact source scope")
    audit.check(identity.get("ordered_cell_id_sha256")==prepared["ordered_cell_id_sha256"],str(folder)+" ordered cell identity")
    audit.check(identity.get("prepared_manifest_sha256")==audit.sha(prepared["root"]/"manifest.json"),str(folder)+" prepared source identity")
    audit.check(identity.get("protocol",{}).get("sha256")==audit.sha(protocol_path),str(folder)+" canonical protocol identity")
    audit.check(identity.get("settings")==protocol[kind],str(folder)+" fixed scientific settings")
    module=ROOT/f"Common/src/asd_ndd/gnn_benchmark/p2_full_{kind}.py"
    audit.check(done.get("module_sha256")==audit.sha(module) and identity.get("module_sha256")==audit.sha(module),str(folder)+" frozen followup source")
    audit.check(identity.get("io_module_sha256")==audit.sha(ROOT/"Common/src/asd_ndd/gnn_benchmark/p2_full_extra_io.py"),str(folder)+" frozen IO source")
    if kind=="perturbation":
        audit.check(identity.get("training_profile_source_sha256")==audit.sha(ROOT/"Common/src/asd_ndd/gnn_benchmark/p2_full_stats.py"),str(folder)+" training profile source")
    audit.artifacts(folder,done)
    expected={(s["id"],str(c),t) for s in source["selected_splits"] for c in protocol[kind]["contexts"][dataset]
              for t in (sorted(prepared["obs"].cell_type.unique()) if kind=="perturbation" else [None])}
    observed={(s["split"],str(s["context"]),s.get("cell_type") if kind=="perturbation" else None) for s in done["strata"]}
    audit.check(observed==expected and len(done["strata"])==len(expected),str(folder)+" complete explicit stratum registry")
    split_lookup={s["id"]:s for s in source["selected_splits"]}
    disk_strata=list((folder/"strata").glob("*/completion.json"))
    audit.check(len(disk_strata)==len(expected),str(folder)+" all stratum completion files")
    for path in disk_strata:
        record=read(path);base=path.parent
        audit.check(record["identity"]==identity,str(path)+" same frozen identity")
        audit.artifacts(base,record,required=record.get("status")=="computed")
        split=split_lookup[record["split"]];train,test=set(split["train"]),set(split["test"])
        if record.get("status")!="computed":
            audit.check(bool(record.get("reason")),str(path)+" explicit nonestimable reason")
            continue
        if kind=="perturbation":
            audit.check(record.get("axis_and_markers_exclude_test_donors") is True,str(path)+" train-only axis/markers")
            audit.check(set(record["training_axis_donors"])<=train and set(record["matching_training_controls"])<=train,str(path)+" train-only axis/control IDs")
            profile=pd.read_csv(base/"training_profiles.tsv.gz",sep="\t")
            audit.check(profile.training_ids.map(ids).map(lambda x:x==train).all(),str(path)+" explicit marker training IDs")
            for column in ["contributing_control_ids","contributing_disease_ids"]:
                audit.check(profile[column].map(ids).map(lambda x:x<=train and not x&test).all(),str(path)+" no heldout profile contributor "+column)
            audit.check(profile.direction_source.eq("training_only_equal_donor_CP10K_pseudobulk_mean").all(),str(path)+" train-only expression direction source")
            for name in ["C3prime_query_effects.tsv.gz","C4_query_effects.tsv.gz"]:
                frame=pd.read_csv(base/name,sep="\t",dtype={"donor_id":str})
                audit.check(set(frame.donor_id)<=test,str(path)+" heldout perturbation queries "+name)
            noops=pd.read_csv(base/"forced_noops.tsv",sep="\t")
            z=np.load(source["folder"]/"embedding.npy",mmap_mode="r",allow_pickle=False)
            query_indices=noops.query_index.to_numpy(int)
            bound=2e-5+2e-4*np.abs(z[query_indices]).max(axis=1)
            audit.check(len(noops)>0 and np.isfinite(noops.baseline_max_abs_error).all()
                        and (noops.baseline_max_abs_error.to_numpy()<=bound+1e-12).all()
                        and noops.repeat_max_abs_error.eq(0).all(),str(path)+" actual unchanged-row reencoding")
            audit.check(noops.query_cell_id.astype(str).tolist()==prepared["obs"].iloc[query_indices].cell_id.tolist(),str(path)+" no-op original source index mapping")
        else:
            audit.check(record.get("axis_and_standardizer_fit_on_training_donors_only") is True and record.get("neighbors_training_reference_only") is True,str(path)+" train-only axis/scaler/reference")
            axis=np.load(base/"axis.npz",allow_pickle=False)
            groups=set(prepared["obs"].iloc[axis["training_cell_indices"].astype(int)].donor_id)
            audit.check(groups<=train and not groups&test,str(path)+" actual axis fitting cell IDs")


def raw_pseudobulk_conservation(audit,dataset,source_path,obs,samples,counts):
    """Reaggregate every source count, bounded by the small PB x gene matrix.

    The largest dense object is 690 x 65,217 int64 (344 MiB), never the
    approximately100k x gene source cell matrix. Source CSR blocks stay sparse.
    """
    import h5py
    columns=["donor_id","cell_type","context"]
    keys=pd.MultiIndex.from_frame(samples[columns].astype(str))
    cell_keys=pd.MultiIndex.from_frame(obs[columns].astype(str))
    audit.check(not keys.duplicated().any(),dataset+" unique PB aggregation units")
    owners=keys.get_indexer(cell_keys)
    audit.check((owners>=0).all(),dataset+" every source cell assigned to a saved PB unit")
    if (owners<0).any():raise ValueError("Missing original PB unit")
    audit.check(np.array_equal(np.bincount(owners,minlength=len(samples)),samples.n_cells),dataset+" exact source cells per PB unit")
    aggregated=np.zeros(counts.shape,dtype=np.int64)
    flat=aggregated.ravel();p=counts.shape[1]
    with h5py.File(source_path,"r") as source:
        raw=source["layers/counts"]
        audit.check(raw.attrs.get("encoding-type")=="csr_matrix",dataset+" source raw counts CSR")
        indptr=np.asarray(raw["indptr"],np.int64)
        audit.check(len(indptr)==len(obs)+1,dataset+" source CSR cell row count")
        for first in range(0,len(obs),512):
            last=min(first+512,len(obs));begin,end=int(indptr[first]),int(indptr[last])
            values=np.asarray(raw["data"][begin:end]);features=np.asarray(raw["indices"][begin:end])
            audit.check(np.isfinite(values).all() and np.all(values>=0) and np.all(values==np.rint(values)),dataset+" valid raw count block")
            row_owners=np.repeat(owners[first:last],np.diff(indptr[first:last+1]))
            np.add.at(flat,row_owners*p+features,values.astype(np.int64))
    audit.check(all(np.array_equal(aggregated[i],counts.getrow(i).toarray().ravel()) for i in range(len(samples))),dataset+" exact original counts in EVERY PB unit and feature")
    return int(aggregated.sum())


def pseudobulk_check(audit,dataset,setting,prepared):
    pb=ROOT/setting["pseudobulk_directory"];m=read(pb/"manifest.json")
    audit.check(m.get("status")=="complete" and m.get("source_shape")==setting["source_shape"],dataset+" all-source raw pseudobulk")
    audit.check(m.get("source_sha256")==prepared["meta"]["source_sha256"] and m.get("source_unchanged") is True,dataset+" raw PB source checksum")
    audit.artifacts(pb,m)
    counts=sparse.load_npz(pb/"pseudobulk_counts.npz");samples=pd.read_csv(pb/"samples.tsv",sep="\t",dtype={"donor_id":str,"context":str})
    genes=pd.read_csv(pb/"genes.tsv",sep="\t",keep_default_na=False)
    audit.check(counts.shape==(len(samples),setting["source_shape"][1]) and len(genes)==counts.shape[1],dataset+" original features in PB")
    audit.check(samples.n_cells.sum()==setting["source_shape"][0],dataset+" all original cells in PB")
    audit.check(int(counts.sum())==int(m["source_total_counts"]),dataset+" raw count conservation")
    audit.check(np.array_equal(np.asarray(counts.sum(axis=1)).ravel(),samples.source_library_size),dataset+" PB count/libraries per unit")
    total=raw_pseudobulk_conservation(audit,dataset,prepared["meta"]["source_input"],prepared["obs"],samples,counts)
    audit.check(total==int(counts.sum()),dataset+" exact source raw count total")
    output=ROOT/setting["followup_directory"]/"01_pseudobulk";done=read(output/"completion.json")
    audit.check(done.get("status")=="complete" and done.get("whole_cohort_effects_not_for_heldout_marker_selection") is True,dataset+" complete PB associations separate from markers")
    audit.artifacts(output,done)


def formal_check(audit,dataset,setting,protocol_path):
    output=ROOT/setting["followup_directory"]/"04_formal_tests";done=read(output/"completion.json")
    audit.check(done.get("status")=="complete" and done.get("families")==FAMILIES[dataset],dataset+" completed fixed formal families")
    audit.check(done.get("protocol_sha256")==audit.sha(protocol_path) and done.get("frozen_protocol_core_sha256")==EXPECTED_PROTOCOL_CORE,dataset+" formal frozen protocol")
    audit.check(done.get("source_sha256")==audit.sha(ROOT/"Common/src/asd_ndd/gnn_benchmark/p2_full_stats.py"),dataset+" formal frozen source")
    audit.artifacts(output,done)
    audit.check(bool(done.get("prediction_sources")),dataset+" heldout prediction source registry")
    for item in done.get("prediction_sources",[]):
        audit.check(audit.sha(item["path"])==item["sha256"],dataset+" exact formal heldout prediction source")
        if "manifest_sha256" in item:
            run=Path(item["path"]).parent.parent.parent
            audit.check(audit.sha(run/"manifest.json")==item["manifest_sha256"],dataset+" exact formal source manifest")
    table=pd.read_csv(output/"tables/hypothesis_tests.tsv",sep="\t",dtype={"context":str})
    audit.check(table.groupby("family").size().to_dict()==FAMILIES[dataset] and len(table)==sum(FAMILIES[dataset].values()),dataset+" all planned hypotheses, including NA")
    keys=["family","model","cell_type","context","gene_symbol"]
    observed=set(map(tuple,table[keys].fillna("").astype(str).to_numpy()))
    types=read(ROOT/setting["prepared"]/"manifest.json")["cell_types"]
    expected=set()
    for family in FAMILIES[dataset]:
        if family.startswith("target_nb"):
            expected.update((family,"pseudobulk_NB",typ,str(context),gene)
                            for typ in types for context in setting["contexts"] for gene in setting["targets"])
        else:
            expected.update((family,model,typ,str(context),"") for model in MODELS
                            for typ in (["__macro__"] if family=="heldout_macro_AUROC_primary" else types)
                            for context in ["all",*setting["contexts"]])
    audit.check(observed==expected and len(observed)==len(table),dataset+" exact unique formal hypothesis registry")
    for family,part in table.groupby("family"):
        for column in ["p","q_BH","q_BY"]:
            value=part[column].dropna()
            audit.check(np.isfinite(value).all() and value.between(0,1).all(),dataset+" p/q range "+family+"/"+column)
        for method in ["BH","BY"]:
            expected=planned_fdr(part.p,method)
            audit.check(np.allclose(expected,part["q_"+method],atol=2e-12,rtol=2e-12,equal_nan=True),dataset+" independent planned-family "+method+" replay "+family)
        audit.check(part.loc[part.p.isna(),["q_BH","q_BY"]].isna().all().all(),dataset+" NA hypotheses stay NA "+family)
    folds=pd.read_csv(output/"tables/fold_tests.tsv",sep="\t")
    audit.check(folds.other_fold_models_used_under_permutation.astype(str).str.lower().eq("false").all() and folds.training_labels_or_weights_permuted.astype(str).str.lower().eq("false").all(),dataset+" current-fold-only conditional inference")
    if dataset=="perez":
        finite=folds.loc[folds.p.notna()]
        audit.check(len(finite)>0 and finite.legal_assignments.eq(1).all() and finite.p.eq(1).all(),"Perez exact singleton heldout null")
        finite=table.loc[table.family.str.startswith("heldout")&table.p.notna()]
        audit.check((finite[["p","q_BH","q_BY"]]==1).all().all(),"Perez all estimable F2 p/q exactly one")
    planned_folds=3 if dataset=="velmeshev" else 9
    for _,row in table.loc[table.family.str.startswith("heldout")].iterrows():
        part=folds.loc[folds.family.eq(row.family)&folds.model.eq(row.model)
                       &folds.cell_type.eq(row.cell_type)&folds.context.astype(str).eq(str(row.context))]
        audit.check(len(part)==planned_folds and part.split.nunique()==planned_folds,dataset+" complete heldout fold registry")
        p=part.p.dropna()
        expected_p=min(1.,planned_folds*float(p.min())) if len(p) else np.nan
        audit.check((pd.isna(row.p) and pd.isna(expected_p)) or np.isclose(row.p,expected_p,atol=1e-12),dataset+" Bonferroni fold-p replay")
    return len(table)


def report_check(audit,path):
    from PIL import Image
    path=Path(path)
    content=path.read_text()
    audit.check(len(content)>500,str(path)+" reader report present")
    for link in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",content):
        link=link.strip().strip("<>")
        if re.match(r"(?:https?|mailto):",link) or link.startswith("#"):continue
        target=unquote(link.split("#",1)[0])
        destination=Path(target) if Path(target).is_absolute() else path.parent/target
        audit.check(destination.exists(),str(path)+" local link "+link)
    pngs=list((path.parent/"figures").glob("*.png"));pdfs=list((path.parent/"figures").glob("*.pdf"))
    audit.check(bool(pngs) and bool(pdfs),str(path)+" PNG and PDF figures")
    for image in pngs:
        with Image.open(image) as picture:
            audit.check(picture.width>=100 and picture.height>=100,str(image)+" positive figure dimensions")
            picture.verify()
    for pdf in pdfs:
        data=pdf.read_bytes()
        box=re.search(rb"/MediaBox\s*\[\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\]",data)
        audit.check(data.startswith(b"%PDF-") and box is not None and float(box[3])>float(box[1]) and float(box[4])>float(box[2]),str(pdf)+" valid PDF page dimensions")


def verify(protocol_path=DEFAULT_PROTOCOL):
    started=time.time();audit=Audit();protocol_path=Path(protocol_path)
    report=ROOT/"GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/report/validation.json"
    provenance=ROOT/"Common/provenance/p2_full_followup_20261112/final_validation.json"
    # Dataset reports already exist when root120 calls us. Their validation
    # self-link must resolve before checking them; a running marker is not pass.
    write_json(report,{"status":"running","started_unix":started})
    protocol=audit.stage("read_protocol",read,protocol_path)
    neural=Counter();sources_total=0;formal_rows=0;preserved=0
    required=[];contexts={}
    if protocol:
        payload=dict(protocol);core=payload.pop("protocol_sha256",None)
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        audit.check(protocol.get("status")=="frozen" and core==digest==EXPECTED_PROTOCOL_CORE,"Canonical frozen protocol core unchanged")
        audit.check(audit.sha(protocol_path)==EXPECTED_PROTOCOL_FILE,"Canonical frozen protocol bytes unchanged")
        for dataset,setting in protocol["datasets"].items():
            splits_path=ROOT/setting["prepared"]/"splits.json"
            split_record=audit.stage(dataset+"_split_registry",read,splits_path)
            if not split_record:continue
            split_ids=[s["id"] for s in split_record["splits"]]
            jobs=[(model,seed,label) for model in MODELS for seed,label in ([(SEEDS[0],"all_splits")] if model=="pca50" else [(s,k) for s in SEEDS for k in split_ids])]
            contexts[dataset]=(setting,jobs)
            for model,seed,label in jobs:
                base=ROOT/setting["run_root"]/dataset/model/label/f"seed_{seed}"
                required.extend([base/"manifest.json",base/"completion.json",base/"embedding.npy"])
                for kind in ["02_perturbation","03_decomposition"]:
                    required.append(ROOT/setting["followup_directory"]/kind/model/label/f"seed_{seed}/completion.json")
            for folder in ["01_pseudobulk","04_formal_tests"]:
                required.append(ROOT/setting["followup_directory"]/folder/"completion.json")
            required.append(report.parent/dataset/"report.md")
        for path in required:audit.check(path.is_file(),"Required final output: "+str(path))
    # A missing final artifact fails immediately, without scanning GB of raw
    # counts or the historical archive during an intentional incomplete check.
    if protocol and not audit.failures and set(contexts)=={"velmeshev","perez"}:
        for dataset,(setting,jobs) in contexts.items():
            prepared=audit.stage(dataset+"_prepared",prepared_check,audit,dataset,setting)
            if prepared is None:continue
            expected_paths={str((ROOT/setting["run_root"]/dataset/m/k/f"seed_{s}/manifest.json").resolve()) for m,s,k in jobs}
            actual_paths={str(p.resolve()) for m in MODELS for p in (ROOT/setting["run_root"]/dataset/m).glob("*/seed_*/manifest.json")}
            audit.check(actual_paths==expected_paths,dataset+" exact canonical source run registry")
            for model,seed,label in jobs:
                source=audit.stage(dataset+"_source",source_check,audit,dataset,setting,prepared,model,label,seed)
                if source is None:continue
                sources_total+=1;neural[dataset]+=model!="pca50"
                audit.stage(dataset+"_prediction",prediction_check,audit,source,prepared)
                for kind in ["perturbation","decomposition"]:
                    audit.stage(dataset+"_"+kind,followup_check,audit,dataset,setting,prepared,source,kind,protocol_path,protocol)
            audit.stage(dataset+"_pseudobulk",pseudobulk_check,audit,dataset,setting,prepared)
            count=audit.stage(dataset+"_formal",formal_check,audit,dataset,setting,protocol_path)
            formal_rows+=count or 0
            audit.stage(dataset+"_report",report_check,audit,report.parent/dataset/"report.md")
        audit.check(dict(neural)=={"velmeshev":54,"perez":162} and sources_total==218,"Exactly216 neural runs and2 PCA sources")
        audit.check(formal_rows==1250,"Exactly1250 planned formal hypotheses")
        snapshot=audit.stage("historical_snapshot",read,ROOT/"Common/provenance/p2_perez_full_20261112/frozen_before.json") or {"files":{}}
        files={name:record for name,record in snapshot["files"].items() if not name.lower().endswith(".md")}
        audit.check(len(files)==10403,"Historical non-Markdown preservation denominator")
        for name,record in files.items():
            valid=audit.stage("historical_hash",audit.sha,ROOT/name)==record["sha256"]
            audit.check(valid,"Historical original unchanged: "+name)
            preserved+=bool(valid)
        audit.check(preserved==10403,"All10403 historical artifacts byte-identical")
    elif not audit.failures:
        audit.check(False,"Both complete dataset registries are mandatory")
    result={"status":"passed" if not audit.failures else "failed","passed":not audit.failures,
            "checks":audit.checks,"failures":audit.failures,"source_sha256":audit.sha(__file__),
            "protocol_sha256":audit.sha(protocol_path) if protocol_path.exists() else None,
            "frozen_protocol_core_sha256":EXPECTED_PROTOCOL_CORE,"neural_runs":dict(neural),
            "source_runs":sources_total,"formal_hypothesis_rows":formal_rows,
            "historical_non_Markdown_files_verified":preserved,"historical_expected":10403,
            "source_H5AD_and_prepared_files_read_only":True,"scientific_files_modified":False,
            "partial_outputs_can_pass":False,"stages":dict(audit.stage_counts),
            "unique_stable_file_hashes":len(audit.hash_cache),"elapsed_seconds":time.time()-started,
            "finished_unix":time.time()}
    write_json(report,result);write_json(provenance,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=DEFAULT_PROTOCOL)
    args=parser.parse_args();result=verify(args.protocol)
    print(json.dumps({k:result[k] for k in ["status","checks","source_runs","formal_hypothesis_rows","historical_non_Markdown_files_verified"]}))
    if result["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
