#!/usr/bin/env python3
"""Restartable sparse per-capture QC for explicitly catalogued H5AD sources."""
from pathlib import Path
import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import sys
import time
import traceback
from collections import OrderedDict

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
_GENE_ALIGN_CACHE=OrderedDict()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str)+"\n")
    os.replace(temp,path)


def safe_key(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:20]


def load_cached_source_metadata(spec):
    import pandas as pd
    import h5ad_sources
    source_id=spec.get("source_id",spec.get("id"))
    directory=ROOT/"staging/source_metadata"/safe_key(source_id)
    path=Path(spec["path"])
    signature={"source_id":source_id,"source_bytes":path.stat().st_size,"source_mtime_ns":path.stat().st_mtime_ns,
        "spec":spec,"adapter_sha256":hashlib.sha256(Path(h5ad_sources.__file__).read_bytes()).hexdigest()}
    proof=directory/"manifest.json"
    if proof.exists() and json.loads(proof.read_text())==signature:
        return pd.read_parquet(directory/"obs.parquet"),pd.read_parquet(directory/"var.parquet")
    obs,var=h5ad_sources.load_source_metadata(spec)
    directory.mkdir(parents=True,exist_ok=True)
    for name,frame in [("obs",obs),("var",var)]:
        temporary=directory/f"{name}.partial.parquet"
        frame.to_parquet(temporary,index=True)
        os.replace(temporary,directory/f"{name}.parquet")
    write_json(proof,signature)
    return obs,var


def align_matrices(pieces):
    import numpy as np
    import pandas as pd
    from scipy import sparse
    genes=[];lookup={};vars=[]
    for counts,obs,var in pieces:
        for gene in var.index.astype(str):
            if gene not in lookup:lookup[gene]=len(genes);genes.append(gene)
        vars.append(var)
    matrices=[];observations=[]
    for counts,obs,var in pieces:
        columns=np.array([lookup[g] for g in var.index.astype(str)],dtype=np.int64)
        projection=sparse.csr_matrix((np.ones(len(columns),dtype=np.int32),(np.arange(len(columns)),columns)),shape=(len(columns),len(genes)))
        matrices.append((counts@projection).tocsr());observations.append(obs)
    var=pd.concat(vars).groupby(level=0,sort=False).first().reindex(genes)
    return sparse.vstack(matrices,format="csr"),pd.concat(observations,ignore_index=True),var


def deduplicate_exact_cells(counts,obs):
    """Only a documented biological equivalence key can identify duplicate cells."""
    import numpy as np
    if "cell_equivalence_key" not in obs:return counts,obs,[]
    keep=np.ones(len(obs),dtype=bool);seen={};duplicates=[]
    for i,value in enumerate(obs.cell_equivalence_key.fillna("").astype(str)):
        if not value:continue
        if value not in seen:seen[value]=i;continue
        previous=seen[value]
        if (counts.getrow(previous)!=counts.getrow(i)).nnz:
            raise ValueError(f"equivalent cell key has conflicting count versions: {value}")
        keep[i]=False
        duplicates.append({"cell_equivalence_key":value,"retained_source_id":str(obs.iloc[previous].get("dataset","")),
            "duplicate_source_id":str(obs.iloc[i].get("dataset","")),"duplicate_source_cell_id":str(obs.iloc[i].get("source_cell_id",""))})
    return counts[keep],obs.loc[keep].reset_index(drop=True),duplicates


def load_library_parts(members,source_cache,reference):
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from source_readers import read_h5ad_rows
    from gene_harmonization import harmonize_counts
    pieces=[];mappings=[]
    for source_id,positions in members:
        spec,obs,var=source_cache[source_id]
        selected=obs.iloc[positions].copy()
        rows=selected.source_row.to_numpy(dtype=np.int64)
        blocks=[read_h5ad_rows(spec["path"],spec["matrix_key"],rows[start:start+4096]) for start in range(0,len(rows),4096)]
        counts=sparse.vstack(blocks,format="csr")
        cache_key=(source_id,id(var),id(reference))
        if cache_key not in _GENE_ALIGN_CACHE:
            _,standard_var,mapping=harmonize_counts(sparse.csr_matrix((0,len(var)),dtype=np.int64),var,source_id,reference)
            positions={str(gene):i for i,gene in enumerate(standard_var.index)}
            codes=np.array([positions[str(g)] for g in mapping.canonical_gene_id],dtype=np.int64)
            projection=sparse.csr_matrix((np.ones(len(var),dtype=np.int64),(np.arange(len(var)),codes)),shape=(len(var),len(standard_var)))
            # Keep original objects alive: a recycled Python id must never reuse
            # a different library's feature alignment. Bound cached metadata.
            _GENE_ALIGN_CACHE[cache_key]=(var,reference,standard_var,mapping,projection)
            while len(_GENE_ALIGN_CACHE)>32:_GENE_ALIGN_CACHE.popitem(last=False)
        _GENE_ALIGN_CACHE.move_to_end(cache_key)
        _,_,standard_var,mapping,projection=_GENE_ALIGN_CACHE[cache_key]
        before=int(counts.data.sum(dtype=np.int64))
        counts=(counts@projection).tocsr();counts.sum_duplicates();counts.eliminate_zeros()
        if int(counts.data.sum(dtype=np.int64))!=before:raise RuntimeError("gene alignment changed count mass")
        selected["dataset"]=source_id
        pieces.append((counts,selected,standard_var));mappings.append(mapping)
    counts,obs,var=align_matrices(pieces)
    counts,obs,duplicates=deduplicate_exact_cells(counts,obs)
    return counts,obs,var,pd.concat(mappings,ignore_index=True),duplicates


def process_library(library_id,members,source_cache,reference,output,config,scorer=None):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from common_qc import run_common_qc
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summary_path=output/"summary.json"
    source_stats={source_id:{"path":source_cache[source_id][0]["path"],
        "bytes":Path(source_cache[source_id][0]["path"]).stat().st_size,
        "mtime_ns":Path(source_cache[source_id][0]["path"]).stat().st_mtime_ns,
        "matrix_key":source_cache[source_id][0]["matrix_key"]} for source_id,_ in members}
    if summary_path.exists():
        saved=json.loads(summary_path.read_text())
        if saved.get("source_stats")!=source_stats or saved.get("criteria")!=dataclasses.asdict(config):
            raise ValueError("refusing to reuse QC with changed sources or criteria")
        if saved.get("status")=="passed" and not (output/"singlets.h5ad").is_file():
            raise ValueError("QC summary exists but its singlet shard is missing")
        return saved
    counts,obs,var,mapping,duplicates=load_library_parts(members,source_cache,reference)
    if counts.shape[0]!=len(obs):raise RuntimeError("cell/count row mismatch")
    qc=run_common_qc(counts,var.mito.to_numpy(dtype=bool),library_id=library_id,config=config,scorer=scorer)
    audit=pd.concat([obs.reset_index(drop=True),qc.cells.reset_index(drop=True)],axis=1)
    audit.to_csv(output/"all_cell_qc.tsv.gz",sep="\t",index=False)
    mapping.to_csv(output/"gene_mapping.tsv.gz",sep="\t",index=False)
    if duplicates:pd.DataFrame(duplicates).to_csv(output/"duplicate_cells.tsv",sep="\t",index=False)
    if qc.keep.any():
        kept=obs.loc[qc.keep].copy().reset_index(drop=True)
        aliases={"n_umi":"qc_n_counts","n_genes":"qc_n_genes","pct_mito":"qc_pct_mito",
            "mito_qc_applied":"qc_mito_evaluated","doublet_score":"qc_doublet_score","qc_pass":"qc_pass"}
        for source,target in aliases.items():kept[target]=qc.cells.loc[qc.keep,source].to_numpy()
        if "cell_id" in kept:
            ids=kept.pop("cell_id").astype(str)
        else:
            ids=kept.dataset.astype(str)+"::"+kept.source_row.astype(str)
        kept.index=pd.Index(ids,name="cell_id")
        if not kept.index.is_unique:raise ValueError("duplicate master cell IDs within a capture library")
        for col in kept:
            if kept[col].dtype==object or pd.api.types.is_string_dtype(kept[col].dtype):
                kept[col]=pd.Categorical(kept[col].fillna("").astype(str).to_numpy(dtype=object))
        matrix=counts[qc.keep].tocsr()
        if matrix.data.size and matrix.data.max()>np.iinfo(np.int32).max:
            raise OverflowError("a count exceeds the planned int32 master format")
        matrix=matrix.astype(np.int32)
        result=ad.AnnData(matrix,obs=kept,var=var)
        result.uns["integration_source"]={"library_id":str(library_id),"source_paths":[v["path"] for v in source_stats.values()],
            "criteria":dataclasses.asdict(config),"counts_unchanged_except_gene_ID_aggregation":True}
        temp=output/"singlets.partial.h5ad"
        result.write_h5ad(temp,compression="lzf")
        os.replace(temp,output/"singlets.h5ad")
    summary={**qc.summary,"source_stats":source_stats,"deduplicated_cells":len(duplicates),
        "source_rows":{source_id:len(positions) for source_id,positions in members},
        "output_shard":str(output/"singlets.h5ad") if qc.keep.any() else None,
        "completed_UTC":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(summary_path,summary)
    return summary


def main():
    import numpy as np
    import pandas as pd
    from common_qc import QCConfig
    from frozen_gene_reference import load_frozen_reference
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",default=str(ROOT/"manifests/h5ad_sources_20261126.json"))
    p.add_argument("--source-ids",nargs="*")
    p.add_argument("--max-libraries",type=int)
    p.add_argument("--output-root",default=str(ROOT/"processed/libraries"))
    p.add_argument("--status",default=str(ROOT/"reports/h5ad_qc_status_20261126.json"))
    args=p.parse_args()
    config=QCConfig();started=time.perf_counter()
    raw=json.loads(Path(args.manifest).read_text())
    specs=raw["sources"] if isinstance(raw,dict) else raw
    source_cache={};units={};blocked=[]
    state={"status":"preparing_metadata","pid":os.getpid(),"started_UTC":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "completed_libraries":0,"kept_cells":0,"input_cells":0,"failed_libraries":0,"criteria":dataclasses.asdict(config)}
    write_json(args.status,state)
    for spec in specs:
        sid=spec.get("source_id",spec.get("id"))
        if args.source_ids and sid not in args.source_ids:continue
        if str(spec.get("status","")).startswith(("excluded","blocked")):
            blocked.append({"source_id":sid,"reason":spec.get("status")});continue
        if spec.get("capture_identity_verified") is False:
            blocked.append({"source_id":sid,"reason":"capture_library_requires_metadata_confirmation"});continue
        state.update(current_source=sid,elapsed_seconds=time.perf_counter()-started)
        write_json(args.status,state)
        try:
            obs,var=load_cached_source_metadata(spec)
        except Exception as exc:
            blocked.append({"source_id":sid,"reason":"source_metadata_processing_error","error":f"{type(exc).__name__}: {exc}"})
            write_json(ROOT/"reports/metadata_errors"/f"{safe_key(sid)}.json",{"source_id":sid,"traceback":traceback.format_exc()})
            state["blocked_sources"]=blocked;write_json(args.status,state)
            continue
        aliases={"study_id":"study","donor_mapping_status":"donor_link_status","cell_type_original":"cell_type"}
        for target,source in aliases.items():
            if target not in obs:obs[target]=obs[source] if source in obs else ""
        if "label_known" not in obs:
            obs["label_known"]=~obs.get("diagnosis_missing",obs.diagnosis_original.fillna("").eq(""))
        source_cache[sid]=(spec,obs,var)
        available=obs.library_id.notna()&obs.library_id.astype(str).ne("")
        if "capture_identity_verified" in obs:
            available&=obs.capture_identity_verified.fillna(False).astype(bool)
        if (~available).any():blocked.append({"source_id":sid,"reason":"capture_library_unresolved","cells":int((~available).sum())})
        eligible_positions=np.flatnonzero(available.to_numpy())
        for library,positions in obs.iloc[eligible_positions].groupby("library_id",sort=False,observed=True).indices.items():
            original=eligible_positions[positions]
            units.setdefault(str(library),[]).append((sid,original))
    reference=load_frozen_reference()
    state.update(status="running",planned_libraries=len(units),blocked_sources=blocked)
    write_json(args.status,state)
    summaries=[]
    for number,(library,members) in enumerate(units.items(),1):
        if args.max_libraries and number>args.max_libraries:break
        state.update(current_library=library,elapsed_seconds=time.perf_counter()-started)
        write_json(args.status,state)
        directory=Path(args.output_root)/safe_key(library)
        try:
            summary=process_library(library,members,source_cache,reference,directory,config)
        except Exception as exc:
            summary={"library_id":library,"status":"blocked_processing_error","error":f"{type(exc).__name__}: {exc}"}
            write_json(directory/"processing_error.json",{**summary,"traceback":traceback.format_exc()})
        summaries.append(summary)
        state["completed_libraries"]=number
        state["kept_cells"]+=int(summary.get("kept_cells",0));state["input_cells"]+=int(summary.get("input_cells",0))
        state["failed_libraries"]+=int(summary["status"]!="passed")
        state.update(last_library=summary,elapsed_seconds=time.perf_counter()-started)
        write_json(args.status,state);print(json.dumps({"library":library,"status":summary["status"],"kept":summary.get("kept_cells"),"completed":number,"planned":len(units)},ensure_ascii=False),flush=True)
    pd.DataFrame(summaries).to_csv(Path(args.status).with_suffix(".libraries.tsv"),sep="\t",index=False)
    state.update(status="complete" if not any(s["status"].startswith("blocked") for s in summaries) and not blocked else "finished_with_unresolved_sources",
        elapsed_seconds=time.perf_counter()-started)
    if args.max_libraries and len(units)>args.max_libraries:state["status"]="pilot_limit_completed"
    write_json(args.status,state)


if __name__=="__main__":main()
