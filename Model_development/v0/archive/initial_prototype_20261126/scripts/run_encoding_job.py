#!/usr/bin/env python3
"""One offline GPU0 inference job, with explicit state and no parameter training."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"src"))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0":
        raise RuntimeError("this approved job must see physical GPU0 only")
    import torch
    from biobert_graph_contrastive.priors import load_node_tsv,encode_descriptions,save_feature_cache,load_feature_cache
    from biobert_graph_contrastive.pipeline import file_sha,write_json
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.5,device=0)
    output=HERE/"assets/biobert_gene_features_30031.npz"
    status_path=HERE/"reports/biobert_encoding_status_20261126.json"
    nodes=HERE/"assets/mapkg_20261126/nodes.tsv"
    model=HERE/"assets/biobert_base_cased_v1_2"
    genes,texts=load_node_tsv(nodes)
    if len(genes)!=30031:raise ValueError("approved gene universe changed")
    if output.exists():
        cached,_,metadata=load_feature_cache(output)
        if cached!=genes or metadata.get("node_table_sha256")!=file_sha(nodes) or metadata.get("do_lower_case") is not False:
            raise ValueError("existing feature cache does not match the approved cased run")
        print(json.dumps({"status":"already_complete","genes":len(genes)}),flush=True)
        return
    state={"stage":"frozen_BioBERT_inference","status":"running","physical_gpu":0,
        "logical_device":"cuda:0","total_genes":len(genes),"completed_genes":0,
        "do_lower_case":False,"batch_size":16,"max_length":256,
        "model_training":False,"patient_expression_used":False,
        "pid":os.getpid(),"started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
    started=time.perf_counter()
    def progress(completed,total):
        if completed==total or completed%256==0:
            state.update(completed_genes=completed,elapsed_seconds=time.perf_counter()-started)
            write_json(status_path,state)
            print(json.dumps({"completed_genes":completed,"total_genes":total,"elapsed_seconds":state["elapsed_seconds"]}),flush=True)
    write_json(status_path,state)
    try:
        values,metadata=encode_descriptions(genes,texts,str(model),revision="67c9c25b46986521ca33df05d8540da1210b3256",
            batch_size=16,max_length=256,device="cuda:0",local_files_only=True,do_lower_case=False,progress=progress)
        metadata.update(node_table=str(nodes),node_table_sha256=file_sha(nodes),physical_gpu=0,
            model_asset_provenance=json.loads((model/"asset_manifest.json").read_text()),
            model_asset_manifest_sha256=file_sha(model/"asset_manifest.json"))
        save_feature_cache(output,genes,values,metadata)
        reloaded_ids,reloaded,_=load_feature_cache(output)
        if reloaded_ids!=genes or reloaded.shape!=(30031,768):raise RuntimeError("saved feature validation failed")
        state.update(status="complete",completed_genes=len(genes),feature_cache=str(output),
            feature_cache_sha256=file_sha(output),elapsed_seconds=time.perf_counter()-started,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0))
        write_json(status_path,state)
        print(json.dumps(state),flush=True)
    except BaseException as error:
        state.update(status="failed",error=str(error),elapsed_seconds=time.perf_counter()-started)
        write_json(status_path,state)
        raise


if __name__=="__main__":main()
