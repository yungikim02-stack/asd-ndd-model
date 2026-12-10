#!/usr/bin/env python3
"""User-approved 1,000-update first GNN job; no disease training."""
from pathlib import Path
import csv
import datetime
import fcntl
import json
import os
import sys
import time

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"src"))


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0":
        raise RuntimeError("this approved job must see physical GPU0 only")
    import numpy as np
    import torch
    from biobert_graph_contrastive.pipeline import pretrain_prior,load_prior,file_sha
    from biobert_graph_contrastive.priors import load_feature_cache

    reports=HERE/"reports";reports.mkdir(exist_ok=True)
    lock=(reports/"first_encoder_pretraining_20261126.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    features=HERE/"assets/biobert_gene_features_30031.npz"
    edges=HERE/"assets/mapkg_20261126/edges.tsv"
    nodes=HERE/"assets/mapkg_20261126/nodes.tsv"
    output=HERE/"results/first_encoder_1000_20261126"
    status_path=reports/"first_encoder_pretraining_status_20261126.json"
    state={"stage":"first_GNN_pretraining","status":"initializing",
        "physical_gpu":0,"logical_device":"cuda:0","pid":os.getpid(),
        "started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "target_updates":1000,"completed_updates":0,"patient_expression_used":False,
        "diagnosis_labels_used":False,"BioBERT_updated":False,"output":str(output)}
    started=time.perf_counter()
    def save_status():
        state["elapsed_seconds"]=time.perf_counter()-started
        temp=status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        os.replace(temp,status_path)
    save_status()
    try:
        if output.exists():raise FileExistsError(f"refusing to overwrite {output}")
        genes,_,metadata=load_feature_cache(features)
        if len(genes)!=30031 or metadata.get("do_lower_case") is not False:
            raise ValueError("approved cased BioBERT cache changed")
        if metadata.get("node_table_sha256")!=file_sha(nodes):
            raise ValueError("node table changed since approved encoding")
        encoded=json.loads((reports/"biobert_encoding_status_20261126.json").read_text())
        if encoded.get("status")!="complete" or encoded.get("feature_cache_sha256")!=file_sha(features):
            raise ValueError("completed BioBERT cache hash does not match")
        state["source_hashes"]={"features":file_sha(features),"edges":file_sha(edges),
            "nodes":file_sha(nodes),"runner":file_sha(__file__),
            **{name:file_sha(HERE/"src/biobert_graph_contrastive"/name) for name in ["model.py","graph.py","pipeline.py","priors.py"]}}
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.5,device=0)
        state.update(status="running",gpu_name=torch.cuda.get_device_name(0))
        save_status()
        live=reports/"first_encoder_training_live_20261126.tsv"
        with live.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["update","loss","relation_loss","description_loss"],delimiter="\t")
            writer.writeheader();stream.flush()
            def progress(step,record):
                writer.writerow(record)
                if step==1 or step%10==0 or step==1000:
                    stream.flush()
                    state.update(completed_updates=step,latest_losses=record,
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0))
                    save_status()
                    print(json.dumps({"update":step,**record,"elapsed_seconds":state["elapsed_seconds"]}),flush=True)
            checkpoint=pretrain_prior(features,edges,output,steps=1000,hidden_dim=128,layers=2,
                dropout=.1,learning_rate=1e-3,mask_fraction=.2,relation_weight=1.,
                description_weight=1.,seed=20261126,device="cuda:0",progress=progress)
        state.update(status="validating",completed_updates=1000);save_status()
        prior,restored,ckpt=load_prior(checkpoint)
        vectors=np.load(output/"gene_embeddings.npy",allow_pickle=False)
        if restored!=genes or vectors.shape!=(30031,128) or not np.isfinite(vectors).all():
            raise RuntimeError("saved first encoder gene embeddings failed validation")
        np.testing.assert_allclose(vectors,prior().numpy(),rtol=0,atol=0)
        if ckpt["updates"]!=1000 or any(p.requires_grad for p in prior.parameters()):
            raise RuntimeError("frozen checkpoint validation failed")
        state.update(status="complete",checkpoint=str(checkpoint),
            checkpoint_sha256=file_sha(checkpoint),
            gene_embeddings_sha256=file_sha(output/"gene_embeddings.npy"),
            gene_embedding_shape=list(vectors.shape),frozen_export_verified=True,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0))
        save_status();print(json.dumps(state),flush=True)
    except BaseException as error:
        state.update(status="failed",error=str(error));save_status()
        raise


if __name__=="__main__":main()
