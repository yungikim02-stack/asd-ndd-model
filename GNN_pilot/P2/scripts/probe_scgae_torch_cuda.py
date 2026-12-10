#!/usr/bin/env python3
"""Two-step, full-cohort exact-Spektral port probe; run via bounded GPU wrapper."""
from pathlib import Path
import argparse
import copy
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P2/src")]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]=str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    import numpy as np
    import tensorflow as tf
    # TensorFlow only creates the native initial weights on CPU. It must never
    # initialize either visible physical GPU in this Torch-only GPU probe.
    tf.config.set_visible_devices([],"GPU")
    import torch
    from torch import nn
    from asd_ndd.gnn_benchmark.execution import load_execution_data
    from asd_ndd.gnn_benchmark.scgae_torch import ScGAETorchEncoder,canonical_sparse_edges
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    from gnn_p2.runtime import TensorFlowEncoder
    from gnn_p2.training import split_sampler,torch_common_loss
    torch.set_num_threads(args.threads)
    tf.keras.utils.set_random_seed(20261111)
    torch.manual_seed(20261111)
    data=load_execution_data(args.prepared)
    native=TensorFlowEncoder(data)
    port=ScGAETorchEncoder.from_tensorflow(native.encoder)
    prototype=copy.deepcopy(port).cpu()
    port=port.to("cuda:0")
    head=nn.Linear(port.output_dim,1).to("cuda:0")
    optimizer=torch.optim.AdamW(list(port.parameters())+list(head.parameters()),lr=1e-4,weight_decay=1e-4,eps=1e-8)
    rows=np.stack([c["indices"] for c in data["contexts"]])
    valid=torch.tensor(np.stack([c["valid_mask"] for c in data["contexts"]]).reshape(-1),device="cuda:0")
    order=torch.tensor(np.argsort(rows.reshape(-1)[valid.cpu().numpy()]),device="cuda:0")
    edges=np.concatenate([c["edge_index"]+i*rows.shape[1] for i,c in enumerate(data["contexts"])],axis=1)
    edges=canonical_sparse_edges(torch.tensor(edges,device="cuda:0"),rows.size)
    x=torch.tensor(np.asarray(data["x"])[rows].reshape(-1,data["x"].shape[1]).copy(),device="cuda:0")
    _,_,_,y,_,_,sample=split_sampler(data,data["splits"][0]["id"],20261111,8)
    y=torch.tensor(y,device="cuda:0")
    def full(model):
        return model(x,edges,canonical=True)[valid][order]
    times=[];losses=[]
    for _ in range(2):
        bags=torch.tensor(np.stack([np.stack(row) for row in sample()]),device="cuda:0")
        optimizer.zero_grad(set_to_none=True);port.train()
        torch.cuda.synchronize();start=time.monotonic()
        z=full(port)
        loss=torch_common_loss(head(z[bags].mean(2)).squeeze(-1),y)[0]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(port.parameters())+list(head.parameters()),5.)
        optimizer.step();torch.cuda.synchronize()
        times.append(time.monotonic()-start);losses.append(float(loss.detach()))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    port.eval()
    torch.cuda.synchronize();start=time.monotonic()
    with torch.no_grad():baseline=full(port).cpu().numpy()
    torch.cuda.synchronize();inference_seconds=time.monotonic()-start
    torch.save({"encoder":port.state_dict(),"head":head.state_dict()},out/"probe_checkpoint.pt")
    restored=prototype.to("cuda:0")
    restored.load_state_dict(torch.load(out/"probe_checkpoint.pt",map_location="cuda:0")["encoder"])
    restored.eval()
    with torch.no_grad():reloaded=full(restored).cpu().numpy()
    checks=[]
    for block in [0,len(data["contexts"])-1]:
        context=data["contexts"][block]
        local_x=torch.tensor(np.asarray(data["x"])[context["indices"]].copy(),device="cuda:0")
        local_edge=torch.tensor(context["edge_index"],device="cuda:0")
        with torch.no_grad():local=restored(local_x,local_edge).cpu().numpy()
        for position in np.flatnonzero(context["valid_mask"])[:3]:
            q=int(context["indices"][position])
            checks.append({"query_index":q,"context":block,"max_abs_error":float(np.max(np.abs(local[position]-baseline[q]))),
                           "passed":bool(np.allclose(local[position],baseline[q],atol=2e-5,rtol=2e-4))})
    # Synchronous post-backward observation complements the dispatcher's polling
    # because a complete warm GPU update is shorter than one polling interval.
    memory_rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
    own_mib=sum(int(line.split(",")[1].strip()) for line in memory_rows.splitlines() if line.split(",")[0].strip()==str(os.getpid()))
    if own_mib>2048:raise RuntimeError("This process exceeded its 2048MiB memory budget.")
    result={"status":"passed" if np.allclose(baseline,reloaded,atol=2e-5,rtol=2e-4) and all(c["passed"] for c in checks) else "failed",
            "dataset":data["manifest"]["dataset"],"cells":len(data["x"]),"context_nodes":int(rows.size),
            "native_weight_initialization":"actual TensorFlow Spektral0.6 CPU encoder, parameter-layout-preserving copy",
            "torch_model":"exact native sparse equations; no PyG GATConv","updates":2,"losses":losses,
            "seconds_per_update":times,"full_inference_seconds":inference_seconds,
            "checkpoint_reload_max_abs_error":float(np.max(np.abs(baseline-reloaded))),"local_frozen_noop_checks":checks,
            "allocator_fraction":.05,"own_GPU_memory_guard":"Common/scripts/94_run_gnn_gpu.py <=2048MiB",
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "own_NVML_mib_after_full_backward":own_mib,
            "port_source_sha256":sha256_file(ROOT/"Common/src/asd_ndd/gnn_benchmark/scgae_torch.py"),
            "production_sources_modified":False,"optimizer":"PyTorch AdamW eps1e-8; not a TF optimizer trajectory reproduction"}
    write_json(out/"gpu_probe.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if result["status"]!="passed":raise RuntimeError("Exact scGAE port CUDA replay check failed.")


if __name__=="__main__":main()
