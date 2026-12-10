#!/usr/bin/env python3
"""Compare official optimizer/clip/scheduler source and saved CGC input replay."""
from pathlib import Path
import argparse
import ast
import json
import math
import os
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P1/src")]


def oracle(out):
    import torch
    from gnn_p1 import cgc_native_optimizer as backend
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    folder=ROOT/"Common/provenance/p1_native_contract_audit_20261111/source_snapshots"
    adam_file=folder/"unicore_0_0_1_adam.py"
    adam=next(n for n in ast.parse(adam_file.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="Adam")
    ns={"torch":torch,"math":math};exec(compile(ast.Module(body=[adam],type_ignores=[]),str(adam_file),"exec"),ns)
    NativeAdam=ns["Adam"]
    clip_file=folder/"unicore_0_0_1_utils.py"
    functions=[n for n in ast.parse(clip_file.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in {"clip_grad_norm_","multi_tensor_total_norm"}]
    clip_ns={"torch":torch,"HAS_MULTI_TENSOR":False}
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(clip_file),"exec"),clip_ns)
    native_clip=clip_ns["clip_grad_norm_"]
    sched_file=folder/"unicore_0_0_1_exponential_decay_schedule.py"
    scheduler=next(n for n in ast.parse(sched_file.read_text()).body if isinstance(n,ast.ClassDef))
    scheduler.decorator_list=[]
    class Base:
        def __init__(self,args,optimizer,total):self.optimizer=optimizer
    sched_ns={"UnicoreLRScheduler":Base}
    exec(compile(ast.Module(body=[scheduler],type_ignores=[]),str(sched_file),"exec"),sched_ns)
    NativeScheduler=sched_ns["ExponentialDecayLRSchedule"]
    class Adapter:
        def __init__(self,opt):self.opt=opt
        def set_lr(self,value):
            for group in self.opt.param_groups:group["lr"]=value
        def get_lr(self):return self.opt.param_groups[0]["lr"]
    a=[torch.nn.Parameter(torch.tensor([[1.,-.5],[2.,-.125]])),torch.nn.Parameter(torch.tensor([.1,-.9,3.]))]
    b=[torch.nn.Parameter(v.detach().clone()) for v in a]
    reference=NativeAdam(a,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    port=backend.OfficialScheduledAdam(b,lr=1e-3,weight_decay=0.)
    scheduler=NativeScheduler(SimpleNamespace(lr=[1e-4],warmup_updates=500,decay_ratio=.95,decay_steps=300,stair_decay=True),Adapter(reference),3000)
    scheduler.step_update(0)
    scalar_errors=[];state_errors=[];clip_errors=[];rows=[];first_unchanged=False
    initial=[v.detach().clone() for v in a]
    for step in range(1,3001):
        for i,(x,y) in enumerate(zip(a,b)):
            gradient=torch.arange(1,x.numel()+1,dtype=torch.float32).reshape(x.shape)*(1e-9 if step%7==0 else (step%5+1)*.3)
            if step%2:gradient=-gradient
            x.grad=gradient.clone();y.grad=gradient.clone()
        expected_norm=native_clip(a,1.)
        lr_used=reference.param_groups[0]["lr"]
        reference.step();scheduler.step_update(step)
        port.step()
        scalar_errors.append(abs(reference.param_groups[0]["lr"]-backend.official_lr(step)))
        clip_errors.append(float(abs(expected_norm-port.last_grad_norm)))
        for x,y in zip(a,b):
            state_errors.append(float((x-y).abs().max()))
            for key in ["exp_avg","exp_avg_sq"]:
                state_errors.append(float((reference.state[x][key]-port.state[y][key]).abs().max()))
            if reference.state[x]["step"]!=port.state[y]["step"]:raise ValueError("Native Adam per-parameter step mismatch.")
        if step==1:first_unchanged=all(torch.equal(x,v) for x,v in zip(a,initial))
        if step in [1,2,499,500,501,502,600,601,3000]:
            rows.append({"optimizer_step_call":step,"learning_rate_used":lr_used,"learning_rate_after_update":reference.param_groups[0]["lr"]})
    result={"status":"passed" if max(state_errors)==0 and max(clip_errors)==0 and max(scalar_errors)==0 and first_unchanged else "failed",
            "reference":"unaltered Uni-Core0.0.1 source methods/classes loaded by AST, CPU FP32 non-fused path",
            "actual_model_training_performed":False,"toy_optimizer_step_calls":3000,"nonzero_lr_steps":port.nonzero_lr_steps,
            "first_zero_lr_step_leaves_parameters_unchanged":first_unchanged,
            "parameter_and_Adam_state_max_abs_error":max(state_errors),"gradient_clip_norm_max_abs_error":max(clip_errors),
            "scheduler_scalar_max_abs_error":max(scalar_errors),"schedule_boundary_samples":rows,
            "source_sha256":{str(p.relative_to(ROOT)):sha256_file(p) for p in [adam_file,clip_file,sched_file,Path(backend.__file__)]}}
    write_json(out,result);return result


def saved_run(run,prepared,out):
    import numpy as np
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    from gnn_p1.cgc_native_optimizer import load_runtime,BACKEND
    runtime=load_runtime(run,prepared,"cpu")
    stored=np.load(run/"embedding.npy")
    replay=runtime.encode_all()
    queries=[]
    for _,part in runtime.data["obs"].groupby("cell_type",sort=True):queries.extend(part.index.to_numpy()[:2].tolist())
    queries.append(int(runtime.contexts[-1]["indices"][0]))
    rows=[]
    for q in sorted(set(map(int,queries))):
        count=runtime.data["counts"].getrow(q)
        actual=runtime.reencode(q,count,"library_fixed")
        rows.append({"query_index":q,"max_abs_error":float(np.max(np.abs(actual-stored[q]))),
                     "passed":bool(np.allclose(actual,stored[q],atol=2e-5,rtol=2e-4))})
    meta=json.loads((run/"manifest.json").read_text())
    result={"status":"passed" if np.allclose(replay,stored,atol=2e-5,rtol=2e-4) and all(r["passed"] for r in rows) else "failed",
            "run":str(run),"dataset":runtime.data["manifest"]["dataset"],"independent_process_reload":True,
            "full_cohort_embedding_shape":list(stored.shape),"full_replay_max_abs_error":float(np.max(np.abs(replay-stored))),
            "forced_original_count_checks":rows,"optimizer_backend":meta["optimizer_backend"],
            "optimizer_execution":runtime.extra["optimizer_execution"],"native_loss_input_readout_changed":False,
            "model_training_updates_during_validation":0,"GPU_used":False}
    if meta["optimizer_backend"]!=BACKEND:result["status"]="failed"
    write_json(out,result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle",action="store_true")
    parser.add_argument("--run")
    parser.add_argument("--prepared")
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["OMP_NUM_THREADS"]="2"
    import torch
    torch.set_num_threads(2)
    result=oracle(args.out) if args.oracle else saved_run(Path(args.run),Path(args.prepared),args.out)
    print(json.dumps(result,indent=2),flush=True)
    if result["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
