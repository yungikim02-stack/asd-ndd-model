"""CGCompass cellClus optimizer correction, keeping the P1 trainer unchanged.

Adam equations and clipping follow Uni-Core tag0.0.1 (MIT, DP Technology and
Facebook). The official preset is selected from source, without score tuning.
This module does not alter the gene input, mask recipe, model, loss or readout.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch

from asd_ndd.gnn_benchmark.data import write_json,sha256_file
from . import training as native

BACKEND="cgc_official_optimizer_v1"
_BASE_RUNTIME=native.NativeRuntime
_ACTIVE_OPTIMIZER=None
_ACTIVE_OUT=None


def official_lr(num_updates):
    """The original scheduler value AFTER num_updates completed updates."""
    if num_updates<=500:return (num_updates/float(500))*1e-4
    return 1e-4*(.95**int(num_updates//300))


@torch.no_grad()
def official_clip_grad_norm(params,max_norm=1.):
    """Uni-Core0.0.1 non-fused FP32 global norm and epsilon1e-6 coefficient."""
    params=list(params)
    grads=[p.grad.detach() for p in params if p.grad is not None]
    if not grads:return params[0].new_tensor(0.) if params else torch.tensor(0.)
    if len(grads)==1:
        total=torch.norm(grads[0],p=2,dtype=torch.float32)
    else:
        total=torch.norm(torch.stack([torch.norm(g,p=2,dtype=torch.float32) for g in grads]),p=2,dtype=torch.float32)
    if max_norm>0:
        coefficient=(float(max_norm)/(total+1e-6)).clamp_(max=1)
        for g in grads:g.mul_(coefficient)
    return total


class UniCoreAdamPort(torch.optim.Optimizer):
    """Non-fused Uni-Core0.0.1 Adam, including its uncorrected-v epsilon."""
    def __init__(self,params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=0.,amsgrad=False):
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay,amsgrad=amsgrad))

    def step(self,closure=None):
        loss=closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:continue
                grad=p.grad.data
                if grad.dtype in {torch.float16,torch.bfloat16}:grad=grad.float()
                if grad.is_sparse:raise RuntimeError("Native Adam does not support sparse gradients.")
                p_data=p.data.float() if p.data.dtype in {torch.float16,torch.bfloat16} else p.data
                state=self.state[p]
                if not state:
                    state["step"]=0
                    state["exp_avg"]=torch.zeros_like(p_data)
                    state["exp_avg_sq"]=torch.zeros_like(p_data)
                    if group["amsgrad"]:state["max_exp_avg_sq"]=torch.zeros_like(p_data)
                else:
                    state["exp_avg"]=state["exp_avg"].to(p_data)
                    state["exp_avg_sq"]=state["exp_avg_sq"].to(p_data)
                    if group["amsgrad"]:state["max_exp_avg_sq"]=state["max_exp_avg_sq"].to(p_data)
                first,second=state["exp_avg"],state["exp_avg_sq"]
                beta1,beta2=group["betas"]
                state["step"]+=1
                first.mul_(beta1).add_(grad,alpha=1-beta1)
                second.mul_(beta2).addcmul_(grad,grad,value=1-beta2)
                if group["amsgrad"]:
                    torch.max(state["max_exp_avg_sq"],second,out=state["max_exp_avg_sq"])
                    denominator=state["max_exp_avg_sq"].sqrt().add_(group["eps"])
                else:
                    denominator=second.sqrt().add_(group["eps"])
                scale=group["lr"]*math.sqrt(1-beta2**state["step"])/(1-beta1**state["step"])
                if group["weight_decay"]!=0:
                    p_data.add_(p_data,alpha=-group["weight_decay"]*group["lr"])
                p_data.addcdiv_(first,denominator,value=-scale)
                if p.data.dtype in {torch.float16,torch.bfloat16}:p.data.copy_(p_data)
        return loss


class OfficialScheduledAdam(UniCoreAdamPort):
    def __init__(self,params,**ignored_generic_arguments):
        global _ACTIVE_OPTIMIZER
        super().__init__(params,lr=official_lr(0),betas=(.9,.999),eps=1e-8,weight_decay=0.)
        self.completed_updates=0
        self.nonzero_lr_steps=0
        self.last_lr_used=0.
        self.last_grad_norm=None
        self.original_generic_arguments=ignored_generic_arguments
        _ACTIVE_OPTIMIZER=self

    def step(self,closure=None):
        params=[p for group in self.param_groups for p in group["params"]]
        self.last_grad_norm=official_clip_grad_norm(params,1.)
        if not torch.isfinite(self.last_grad_norm):raise FloatingPointError("Nonfinite native CGC gradient norm.")
        self.last_lr_used=float(self.param_groups[0]["lr"])
        result=super().step(closure)
        self.completed_updates+=1
        self.nonzero_lr_steps+=int(self.last_lr_used!=0.)
        for group in self.param_groups:group["lr"]=official_lr(self.completed_updates)
        return result


def optimizer_contract():
    return {"optimizer_backend":BACKEND,"optimizer":"Uni-Core0.0.1 non-fused Adam equations in FP32",
            "base_learning_rate":1e-4,"betas":[.9,.999],"eps":1e-8,"weight_decay":0.,
            "epsilon_placement":"sqrt(uncorrected_v)+eps; bias-corrected step size",
            "clip_global_grad_norm":1.,"clip_coefficient_epsilon":1e-6,
            "warmup_updates":500,"decay_ratio":.95,"decay_steps":300,"stair_decay":True,
            "scheduler_order":"initialize scheduler(0); Adam.step(); increment completed count; scheduler(count)",
            "stair_exponent":"floor(total completed updates/300), after warmup",
            "first_optimizer_step_learning_rate":0.,"total_budget_includes_first_zero_lr_step":True,
            "selection":"official cellClus.sh/Uni-Core0.0.1 source preset; no performance-based hyperparameter choice",
            "reference_preset":"GNN_pilot/assets/source/CGCompass/exps/cellClus.sh",
            "native_trainer_sha256":sha256_file(Path(native.__file__)),
            "optimizer_backend_source_sha256":sha256_file(Path(__file__)),
            "model_input_mask_loss_readout_changed":False}


class OptimizerNativeRuntime(_BASE_RUNTIME):
    def __init__(self,prepared,model,seed,device="cpu",config=None):
        if model!="cgc":raise ValueError("This backend only supports P1 CGCompass.")
        super().__init__(prepared,model,seed,device,config)
        self.extra["optimizer_backend"]=BACKEND
        self.extra["optimizer_contract"]=optimizer_contract()

    def save(self,out,updates):
        optimizer=_ACTIVE_OPTIMIZER
        if optimizer is None or optimizer.completed_updates!=updates:
            raise ValueError("Official optimizer update count differs from the requested budget.")
        self.extra["optimizer_execution"]={"optimizer_step_calls":optimizer.completed_updates,
            "nonzero_lr_steps":optimizer.nonzero_lr_steps,"last_lr_used":optimizer.last_lr_used,
            "lr_after_last_update":float(optimizer.param_groups[0]["lr"]),
            "last_preclip_gradient_norm":float(optimizer.last_grad_norm),
            "generic_loop_arguments_overridden_by_official_preset":optimizer.original_generic_arguments}
        super().save(out,updates)


@contextmanager
def _dispatch():
    global _ACTIVE_OPTIMIZER
    old_runtime=native.NativeRuntime;old_adam=torch.optim.Adam;old_progress=native.Progress.update
    _ACTIVE_OPTIMIZER=None
    def progress(self,step,stage,loss,components=None,state="running"):
        optimizer=_ACTIVE_OPTIMIZER
        if optimizer is not None and (step%25==0 or state!="running"):
            components={**(components or {}),"learning_rate_used":optimizer.last_lr_used,
                        "learning_rate_next":float(optimizer.param_groups[0]["lr"]),
                        "preclip_gradient_norm":float(optimizer.last_grad_norm) if optimizer.last_grad_norm is not None else None}
        return old_progress(self,step,stage,loss,components,state)
    native.NativeRuntime=OptimizerNativeRuntime
    torch.optim.Adam=OfficialScheduledAdam
    native.Progress.update=progress
    try:yield
    finally:
        native.NativeRuntime=old_runtime;torch.optim.Adam=old_adam;native.Progress.update=old_progress


def run(prepared,model,seed,updates,out,device="cpu",threads=2):
    if model!="cgc":raise ValueError("Only model=cgc uses this optimizer backend.")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    marker=out/"optimizer_backend.json"
    if any((out/name).exists() for name in ["manifest.json","checkpoint.pt","embedding.npy"]):
        if not marker.exists() or json.loads(marker.read_text()).get("optimizer_backend")!=BACKEND:
            raise ValueError("Existing run uses another optimizer; preserve/archive it before using this output.")
        if json.loads(marker.read_text()).get("optimizer_backend_source_sha256")!=sha256_file(Path(__file__)):
            raise ValueError("Official optimizer backend source changed after this run.")
    write_json(marker,optimizer_contract())
    with _dispatch():path=native.run(prepared,model,seed,updates,out,device,threads)
    import torch as torch_module
    checkpoint=torch_module.load(out/"checkpoint.pt",map_location="cpu",weights_only=False)
    execution=checkpoint["extra"]["optimizer_execution"]
    info={**optimizer_contract(),"execution":execution}
    write_json(marker,info)
    manifest=json.loads((out/"manifest.json").read_text())
    manifest.update(optimizer_backend=BACKEND,optimizer=info,
                    optimizer_backend_source_sha256=info["optimizer_backend_source_sha256"])
    write_json(out/"manifest.json",manifest)
    status=json.loads((out/"status.json").read_text())
    write_json(out/"status.json",{**status,"optimizer_backend":BACKEND})
    return path


def load_runtime(run_dir,prepared_dir=None,device="cpu"):
    state=torch.load(Path(run_dir)/"checkpoint.pt",map_location="cpu",weights_only=False)
    if state.get("extra",{}).get("optimizer_backend")!=BACKEND:
        raise ValueError("Checkpoint is not from the official CGC optimizer backend.")
    return native.load_runtime(run_dir,prepared_dir,device)


def load_predictor(run_dir,prepared_dir=None):
    return load_runtime(run_dir,prepared_dir,"cpu").reencode
