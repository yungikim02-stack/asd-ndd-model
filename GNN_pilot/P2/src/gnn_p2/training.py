"""Exact donor-balanced BCE + logit ranking training with resumable artifacts."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from asd_ndd.gnn_benchmark.data import write_json,sha256_file
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.encoders import configuration,source_provenance
from .runtime import TorchEncoder,TensorFlowEncoder,FrozenPredictor,validate_frozen_predictor


def split_sampler(data,split_id,seed,bag_size=8):
    split=next(s for s in data["splits"] if s["id"]==split_id)
    donors=sorted(map(str,split["train"]))
    types=list(data["manifest"]["cell_types"])
    obs=data["obs"]
    y=np.array([int(obs.loc[obs.donor_id.eq(d),"y"].iloc[0]) for d in donors])
    if set(y)!={0,1}:raise ValueError("Training split needs both conditions.")
    pools=[[np.flatnonzero(obs.donor_id.eq(d)&obs.cell_type.eq(c)) for d in donors] for c in types]
    if any(not len(p) for row in pools for p in row):raise ValueError("Missing donor/type bag.")
    rng=np.random.default_rng(seed)
    def sample():
        return [[rng.choice(pool,min(bag_size,len(pool)),replace=False) for pool in row] for row in pools]
    return split,donors,types,y,pools,rng,sample


def torch_common_loss(logits,y,margin=1.0,ranking_weight=1.0):
    diag=0.5*(F.binary_cross_entropy_with_logits(logits[:,y==1],torch.ones_like(logits[:,y==1]))+
              F.binary_cross_entropy_with_logits(logits[:,y==0],torch.zeros_like(logits[:,y==0])))
    pair=logits[:,y==1].unsqueeze(-1)-logits[:,y==0].unsqueeze(-2)
    hinge=F.relu(float(margin)-pair)
    rank=hinge.mean()
    return diag+float(ranking_weight)*rank,diag,rank,(hinge>0).float().mean()


def tf_common_loss(tf,logits,y,margin=1.0,ranking_weight=1.0):
    pos=tf.boolean_mask(logits,y==1,axis=1);neg=tf.boolean_mask(logits,y==0,axis=1)
    diag=0.5*(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(pos),logits=pos))+
              tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(neg),logits=neg)))
    hinge=tf.nn.relu(float(margin)-(pos[:,:,None]-neg[:,None,:]))
    rank=tf.reduce_mean(hinge)
    return diag+float(ranking_weight)*rank,diag,rank,tf.reduce_mean(tf.cast(hinge>0,tf.float32))


def _grad_audit(encoder,head):
    result={}
    for name,p in list(encoder.named_parameters())+[("head."+n,p) for n,p in head.named_parameters()]:
        result[name]={"trainable":bool(p.requires_grad),"gradient_present":p.grad is not None,
                      "gradient_finite":bool(p.grad is not None and torch.isfinite(p.grad).all()),
                      "gradient_norm":float(p.grad.norm().detach()) if p.grad is not None else None}
    return result


def train(prepared,model,split_id,seed,updates,out,device="cpu",threads=4,config=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists():
        old=json.loads((out/"manifest.json").read_text())
        if old.get("status")=="completed" and old.get("completed_updates")==updates:
            if not (out/"embedding.npy").exists():raise ValueError("Completed manifest lacks embedding.")
            if old.get("trainer_sha256")!=sha256_file(Path(__file__)) or old.get("runtime_sha256")!=sha256_file(Path(__file__).with_name("runtime.py")):
                raise ValueError("Completed run uses different source; preserve it and choose a new output directory.")
            if not old.get("frozen_reencoding_validated"):
                raise ValueError("Completed training lacks actual frozen input-path validation.")
            return old
    c=configuration(config)
    c.update({"loss_bag_size":int(c.get("loss_bag_size",8)),"learning_rate":float(c.get("learning_rate",1e-4)),
              "weight_decay":float(c.get("weight_decay",1e-4)),"margin":1.0,"ranking_weight":1.0})
    torch.set_num_threads(threads)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    data=load_execution_data(prepared)
    split,donors,types,y,pools,rng,sample=split_sampler(data,split_id,seed,c["loss_bag_size"])
    metadata={"pipeline":"P2","model":model,"dataset":data["manifest"]["dataset"],"split_id":split_id,
              "seed":seed,"requested_updates":updates,"prepared":str(Path(prepared).resolve()),
              "config":c,"train_donors":donors,"test_donors":list(map(str,split["test"])),
              "cells":len(data["obs"]),"input_genes":len(data["feature_genes"]),
              "scope":"full-cohort-expression transductive diagnosis-label holdout",
              "architecture_track":"official-source-derived compact budget/context variant",
              "source_provenance":source_provenance(),"device":device,"threads":threads,
              "prepared_manifest_sha256":sha256_file(Path(prepared)/"manifest.json"),
              "execution_manifest_sha256":sha256_file(Path(prepared)/"execution_manifest.json"),
              "trainer_sha256":sha256_file(Path(__file__)),
              "runtime_sha256":sha256_file(Path(__file__).with_name("runtime.py")),
              "prior_manifest_sha256":sha256_file(Path(prepared)/"prior_manifest.json") if (Path(prepared)/"prior_manifest.json").exists() else None,
              "started_at_unix":time.time(),"status":"running","completed_updates":0,
              "loss":"equal-type class-balanced donor BCE + all within-type positive/negative donor-pair logit margin ranking",
              "diagnosis_feature":False,"evaluation_diagnosis_in_training_loss":False,
              "cgc_quantile_ties":"deterministic right searchsorted; paired no-op stable"}
    write_json(out/"manifest.json",metadata)
    write_json(out/"status.json",metadata)
    log_path=out/"training.tsv"
    start_step=0;elapsed_offset=0
    begin=time.monotonic()
    if model=="scgae":
        import tensorflow as tf
        try:
            tf.config.threading.set_intra_op_parallelism_threads(threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        except RuntimeError:pass
        tf.random.set_seed(seed)
        encoder=TensorFlowEncoder(data,c)
        head=tf.keras.layers.Dense(1)
        head(tf.zeros((1,encoder.output_dim)))
        variables=encoder.encoder.trainable_variables+head.trainable_variables
        optimizer=tf.keras.optimizers.AdamW(learning_rate=c["learning_rate"],weight_decay=c["weight_decay"])
        optimizer.build(variables)
        checkpoint=tf.train.Checkpoint(encoder=encoder.encoder,head=head,optimizer=optimizer)
        resume_meta=out/"resume.json"
        if resume_meta.exists():
            resume=json.loads(resume_meta.read_text());checkpoint.restore(str(out/"resume")).expect_partial()
            start_step=int(resume["completed_updates"]);rng.bit_generator.state=resume["numpy_rng_state"]
            elapsed_offset=float(resume["elapsed_seconds"])
        metadata["parameter_count"]=int(sum(np.prod(v.shape) for v in variables))
    else:
        encoder=TorchEncoder(model,data,c,device)
        head=nn.Linear(encoder.output_dim,1).to(device)
        optimizer=torch.optim.AdamW(list(encoder.parameters())+list(head.parameters()),lr=c["learning_rate"],weight_decay=c["weight_decay"])
        if (out/"resume.pt").exists():
            resume=torch.load(out/"resume.pt",map_location=device)
            if resume.get("trainer_sha256")!=metadata["trainer_sha256"] or resume.get("runtime_sha256")!=metadata["runtime_sha256"]:
                raise ValueError("Cannot resume after source changed; use a new output directory.")
            encoder.load_state_dict(resume["encoder"]);head.load_state_dict(resume["head"])
            optimizer.load_state_dict(resume["optimizer"]);start_step=int(resume["completed_updates"])
            rng.bit_generator.state=resume["numpy_rng_state"];torch.set_rng_state(resume["torch_rng_state"].cpu())
            elapsed_offset=float(resume["elapsed_seconds"])
        metadata["parameter_count"]=sum(p.numel() for p in encoder.parameters())+sum(p.numel() for p in head.parameters())
        x=np.asarray(data["x"]).copy() if model=="cgc" else torch.tensor(np.asarray(data["x"]).copy(),dtype=torch.float32,device=device)
        y_tensor=torch.tensor(y,dtype=torch.long,device=device)
    with log_path.open("a",buffering=1) as log:
        writer=csv.writer(log,delimiter="\t")
        if log_path.stat().st_size==0:writer.writerow(["update","loss","diagnosis_loss","ranking_loss","active_hinge_fraction","elapsed_seconds"])
        for step in range(start_step,updates):
            bags=sample()
            if model=="scgae":
                with tf.GradientTape() as tape:
                    z=encoder(data["x"],training=True)
                    bank=tf.stack([tf.stack([tf.reduce_mean(tf.gather(z,idx),axis=0) for idx in row]) for row in bags])
                    logits=tf.squeeze(head(bank),axis=-1)
                    loss,diag,rank,hinge=tf_common_loss(tf,logits,y)
                gradients=tape.gradient(loss,variables)
                if not np.isfinite(float(loss)) or any(g is not None and not np.isfinite(g.numpy()).all() for g in gradients):
                    raise FloatingPointError(f"Nonfinite TF loss/gradient at {step+1}")
                if step==0:
                    write_json(out/"gradient_audit.json",{v.name:{"gradient_present":g is not None,
                               "gradient_finite":bool(g is not None and np.isfinite(g.numpy()).all()),
                               "gradient_norm":float(tf.linalg.global_norm([g])) if g is not None else None}
                               for v,g in zip(variables,gradients)})
                optimizer.apply_gradients((g,v) for g,v in zip(gradients,variables) if g is not None)
            else:
                encoder.train();head.train();optimizer.zero_grad(set_to_none=True)
                if model in {"mlp","cgc"}:
                    selected=np.unique(np.concatenate([idx for row in bags for idx in row]))
                    z=encoder(x,selected)
                    inverse=np.full(len(data["obs"]),-1,np.int64);inverse[selected]=np.arange(len(selected))
                    local_bags=[[inverse[idx] for idx in row] for row in bags]
                else:
                    z=encoder(x);local_bags=bags
                bank=torch.stack([torch.stack([z[torch.as_tensor(idx,dtype=torch.long,device=device)].mean(0) for idx in row]) for row in local_bags])
                logits=head(bank).squeeze(-1)
                loss,diag,rank,hinge=torch_common_loss(logits,y_tensor)
                if not torch.isfinite(loss):raise FloatingPointError(f"Nonfinite loss at {step+1}")
                loss.backward()
                if step==0:write_json(out/"gradient_audit.json",_grad_audit(encoder,head))
                for p in encoder.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError(f"Nonfinite gradient at {step+1}")
                optimizer.step()
            elapsed=elapsed_offset+time.monotonic()-begin
            if step==0 or (step+1)%25==0 or step+1==updates:
                writer.writerow([step+1,float(loss),float(diag),float(rank),float(hinge),elapsed])
                print(f"{model} {metadata['dataset']} {split_id} seed={seed} update={step+1}/{updates} loss={float(loss):.6g} sec={elapsed:.1f}",flush=True)
            if (step+1)%100==0 or step+1==updates:
                metadata.update(completed_updates=step+1,elapsed_seconds=elapsed,last_loss=float(loss))
                write_json(out/"status.json",metadata)
                if model=="scgae":
                    checkpoint.write(str(out/"resume"));write_json(out/"resume.json",{**metadata,"numpy_rng_state":rng.bit_generator.state})
                else:
                    temp=out/"resume.tmp"
                    torch.save({**metadata,"encoder":encoder.state_dict(),"head":head.state_dict(),"optimizer":optimizer.state_dict(),
                                "numpy_rng_state":rng.bit_generator.state,"torch_rng_state":torch.get_rng_state()},temp)
                    temp.replace(out/"resume.pt")
    if model=="scgae":
        z=encoder(data["x"],training=False).numpy()
        scores=np.asarray(head(z)).ravel()
        encoder.encoder.save_weights(str(out/"encoder.weights.h5"))
        np.savez(out/"head.npz",kernel=head.kernel.numpy(),bias=head.bias.numpy())
        for file in out.glob("resume*"):file.unlink()
    else:
        encoder.eval();head.eval()
        with torch.no_grad():
            z=encoder(x).cpu().numpy();scores=head(torch.tensor(z,dtype=torch.float32,device=device)).cpu().numpy().ravel()
        torch.save({"encoder":encoder.state_dict(),"head":head.state_dict(),"config":c,"model":model},out/"checkpoint.pt")
        (out/"resume.pt").unlink(missing_ok=True)
    if z.shape[0]!=len(data["obs"]) or not np.isfinite(z).all():raise ValueError("Invalid full-cohort final embedding")
    np.save(out/"embedding.npy",z.astype(np.float32));np.save(out/"head_scores.npy",scores.astype(np.float32))
    validation=validate_frozen_predictor(FrozenPredictor(encoder,data,z,model,device))
    write_json(out/"frozen_reencoding_validation.json",validation)
    if not validation["passed"]:raise ValueError("Frozen original-count reencoding disagrees with the canonical final embedding.")
    metadata.update(status="completed",completed_updates=updates,embedding_shape=list(z.shape),
                    frozen_reencoding_validated=True,
                    elapsed_seconds=elapsed_offset+time.monotonic()-begin,finished_at_unix=time.time())
    write_json(out/"manifest.json",metadata);write_json(out/"status.json",metadata)
    return metadata


def load_predictor(run_dir,prepared_dir=None,device="cpu"):
    out=Path(run_dir);metadata=json.loads((out/"manifest.json").read_text())
    data=load_execution_data(prepared_dir or metadata["prepared"])
    if metadata.get("execution_manifest_sha256")!=sha256_file(Path(data["root"])/"execution_manifest.json"):
        raise ValueError("The execution feature/context artifacts changed since training.")
    if metadata.get("prior_manifest_sha256") and metadata["prior_manifest_sha256"]!=sha256_file(Path(data["root"])/"prior_manifest.json"):
        raise ValueError("Biological priors changed since training.")
    model=metadata["model"];c=metadata["config"]
    if model=="scgae":
        encoder=TensorFlowEncoder(data,c);encoder.encoder.load_weights(str(out/"encoder.weights.h5"))
    else:
        encoder=TorchEncoder(model,data,c,device)
        checkpoint=torch.load(out/"checkpoint.pt",map_location=device)
        encoder.load_state_dict(checkpoint["encoder"]);encoder.eval()
    return FrozenPredictor(encoder,data,np.load(out/"embedding.npy"),model,device)
