#!/usr/bin/env python3
"""User-approved GPU0 E2/decoder training with validation-only selection."""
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
    import pandas as pd
    import torch
    from biobert_graph_contrastive.pipeline import train_disease,file_sha
    reports=HERE/"reports"
    lock=(reports/"disease_training_20261126.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    output=HERE/"results/disease_joint_2000_valbest_20261126"
    prior=HERE/"results/first_encoder_1000_20261126/first_encoder.pt"
    prepared=HERE/"results/hjl_frozen_readouts_20261126"
    splits=HERE/"configs/hjl_split_20261126.json"
    status_path=reports/"disease_training_status_20261126.json"
    started=time.perf_counter()
    state={"stage":"second_encoder_and_diagnosis_decoder_training","status":"initializing",
        "pid":os.getpid(),"physical_gpu":0,"started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "target_updates":2000,"completed_updates":0,"checkpoint_selection":"best_validation_loss",
        "validation_every":100,"first_encoder_frozen":True,"BioBERT_frozen":True,
        "test_used_for_training_or_selection":False,"output":str(output)}
    def save_status():
        state["elapsed_seconds"]=time.perf_counter()-started
        temp=status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
        os.replace(temp,status_path)
    save_status()
    try:
        if output.exists():raise FileExistsError(f"refusing to overwrite {output}")
        first=json.loads((reports/"first_encoder_pretraining_status_20261126.json").read_text())
        if first.get("status")!="complete" or first.get("checkpoint_sha256")!=file_sha(prior):
            raise ValueError("first encoder no longer matches completed pretraining")
        readout_manifest=json.loads((prepared/"manifest.json").read_text())
        if readout_manifest.get("cells")!=69740 or readout_manifest.get("num_classes")!=3:
            raise ValueError("approved cohort changed")
        split=json.loads(splits.read_text())
        if [len(split[key]) for key in ["train_donors","val_donors","test_donors"]]!=[65,19,9]:
            raise ValueError("approved donor split changed")
        state["source_hashes"]={"prior":file_sha(prior),"readout_manifest":file_sha(prepared/"manifest.json"),
            "splits":file_sha(splits),"runner":file_sha(__file__),
            **{name:file_sha(HERE/"src/biobert_graph_contrastive"/name) for name in ["model.py","data.py","objectives.py","pipeline.py"]}}
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(.5,device=0)
        state.update(status="running",gpu_name=torch.cuda.get_device_name(0))
        save_status()
        live=reports/"disease_training_live_20261126.tsv"
        with live.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["update","loss","classification_loss","contrastive_loss","valid_anchors"],delimiter="\t",extrasaction="ignore")
            writer.writeheader();stream.flush()
            def progress(step,record):
                writer.writerow(record)
                if step==1 or step%20==0 or step==2000:
                    stream.flush();state.update(completed_updates=step,latest_losses=record,
                        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0))
                    if "validation_classification_loss" in record:
                        state.update(latest_validation_loss=record["validation_classification_loss"],
                            selected_update=record["selected_update"])
                    save_status();print(json.dumps({**record,"elapsed_seconds":state["elapsed_seconds"]}),flush=True)
            train_disease(prior,prepared,splits,output,steps=2000,seed=20261126,
                cells_per_bag=8,min_cells=20,classification_min_cells=3,donors_per_class=2,
                disease_dim=128,projection_dim=64,contrastive_weight=.1,temperature=.1,
                learning_rate=1e-3,device="cuda:0",num_classes=3,
                checkpoint_selection="best_validation_loss",validation_every=100,progress=progress)
        state.update(status="validating",completed_updates=2000);save_status()
        manifest=json.loads((output/"manifest.json").read_text())
        if not manifest["frozen_prior_unchanged"] or not manifest["all_train_donors_used_for_classification"]:
            raise RuntimeError("freeze or train donor coverage validation failed")
        if manifest["test_used_for_training_or_selection"] or not manifest["validation_used_for_selection"]:
            raise RuntimeError("selection policy validation failed")
        history=pd.read_csv(output/"validation_history.tsv",sep="\t")
        best=int(history.loc[history.validation_classification_loss.idxmin(),"update"])
        checkpoint=torch.load(output/"disease_model.pt",map_location="cpu",weights_only=True)
        if best!=manifest["selected_update"] or best!=checkpoint["selected_update"]:
            raise RuntimeError("selected checkpoint does not minimize validation loss")
        cells=np.load(output/"cell_embeddings.npy",mmap_mode="r",allow_pickle=False)
        if cells.shape!=(69740,128) or not np.isfinite(cells).all():
            raise RuntimeError("invalid final cell embeddings")
        state.update(status="complete",selected_update=best,selected_validation_loss=manifest["selected_validation_loss"],
            final_checkpoint=str(output/"disease_model.pt"),checkpoint_sha256=file_sha(output/"disease_model.pt"),
            cell_embedding_shape=list(cells.shape),frozen_prior_unchanged=True,
            classification_donors=len(manifest["classification_donors_seen"]),
            contrastive_donors=len(manifest["contrastive_donors_seen"]),
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0))
        save_status();print(json.dumps(state),flush=True)
    except BaseException as error:
        state.update(status="failed",error=str(error));save_status()
        raise


if __name__=="__main__":main()
