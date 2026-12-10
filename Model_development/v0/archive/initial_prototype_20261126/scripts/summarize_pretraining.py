#!/usr/bin/env python3
"""Validate a completed first encoder and plot its training losses on CPU."""
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"src"))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch
    from biobert_graph_contrastive.pipeline import load_prior,file_sha,write_json
    torch.set_num_threads(2)
    status=json.loads((HERE/"reports/first_encoder_pretraining_status_20261126.json").read_text())
    if status["status"]!="complete":raise RuntimeError("pretraining has not completed")
    output=Path(status["output"])
    prior,genes,checkpoint=load_prior(output/"first_encoder.pt")
    vectors=np.load(output/"gene_embeddings.npy",allow_pickle=False)
    node_order=pd.read_csv(HERE/"assets/mapkg_20261126/nodes.tsv",sep="\t",usecols=["gene_id"]).gene_id.astype(str).tolist()
    assert genes==node_order and vectors.shape==(30031,128)
    assert np.isfinite(vectors).all() and (np.linalg.norm(vectors,axis=1)>0).all()
    np.testing.assert_array_equal(vectors,prior().numpy())
    assert checkpoint["updates"]==1000
    assert all(not p.requires_grad for p in prior.parameters())
    prior.train(True)
    assert all(not m.training for m in prior.modules())
    before=prior().clone()
    torch.testing.assert_close(prior(),before,rtol=0,atol=0)
    text=checkpoint["state_dict"]["text_features"]
    from biobert_graph_contrastive.priors import load_feature_cache
    cached_genes,cached_text,_=load_feature_cache(HERE/"assets/biobert_gene_features_30031.npz")
    assert genes==cached_genes
    np.testing.assert_array_equal(text.numpy(),cached_text)
    history=pd.read_csv(output/"training.tsv",sep="\t")
    live=pd.read_csv(HERE/"reports/first_encoder_training_live_20261126.tsv",sep="\t")
    pd.testing.assert_frame_equal(history,live)
    assert history["update"].tolist()==list(range(1,1001))
    names=["loss","relation_loss","description_loss"]
    assert np.isfinite(history[names]).all().all()
    report={"status":"passed","stage":"first_encoder_only","updates":1000,
        "genes":len(genes),"embedding_shape":list(vectors.shape),"physical_gpu":0,
        "gene_order_exact":True,"finite_embeddings":True,"nonzero_rows":True,
        "cached_and_reloaded_embeddings_equal":True,"BioBERT_features_unchanged":True,
        "frozen_prior_eval_and_no_grad_verified":True,"live_and_final_loss_logs_equal":True,
        "diagnosis_labels_used":False,"patient_expression_used":False,
        "first_update":history.iloc[0].to_dict(),"last_update":history.iloc[-1].to_dict(),
        "first_100_mean_losses":history.head(100)[names].mean().to_dict(),
        "last_100_mean_losses":history.tail(100)[names].mean().to_dict(),
        "mean_gene_dimension_std":float(vectors.std(axis=0).mean()),
        "checkpoint_sha256":file_sha(output/"first_encoder.pt"),
        "gene_embeddings_sha256":file_sha(output/"gene_embeddings.npy"),
        "limitations":["training losses only; no independent held-out-edge evaluation",
            "no disease classification training or biological performance claim"]}
    write_json(output/"validation.json",report)
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),constrained_layout=True)
    for ax,key,label in zip(axes,names,["Total loss","Masked-relation loss","Description-preservation loss"]):
        ax.plot(history["update"],history[key],color="#88adb8",alpha=.55,lw=.7)
        ax.plot(history["update"],history[key].rolling(25,min_periods=1).mean(),color="#007d8a",lw=1.4)
        ax.set(xlabel="Optimizer update",ylabel="Training loss",title=label)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("First GNN pretraining | 30,031 genes | 1,000 updates | no diagnosis labels")
    figures=output/"figures";figures.mkdir(exist_ok=True)
    for suffix in ["png","pdf"]:fig.savefig(figures/f"training_losses.{suffix}",dpi=180)
    plt.close(fig)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
