#!/usr/bin/env python3
"""CPU integrity checks and descriptive metrics from already saved predictions."""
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
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,roc_auc_score,confusion_matrix
    from biobert_graph_contrastive.pipeline import file_sha,write_json,load_prior
    torch.set_num_threads(2)
    output=HERE/"results/disease_joint_2000_valbest_20261126"
    manifest=json.loads((output/"manifest.json").read_text())
    assert manifest["complete"] and manifest["updates"]==2000
    assert manifest["frozen_prior_unchanged"] and manifest["validation_used_for_selection"]
    assert not manifest["test_used_for_training_or_selection"]
    checkpoint=torch.load(output/"disease_model.pt",map_location="cpu",weights_only=True)
    selected=torch.load(output/"best_trainable_state.pt",map_location="cpu",weights_only=True)
    assert checkpoint["selected_update"]==selected["selected_update"]==manifest["selected_update"]
    for key,value in selected["state_dict"].items():
        torch.testing.assert_close(checkpoint["state_dict"][key],value,rtol=0,atol=0)
    prior,_,_=load_prior(HERE/"results/first_encoder_1000_20261126/first_encoder.pt")
    for key,value in prior.state_dict().items():
        torch.testing.assert_close(checkpoint["state_dict"]["prior."+key],value,rtol=0,atol=0)
    history=pd.read_csv(output/"training.tsv",sep="\t")
    live=pd.read_csv(HERE/"reports/disease_training_live_20261126.tsv",sep="\t")
    pd.testing.assert_frame_equal(history,live)
    assert history["update"].tolist()==list(range(1,2001))
    assert np.isfinite(history.select_dtypes(include="number")).all().all()
    validation=pd.read_csv(output/"validation_history.tsv",sep="\t")
    assert validation["update"].tolist()==list(range(100,2001,100))
    assert validation.donors.eq(19).all()
    best=validation.loc[validation.validation_classification_loss.idxmin()]
    assert int(best["update"])==manifest["selected_update"]
    meta=pd.read_csv(output/"cell_metadata.tsv",sep="\t")
    cells=np.load(output/"cell_embeddings.npy",mmap_mode="r",allow_pickle=False)
    assert cells.shape==(69740,128) and np.isfinite(cells).all()
    source_meta=pd.read_csv(HERE/"results/hjl_frozen_readouts_20261126/metadata.tsv",sep="\t")
    pd.testing.assert_frame_equal(meta,source_meta)
    predictions=pd.read_csv(output/"donor_predictions.tsv",sep="\t")
    probabilities=[f"probability_class_{i}" for i in range(3)]
    np.testing.assert_allclose(predictions[probabilities].sum(axis=1),1.,rtol=0,atol=2e-6)
    assert np.isfinite(predictions[probabilities]).all().all()
    assert predictions[probabilities].ge(0).all().all() and predictions[probabilities].le(1).all().all()
    assert not predictions.duplicated(["split","donor_id","cell_type","context"]).any()
    donor_vectors=np.load(output/"donor_embeddings.npy",allow_pickle=False)
    projection=np.load(output/"contrastive_donor_embeddings.npy",allow_pickle=False)
    assert donor_vectors.shape==(len(predictions),128) and projection.shape==(len(predictions),64)
    assert np.isfinite(donor_vectors).all() and np.isfinite(projection).all()
    split=json.loads((HERE/"configs/hjl_split_20261126.json").read_text())
    classes=manifest["class_labels"]
    keys=["split","donor_id","diagnosis"]
    donor_predictions=predictions.groupby(keys,as_index=False)[probabilities].mean()
    donor_predictions["predicted_class"]=donor_predictions[probabilities].to_numpy().argmax(axis=1)
    donor_predictions.to_csv(output/"donor_level_predictions.tsv",sep="\t",index=False)
    results={}
    for role,split_key in [("train","train_donors"),("validation","val_donors"),("test","test_donors")]:
        data=donor_predictions[donor_predictions.split.eq(role)]
        assert set(data.donor_id)==set(split[split_key])
        y=data.diagnosis.to_numpy();p=data[probabilities].to_numpy();pred=data.predicted_class.to_numpy()
        aucs={name:float(roc_auc_score(y==i,p[:,i])) for i,name in enumerate(classes)}
        results[role]={"independent_donors":len(data),"donor_class_counts":{name:int((y==i).sum()) for i,name in enumerate(classes)},
            "accuracy":float(accuracy_score(y,pred)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=list(range(3)),average="macro",zero_division=0)),
            "ovr_auroc":aucs,"macro_ovr_auroc":float(np.mean(list(aucs.values()))),
            "confusion_matrix_true_rows_predicted_columns":confusion_matrix(y,pred,labels=list(range(3))).tolist()}
    metrics={"scope":"descriptive single donor split, no clinical validation",
        "classes":classes,"training_updates":2000,"selected_update":manifest["selected_update"],
        "selected_validation_classification_loss":manifest["selected_validation_loss"],
        "selection_loss_aggregation":manifest["validation_loss_aggregation"],
        "donor_prediction_aggregation":"unweighted mean class probabilities over eligible cell_type x region groups within donor",
        "first_encoder_frozen_verified":True,"best_state_restored_verified":True,
        "cell_embedding_shape":list(cells.shape),"classification_train_donors":len(manifest["classification_donors_seen"]),
        "contrastive_train_donors":len(manifest["contrastive_donors_seen"]),
        "test_used_for_model_selection":False,"metrics":results,
        "checkpoint_sha256":file_sha(output/"disease_model.pt"),
        "limitations":["test has only nine donors, including one Dup15q donor",
            "diagnosis and source dataset are associated; Dup15q occurs only in Perez",
            "supervised diagnosis separation is not independent discovery of disease shift",
            "not a comparison to P1/P2 or proof of improvement over other models"]}
    write_json(output/"evaluation.json",metrics)
    figures=output/"figures";figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for ax,key,label in zip(axes,["loss","classification_loss","contrastive_loss"],["Total training loss","Classification loss","Supervised contrastive loss"]):
        ax.plot(history["update"],history[key],color="#8db2bf",lw=.6,alpha=.5)
        ax.plot(history["update"],history[key].rolling(50,min_periods=1).mean(),color="#007d8a",lw=1.4)
        ax.set(title=label,xlabel="Optimizer update",ylabel="Training loss")
        ax.spines[["top","right"]].set_visible(False)
    for ext in ["png","pdf"]:fig.savefig(figures/f"disease_training_losses.{ext}",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5),constrained_layout=True)
    ax.plot(validation["update"],validation.validation_classification_loss,"o-",color="#007d8a",ms=4)
    ax.scatter([best["update"]],[best.validation_classification_loss],s=100,marker="*",color="#dca52b",label=f"Selected update {int(best['update'])}",zorder=4)
    ax.set(xlabel="Optimizer update",ylabel="Donor- and class-balanced validation CE",title="Checkpoint selection | 19 validation donors")
    ax.legend(frameon=False);ax.spines[["top","right"]].set_visible(False)
    for ext in ["png","pdf"]:fig.savefig(figures/f"validation_selection.{ext}",dpi=180)
    plt.close(fig)
    confusion=np.array(results["test"]["confusion_matrix_true_rows_predicted_columns"])
    fig,ax=plt.subplots(figsize=(4.8,4),constrained_layout=True)
    ax.imshow(confusion,cmap="Blues",vmin=0,vmax=max(1,int(confusion.max())))
    for i in range(3):
        for j in range(3):ax.text(j,i,str(confusion[i,j]),ha="center",va="center",color="white" if confusion[i,j]>confusion.max()/2 else "#17334a")
    ax.set(xticks=range(3),yticks=range(3),xticklabels=classes,yticklabels=classes,
        xlabel="Predicted diagnosis",ylabel="True diagnosis",title="Held-out test | 9 independent donors")
    for ext in ["png","pdf"]:fig.savefig(figures/f"test_donor_confusion.{ext}",dpi=180)
    plt.close(fig)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
