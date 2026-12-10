"""Explicit CLI stages. No automatic training on any existing cohort."""
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import pandas as pd
import torch
from .model import GenePriorPretrainer, TextGraphDiseaseModel, expression_weighted_readout
from .objectives import joint_disease_loss,separate_batch_disease_loss
from .priors import load_feature_cache, load_curated_edges


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


def seed_everything(seed, threads=2):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(threads)


def prepare_output(path):
    path=Path(path)
    path.mkdir(parents=True,exist_ok=False)
    return path


def pretrain_prior(features, edges, output, steps=1000, hidden_dim=128, layers=2,
                   dropout=.1, learning_rate=1e-3, mask_fraction=.2,
                   relation_weight=1., description_weight=1., seed=20261126,
                   device="cpu", progress=None):
    if steps<1:
        raise ValueError("pretraining must perform at least one update")
    genes, text, metadata=load_feature_cache(features)
    if text.shape[1]!=768 or metadata.get("frozen") is not True:
        raise ValueError("use the frozen 768-dimensional BioBERT feature cache from the encode stage")
    graph,weights,graph_audit=load_curated_edges(edges,genes)
    seed_everything(seed)
    kwargs={"hidden_dim":hidden_dim,"layers":layers,"dropout":dropout}
    model=GenePriorPretrainer(text,graph,weights,**kwargs).to(device)
    output=prepare_output(output)
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    rng=torch.Generator().manual_seed(seed)
    records=[]
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True)
        losses=model.pretraining_loss(mask_fraction=mask_fraction,relation_weight=relation_weight,description_weight=description_weight,generator=rng)
        if not torch.isfinite(losses["loss"]):
            raise RuntimeError("nonfinite first-encoder loss")
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        record={"update":step,**{key:float(losses[key].detach()) for key in ["loss","relation_loss","description_loss"]}}
        records.append(record)
        if progress is not None:
            progress(step,dict(record))
    checkpoint={"schema_version":1,"stage":"first_encoder_pretrained",
        "scope":"supplied_gene_descriptions_and_curated_graph_no_diagnosis",
        "gene_ids":genes,"model_kwargs":kwargs,"state_dict":model.cpu().state_dict(),
        "updates":steps,"feature_metadata":metadata,
        "training_settings":{"seed":seed,"learning_rate":learning_rate,
            "mask_fraction":mask_fraction,"relation_weight":relation_weight,
            "description_weight":description_weight,"device":str(device),
            "optimizer":"AdamW","weight_decay":.01,"gradient_clip_norm":5.},
        "feature_cache_sha256":file_sha(features),"edges_sha256":file_sha(edges)}
    torch.save(checkpoint,output/"first_encoder.pt")
    frozen=model.export_frozen_prior()
    np.save(output/"gene_embeddings.npy",frozen().cpu().numpy(),allow_pickle=False)
    pd.DataFrame({"gene_id":genes}).to_csv(output/"genes.tsv",sep="\t",index=False)
    pd.DataFrame(records).to_csv(output/"training.tsv",sep="\t",index=False)
    write_json(output/"graph_evidence.json",graph_audit)
    write_json(output/"manifest.json",{key:value for key,value in checkpoint.items() if key!="state_dict"})
    return output/"first_encoder.pt"


def load_prior(path, device="cpu"):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint.get("stage")!="first_encoder_pretrained" or checkpoint.get("updates",0)<1:
        raise ValueError("require a checkpoint from completed first-encoder pretraining")
    if checkpoint.get("scope")!="supplied_gene_descriptions_and_curated_graph_no_diagnosis":
        raise ValueError("synthetic/test priors must not be used as a biological pretrained model")
    state=checkpoint["state_dict"]
    model=GenePriorPretrainer(state["text_features"],state["edge_index"],state["edge_weight"],**checkpoint["model_kwargs"])
    model.load_state_dict(state,strict=True)
    return model.export_frozen_prior().to(device),checkpoint["gene_ids"],checkpoint


def prepare_h5ad_readouts(input_path, prior_checkpoint, output, *, counts_layer="counts",
        gene_key="gene_symbol", donor_key="donor_id", condition_key="condition",
        cell_type_key="cell_type", context_key="brain_region", control_label="control",
        disease_label="ASD", chunk_size=256, class_labels=None, exclude_donors=None):
    """Read contiguous CSR row blocks; never materialize a cohort-by-gene dense array."""
    import h5py
    from scipy import sparse
    from anndata._io.specs import read_elem
    if chunk_size<1 or control_label==disease_label:
        raise ValueError("need a positive chunk size and distinct condition names")
    prior,genes,_=load_prior(prior_checkpoint)
    h=prior().cpu()
    with h5py.File(input_path,"r") as handle:
        source_obs=read_elem(handle["obs"]);var=read_elem(handle["var"])
        obs=source_obs
        if not obs.index.is_unique:
            raise ValueError("cell IDs must be unique")
        required=[donor_key,condition_key,cell_type_key,context_key]
        if any(key not in obs for key in required):
            raise ValueError(f"input obs requires metadata columns {required}")
        if obs[required].isna().any().any():
            raise ValueError("missing donor/diagnosis/type/context metadata")
        exclude=set(map(str,exclude_donors or []))
        if exclude-set(obs[donor_key].astype(str)):
            raise ValueError("an explicitly excluded donor ID does not exist in this input")
        keep=~source_obs[donor_key].astype(str).isin(exclude).to_numpy()
        obs=source_obs.loc[keep]
        labels=list(class_labels) if class_labels is not None else [control_label,disease_label]
        if len(labels)<2 or len(set(labels))!=len(labels):
            raise ValueError("declare at least two unique class labels in numerical class order")
        condition=obs[condition_key].astype(str)
        if set(condition)!=set(labels):
            raise ValueError("selected cells must contain exactly the explicitly declared class labels")
        label_map={value:i for i,value in enumerate(labels)}
        metadata=pd.DataFrame({"cell_id":obs.index.astype(str),"donor_id":obs[donor_key].astype(str).to_numpy(),
            "diagnosis":condition.map(label_map).to_numpy(),"cell_type":obs[cell_type_key].astype(str).to_numpy(),
            "context":obs[context_key].astype(str).to_numpy(),"source_diagnosis":condition.to_numpy()})
        if "dataset" in obs:metadata["source_dataset"]=obs["dataset"].astype(str).to_numpy()
        if metadata.groupby("donor_id").diagnosis.nunique().gt(1).any():
            raise ValueError("conflicting diagnoses for the same independent donor/line; resolve or exclude before preparation")
        identifiers=var.index.astype(str).tolist() if gene_key=="var_names" else var[gene_key].astype(str).tolist()
        lookup={gene:i for i,gene in enumerate(genes)}
        mapping=[(i,lookup[gene]) for i,gene in enumerate(identifiers) if gene in lookup]
        present={identifiers[i] for i,_ in mapping}
        missing=[gene for gene in genes if gene not in present]
        if missing:
            raise ValueError(f"prior gene IDs absent from input: {missing[:10]}; align the declared gene universe before training")
        col,node=zip(*mapping)
        projection=sparse.csr_matrix((np.ones(len(mapping)),(col,node)),shape=(len(var),len(genes)))
        path="X" if counts_layer=="X" else f"layers/{counts_layer}"
        matrix=handle[path]
        encoding=matrix.attrs.get("encoding-type","")
        if isinstance(encoding,bytes):encoding=encoding.decode()
        if encoding!="csr_matrix":
            raise ValueError("streaming preparation requires a CSR counts layer (raw counts)")
        indptr=np.asarray(matrix["indptr"],dtype=np.int64)
        if tuple(matrix.attrs.get("shape",()))!=(len(source_obs),len(var)) or len(indptr)!=len(source_obs)+1:
            raise ValueError("counts matrix and cell/gene metadata shapes do not agree")
        output=prepare_output(output)
        readouts=np.lib.format.open_memmap(output/"readouts.npy",mode="w+",dtype=np.float32,shape=(len(obs),h.shape[1]))
        library=np.lib.format.open_memmap(output/"library_sizes.npy",mode="w+",dtype=np.float64,shape=(len(obs),))
        offset=0
        for start in range(0,len(source_obs),chunk_size):
            stop=min(len(source_obs),start+chunk_size);a,b=int(indptr[start]),int(indptr[stop])
            local_keep=keep[start:stop]
            if not local_keep.any():continue
            data=np.asarray(matrix["data"][a:b])
            if not np.isfinite(data).all() or (data<0).any() or not np.allclose(data,np.rint(data),rtol=0,atol=1e-6):
                raise ValueError("the selected layer does not contain nonnegative finite raw counts")
            block=sparse.csr_matrix((data,np.asarray(matrix["indices"][a:b]),indptr[start:stop+1]-a),shape=(stop-start,len(var)))
            block=block[local_keep]
            total=np.asarray(block.sum(axis=1)).ravel()
            selected=np.asarray((block@projection).toarray(),dtype=np.float32)
            with torch.no_grad():
                values=expression_weighted_readout(torch.from_numpy(selected),h,torch.as_tensor(total,dtype=torch.float32))
            count=int(local_keep.sum())
            readouts[offset:offset+count]=values.numpy();library[offset:offset+count]=total
            offset+=count
        if offset!=len(obs):raise RuntimeError("selected cell accounting mismatch")
        readouts.flush();library.flush()
        metadata.to_csv(output/"metadata.tsv",sep="\t",index=False)
        manifest={"schema_version":1,"complete":True,"input_h5ad":str(Path(input_path).resolve()),
            "prior_checkpoint":str(Path(prior_checkpoint).resolve()),"prior_checkpoint_sha256":file_sha(prior_checkpoint),
            "cells":len(obs),"prior_genes":len(genes),"original_features":len(var),
            "mapped_original_features":len(mapping),"duplicate_ID_policy":"sum raw counts of original features mapping to the same declared gene ID",
            "counts_layer":counts_layer,"gene_key":gene_key,"normalization":"log1p CP10K using full input-H5AD gene library size, then expression-weighted gene-vector mean",
            "cell_order_sha256":hashlib.sha256("\n".join(metadata.cell_id).encode()).hexdigest(),
            "readouts_sha256":file_sha(output/"readouts.npy"),"metadata_sha256":file_sha(output/"metadata.tsv"),
            "library_sizes_sha256":file_sha(output/"library_sizes.npy"),"disease_label":disease_label,"control_label":control_label,
            "class_labels":labels,"num_classes":len(labels),"class_mapping":label_map,
            "excluded_donors":sorted(exclude),"original_cells":len(source_obs),"excluded_cells":len(source_obs)-len(obs),
            "label_used_to_construct_embeddings":False,"cohort_expression_fit":False,"chunk_size":chunk_size}
        write_json(output/"manifest.json",manifest)
    return output


def predict_donor_groups(model,readouts,metadata,donors,*,min_cells,num_classes,device):
    """Deterministic full-bag inference for only the explicitly requested donors."""
    from .data import iter_donor_bags
    was_training=model.training
    model.eval();records=[];embeddings=[];projections=[]
    try:
        with torch.no_grad():
            for bag in iter_donor_bags(readouts,metadata,donors,min_cells=min_cells,num_classes=num_classes):
                values=bag["readouts"][0]
                total=torch.zeros(model.disease_dim,device=device)
                for start in range(0,len(values),512):
                    total+=model.forward_readout_cells(values[start:start+512].to(device))["cell_embedding"].sum(0)
                embedding=(total/len(values)).unsqueeze(0)
                logits=model.diagnosis_decoder(embedding)
                label=int(bag["labels"][0])
                if num_classes==2:
                    probability=torch.sigmoid(logits[0,0])
                    probabilities=torch.stack((1-probability,probability)).cpu().numpy()
                    nll=torch.nn.functional.binary_cross_entropy_with_logits(logits[0,0],logits.new_tensor(float(label)))
                else:
                    probabilities=torch.softmax(logits[0],dim=-1).cpu().numpy()
                    nll=-torch.nn.functional.log_softmax(logits[0],dim=-1)[label]
                embeddings.append(embedding[0].cpu().numpy())
                projections.append(torch.nn.functional.normalize(model.projection_head(embedding),dim=-1)[0].cpu().numpy())
                record={"donor_id":bag["donor_ids"][0],"cell_type":bag["cell_types"][0],
                    "context":bag["contexts"][0],"diagnosis":label,"predicted_class":int(np.argmax(probabilities)),
                    "cells":len(values),"classification_nll":float(nll)}
                record.update({f"probability_class_{i}":float(prob) for i,prob in enumerate(probabilities)})
                if num_classes==2:record["probability"]=float(probabilities[1])
                records.append(record)
    finally:
        model.train(was_training)
    return records,embeddings,projections


def donor_balanced_validation_loss(records,expected_donors,num_classes):
    """Mean group NLL per donor, mean donors per class, then macro class mean."""
    frame=pd.DataFrame(records)
    if frame.empty or set(frame.donor_id)!=set(expected_donors):
        raise ValueError("validation must cover every declared validation donor exactly as an independent ID")
    if frame.groupby("donor_id").diagnosis.nunique().gt(1).any():
        raise ValueError("conflicting validation donor labels")
    if frame.duplicated(["donor_id","cell_type","context"]).any():
        raise ValueError("duplicate validation donor/type/context groups")
    if not np.isfinite(frame.classification_nll).all():
        raise ValueError("nonfinite validation classification loss")
    per_donor=frame.groupby(["donor_id","diagnosis"],as_index=False).classification_nll.mean()
    per_class=per_donor.groupby("diagnosis").classification_nll.mean()
    if set(per_class.index)!=set(range(num_classes)):
        raise ValueError("validation requires every diagnosis class")
    return {"loss":float(per_class.mean()),"donors":len(per_donor),"groups":len(frame),
        "per_class_loss":{str(int(k)):float(v) for k,v in per_class.items()},
        "donor_counts":{str(int(k)):int(v) for k,v in per_donor.groupby("diagnosis").size().items()},
        "per_donor":per_donor.to_dict("records")}


def train_disease(prior_checkpoint, prepared, splits, output, *, steps=2000, seed=20261126,
        cells_per_bag=8,min_cells=20,donors_per_class=2,disease_dim=128,projection_dim=64,
        contrastive_weight=.1,temperature=.1,learning_rate=1e-3,device="cpu",num_classes=None,
        classification_min_cells=None,checkpoint_selection="last",validation_every=0,progress=None):
    from .data import validate_donor_split,DonorBagSampler,ClassificationDonorSampler,iter_donor_bags
    if steps<1:
        raise ValueError("disease training requires at least one update")
    prepared=Path(prepared);manifest=json.loads((prepared/"manifest.json").read_text())
    if manifest.get("complete") is not True or manifest["prior_checkpoint_sha256"]!=file_sha(prior_checkpoint):
        raise ValueError("readout cache does not match this pretrained first encoder")
    for filename,key in [("readouts.npy","readouts_sha256"),("metadata.tsv","metadata_sha256")]:
        if file_sha(prepared/filename)!=manifest[key]:
            raise ValueError(f"modified or reordered prepared cache: {filename}")
    metadata=pd.read_csv(prepared/"metadata.tsv",sep="\t",dtype={"cell_id":str,"donor_id":str,"cell_type":str,"context":str})
    classes=manifest.get("class_labels",["control","disease"])
    if num_classes is not None and num_classes!=len(classes):
        raise ValueError("requested class count disagrees with the prepared diagnosis mapping")
    num_classes=len(classes)
    readouts=np.load(prepared/"readouts.npy",mmap_mode="r",allow_pickle=False)
    split=json.loads(Path(splits).read_text())
    train,val,test=[list(map(str,split.get(key,[]))) for key in ["train_donors","val_donors","test_donors"]]
    if not test:
        raise ValueError("declare held-out test donors/lines before training")
    if checkpoint_selection not in ("last","best_validation_loss"):
        raise ValueError("checkpoint selection must be last or best_validation_loss")
    select_validation=checkpoint_selection=="best_validation_loss"
    if select_validation and (not val or validation_every<1):
        raise ValueError("best validation selection requires validation donors and a positive validation interval")
    split_manifest=validate_donor_split(metadata,train,val,test,num_classes=num_classes)
    seed_everything(seed)
    prior,genes,_=load_prior(prior_checkpoint,device)
    model=TextGraphDiseaseModel(prior,disease_dim,projection_dim,num_classes=num_classes).to(device)
    sampler=DonorBagSampler(readouts,metadata,train,cells_per_bag=cells_per_bag,min_cells=min_cells,donors_per_class=donors_per_class,seed=seed,num_classes=num_classes)
    classification_min_cells=min_cells if classification_min_cells is None else classification_min_cells
    classification_sampler=ClassificationDonorSampler(readouts,metadata,train,cells_per_bag=cells_per_bag,min_cells=classification_min_cells,donors_per_class=donors_per_class,seed=seed+1,num_classes=num_classes)
    maximum_class_donors=int(metadata.loc[metadata.donor_id.isin(train),["donor_id","diagnosis"]].drop_duplicates().groupby("diagnosis").size().max())
    if steps<int(np.ceil(maximum_class_donors/donors_per_class)):
        raise ValueError("training budget is too small to visit every declared train donor for classification")
    output=prepare_output(output)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=learning_rate)
    frozen_before={name:tensor_sha(value) for name,value in model.prior.state_dict().items()}
    rows=[];classification_seen=set();contrastive_seen=set()
    validation_rows=[];best_loss=float("inf");selected_update=steps
    selection_path=output/"best_trainable_state.pt"
    for step in range(1,steps+1):
        model.train();batch=sampler.sample();class_batch=classification_sampler.sample()
        classification_seen.update(class_batch["donor_ids"]);contrastive_seen.update(batch["donor_ids"])
        if (classification_seen|contrastive_seen)-set(train):raise RuntimeError("held-out donor entered a training batch")
        optimizer.zero_grad(set_to_none=True)
        out=model.forward_readout_bags(batch["readouts"].to(device),batch["cell_mask"].to(device))
        class_out=model.forward_readout_bags(class_batch["readouts"].to(device),class_batch["cell_mask"].to(device))
        batch["labels"]=batch["labels"].to(device);class_batch["labels"]=class_batch["labels"].to(device)
        loss=separate_batch_disease_loss(out,batch,class_out,class_batch,contrastive_weight=contrastive_weight,temperature=temperature)
        if not torch.isfinite(loss["loss"]):raise RuntimeError("nonfinite disease objective")
        loss["loss"].backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
        optimizer.step()
        record={"update":step,**{k:float(loss[k].detach()) for k in ["loss","classification_loss","contrastive_loss"]},"valid_anchors":loss["valid_anchors"]}
        rows.append(dict(record))
        if select_validation and (step%validation_every==0 or step==steps):
            validation_records,_,_=predict_donor_groups(model,readouts,metadata,val,
                min_cells=classification_min_cells,num_classes=num_classes,device=device)
            summary=donor_balanced_validation_loss(validation_records,val,num_classes)
            is_best=summary["loss"]<best_loss
            validation_record={"update":step,"validation_classification_loss":summary["loss"],
                "donors":summary["donors"],"groups":summary["groups"],"is_best":is_best}
            validation_record.update({f"class_{k}_loss":v for k,v in summary["per_class_loss"].items()})
            validation_rows.append(validation_record)
            pd.DataFrame(validation_rows).to_csv(output/"validation_history.tsv",sep="\t",index=False)
            if is_best:
                best_loss=summary["loss"];selected_update=step
                trainable_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items() if not key.startswith("prior.")}
                torch.save({"state_dict":trainable_state,"selected_update":step,
                    "validation_loss":best_loss,"selection":"best_validation_loss"},selection_path)
                write_json(output/"best_validation_summary.json",{"update":step,**summary})
            record.update(validation_classification_loss=summary["loss"],selected_update=selected_update)
        if progress is not None:progress(step,dict(record))
    frozen_after={name:tensor_sha(value) for name,value in model.prior.state_dict().items()}
    if frozen_before!=frozen_after:raise RuntimeError("first-encoder state changed during disease training")
    if classification_seen!=set(train):raise RuntimeError("not all declared train donors participated in classification")
    if select_validation:
        torch.save({"update":steps,"state_dict":{key:value.detach().cpu().clone() for key,value in model.state_dict().items() if not key.startswith("prior.")}},output/"last_trainable_state.pt")
        selected=torch.load(selection_path,map_location="cpu",weights_only=True)
        missing,unexpected=model.load_state_dict(selected["state_dict"],strict=False)
        expected_missing={key for key in model.state_dict() if key.startswith("prior.")}
        if set(missing)!=expected_missing or unexpected:raise RuntimeError("selected disease state does not match model")
        if {name:tensor_sha(value) for name,value in model.prior.state_dict().items()}!=frozen_before:
            raise RuntimeError("first encoder changed while loading selected disease state")
        selected_update=selected["selected_update"]
    model.eval();predictions=[];donor_embeddings=[];donor_projections=[]
    cell_embeddings=np.lib.format.open_memmap(output/"cell_embeddings.npy",mode="w+",dtype=np.float32,shape=(len(metadata),disease_dim))
    # Whole-cohort and test inference occurs only after final checkpoint selection.
    with torch.no_grad():
        for start in range(0,len(readouts),512):
            stop=min(len(readouts),start+512)
            batch=torch.from_numpy(np.array(readouts[start:stop],dtype=np.float32,copy=True)).to(device)
            cell_embeddings[start:stop]=model.forward_readout_cells(batch)["cell_embedding"].cpu().numpy()
        cell_embeddings.flush()
        for role,donors in [("train",train),("validation",val),("test",test)]:
            if not donors:continue
            records,embeddings,projections=predict_donor_groups(model,readouts,metadata,donors,
                min_cells=classification_min_cells,num_classes=num_classes,device=device)
            predictions.extend({"split":role,**record} for record in records)
            donor_embeddings.extend(embeddings);donor_projections.extend(projections)
    pd.DataFrame(rows).to_csv(output/"training.tsv",sep="\t",index=False)
    pd.DataFrame(predictions).to_csv(output/"donor_predictions.tsv",sep="\t",index=False)
    metadata.to_csv(output/"cell_metadata.tsv",sep="\t",index=False)
    np.save(output/"donor_embeddings.npy",np.asarray(donor_embeddings,dtype=np.float32).reshape(-1,disease_dim),allow_pickle=False)
    np.save(output/"contrastive_donor_embeddings.npy",np.asarray(donor_projections,dtype=np.float32).reshape(-1,projection_dim),allow_pickle=False)
    torch.save({"schema_version":1,"stage":"disease_joint_training","state_dict":model.cpu().state_dict(),
        "model_kwargs":{"disease_dim":disease_dim,"projection_dim":projection_dim,"dropout":.1,"num_classes":num_classes},
        "prior_checkpoint_sha256":file_sha(prior_checkpoint),"gene_ids":genes,"class_labels":classes,
        "updates":selected_update,"total_training_updates":steps,"selected_update":selected_update,
        "checkpoint_selection":checkpoint_selection},output/"disease_model.pt")
    write_json(output/"manifest.json",{"complete":True,"updates":steps,"seed":seed,
        "device":device,"split":split_manifest,"prior_checkpoint_sha256":file_sha(prior_checkpoint),
        "frozen_prior_unchanged":frozen_before==frozen_after,"first_encoder_updates_during_disease":0,
        "disease_loss":"class-balanced classification + weighted donor/type/context supervised contrastive",
        "class_labels":classes,"num_classes":num_classes,
        "contrastive_weight":contrastive_weight,"temperature":temperature,
        "contrastive_min_cells":min_cells,"classification_min_cells":classification_min_cells,
        "training_unit":"donor representative of per-cell second-encoder embeddings",
        "validation_used_for_selection":select_validation,"test_used_for_training_or_selection":False,
        "checkpoint_selection":checkpoint_selection,"selected_update":selected_update,
        "validation_every":validation_every if select_validation else None,
        "selected_validation_loss":best_loss if select_validation else None,
        "validation_loss_aggregation":"mean group NLL within donor, mean donors within class, macro mean over classes" if select_validation else None,
        "learning_rate":learning_rate,"cells_per_bag":cells_per_bag,"donors_per_class":donors_per_class,
        "prepared_manifest_sha256":file_sha(prepared/"manifest.json"),"split_file_sha256":file_sha(splits),
        "contrastive_sampler":sampler.manifest,"classification_sampler":classification_sampler.manifest,
        "classification_donors_seen":sorted(classification_seen),"contrastive_donors_seen":sorted(contrastive_seen),
        "all_train_donors_used_for_classification":classification_seen==set(train)})
    return output
