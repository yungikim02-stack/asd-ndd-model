#!/usr/bin/env python3
"""Explicit preparation/training stages for the new prototype."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="stage",required=True)
    encode=sub.add_parser("encode",help="encode existing descriptions with frozen BioBERT")
    encode.add_argument("--nodes",required=True);encode.add_argument("--output",required=True)
    encode.add_argument("--model",default="dmis-lab/biobert-base-cased-v1.2");encode.add_argument("--revision")
    encode.add_argument("--batch-size",type=int,default=16);encode.add_argument("--max-length",type=int,default=256)
    encode.add_argument("--device",default="cpu");encode.add_argument("--local-only",action="store_true")
    prior=sub.add_parser("pretrain",help="pretrain first encoder without donor diagnosis labels")
    for key in ["features","edges","output"]:prior.add_argument("--"+key,required=True)
    prior.add_argument("--steps",type=int,default=1000);prior.add_argument("--hidden-dim",type=int,default=128)
    prior.add_argument("--layers",type=int,default=2);prior.add_argument("--dropout",type=float,default=.1)
    prior.add_argument("--learning-rate",type=float,default=1e-3);prior.add_argument("--mask-fraction",type=float,default=.2)
    prior.add_argument("--relation-weight",type=float,default=1.);prior.add_argument("--description-weight",type=float,default=1.)
    prior.add_argument("--seed",type=int,default=20261126);prior.add_argument("--device",default="cpu")
    prepare=sub.add_parser("prepare",help="stream counts into fixed first-encoder cell readouts")
    prepare.add_argument("--input-h5ad",required=True);prepare.add_argument("--prior-checkpoint",required=True);prepare.add_argument("--output",required=True)
    for key,default in [("counts-layer","counts"),("gene-key","gene_symbol"),("donor-key","donor_id"),("condition-key","condition"),("cell-type-key","cell_type"),("context-key","brain_region"),("control-label","control"),("disease-label","ASD")]:
        prepare.add_argument("--"+key,default=default)
    prepare.add_argument("--chunk-size",type=int,default=256)
    prepare.add_argument("--class-labels",nargs="+")
    prepare.add_argument("--exclude-donors",nargs="*",default=[])
    train=sub.add_parser("train",help="joint disease SupCon and diagnosis-head training; E1 frozen")
    for key in ["prior-checkpoint","prepared","splits","output"]:train.add_argument("--"+key,required=True)
    for key,default in [("steps",2000),("seed",20261126),("cells-per-bag",8),("min-cells",20),("donors-per-class",2),("disease-dim",128),("projection-dim",64)]:train.add_argument("--"+key,type=int,default=default)
    for key,default in [("contrastive-weight",.1),("temperature",.1),("learning-rate",1e-3)]:train.add_argument("--"+key,type=float,default=default)
    train.add_argument("--device",default="cpu")
    train.add_argument("--num-classes",type=int)
    train.add_argument("--classification-min-cells",type=int)
    train.add_argument("--checkpoint-selection",choices=["last","best_validation_loss"],default="last")
    train.add_argument("--validation-every",type=int,default=0)
    smoke=sub.add_parser("smoke",help="SYNTHETIC gradient/wiring check, not biological training")
    smoke.add_argument("--output",required=True);smoke.add_argument("--seed",type=int,default=20261126)
    smoke.add_argument("--num-classes",type=int,default=3)
    args=vars(p.parse_args());stage=args.pop("stage")
    if stage=="encode":
        from biobert_graph_contrastive.priors import load_node_tsv,encode_descriptions,save_feature_cache
        from biobert_graph_contrastive.pipeline import file_sha
        if Path(args["output"]).exists():raise FileExistsError(args["output"])
        genes,texts=load_node_tsv(args["nodes"])
        def progress(completed,total):
            if completed==total or completed%256==0:
                print(json.dumps({"stage":"BioBERT_encoding","completed_genes":completed,"total_genes":total}),flush=True)
        vectors,metadata=encode_descriptions(genes,texts,args["model"],revision=args["revision"],batch_size=args["batch_size"],max_length=args["max_length"],device=args["device"],local_files_only=args["local_only"],progress=progress)
        metadata.update({"node_table":str(Path(args["nodes"]).resolve()),"node_table_sha256":file_sha(args["nodes"])})
        model_manifest=Path(args["model"])/"asset_manifest.json"
        if model_manifest.is_file():
            metadata["model_asset_manifest_sha256"]=file_sha(model_manifest)
            metadata["model_asset_provenance"]=json.loads(model_manifest.read_text())
        save_feature_cache(args["output"],genes,vectors,metadata);result={"feature_cache":args["output"],"genes":len(genes)}
    elif stage=="pretrain":
        from biobert_graph_contrastive.pipeline import pretrain_prior
        result={"first_encoder_checkpoint":str(pretrain_prior(**args))}
    elif stage=="prepare":
        from biobert_graph_contrastive.pipeline import prepare_h5ad_readouts
        args["input_path"]=args.pop("input_h5ad");result={"prepared":str(prepare_h5ad_readouts(**args))}
    elif stage=="train":
        from biobert_graph_contrastive.pipeline import train_disease
        result={"run":str(train_disease(**args))}
    else:
        from biobert_graph_contrastive.smoke import run_smoke
        report=run_smoke(**args);result={"passed":report["passed"],"scope":report["scope"]}
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":main()
