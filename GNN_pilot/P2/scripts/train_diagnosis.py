#!/usr/bin/env python3
"""Train one P2 model/diagnosis fold, preserving the entire singlet cohort."""
from pathlib import Path
import argparse
import json
import os
import sys

PROJECT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PROJECT/"Common/src"),str(PROJECT/"GNN_pilot/P2/src")]


def main():
    parser=argparse.ArgumentParser(description="Train one P2 fold. scGAE uses the scaled_v2 Torch backend with frozen full-cohort gene scaling.")
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--model",required=True,choices=["scnet","scgnn","scgae","cgc","gcn","mlp"],help="scgae selects spektral_equations_torch_scaled_v2; other models use the common P2 trainer.")
    parser.add_argument("--split-id",required=True)
    parser.add_argument("--seed",type=int,default=20261111)
    parser.add_argument("--updates",type=int,default=3000)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--config")
    args=parser.parse_args()
    if args.device=="cpu":os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    os.environ["MKL_NUM_THREADS"]=str(args.threads)
    config={}
    if args.config:
        import yaml
        config=yaml.safe_load(Path(args.config).read_text())
        config=config.get("model_config",config)
    try:
        if args.model=="scgae":
            from gnn_p2.scgae_torch_training import train
            result=train(args.prepared,args.split_id,args.seed,args.updates,args.out,args.device,args.threads,config)
        else:
            from gnn_p2.training import train
            result=train(args.prepared,args.model,args.split_id,args.seed,args.updates,args.out,args.device,args.threads,config)
        summary={key:result[key] for key in ["status","model","dataset","split_id","completed_updates","elapsed_seconds"]}
        summary.update({key:result[key] for key in ["encoder_backend","preprocessing_backend"] if key in result})
        print(json.dumps(summary),flush=True)
    except Exception as error:
        import traceback
        from asd_ndd.gnn_benchmark.data import write_json
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        status=json.loads((out/"status.json").read_text()) if (out/"status.json").exists() else {}
        write_json(out/"status.json",{**status,"status":"failed","error":repr(error),"traceback":traceback.format_exc()})
        raise


if __name__=="__main__":main()
