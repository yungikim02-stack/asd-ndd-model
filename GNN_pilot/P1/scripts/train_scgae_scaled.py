#!/usr/bin/env python3
"""P1 native scGAE with the restored, frozen global gene-scaling step."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P1/src")]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--model",choices=["scgae"],default="scgae")
    parser.add_argument("--seed",type=int,default=20261111)
    parser.add_argument("--updates",type=int,default=3000)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",choices=["cpu"],default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]=str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    from gnn_p1.scgae_scaled import run
    path=run(args.prepared,args.model,args.seed,args.updates,args.out,args.device,args.threads)
    manifest=json.loads((path/"manifest.json").read_text())
    print(json.dumps({k:manifest[k] for k in ["status","model","dataset","optimizer_updates","preprocessing_backend","elapsed_seconds"]}),flush=True)


if __name__=="__main__":main()
