#!/usr/bin/env python3
"""P1 CGCompass native objectives with its exact official optimizer preset."""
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
    parser.add_argument("--model",choices=["cgc"],default="cgc")
    parser.add_argument("--seed",type=int,default=20261111)
    parser.add_argument("--updates",type=int,default=3000)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    if args.device=="cpu":os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    from gnn_p1.cgc_native_optimizer import run
    path=run(args.prepared,args.model,args.seed,args.updates,args.out,args.device,args.threads)
    metadata=json.loads((path/"manifest.json").read_text())
    print(json.dumps({k:metadata[k] for k in ["status","model","dataset","optimizer_updates","optimizer_backend","elapsed_seconds"]}),flush=True)


if __name__=="__main__":main()
