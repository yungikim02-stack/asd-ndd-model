#!/usr/bin/env python
"""Run one P1 model using the current preprocessing/optimizer contract."""
from pathlib import Path
import argparse
import runpy
import sys

PROJECT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PROJECT/"Common/src"),str(PROJECT/"GNN_pilot/P1/src")]

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model")
    selected,_=parser.parse_known_args()
    scripts={"scgae":"train_scgae_scaled.py","cgc":"train_cgc_native_optimizer.py"}
    if selected.model in scripts:
        runpy.run_path(str(Path(__file__).with_name(scripts[selected.model])),run_name="__main__")
    else:
        from gnn_p1.training import main as native_main
        native_main()

if __name__=="__main__":main()
