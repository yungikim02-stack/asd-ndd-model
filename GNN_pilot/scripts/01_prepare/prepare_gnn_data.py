#!/usr/bin/env python
"""Prepare exact, read-only singlet cohorts for P1 and P2 GNN comparisons."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Common/src"))
from asd_ndd.gnn_benchmark.data import prepare_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset", choices=["velmeshev", "perez", "both"], default="both")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--hvg", type=int, default=2000)
    args = parser.parse_args()
    for name in ["velmeshev", "perez"] if args.dataset == "both" else [args.dataset]:
        output = None if args.output_root is None else args.output_root / name
        print("PREPARE", name, prepare_dataset(name, output=output, n_hvg=args.hvg), flush=True)
