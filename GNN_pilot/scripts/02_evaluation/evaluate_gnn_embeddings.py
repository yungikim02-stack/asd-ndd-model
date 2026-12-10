#!/usr/bin/env python
"""Evaluate frozen embeddings in exact prepared GNN benchmark cell order."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Common/src"))
from asd_ndd.gnn_benchmark.evaluation import evaluate_embedding

if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--embedding", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split-id")
    p.add_argument("--pipeline", default="unknown")
    p.add_argument("--model", default="unknown")
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--no-distribution", action="store_true")
    a = p.parse_args()
    print(evaluate_embedding(a.embedding, a.prepared, a.output, split_id=a.split_id, pipeline=a.pipeline,
                             model=a.model, seed=a.seed, bootstrap=a.bootstrap, distribution=not a.no_distribution))
