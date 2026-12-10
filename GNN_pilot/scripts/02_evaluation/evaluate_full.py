#!/usr/bin/env python3
"""Stage-based CLI; dataset-specific defaults and scientific implementations are preserved."""
from pathlib import Path
import argparse
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"Common/src"), str(ROOT/"GNN_pilot/P2/src")]

def main():
    if "--list" in sys.argv[1:]:
        print("\n".join(['perez', 'velmeshev'])); return
    if "--dry-run" in sys.argv[1:]:
        print(json.dumps({"dry_run": True, "entrypoint": str(Path(__file__).resolve().relative_to(ROOT)), "arguments": [x for x in sys.argv[1:] if x != "--dry-run"], "note": "Routing preview only; no input validation, download, training or result writes."})); return
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["perez", "velmeshev"])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prepared")
    parser.add_argument("--query-cap", type=int, default=2)
    parser.add_argument("--controls", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--pca-reference", action="store_true")
    parser.add_argument("--no-extras", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    from threadpoolctl import threadpool_limits
    if args.dataset == "perez":
        from asd_ndd.gnn_benchmark.perez_full_evaluation import evaluate_run
    else:
        from asd_ndd.gnn_benchmark.velmeshev_full_evaluation import evaluate_run
    with threadpool_limits(limits=args.threads):
        result = evaluate_run(args.run_dir, args.prepared, args.query_cap, args.controls,
                              extras=not args.no_extras, pca_reference=args.pca_reference)
    print({"status": result["status"], "run_dir": args.run_dir,
           "macro_auroc": result["evaluation"]["macro_auroc"]}, flush=True)


if __name__ == "__main__": main()
