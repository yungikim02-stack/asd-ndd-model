#!/usr/bin/env python3
"""Finalize all-Perez P2 reports after every required analysis has completed."""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20261112_perez_all_div")
    parser.add_argument("--prepared")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    from threadpoolctl import threadpool_limits
    from asd_ndd.gnn_benchmark.perez_full_reports import refresh
    with threadpool_limits(limits=args.threads):
        result = refresh(args.run_id, args.prepared, publish=not args.no_publish)
    print({"status": result["status"], "run_id": args.run_id, "neural_runs": result["neural_runs"]}, flush=True)


if __name__ == "__main__":
    main()
