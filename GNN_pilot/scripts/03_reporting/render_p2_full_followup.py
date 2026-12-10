#!/usr/bin/env python3
"""Generate figures and publish both full P2 reports after independent audit."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NUMBA_NUM_THREADS", str(args.threads))
    from threadpoolctl import threadpool_limits
    from asd_ndd.gnn_benchmark.p2_full_followup_reports import publish
    with threadpool_limits(limits=args.threads):
        result = publish(args.protocol, args.output)
    print({"status": result["status"], "datasets": result["datasets"]}, flush=True)


if __name__ == "__main__":
    main()
