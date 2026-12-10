#!/usr/bin/env python3
"""Stage-based CLI; dataset-specific defaults and scientific implementations are preserved."""
from pathlib import Path
import argparse
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"Common/src"), str(ROOT/"GNN_pilot/P2/src")]

def perez():
    from asd_ndd.gnn_benchmark.perez_full_data import DEFAULT_OUTPUT, prepare_full_perez
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--hvg", type=int, default=2000)
    parser.add_argument("--skip-priors", action="store_true")
    args = parser.parse_args()
    path = prepare_full_perez(args.output, seed=args.seed, n_hvg=args.hvg,
                              threads=args.threads, prepare_priors=not args.skip_priors)
    print(path, flush=True)


def velmeshev():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Common/data/metadata/gnn_benchmark_velmeshev_full_v1/velmeshev")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--hvg", type=int, default=2000)
    parser.add_argument("--skip-priors", action="store_true")
    args = parser.parse_args()
    os.environ.update({name: str(args.threads) for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
    from asd_ndd.gnn_benchmark.velmeshev_full_data import prepare_full_velmeshev
    print(prepare_full_velmeshev(args.output, seed=args.seed, n_hvg=args.hvg,
                                threads=args.threads, prepare_priors=not args.skip_priors), flush=True)


def main():
    if "--list" in sys.argv[1:]:
        print("\n".join(['perez', 'velmeshev'])); return
    if "--dry-run" in sys.argv[1:]:
        print(json.dumps({"dry_run": True, "entrypoint": str(Path(__file__).resolve().relative_to(ROOT)), "arguments": [x for x in sys.argv[1:] if x != "--dry-run"], "note": "Routing preview only; no input validation, download, training or result writes."})); return
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--dataset", required=True, choices=["perez", "velmeshev"])
    if any(x in sys.argv for x in ("-h", "--help")) and "--dataset" not in sys.argv:
        parser.print_help(); return
    args, rest = parser.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    {"perez": perez, "velmeshev": velmeshev}[args.dataset]()

if __name__ == "__main__": main()
