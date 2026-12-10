#!/usr/bin/env python3
"""Stage-based CLI; dataset-specific defaults and scientific implementations are preserved."""
from pathlib import Path
import argparse
import json
import os
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/"Common/src"), str(ROOT/"GNN_pilot/P2/src")]

def pseudobulk():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--dataset", choices=["velmeshev", "perez"], required=True)
    prepare.add_argument("--output", type=Path)
    prepare.add_argument("--source", type=Path)
    prepare.add_argument("--threads", type=int, default=2)
    fit = sub.add_parser("fit")
    fit.add_argument("--dataset", choices=["velmeshev", "perez"], required=True)
    fit.add_argument("--pb-root", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--protocol", type=Path, required=True)
    fit.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    # PyDESeq2's own workers use --threads; keep BLAS inside each worker at one.
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ[name] = "1"
    from asd_ndd.gnn_benchmark import p2_full_stats as stats
    if args.command == "prepare":
        result = stats.prepare_pseudobulk(args.dataset, args.output, args.source, args.threads)
        print(json.dumps({"status": "complete", "prepared": str(result)}), flush=True)
    else:
        result = stats.fit_pseudobulk_associations(args.dataset, args.pb_root, args.output,
                                                args.protocol, args.threads)
        print(json.dumps(result), flush=True)


def perturbation():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prepared")
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = str(args.threads)
    from threadpoolctl import threadpool_limits
    from asd_ndd.gnn_benchmark.p2_full_perturbation import run_perturbations
    with threadpool_limits(limits=args.threads):
        value = run_perturbations(args.run_dir, args.prepared, args.output, args.protocol)
    print({"status": value["status"], "computed_strata": value["computed_strata"]}, flush=True)


def formal_tests():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["velmeshev", "perez"], required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pseudobulk-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    from asd_ndd.gnn_benchmark.p2_full_stats import formal_tests
    result = formal_tests(args.dataset, args.prepared, args.run_root, args.pseudobulk_results,
                          args.output, args.protocol, args.threads)
    print({"status": result["status"], "dataset": args.dataset, "families": result["families"]}, flush=True)


def decomposition():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--prepared")
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = str(args.threads)
    from threadpoolctl import threadpool_limits
    from asd_ndd.gnn_benchmark.p2_full_decomposition import run_decomposition
    with threadpool_limits(limits=args.threads):
        value = run_decomposition(args.run_dir, args.prepared, args.output, args.protocol)
    print({"status": value["status"], "computed_strata": value["computed_strata"]}, flush=True)


def main():
    if "--list" in sys.argv[1:]:
        print("\n".join(['pseudobulk', 'perturbation', 'formal-tests', 'decomposition'])); return
    if "--dry-run" in sys.argv[1:]:
        print(json.dumps({"dry_run": True, "entrypoint": str(Path(__file__).resolve().relative_to(ROOT)), "arguments": [x for x in sys.argv[1:] if x != "--dry-run"], "note": "Routing preview only; no input validation, download, training or result writes."})); return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pseudobulk", "perturbation", "formal-tests", "decomposition"])
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help(); return
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    globals()[args.stage.replace("-", "_")]()

if __name__ == "__main__": main()
