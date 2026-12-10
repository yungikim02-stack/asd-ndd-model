#!/usr/bin/env python3
"""Evaluate one frozen P1/P2 run, including matched C3/C4 input changes."""
from pathlib import Path
import argparse
import gc
import json
import os
import sys
import datetime as dt

ROOT = Path(__file__).resolve().parents[3]
for path in [ROOT / "Common/src", ROOT / "GNN_pilot/P1/src", ROOT / "GNN_pilot/P2/src"]:
    sys.path.insert(0, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--pipeline", choices=["P1", "P2"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split-id")
    parser.add_argument("--query-cap", type=int, default=2)
    parser.add_argument("--controls", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    from threadpoolctl import threadpool_limits
    from asd_ndd.gnn_benchmark.data import write_json
    from asd_ndd.gnn_benchmark.evaluation import evaluate_embedding
    from asd_ndd.gnn_benchmark.perturbation import evaluate_perturbations
    from asd_ndd.gnn_benchmark.canonicalization import ensure_cpu_canonical
    out = Path(args.run_dir)
    training = json.loads((out / "manifest.json").read_text())
    updates = training.get("completed_updates", training.get("optimizer_updates", training.get("updates", 0)))
    if int(updates) != 3000 or training.get("status") not in {"complete", "completed"}:
        raise RuntimeError("Main evaluation requires a completed 3,000-update checkpoint.")
    ensure_cpu_canonical(out, args.prepared, args.pipeline)
    evaluation = out / "evaluation"
    protocol = "shared_supported128_v2"
    existing = [evaluation / "metrics/evaluation.json", evaluation / "metrics/perturbation.json"]
    legacy = any(path.exists() and json.loads(path.read_text()).get("evaluation_protocol") != protocol for path in existing)
    if legacy:
        archive = out / ("evaluation_legacy_supported512_v1_" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S"))
        evaluation.rename(archive)
        marker = out / "completion.json"
        if marker.exists():
            marker.rename(archive / "completion_legacy.json")
    evaluation.mkdir(exist_ok=True)
    with threadpool_limits(limits=args.threads):
        metrics_path = evaluation / "metrics/evaluation.json"
        if not metrics_path.exists():
            evaluate_embedding(out / "embedding.npy", args.prepared, evaluation,
                               split_id=args.split_id, pipeline=args.pipeline,
                               model=args.model, seed=args.seed, bootstrap=1000)
        gc.collect()
        perturb_path = evaluation / "metrics/perturbation.json"
        if not perturb_path.exists():
            from asd_ndd.gnn_benchmark.loaders import load_run_predictor
            adapter = load_run_predictor(out, args.prepared, args.pipeline, device="cpu")
            evaluate_perturbations(adapter, out / "embedding.npy", args.prepared,
                                  evaluation, split_id=args.split_id, query_cap=args.query_cap,
                                  matched_controls=args.controls, seed=args.seed)
        ev = json.loads(metrics_path.read_text())
        pert = json.loads(perturb_path.read_text())
        if ev.get("evaluation_protocol") != protocol or pert.get("evaluation_protocol") != protocol:
            raise RuntimeError("Evaluation/control support protocol mismatch.")
        if pert.get("status") not in {"completed", "complete"} or pert.get("c3_completed") is False or pert.get("c4_completed") is False:
            write_json(out / "completion.json", {"status": "incomplete_perturbation", "pipeline": args.pipeline,
                       "model": args.model, "seed": args.seed, "split_id": args.split_id,
                       "evaluation": ev, "perturbation": pert})
            raise RuntimeError(f"Frozen C3/C4 did not complete: {pert.get('status')}")
        write_json(out / "completion.json", {"status": "complete", "pipeline": args.pipeline,
                   "model": args.model, "seed": args.seed, "split_id": args.split_id,
                   "evaluation_protocol": protocol,
                   "evaluation": ev, "perturbation": pert})
    print(json.dumps({"status": "complete", "run_dir": str(out),
                      "macro_auroc": ev.get("macro_auroc"),
                      "perturbation_status": pert.get("status")}), flush=True)


if __name__ == "__main__":
    main()
