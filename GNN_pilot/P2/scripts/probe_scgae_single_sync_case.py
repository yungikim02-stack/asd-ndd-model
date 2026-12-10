#!/usr/bin/env python3
"""One CPU-only, isolated actual P2 port fit with optimizer-boundary capture."""
from pathlib import Path
import argparse, csv, hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Common/src"), str(ROOT / "GNN_pilot/P2/src")]
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["velmeshev", "perez"], required=True)
parser.add_argument("--mode", choices=["original", "single_sync"], required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--python-seed", type=int)
args = parser.parse_args()
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                  OPENBLAS_NUM_THREADS="2", TF_NUM_INTRAOP_THREADS="2",
                  TF_NUM_INTEROP_THREADS="1", TF_CPP_MIN_LOG_LEVEL="2")
import numpy as np
import torch
import random
from asd_ndd.gnn_benchmark.data import write_json, sha256_file
from gnn_p2 import training
from gnn_p2.gradient_guard import build_single_sync_train
from gnn_p2.scgae_torch_training import train

out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
source_paths = [ROOT / f"GNN_pilot/P2/src/gnn_p2/{name}.py"
                for name in ["training", "runtime", "scgae_torch_training"]]
before = {str(p): sha256_file(p) for p in source_paths}
transformed, proof = build_single_sync_train(out / "generated_train.py")
if args.mode == "single_sync":
    training.train = transformed
write_json(out / "probe_backend.json", {**proof, "active": args.mode == "single_sync"})

def clone(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(clone(item) for item in value)
    return value

captures = []
original_step = torch.optim.AdamW.step

def capture_step(optimizer, *positional, **keywords):
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    record = {
        "parameters_before": [clone(p) for p in parameters],
        "gradients": [clone(p.grad) if p.grad is not None else None for p in parameters],
        "torch_rng_before": torch.get_rng_state().clone(),
        "numpy_rng_before": clone(np.random.get_state()),
        "python_rng_before": random.getstate(),
    }
    result = original_step(optimizer, *positional, **keywords)
    record.update(parameters_after=[clone(p) for p in parameters],
                  optimizer_state=clone(optimizer.state_dict()),
                  torch_rng_after=torch.get_rng_state().clone(),
                  numpy_rng_after=clone(np.random.get_state()))
    record["python_rng_after"] = random.getstate()
    captures.append(record)
    return result

torch.optim.AdamW.step = capture_step
if args.python_seed is not None:
    random.seed(args.python_seed)
metadata = train(ROOT / "Common/data/metadata/gnn_benchmark_v1" / args.dataset,
                 "seed_20261105_fold_0" if args.dataset == "velmeshev" else "pair_0",
                 20261111, 2, out, device="cpu", threads=2)
torch.optim.AdamW.step = original_step
assert len(captures) == 2
torch.save(captures, out / "optimizer_boundary_captures.pt")
with (out / "training.tsv").open() as stream:
    losses = [{key: float(row[key]) for key in ["loss", "diagnosis_loss", "ranking_loss", "active_hinge_fraction"]}
              for row in csv.DictReader(stream, delimiter="\t")]
report = {"dataset": args.dataset, "mode": args.mode, "status": "completed",
          "updates": 2, "device": "cpu", "losses": losses,
          "core_sources_unchanged": all(sha256_file(Path(p)) == digest for p, digest in before.items()),
          "capture_count": len(captures), "sources_before": before,
          "frozen_reencoding_validated": metadata["frozen_reencoding_validated"],
          "production_training_path_used": True,
          "extra_initialization_or_rng_seed_applied": args.python_seed is not None,
          "python_seed": args.python_seed}
write_json(out / "probe_case.json", report)
print(json.dumps(report, indent=2), flush=True)
