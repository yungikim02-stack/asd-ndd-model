#!/usr/bin/env python3
"""Resume one full-Velmeshev P2 fold; independent of the SSH terminal lifecycle."""
from pathlib import Path
import argparse
import json
import os
import sys

PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PROJECT / "Common/src"), str(PROJECT / "GNN_pilot/P2/src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--model", required=True, choices=["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"])
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--config")
    parser.add_argument("--context-batch-size", type=int, default=8)
    parser.add_argument("--gpu-memory-fraction", type=float, default=.45)
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[key] = str(args.threads)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("DGLBACKEND", "pytorch")
    config = {}
    if args.config:
        import yaml
        config = yaml.safe_load(Path(args.config).read_text())
        config = config.get("model_config", config)
    config["context_batch_size"] = args.context_batch_size
    import torch
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    from asd_ndd.gnn_benchmark.data import write_json
    from gnn_p2.velmeshev_full_training import train
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "training_device.json", {"device": args.device, "pid": os.getpid(),
                                              "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                              "max_allocator_fraction": args.gpu_memory_fraction if args.device.startswith("cuda") else None,
                                              "recorded_by": "train_velmeshev_full_v1"})
    try:
        result = train(args.prepared, args.model, args.split_id, args.seed, args.updates,
                       args.out, args.device, args.threads, config)
        print(json.dumps({key: result[key] for key in ["status", "model", "dataset", "split_id",
                                                       "completed_updates", "elapsed_seconds"]}), flush=True)
        return 0 if result["status"] == "completed" else 75
    except Exception as error:
        import traceback
        status = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
        write_json(out / "status.json", {**status, "status": "failed", "error": repr(error),
                                        "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
