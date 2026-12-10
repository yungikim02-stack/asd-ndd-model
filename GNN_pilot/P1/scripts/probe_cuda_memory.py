#!/usr/bin/env python3
"""Isolated P1 CUDA probe: <=5% allocator and <=2 GiB of this PID's memory.

Never sends a signal to another process. The unchanged native trainer performs
short updates, complete-cohort inference and checkpoint serialization. A fresh
runtime then validates forced original-count paths against the saved embedding.
"""
from pathlib import Path
import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
import traceback

PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PROJECT / "Common/src"), str(PROJECT / "GNN_pilot/P1/src")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["scnet", "scgnn", "cgc", "gcn", "mlp"])
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--dataset", choices=["velmeshev", "perez"], default="velmeshev")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    out = Path(args.out or PROJECT / f"GNN_pilot/P1/results/archive/probes/cuda_memory_probe_{args.model}_gpu{args.gpu}_v1")
    out.mkdir(parents=True, exist_ok=True)
    result = {"pid": os.getpid(), "pipeline": "P1", "model": args.model, "dataset": args.dataset,
              "gpu_visible": args.gpu, "per_process_allocator_fraction": .05,
              "own_process_limit_mib": 2048, "other_processes_modified": False,
              "core_sources_modified": False, "peak_own_nvidia_mib": 0,
              "requested_updates": args.updates}
    stop = threading.Event()

    def save():
        tmp = out / "gpu_probe.json.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(out / "gpu_probe.json")

    def monitor():
        while not stop.is_set():
            try:
                rows = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    text=True, timeout=3,
                )
                for row in rows.strip().splitlines():
                    pid, memory = [v.strip() for v in row.split(",")]
                    if pid == str(os.getpid()):
                        value = int(memory)
                        result["peak_own_nvidia_mib"] = max(result["peak_own_nvidia_mib"], value)
                        if value > 2048:
                            result.update(status="stopped_own_process_memory_limit", current_own_mib=value)
                            save()
                            os._exit(72)
                save()
            except Exception as error:
                result["monitor_last_error"] = repr(error)
            stop.wait(.25)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        import torch
        import numpy as np
        from asd_ndd.gnn_benchmark.data import sha256_file
        import gnn_p1.training as native
        source_sha = sha256_file(Path(native.__file__))
        torch.cuda.set_per_process_memory_fraction(.05, device=0)
        torch.cuda.reset_peak_memory_stats(0)
        begin = time.monotonic()
        prepared = PROJECT / "Common/data/metadata/gnn_benchmark_v1" / args.dataset
        native.run(prepared, args.model, 20261111, args.updates, out, device="cuda:0", threads=args.threads)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        runtime = native.load_runtime(out, prepared, device="cuda:0")
        stored = np.load(out / "embedding.npy")
        indices = []
        for _, part in runtime.data["obs"].groupby("cell_type", sort=True):
            indices.extend(part.index.to_numpy()[:2])
        indices.append(int(runtime.contexts[-1]["indices"][0]))
        checks = []
        for q in sorted(set(map(int, indices))):
            actual = runtime.reencode(q, runtime.data["counts"].getrow(q), "library_fixed")
            expected = stored[q]
            checks.append({"query_index": q, "max_abs_error": float(np.max(np.abs(actual - expected))),
                           "passed": bool(np.allclose(actual, expected, atol=2e-5, rtol=2e-4))})
        torch.cuda.synchronize()
        passed = all(c["passed"] for c in checks)
        result.update(status="completed" if passed else "failed_frozen_reload_validation",
                      wall_seconds=time.monotonic() - begin, embedding_shape=list(stored.shape),
                      forced_frozen_reload_checks=checks, frozen_reload_passed=passed,
                      core_training_sha256=source_sha,
                      core_training_source_unchanged=source_sha == sha256_file(Path(native.__file__)),
                      peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0))
        if not passed:
            raise AssertionError("P1 GPU checkpoint failed forced frozen original-count replay.")
    except Exception as error:
        result.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        if "torch" in locals() and torch.cuda.is_initialized():
            result.update(peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(0),
                          peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0))
        print(traceback.format_exc(), flush=True)
    finally:
        stop.set()
        watcher.join(timeout=4)
        save()
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
