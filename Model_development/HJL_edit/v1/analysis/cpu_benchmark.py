#!/usr/bin/env python3
"""CPU-only FP32 feasibility benchmark; never computes KD clinical-axis scores."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import importlib
import json
import os
import sys
import time
from types import SimpleNamespace

# Hide every CUDA device before importing torch, including the failed GPU0.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import numpy as np
from scipy import sparse
import torch

V1 = Path(__file__).resolve().parents[1]
HJL = V1.parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=V1 / "reports/v0_vs_v1/cpu_feasibility.json")
    parser.add_argument("--quick", action="store_true", help="Only threads8, batch8, SDPA")
    args = parser.parse_args()
    os.nice(19)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    source = HJL / "v0/results/v0_transformer_both_raw_s0"
    source_protocol = read(source / "protocol.json")
    cache = HJL / "v0/monitor/cache_eval"
    names = read(cache / "names.json")
    with np.load(cache / "metadata.npz", allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files if key != "fold"}
    data = SimpleNamespace(names=names, **metadata)
    sys.path.insert(0, str(HJL / "v0/src"))
    from hjl_edit.bootstrap import activate_vendor
    activate_vendor()
    from hjl_edit.workflow import build_model
    with np.load(HJL / "v0/assets/knowledge.npz", allow_pickle=False) as archive:
        knowledge = {key: archive[key] for key in archive.files}
    model = build_model(source_protocol["configuration"], knowledge, data, "cpu").float()
    checkpoint = torch.load(source / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint["identity_sha256"] != source_protocol["identity_sha256"]:
        raise ValueError("Frozen v0 checkpoint identity mismatch")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        prior = model.prior().detach()
    X = sparse.load_npz(cache / "expression.npz").tocsr()
    with np.load(V1 / "reports/v0_vs_v1/kd/panel.npz", allow_pickle=False) as archive:
        selected = archive["selected_rows"]
    full_counts = dict(KD_cells=177051, train_axis_cells=37328, baseline_cells=991, two_audit_permutations_cells=1982)
    report = {"benchmark_only": True, "complete": False, "CUDA_VISIBLE_DEVICES": "",
        "dtype": "float32", "autocast": False, "nice": os.nice(0), "torch_version": str(torch.__version__),
        "started_local": datetime.now().astimezone().isoformat(), "estimated_work_per_model": full_counts,
        "checkpoint_sha256": sha(source / "best.pt"), "source_sha256": sha(__file__),
        "note": "v0/v1 share the same CellModel architecture; gene priors cached once. Two-model time is extrapolation, not a completed evaluation.", "measurements": []}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".json.partial")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output)

    configs = [(8, 8, False)] if args.quick else [(8, 8, False), (8, 8, True), (8, 32, False), (16, 8, False), (16, 32, False)]
    save()
    for threads, batch_size, fastpath in configs:
        torch.set_num_threads(threads)
        torch.backends.mha.set_fastpath_enabled(fastpath)
        rows = selected[:batch_size]
        x = torch.from_numpy(X[rows].toarray())
        cond = {key: torch.from_numpy(metadata[key][rows]) for key in ("age", "sex", "region", "species", "dataset")}

        def encode(order):
            index = torch.as_tensor(order, dtype=torch.long)
            return model.embed(x[index], {key: value[index] for key, value in cond.items()}, prior).numpy().copy()

        started = time.monotonic()
        with torch.inference_mode():
            base = encode(np.arange(batch_size))
        cold = time.monotonic() - started
        print(json.dumps({"stage": "cpu_warmup_done", "threads": threads, "batch_size": batch_size, "mha_fastpath": fastpath, "seconds": cold}), flush=True)
        started = time.monotonic()
        with torch.inference_mode():
            repeated = encode(np.arange(batch_size))
        elapsed = time.monotonic() - started
        max_drift = float(np.max(abs(repeated - base)))
        for seed in (0, 1):
            order = np.random.default_rng(seed).permutation(batch_size)
            with torch.inference_mode():
                permuted = encode(order)
            max_drift = max(max_drift, float(np.max(abs(permuted - base[order]))))
        per_cell = elapsed / batch_size
        total = sum(full_counts.values()) * per_cell
        measurement = {"threads": threads, "batch_size": batch_size, "mha_fastpath": fastpath,
            "backend": "native transformer fastpath" if fastpath else "MHA fastpath disabled; CPU scaled-dot-product attention",
            "cold_forward_seconds": cold, "warm_forward_seconds": elapsed, "seconds_per_cell": per_cell,
            "no_op_and_two_permutation_max_abs_delta_z": max_drift, "cache_audit_passed": max_drift <= 1e-6,
            "estimated_seconds_per_model": total, "estimated_two_model_hours": 2 * total / 3600,
            "estimated_KD_seconds_per_model": full_counts["KD_cells"] * per_cell}
        report["measurements"].append(measurement)
        save()
        print(json.dumps(measurement), flush=True)
    report["complete"] = True
    report["best_estimated_two_model_hours"] = min(q["estimated_two_model_hours"] for q in report["measurements"] if q["cache_audit_passed"])
    save()


if __name__ == "__main__":
    main()
