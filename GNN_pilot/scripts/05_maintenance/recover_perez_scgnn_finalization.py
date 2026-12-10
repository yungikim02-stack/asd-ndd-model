#!/usr/bin/env python3
"""Finalize the one blocked trained Perez encoder without another update.

Keep frozen scientific modules/checkpoint bytes, labels, graph, training config,
and the original callback tolerances. Only CPU inference context batching is
aligned with the existing single-context perturbation callback.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Common/src"), str(ROOT / "GNN_pilot/P2/src")]

import numpy as np
import torch
from torch import nn
from asd_ndd.gnn_benchmark.data import sha256_file, write_json
from gnn_p2 import perez_full_training as frozen

RUN = ROOT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_perez_all_div/perez/scgnn/pair_0/seed_20261112"
PROOF = ROOT / "Common/provenance/p2_perez_recovery_20261120"
EXPECTED_CHECKPOINT = "4610a4565710578272bb1881a4f7ced0daa5610c2829dc18abea00f042cb1fc4"
EXPECTED_RESUME = "e04e12604b33df815f26b36bc42ac9041b4f3cf791a8eebec62bfd246e5a3cc2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    PROOF.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(Path(__file__))
    old = json.loads((RUN / "manifest.json").read_text())
    if old.get("status") == "completed":
        record = json.loads((RUN / "finalization_recovery_validation.json").read_text())
        assert record["passed"] and sha256_file(RUN / "checkpoint.pt") == EXPECTED_CHECKPOINT
        assert all(sha256_file(RUN / name) == h for name, h in old["final_artifact_sha256"].items())
        print(json.dumps({"status": "already_completed", "weights_retrained": False}), flush=True)
        return
    assert not (RUN / "completion.json").exists(), "An evaluated run must never be overwritten."
    assert sha256_file(RUN / "checkpoint.pt") == EXPECTED_CHECKPOINT
    assert sha256_file(RUN / "resume.pt") == EXPECTED_RESUME
    resume = torch.load(RUN / "resume.pt", map_location="cpu")
    checkpoint = torch.load(RUN / "checkpoint.pt", map_location="cpu")
    training = resume["metadata"]
    assert training["model"] == "scgnn" and training["split_id"] == "pair_0" and training["seed"] == 20261112
    assert training["completed_updates"] == training["requested_updates"] == 3000
    assert training["config"] == checkpoint["config"] == old["config"]
    assert training["source_sha256"] == checkpoint["source_sha256"] == frozen.source_hashes()
    assert all(torch.equal(value, checkpoint["encoder"][key]) for key, value in resume["encoder"].items())
    assert all(torch.equal(value, checkpoint["head"][key]) for key, value in resume["head"].items())
    updates = [int(line.split("\t", 1)[0]) for line in (RUN / "training.tsv").read_text().splitlines()[1:] if line.strip()]
    assert updates[-1] == 3000 and len(updates) == len(set(updates))
    backup = PROOF / "before"
    backup.mkdir(exist_ok=True)
    for item in RUN.rglob("*"):
        if item.is_file():
            destination = backup / item.relative_to(RUN)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, destination)
            assert sha256_file(item) == sha256_file(destination)
    before = {str(p.relative_to(backup)): sha256_file(p) for p in backup.rglob("*") if p.is_file()}
    write_json(PROOF / "before_sha256.json", before)
    start = time.monotonic()
    predictor = frozen.load_predictor(RUN, device="cpu")
    readout_config = dict(training["config"], inference_context_batch_size=1)
    assert {k: v for k, v in readout_config.items() if k != "inference_context_batch_size"} == training["config"]
    predictor.encoder.config = readout_config
    original = np.asarray(predictor.baseline)
    canonical = frozen.encode_all(predictor.encoder, "scgnn", predictor.data, readout_config, "cpu")
    repeat = frozen.encode_all(predictor.encoder, "scgnn", predictor.data, readout_config, "cpu")
    assert np.array_equal(canonical, repeat), "Full CPU readout must reproduce exactly."
    assert canonical.shape == (97412, 32) and np.isfinite(canonical).all()
    predictor.baseline = canonical
    validation = frozen._validate(predictor)
    write_json(PROOF / "candidate_original_tolerance_validation.json", validation)
    assert validation["passed"] and validation["atol"] == 2e-5 and validation["rtol"] == 2e-4
    # Predefined additional audit: original per-type checks plus fixed random
    # rows, without selecting queries based on diagnosis or observed errors.
    rng = np.random.default_rng(20261120)
    checks = []
    for q in sorted(set(rng.choice(97412, 64, replace=False).tolist() + [0, 97411])):
        actual = predictor.reencode(q, predictor.data["counts"].getrow(q), force=True)
        again = predictor.reencode(q, predictor.data["counts"].getrow(q), force=True)
        okay = np.allclose(actual, canonical[q], atol=2e-5, rtol=2e-4) and np.array_equal(actual, again)
        checks.append({"query_index": q, "passed": bool(okay), "max_abs_error": float(np.max(np.abs(actual - canonical[q])))})
    assert all(row["passed"] for row in checks)
    assert all(torch.equal(value, checkpoint["encoder"][key]) for key, value in frozen.compact_encoder_state(predictor.encoder).items())
    head = nn.Linear(32, 1)
    head.load_state_dict(checkpoint["head"])
    head.eval()
    with torch.no_grad():
        scores = head(torch.as_tensor(canonical)).numpy().ravel()
    delta = canonical.astype(np.float64) - original
    recovery = {"passed": True, "status": "passed", "model": "scgnn", "split_id": "pair_0", "seed": 20261112,
        "reason": "Native GAT global softmax shift and finite denominator epsilon can make disconnected-context batching affect readout; align CPU canonical readout to the existing one-context callback.",
        "completed_updates": 3000, "new_gradient_updates": 0, "weights_retrained": False,
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "resume_sha256": EXPECTED_RESUME,
        "frozen_sources_unchanged": True, "training_config_unchanged": True,
        "original_training_config": training["config"], "effective_readout_config": readout_config,
        "only_config_addition": {"inference_context_batch_size": 1},
        "callback_tolerance_unchanged": {"atol": 2e-5, "rtol": 2e-4},
        "original_validator": validation, "additional_fixed_random_queries": checks,
        "all_cell_readout_repeated_bitwise": True,
        "batch32_vs_context1_max_abs": float(np.max(np.abs(delta))),
        "batch32_vs_context1_max_cell_l2": float(np.max(np.linalg.norm(delta, axis=1))),
        "batch32_vs_context1_mean_cell_l2": float(np.mean(np.linalg.norm(delta, axis=1))),
        "backup": str(backup), "recovery_source_sha256": source_hash,
        "elapsed_seconds": time.monotonic() - start, "finished_unix": time.time()}
    assert sha256_file(RUN / "checkpoint.pt") == EXPECTED_CHECKPOINT
    assert sha256_file(RUN / "resume.pt") == EXPECTED_RESUME
    frozen._atomic_array(RUN / "embedding.npy", canonical)
    frozen._atomic_array(RUN / "head_scores.npy", scores)
    write_json(RUN / "frozen_reencoding_validation.json", validation)
    write_json(RUN / "finalization_recovery_validation.json", recovery)
    canonical_record = {"status": "complete", "pipeline": "P2", "protocol": frozen.PROTOCOL,
        "canonical_device": "cpu", "training_device": training["device"],
        "cpu_embedding_sha256": sha256_file(RUN / "embedding.npy"), "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "embedding_shape": list(canonical.shape), "cpu_callback_validation": validation,
        "weights_retrained": False, "inference_context_batch_size": 1,
        "recovery_validation_sha256": sha256_file(RUN / "finalization_recovery_validation.json")}
    write_json(RUN / "cpu_canonicalization.json", canonical_record)
    metadata = copy.deepcopy(training)
    metadata.update(status="completed", config=readout_config, completed_updates=3000,
        embedding_shape=list(canonical.shape), frozen_reencoding_validated=True,
        cpu_canonical_embedding=True, finalization_phase="complete",
        finished_at_unix=time.time(), finalization_elapsed_seconds=time.monotonic() - start,
        finalization_recovery={"source": str(Path(__file__).resolve().relative_to(ROOT)), "source_sha256": source_hash,
            "validation": "finalization_recovery_validation.json", "training_config": training["config"],
            "inference_context_batch_size": 1, "new_gradient_updates": 0, "weights_retrained": False})
    names = ["embedding.npy", "head_scores.npy", "checkpoint.pt", "cpu_canonicalization.json",
             "frozen_reencoding_validation.json", "finalization_recovery_validation.json"]
    metadata["final_artifact_sha256"] = {name: sha256_file(RUN / name) for name in names}
    write_json(RUN / "manifest.json", metadata)
    write_json(RUN / "status.json", metadata)
    # Keep the original completed-update resume checkpoint as evidence.
    assert sha256_file(RUN / "checkpoint.pt") == EXPECTED_CHECKPOINT
    assert sha256_file(RUN / "resume.pt") == EXPECTED_RESUME
    write_json(PROOF / "recovery_validation.json", recovery)
    print(json.dumps({"status": "completed", "shape": list(canonical.shape), "new_gradient_updates": 0,
                      "weights_retrained": False, "max_readout_change": recovery["batch32_vs_context1_max_abs"]}), flush=True)


if __name__ == "__main__":
    main()
