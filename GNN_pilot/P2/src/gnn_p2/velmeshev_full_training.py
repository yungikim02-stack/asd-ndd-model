"""P2 full-Velmeshev trainer: all regions, all original types and ragged donors.

Exact common objective and context runtime are copied from frozen Perez6051.
The requested cohort has ragged eligible donor bags per fixed type. Each update
draws up to two donors per diagnosis/type before the common loss. This estimates
the fixed-logit objective without claiming full-bag BatchNorm equivalence.
Perez and old shared sources are untouched.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from asd_ndd.gnn_benchmark.data import sha256_file, write_json
from asd_ndd.gnn_benchmark.encoders import configuration, source_provenance
from asd_ndd.gnn_benchmark.execution import load_execution_data
from .runtime import TorchEncoder, FrozenPredictor, _adjacency, modified_execution_row
from .scgae_torch_training import (
    BACKEND as SCGAE_BACKEND, PREPROCESSING_BACKEND, ScGAETorchRuntime,
    _backend_metadata as scgae_backend_metadata,
)
from .training import torch_common_loss, _grad_audit

from asd_ndd.gnn_benchmark.velmeshev_full_data import load_full_velmeshev, support_tables
from .full_cohort_runtime_v1 import (
    compact_encoder_state, load_compact_encoder_state, _atomic_torch, _atomic_array,
    make_encoder, _context_batch, encode_selected, _attach_context_lookup, encode_all,
    FullPredictor, _validate, _rng_state, _restore_rng,
)

PROTOCOL = "p2_velmeshev_all_regions_v1"
MODEL_NAMES = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp")
PROJECT = Path(__file__).resolve().parents[4]

def source_hashes():
    import asd_ndd.gnn_benchmark.scgae_torch as equations
    import asd_ndd.gnn_benchmark.execution as execution
    import asd_ndd.gnn_benchmark.data as base_data
    import asd_ndd.gnn_benchmark.encoders as factories
    import asd_ndd.gnn_benchmark.scgae_scaling as scaling
    from . import runtime, scgae_torch_training, training, cgc_checkpointing, full_cohort_runtime_v1
    import asd_ndd.gnn_benchmark.velmeshev_full_data as preparation
    files = [Path(__file__), Path(runtime.__file__), Path(scgae_torch_training.__file__),
             Path(training.__file__), Path(equations.__file__), Path(execution.__file__),
             Path(cgc_checkpointing.__file__), Path(base_data.__file__),
             Path(factories.__file__), Path(scaling.__file__),
             Path(full_cohort_runtime_v1.__file__), Path(preparation.__file__)]
    # Pin all Python files of each imported official implementation, including
    # transitive feature/GAT modules. source_provenance's displayed subset is
    # therefore covered by the stricter resume/loader source fingerprint.
    vendor = PROJECT / "GNN_pilot/assets/source"
    for directory in ["scNET", "scGNN2", "scGAE", "CGCompass"]:
        files.extend(p for p in (vendor / directory).rglob("*.py") if ".git" not in p.parts)
    return {str(p.relative_to(PROJECT)): sha256_file(p) for p in sorted(set(files))}

def verify_prepared_artifacts(path):
    """Validate cheap base metadata and every materialized execution/prior file.

    Full counts/expression CSR were independently audited and are unused during
    training updates; avoid rehashing gigabytes per fold. Their parent manifest
    is still hash-pinned in both training and resume/load contracts.
    """
    path = Path(path)
    base = json.loads((path / "manifest.json").read_text())
    wanted = ["obs.tsv", "genes.tsv", "splits.json", "library_sizes.npy", "source_rows.npy"]
    for name in wanted:
        expected = base["artifact_sha256"].get(name)
        if expected is None or sha256_file(path / name) != expected:
            raise ValueError(f"Prepared base artifact changed or is unpinned: {name}")
    for manifest_name in ["execution_manifest.json", "prior_manifest.json"]:
        current = json.loads((path / manifest_name).read_text())
        for name, expected in current["artifact_sha256"].items():
            if sha256_file(path / name) != expected:
                raise ValueError(f"Prepared {manifest_name} artifact changed: {name}")
    return True

def full_split_sampler(data, split_id, seed, bag_size=8, min_cells=20, max_donors_per_class=2):
    """Fixed registered types, ragged eligible donor bags; all regions stay together."""
    obs = data["obs"]
    split = next(s for s in data["splits"] if s["id"] == split_id)
    donors = sorted(map(str, split["train"]))
    groups = obs[["donor_id", "y"]].drop_duplicates().set_index("donor_id").y
    if groups.index.duplicated().any():
        raise ValueError("A person has conflicting diagnosis.")
    types = list(map(str, data["manifest"]["diagnosis_cell_types"]))
    expected = support_tables(obs, data["splits"])
    if types != expected or not types:
        raise ValueError("Fixed primary type eligibility differs from the predeclared all-fold contract.")
    all_donors = sorted(map(str, obs.donor_id.unique()))
    if set(donors) & set(split["test"]) or set(donors) | set(split["test"]) != set(all_donors):
        raise ValueError("Invalid person partition.")
    sizes = obs.groupby(["cell_type", "donor_id"], observed=True).size()
    pools, y = [], []
    for typ in types:
        supported = [d for d in donors if int(sizes.get((typ, d), 0)) >= min_cells]
        labels = np.asarray([int(groups.loc[d]) for d in supported], dtype=np.int64)
        if set(labels) != {0, 1}:
            raise ValueError("A registered type lost a training diagnosis class: " + typ)
        test_labels = {int(groups.loc[d]) for d in split["test"] if int(sizes.get((typ, d), 0)) >= min_cells}
        if test_labels != {0, 1}:
            raise ValueError("A registered type lost a heldout diagnosis class: " + typ)
        pools.append([np.flatnonzero(obs.donor_id.eq(d) & obs.cell_type.eq(typ)) for d in supported])
        y.append(labels)
    if max_donors_per_class != 2:
        raise ValueError("The predeclared full-Velmeshev donor cap is two per diagnosis/type/update.")
    rng = np.random.default_rng(seed)
    exposure = [np.zeros(len(row), dtype=np.int64) for row in pools]
    def sample():
        bags = []
        for i, (row, labels) in enumerate(zip(pools, y)):
            selected = np.concatenate([rng.choice(np.flatnonzero(labels == condition),
                                       min(max_donors_per_class, int((labels == condition).sum())),
                                       replace=False) for condition in [0, 1]])
            exposure[i][selected] += 1
            bags.append([rng.choice(row[j], min(bag_size, len(row[j])), replace=False) for j in selected])
        return bags
    sample.exposure_counts = exposure
    eligibility = [{"cell_type": str(typ), "donor_id": d,
                    "condition": "ASD" if int(groups.loc[d]) else "control",
                    "cells": int(sizes.get((typ, d), 0)),
                    "passes_min_cells": int(sizes.get((typ, d), 0)) >= min_cells,
                    "used_in_loss": typ in types and d in donors and int(sizes.get((typ, d), 0)) >= min_cells,
                    "partition": "train" if d in donors else "test"}
                   for typ in sorted(obs.cell_type.unique()) for d in all_donors]
    return split, donors, types, y, pools, rng, sample, eligibility


def write_exposure(out, data, types, pools, labels, exposure, step, bag_size=8):
    rows = []
    for typ, pool_row, label_row, counts in zip(types, pools, labels, exposure):
        if len(counts) != len(pool_row) or (counts < 0).any() or (counts > int(step)).any():
            raise ValueError("Invalid donor/type exposure checkpoint values.")
        for condition in [0, 1]:
            n_class = int((label_row == condition).sum())
            if int(counts[label_row == condition].sum()) != min(2, n_class) * int(step):
                raise ValueError("Donor exposure totals do not match completed optimizer updates.")
        for pool, label, count in zip(pool_row, label_row, counts):
            n_class = int((label_row == label).sum())
            probability = min(2, n_class) / n_class
            rows.append({"cell_type": typ, "donor_id": str(data["obs"].iloc[int(pool[0])].donor_id),
                         "condition": "ASD" if int(label) else "control", "eligible_cells": len(pool),
                         "sampled_updates": int(count), "sampled_cells": int(count) * min(bag_size, len(pool)),
                         "sampling_probability_per_update": probability,
                         "expected_sampled_updates": int(step) * probability,
                         "exposed_at_least_once": bool(count > 0)})
    frame = pd.DataFrame(rows)
    path = Path(out) / "donor_type_training_exposure.tsv"
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, sep="\t", index=False); temporary.replace(path)
    return {"eligible_donor_type_groups": len(frame), "zero_exposure_groups": int((frame.sampled_updates == 0).sum()),
            "minimum_updates_per_group": int(frame.sampled_updates.min()), "maximum_updates_per_group": int(frame.sampled_updates.max())}


def ragged_common_loss(logits_by_type, labels_by_type):
    """Equal type average of the exact qualified class-balanced BCE/ranking.

    Each type has its own eligible donors and own all-positive/negative pairs.
    Donors with fewer than20 source cells of that type are not fabricated bags.
    """
    if len(logits_by_type) != len(labels_by_type) or not logits_by_type:
        raise ValueError("Missing registered type loss.")
    terms = [torch_common_loss(logits.unsqueeze(0), labels)
             for logits, labels in zip(logits_by_type, labels_by_type)]
    return tuple(torch.stack([term[i] for term in terms]).mean() for i in range(4))


def load_training_data(path):
    verify_prepared_artifacts(path)
    return load_full_velmeshev(path, counts=False)


def train(prepared, model, split_id, seed, updates, out, device="cpu", threads=4, config=None):
    if model not in MODEL_NAMES:
        raise ValueError(model)
    out, prepared = Path(out).resolve(), Path(prepared).resolve()
    out.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    metadata_path = out / "manifest.json"
    previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if previous.get("status") == "completed":
        if previous.get("source_sha256") != hashes or previous.get("completed_updates") != updates:
            raise ValueError("Completed run differs in source/update contract; use a new directory.")
        for name, digest in previous.get("final_artifact_sha256", {}).items():
            if sha256_file(out / name) != digest:
                raise ValueError(f"Completed artifact changed: {name}")
        return previous
    c = configuration(config)
    c.update(loss_bag_size=int(c.get("loss_bag_size", 8)), learning_rate=1e-4,
             weight_decay=1e-4, margin=1., ranking_weight=1.,
             context_batch_size=int(c.get("context_batch_size", 8)),
             context_checkpointing=bool(c.get("context_checkpointing", True)),
             cgc_batch_size=int(c.get("cgc_batch_size", 32)),
             scgae_scale=True, scgae_initialization_seed=int(seed), tf_threads=int(threads), max_donors_per_class=2)
    torch.set_num_threads(int(threads))
    # This Torch build aborts in C++ if the setter is called a second time in
    # the same process, even with the same value. Repeated API resume tests and
    # loader callers therefore check the current setting before the setter.
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    data = load_training_data(prepared)
    if len(data["obs"]) != 99634 or set(data["obs"].context.astype(str)) != {"ACC", "PFC"}:
        raise ValueError("P2 full-Velmeshev requires all 99,634 singlets and both original brain regions.")
    _attach_context_lookup(data)
    split, donors, types, y, pools, rng, sample, eligibility = full_split_sampler(
        data, split_id, seed, c["loss_bag_size"], max_donors_per_class=c["max_donors_per_class"])
    pd.DataFrame(eligibility).to_csv(out / "loss_bag_eligibility.tsv", sep="\t", index=False)
    loss_donors = {typ: [str(data["obs"].iloc[int(pool[0])].donor_id) for pool in row]
                   for typ, row in zip(types, pools)}
    metadata = {"pipeline": "P2", "protocol": PROTOCOL, "model": model, "dataset": "velmeshev",
                "split_id": split_id, "seed": int(seed), "requested_updates": int(updates),
                "prepared": str(prepared), "config": c, "device": device, "threads": int(threads),
                "train_donors": donors, "test_donors": list(map(str, split["test"])),
                "cells": len(data["obs"]), "all_cell_types": list(data["manifest"]["cell_types"]),
                "diagnosis_cell_types": types, "excluded_diagnosis_types": list(data["manifest"]["diagnosis_excluded_cell_types"]),
                "excluded_diagnosis_type_reason": "Only donor/type bags with >=20 pooled cells enter loss and diagnosis scoring; every original cell remains in graph and outputs",
                "diagnosis_training_type_denominator": len(types), "loss_donors_by_cell_type": loss_donors, "input_genes": len(data["feature_genes"]),
                "training_donor_sampler": "uniform_without_replacement_up_to_two_per_class_per_type_per_update;all_eligible_donors_retained",
                "max_donors_per_class_per_type_per_update": 2,
                "sampler_unbiasedness_scope": "conditional_fixed_logit_class_donor_type_objective;CGCompass_BN_training_statistics_depend_on_selected_microbatches",
                "scope": "all-region full-cohort-expression transductive diagnosis-label holdout",
                "architecture_track": "same compact encoders and priors; full-Velmeshev cohort; bounded disconnected-context execution",
                "loss": "equal fixed registered types; ragged eligible donors; class-balanced donor BCE + all within-type ASD/control donor-pair logit margin ranking",
                "diagnosis_feature": False, "evaluation_diagnosis_in_training_loss": False,
                "graph_topology_changed_during_training": False,
                "context_execution": "complete disconnected contexts containing loss cells only; native per-context operations; activation checkpointing; dropout RNG preserved on recomputation",
                "context_execution_dropout_trajectory_identical_to_full_cohort_forward": False,
                "source_sha256": hashes, "trainer_sha256": sha256_file(Path(__file__)),
                "runtime_sha256": sha256_file(Path(__file__).with_name("runtime.py")),
                "source_provenance": source_provenance(),
                "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
                "execution_manifest_sha256": sha256_file(prepared / "execution_manifest.json"),
                "prior_manifest_sha256": sha256_file(prepared / "prior_manifest.json"),
                "started_at_unix": previous.get("started_at_unix", time.time()),
                "status": "running", "completed_updates": 0,
                "cpu_canonical_embedding": True, "encoder_backend": SCGAE_BACKEND if model == "scgae" else "full_cohort_context_microbatch_v1"}
    if model == "cgc" and c.get("cgc_checkpointing", True):
        from .cgc_checkpointing import install_cgc_checkpointing
        install_cgc_checkpointing()
        metadata["cgc_activation_checkpointing"] = True
    encoder = make_encoder(model, data, c, device, native_initialization=True)
    if model == "scgae":
        backend = scgae_backend_metadata(c)
        write_json(out / "encoder_backend.json", backend)
        write_json(out / "initialization_mapping.json", encoder.initialization_mapping)
        stats = out / "scaling_stats.npz"
        mean, std = encoder.scale_mean.detach().cpu().numpy(), encoder.scale_std.detach().cpu().numpy()
        if stats.exists():
            with np.load(stats) as old:
                if not np.array_equal(mean, old["mean"]) or not np.array_equal(std, old["std"]):
                    raise ValueError("scGAE frozen scaling changed.")
        else:
            np.savez(stats, mean=mean, std=std)
        scaling = {"preprocessing_backend": PREPROCESSING_BACKEND,
                   "fit_scope": "all99,634 full-cohort singlets, label-free", "ddof": 1,
                   "diagnosis_labels_used": False, "zero_std_replacement": 1,
                   "stats_sha256": sha256_file(stats), "x512_sha256": sha256_file(prepared / "x512.npy"),
                   "frozen_for_forward_encode_context_and_perturbations": True}
        write_json(out / "scaling.json", scaling)
        metadata.update(preprocessing_backend=PREPROCESSING_BACKEND, backend_provenance=backend,
                        scaling_stats_sha256=sha256_file(stats),
                        scaling_provenance_sha256=sha256_file(out / "scaling.json"))
    initial = out / "initial_encoder_state.pt"
    if model == "scgae" and not initial.exists():
        _atomic_torch(initial, {"encoder": {n: p.detach().cpu().clone() for n, p in encoder.named_parameters()},
                                "seed": int(seed), "config": c, "source_sha256": hashes})
    head = nn.Linear(encoder.output_dim, 1).to(device)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()),
                                 lr=1e-4, weight_decay=1e-4, eps=1e-8)
    metadata["parameter_count"] = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in head.parameters())
    resume_path = out / "resume.pt"
    start_step, elapsed_offset = 0, 0.
    if resume_path.exists():
        resume = torch.load(resume_path, map_location=device)
        for key in ("source_sha256", "config", "execution_manifest_sha256", "prior_manifest_sha256",
                    "prepared_manifest_sha256", "diagnosis_cell_types", "split_id", "seed"):
            if resume["metadata"].get(key) != metadata.get(key):
                raise ValueError(f"Resume contract changed: {key}")
        load_compact_encoder_state(encoder, resume["encoder"])
        head.load_state_dict(resume["head"])
        optimizer.load_state_dict(resume["optimizer"])
        _restore_rng(resume["rng"], rng)
        if "sampler_exposure" not in resume:
            raise ValueError("The resume checkpoint lacks donor/type exposure history.")
        if len(resume["sampler_exposure"]) != len(sample.exposure_counts):
            raise ValueError("The resume checkpoint lost a registered exposure type.")
        for current, previous_exposure in zip(sample.exposure_counts, resume["sampler_exposure"]):
            if current.shape != np.asarray(previous_exposure).shape:
                raise ValueError("Sampler exposure shape changed on resume.")
            current[:] = previous_exposure
        start_step = int(resume["metadata"]["completed_updates"])
        elapsed_offset = float(resume["metadata"].get("elapsed_seconds", 0.))
    write_json(metadata_path, metadata)
    begin = time.monotonic()
    requested_stop = {"signal": None}

    def signal_handler(number, frame):
        requested_stop["signal"] = int(number)

    old_handlers = {number: signal.signal(number, signal_handler) for number in (signal.SIGTERM, signal.SIGINT)}

    def save_checkpoint(step, status="running"):
        metadata.update(completed_updates=int(step), elapsed_seconds=elapsed_offset + time.monotonic() - begin,
                        status=status)
        _atomic_torch(resume_path, {"metadata": dict(metadata), "encoder": compact_encoder_state(encoder),
                                   "head": head.state_dict(), "optimizer": optimizer.state_dict(),
                                   "rng": _rng_state(rng), "sampler_exposure": [v.copy() for v in sample.exposure_counts]})
        metadata["training_exposure"] = write_exposure(out, data, types, pools, y, sample.exposure_counts, step, c["loss_bag_size"])
        write_json(out / "status.json", metadata)
        write_json(metadata_path, metadata)

    # A rolled-back interrupted update must not leave a second copy of its log.
    log_path = out / "training.tsv"
    if log_path.exists():
        lines = log_path.read_text().splitlines()
        kept = lines[:1] + [v for v in lines[1:] if v.strip() and int(v.split("\t", 1)[0]) <= start_step]
        log_path.write_text("\n".join(kept) + "\n")
    last_step = start_step
    try:
        with log_path.open("a", buffering=1) as log:
            writer = csv.writer(log, delimiter="\t")
            if log_path.stat().st_size == 0:
                writer.writerow(["update", "loss", "diagnosis_loss", "ranking_loss", "active_hinge_fraction",
                                 "elapsed_seconds", "loss_cells", "touched_contexts"])
            for step in range(start_step, int(updates)):
                bags = sample()
                y_tensor = [torch.as_tensor([int(data["obs"].iloc[int(indices[0])].y) for indices in row],
                                            dtype=torch.long, device=device) for row in bags]
                selected = np.unique(np.concatenate([idx for row in bags for idx in row]))
                inverse = np.full(len(data["obs"]), -1, np.int64)
                inverse[selected] = np.arange(len(selected))
                encoder.train()
                head.train()
                optimizer.zero_grad(set_to_none=True)
                z = encode_selected(encoder, model, data["x"], selected, data, c, device, training=True)
                bank = [torch.stack([
                    z[torch.as_tensor(inverse[idx], dtype=torch.long, device=device)].mean(0)
                    for idx in row]) for row in bags]
                logits = [head(row).squeeze(-1) for row in bank]
                loss, diag, rank, hinge = ragged_common_loss(logits, y_tensor)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at update {step + 1}")
                loss.backward()
                parameters = list(encoder.parameters()) + list(head.parameters())
                finite = [torch.isfinite(p.grad).all() for p in parameters if p.grad is not None]
                if not finite or not bool(torch.stack(finite).all()):
                    raise FloatingPointError(f"Nonfinite or absent gradients at update {step + 1}")
                if step == 0:
                    write_json(out / "gradient_audit.json", _grad_audit(encoder, head))
                optimizer.step()
                last_step = step + 1
                elapsed = elapsed_offset + time.monotonic() - begin
                if step == 0 or last_step % 25 == 0 or last_step == updates:
                    values = [last_step, float(loss.detach()), float(diag.detach()), float(rank.detach()),
                              float(hinge.detach()), elapsed, len(selected),
                              len(np.unique(data["_full_context_lookup"][selected]))]
                    writer.writerow(values)
                    print(f"P2-full-Velmeshev {model} {split_id} seed={seed} update={last_step}/{updates} "
                          f"loss={values[1]:.6g} sec={elapsed:.1f}", flush=True)
                metadata["last_loss"] = float(loss.detach())
                if last_step % int(c.get("checkpoint_interval", 100)) == 0 or last_step == updates or requested_stop["signal"]:
                    save_checkpoint(last_step, "interrupted_resumable" if requested_stop["signal"] else "running")
                if requested_stop["signal"]:
                    return metadata
        metadata["training_exposure"] = write_exposure(out, data, types, pools, y, sample.exposure_counts, updates, c["loss_bag_size"])
        if updates >= 3000 and metadata["training_exposure"]["zero_exposure_groups"]:
            raise ValueError("An eligible donor/type was never sampled; the completed full-Velmeshev run is invalid.")
        metadata["status"] = "canonicalizing"
        write_json(out / "status.json", metadata)
        encoder.eval()
        head.eval()
        _atomic_torch(out / "checkpoint.pt", {"encoder": compact_encoder_state(encoder), "head": head.state_dict(),
                                               "config": c, "model": model, "source_sha256": hashes})
        gpu_embedding, gpu_indices = None, None
        if str(device).startswith("cuda"):
            gpu_indices = sorted(set([int(v[0]) for v in data["obs"].groupby("cell_type", observed=True).indices.values()]
                                     + [len(data["obs"]) - 1]))
            with torch.no_grad():
                gpu_embedding = encode_selected(encoder, model, data["x"], gpu_indices,
                                                data, c, device).cpu().numpy()
            # A small paired numerical audit, not another 12-25 MB/cohort copy.
            np.savez(out / "gpu_cpu_readout_sample.npz", indices=np.asarray(gpu_indices),
                     gpu_embedding=gpu_embedding)
        # Native context operations create adjacency tensors for this target
        # device on demand; stale full-graph runtime caches are never called.
        encoder.to("cpu")
        encoder.device_name = "cpu"
        head.to("cpu")
        # SparseTensor adjacency caches are ordinary attributes rather than
        # buffers; local CPU encoding reconstructs them and never reads these.
        if hasattr(encoder, "cell_sparse"):
            encoder.cell_sparse = None
        if hasattr(encoder, "ppi_sparse"):
            encoder.ppi_sparse = None
        if str(device).startswith("cuda"):
            optimizer.state.clear()
            torch.cuda.empty_cache()
        metadata["finalization_phase"] = "cpu_canonical_readout"
        write_json(out / "status.json", metadata)
        canonical = encode_all(encoder, model, data, c, "cpu")
        with torch.no_grad():
            scores = head(torch.as_tensor(canonical)).numpy().ravel()
        _atomic_array(out / "embedding.npy", canonical)
        _atomic_array(out / "head_scores.npy", scores)
        data["counts"] = sparse.load_npz(prepared / "counts.npz")
        predictor = FullPredictor(encoder, data, canonical, "scgae_torch" if model == "scgae" else model, "cpu")
        validation = _validate(predictor)
        write_json(out / "frozen_reencoding_validation.json", validation)
        if not validation["passed"]:
            raise ValueError("CPU canonical input callback disagrees with full embedding.")
        canonical_record = {"status": "complete", "pipeline": "P2", "protocol": PROTOCOL,
                            "canonical_device": "cpu", "training_device": device,
                            "cpu_embedding_sha256": sha256_file(out / "embedding.npy"),
                            "checkpoint_sha256": sha256_file(out / "checkpoint.pt"),
                            "embedding_shape": list(canonical.shape), "cpu_callback_validation": validation,
                            "weights_retrained": False}
        if gpu_embedding is not None:
            delta = canonical[np.asarray(gpu_indices)].astype(np.float64) - gpu_embedding
            canonical_record.update(gpu_sample_sha256=sha256_file(out / "gpu_cpu_readout_sample.npz"),
                                    gpu_vs_cpu_audit_scope="fixed sample: one cell per original type plus final cell; all-cell GPU duplicate omitted to fit disk",
                                    gpu_vs_cpu_audit_query_indices=gpu_indices,
                                    gpu_vs_cpu_max_abs_error=float(np.max(np.abs(delta))),
                                    gpu_vs_cpu_max_cell_l2=float(np.linalg.norm(delta, axis=1).max()))
        write_json(out / "cpu_canonicalization.json", canonical_record)
        metadata.update(status="completed", completed_updates=int(updates),
                        embedding_shape=list(canonical.shape), frozen_reencoding_validated=True,
                        elapsed_seconds=elapsed_offset + time.monotonic() - begin,
                        finished_at_unix=time.time(),
                        final_artifact_sha256={name: sha256_file(out / name) for name in
                                               ["embedding.npy", "head_scores.npy", "checkpoint.pt",
                                                "cpu_canonicalization.json", "frozen_reencoding_validation.json",
                                                "donor_type_training_exposure.tsv"]})
        write_json(metadata_path, metadata)
        write_json(out / "status.json", metadata)
        resume_path.unlink(missing_ok=True)
        return metadata
    except Exception:
        # On an exception after optimizer.step, the last durable checkpoint is
        # still valid. Do not save a partly consumed next-step RNG/state here.
        raise
    finally:
        for number, handler in old_handlers.items():
            signal.signal(number, handler)

def load_predictor(run_dir, prepared_dir=None, device="cpu"):
    out = Path(run_dir)
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("Not a full-Velmeshev P2 run.")
    if manifest.get("source_sha256") != source_hashes():
        raise ValueError("Full-Velmeshev encoder/trainer source changed since this run.")
    verify_prepared_artifacts(prepared_dir or manifest["prepared"])
    data = load_full_velmeshev(prepared_dir or manifest["prepared"], counts=True)
    _attach_context_lookup(data)
    for name, key in [("execution_manifest.json", "execution_manifest_sha256"),
                      ("prior_manifest.json", "prior_manifest_sha256"),
                      ("manifest.json", "prepared_manifest_sha256")]:
        if sha256_file(Path(data["root"]) / name) != manifest[key]:
            raise ValueError(f"Prepared artifact changed: {name}")
    model, config = manifest["model"], manifest["config"]
    encoder = make_encoder(model, data, config, device, native_initialization=False)
    state = torch.load(out / "checkpoint.pt", map_location=device)
    load_compact_encoder_state(encoder, state["encoder"])
    encoder.eval()
    if model == "scgae":
        with np.load(out / "scaling_stats.npz") as stats:
            if (not np.array_equal(stats["mean"], encoder.scale_mean.detach().cpu().numpy()) or
                    not np.array_equal(stats["std"], encoder.scale_std.detach().cpu().numpy())):
                raise ValueError("scGAE checkpoint scaling differs from frozen sidecar.")
    result = FullPredictor(encoder, data, np.load(out / "embedding.npy"),
                           "scgae_torch" if model == "scgae" else model, device)
    result.backend = manifest["encoder_backend"]
    return result
