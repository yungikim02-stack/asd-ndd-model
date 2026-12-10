"""Full-Perez P2, with fixed supported types and bounded disconnected contexts.

The original P2 modules stay byte-for-byte unchanged. This adapter keeps their
encoders, BCE/ranking objective, priors and compact widths, while restoring all
97,412 singlets and all DIVs. Context microbatches retain every neighbour of each
loss cell; disconnected contexts without a loss cell have zero loss gradient.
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

PROTOCOL = "p2_perez_all_div_v1"
MODEL_NAMES = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp")
PROJECT = Path(__file__).resolve().parents[4]

# These buffers are deterministic artifacts, reconstructed from hash-pinned
# prepared data. All other buffers, especially learned BN running statistics,
# remain in checkpoints. Omitting deterministic N-cell tensors saves disk.
STATIC_BUFFERS = {"batch_cell_edges", "context_row_tensor", "real_mask_tensor", "real_order_tensor",
                  "ppi_edges", "batch_ppi_edges", "context_mean", "context_std", "token_ids",
                  "text_features", "gene_edges", "gene_edge_attr", "rows", "valid", "order", "edge_index"}


def _is_static(name):
    return name in STATIC_BUFFERS or name.startswith("context_edge_")


def compact_encoder_state(encoder):
    return {name: value for name, value in encoder.state_dict().items() if not _is_static(name)}


def load_compact_encoder_state(encoder, values):
    result = encoder.load_state_dict(values, strict=False)
    if result.unexpected_keys or any(not _is_static(v) for v in result.missing_keys):
        raise ValueError(f"Compact checkpoint lost an essential parameter/buffer: {result}")


def _atomic_torch(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_array(path, array):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, np.asarray(array, dtype=np.float32), allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def source_hashes():
    import asd_ndd.gnn_benchmark.scgae_torch as equations
    import asd_ndd.gnn_benchmark.execution as execution
    import asd_ndd.gnn_benchmark.data as base_data
    import asd_ndd.gnn_benchmark.encoders as factories
    import asd_ndd.gnn_benchmark.scgae_scaling as scaling
    from . import runtime, scgae_torch_training, training, cgc_checkpointing
    files = [Path(__file__), Path(runtime.__file__), Path(scgae_torch_training.__file__),
             Path(training.__file__), Path(equations.__file__), Path(execution.__file__),
             Path(cgc_checkpointing.__file__), Path(base_data.__file__),
             Path(factories.__file__), Path(scaling.__file__)]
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


def load_training_data(path):
    """Match execution artifacts without eager, unused multi-GB expression CSR.

    Training only uses x512. Full common counts are loaded once for final frozen
    count re-encoding; the evaluation loader below still returns the standard
    complete schema needed by marker/control selection.
    """
    path = Path(path)
    verify_prepared_artifacts(path)
    execution_manifest = json.loads((path / "execution_manifest.json").read_text())
    obs = pd.read_csv(path / "obs.tsv", sep="\t", dtype={"donor_id": str, "group_id": str, "cell_id": str})
    genes = pd.read_csv(path / "genes.tsv", sep="\t")
    with np.load(path / "contexts256.npz") as archive:
        contexts = [{"indices": archive["rows"][i].copy(), "valid_mask": archive["valid"][i].copy(),
                     "edge_index": archive[f"edges_{i:03d}"].copy()}
                    for i in range(len(archive["rows"]))]
    indices = np.load(path / "execution_gene_indices.npy")
    feature_genes = pd.read_csv(path / "execution_genes.tsv", sep="\t").gene_symbol.astype(str).to_numpy()
    return {"root": path, "manifest": json.loads((path / "manifest.json").read_text()),
            "obs": obs, "genes": genes.gene_symbol.astype(str).to_numpy(), "gene_table": genes,
            "splits": json.loads((path / "splits.json").read_text())["splits"],
            "contexts": contexts, "execution_gene_indices": indices, "gene_indices": indices,
            "feature_genes": feature_genes, "execution_genes": feature_genes,
            "x": np.load(path / "x512.npy", mmap_mode="r"),
            "library_sizes": np.load(path / "library_sizes.npy", mmap_mode="r"),
            "execution_manifest": execution_manifest}


def full_split_sampler(data, split_id, seed, bag_size=8, min_cells=20):
    """The same fixed ten types, four train lines and balanced loss in each LPO."""
    obs = data["obs"]
    splits = data["splits"]
    split = next(s for s in splits if s["id"] == split_id)
    donors = sorted(map(str, split["train"]))
    group_labels = obs[["donor_id", "y"]].drop_duplicates().set_index("donor_id").y
    if group_labels.index.duplicated().any():
        raise ValueError("A line has conflicting diagnoses.")
    sizes = obs.groupby(["cell_type", "donor_id"], observed=True).size()
    all_donors = sorted(map(str, obs.donor_id.unique()))
    # A single predeclared set, eligible in all six lines, avoids fold-varying
    # denominator and excludes AST's insufficient support without dropping cells.
    derived = [str(c) for c in sorted(obs.cell_type.unique())
               if all(int(sizes.get((c, d), 0)) >= min_cells for d in all_donors)]
    declared = data["manifest"].get("diagnosis_cell_types", derived)
    types = list(map(str, declared))
    if types != derived or len(types) != 10 or "AST" in types:
        raise ValueError(f"Unexpected full-Perez fixed diagnosis type set: {types}; derived={derived}")
    y = np.asarray([int(group_labels.loc[d]) for d in donors], dtype=np.int64)
    if set(y) != {0, 1}:
        raise ValueError("Training split needs both diagnoses.")
    if set(donors) & set(split["test"]) or set(donors) | set(split["test"]) != set(all_donors):
        raise ValueError("Invalid line partition.")
    pools = [[np.flatnonzero(obs.donor_id.eq(d) & obs.cell_type.eq(c)) for d in donors]
             for c in types]
    if any(len(p) < min_cells for row in pools for p in row):
        raise ValueError("A fixed supported type lost an eligible train bag.")
    rng = np.random.default_rng(seed)

    def sample():
        return [[rng.choice(p, min(bag_size, len(p)), replace=False) for p in row] for row in pools]

    eligibility = []
    for c in sorted(map(str, obs.cell_type.unique())):
        for d in all_donors:
            eligibility.append({"cell_type": c, "donor_id": d,
                                "condition": "Dup15q" if int(group_labels.loc[d]) else "control",
                                "cells": int(sizes.get((c, d), 0)),
                                "passes_min_cells": int(sizes.get((c, d), 0)) >= min_cells,
                                "used_in_loss": c in types and d in donors,
                                "partition": "train" if d in donors else "test"})
    return split, donors, types, y, pools, rng, sample, eligibility


def make_encoder(model, data, config, device="cpu", native_initialization=True):
    if model == "scgae":
        return ScGAETorchRuntime(data, config, device, native_initialization=native_initialization)
    return TorchEncoder(model, data, config, device)


def _context_batch(encoder, model, values, block_ids, data, device):
    """Original native operators on a union of disconnected complete contexts."""
    count = len(data["contexts"][0]["indices"])
    edges = torch.cat([
        torch.as_tensor(data["contexts"][b]["edge_index"], dtype=torch.long, device=device) + j * count
        for j, b in enumerate(block_ids)
    ], dim=1)
    adjacency = _adjacency(edges, len(block_ids) * count)
    if model == "scgae":
        from asd_ndd.gnn_benchmark.scgae_torch import canonical_sparse_edges
        return encoder.port(encoder.scale_input(values),
                            canonical_sparse_edges(edges, len(values)), canonical=True)
    if model == "scnet":
        blocks = values.reshape(len(block_ids), count, encoder.n_genes)
        positions = torch.as_tensor(block_ids, dtype=torch.long, device=device)
        h = ((blocks - encoder.context_mean[positions]) / encoder.context_std[positions]).transpose(1, 2)
        m, g, c = h.shape
        ppi = torch.cat([encoder.ppi_edges + j * g for j in range(m)], dim=1)
        ppi_adjacency = _adjacency(ppi, m * g)
        for cell_layer, gene_layer in zip(encoder.mutual.cols_layers, encoder.mutual.rows_layers):
            cell = cell_layer(h.transpose(1, 2).reshape(m * c, g), adjacency)
            gene = gene_layer(cell.reshape(m, c, g).transpose(1, 2).reshape(m * g, c), ppi_adjacency)
            h = gene.reshape(m, g, c)
        features = h.transpose(1, 2).reshape(m * c, g)
        h_cell = encoder.cell_encoder.encoder(features, adjacency)
        # scNET's attention normalization is context-wide. It must never be
        # normalized jointly over multiple independent contexts.
        outputs = []
        for j, b in enumerate(block_ids):
            edge = torch.as_tensor(data["contexts"][b]["edge_index"], dtype=torch.long, device=device)
            out = encoder.cell_encoder.atten_layer(h_cell[j * c:(j + 1) * c], edge,
                                                  return_attention_weights=True)[0]
            outputs.append(out)
        return torch.cat(outputs)
    if model == "scgnn":
        return encoder.gat((encoder.feature(values), edges))[0]
    if model == "gcn":
        h = F.relu(encoder.conv1(values, adjacency))
        h = F.dropout(h, p=float(encoder.config["dropout"]), training=encoder.training)
        return encoder.conv2(h, adjacency)
    raise ValueError(model)


def encode_selected(encoder, model, x, selected, data, config, device, training=False):
    """Differentiable bag extraction without building a full-cohort autograd."""
    selected = np.asarray(selected, dtype=np.int64)
    if model == "cgc":
        return encoder(np.asarray(x), selected)
    if model == "mlp":
        return encoder(torch.as_tensor(np.asarray(x)[selected].copy(), dtype=torch.float32, device=device))
    context_lookup = data["_full_context_lookup"]
    position_lookup = data["_full_context_positions"]
    block_ids = np.unique(context_lookup[selected])
    outputs, output_positions = [], []
    batch_size = int(config.get("context_batch_size", 8))
    for start in range(0, len(block_ids), batch_size):
        blocks = block_ids[start:start + batch_size].tolist()
        rows = np.concatenate([data["contexts"][b]["indices"] for b in blocks])
        values = torch.as_tensor(np.asarray(x)[rows].copy(), dtype=torch.float32, device=device)
        wanted = np.flatnonzero(np.isin(context_lookup[selected], blocks))
        offsets = {b: j * len(data["contexts"][b]["indices"]) for j, b in enumerate(blocks)}
        locations = np.asarray([offsets[int(context_lookup[selected[q]])] +
                                int(position_lookup[selected[q]]) for q in wanted], dtype=np.int64)
        local_indices = torch.as_tensor(locations, dtype=torch.long, device=device)

        def operation(v, blocks=blocks, local_indices=local_indices):
            return _context_batch(encoder, model, v, blocks, data, device)[local_indices]

        if training and bool(config.get("context_checkpointing", True)):
            values.requires_grad_(True)
            result = activation_checkpoint(operation, values, use_reentrant=True, preserve_rng_state=True)
        else:
            result = operation(values)
        outputs.append(result)
        output_positions.append(wanted)
    result = torch.cat(outputs)
    positions = np.concatenate(output_positions)
    return result[torch.as_tensor(np.argsort(positions), dtype=torch.long, device=device)]


def _attach_context_lookup(data):
    n = len(data["obs"])
    blocks = np.full(n, -1, dtype=np.int64)
    positions = np.full(n, -1, dtype=np.int64)
    for b, context in enumerate(data["contexts"]):
        for p in np.flatnonzero(context["valid_mask"]):
            q = int(context["indices"][p])
            if blocks[q] != -1:
                raise ValueError("A real cell occurs in multiple contexts.")
            blocks[q], positions[q] = b, p
    if (blocks < 0).any():
        raise ValueError("A real cell is missing from graph contexts.")
    data["_full_context_lookup"] = blocks
    data["_full_context_positions"] = positions


def encode_all(encoder, model, data, config, device="cpu"):
    """Full singlet output, bounded by contexts / independent-cell batches."""
    encoder.eval()
    result = np.empty((len(data["obs"]), encoder.output_dim), dtype=np.float32)
    with torch.no_grad():
        if model in {"mlp", "cgc"}:
            batch = int(config.get("inference_batch_size", 256 if model == "mlp" else 32))
            for start in range(0, len(result), batch):
                ids = np.arange(start, min(start + batch, len(result)))
                result[ids] = encode_selected(encoder, model, data["x"], ids, data, config, device).cpu().numpy()
        else:
            batch = int(config.get("inference_context_batch_size", config.get("context_batch_size", 8)))
            for start in range(0, len(data["contexts"]), batch):
                blocks = list(range(start, min(start + batch, len(data["contexts"]))))
                rows = np.concatenate([data["contexts"][b]["indices"] for b in blocks])
                values = torch.as_tensor(np.asarray(data["x"])[rows].copy(), dtype=torch.float32, device=device)
                z = _context_batch(encoder, model, values, blocks, data, device).cpu().numpy()
                cursor = 0
                for b in blocks:
                    context = data["contexts"][b]
                    valid = np.asarray(context["valid_mask"])
                    n = len(valid)
                    result[np.asarray(context["indices"])[valid]] = z[cursor:cursor + n][valid]
                    cursor += n
    if not np.isfinite(result).all():
        raise FloatingPointError("Full-cohort encoding contains nonfinite values.")
    return result


class FullPredictor(FrozenPredictor):
    """CPU callback avoids copying the entire cohort for a one-cell MLP/CGC call."""
    def reencode(self, query_index, modified_count_row, normalization="library_fixed", force=False):
        q = int(query_index)
        row = modified_execution_row(self.data, q, modified_count_row, normalization)
        if not force and np.array_equal(row, self.x[q]):
            return self.baseline[q].copy()
        self.encoder.eval()
        with torch.no_grad():
            if self.model in {"mlp", "cgc"}:
                return self.encoder(row[None, :]).detach().cpu().numpy()[0]
            block, position = int(self.context_index[q]), int(self.context_position[q])
            values = self.x[self.data["contexts"][block]["indices"]].copy()
            values[position] = row
            return self.encoder.encode_context(values, block).detach().cpu().numpy()[position]

    def encode_all(self):
        model = "scgae" if self.model == "scgae_torch" else self.model
        return encode_all(self.encoder, model, self.data, self.encoder.config, self.device)


def _validate(predictor):
    indices = []
    for _, positions in predictor.data["obs"].groupby("cell_type", observed=True).indices.items():
        indices.extend(list(positions[:2]))
    indices.extend([len(predictor.baseline) - 1,
                    int(predictor.data["contexts"][-1]["indices"][0])])
    rows = []
    for q in sorted(set(map(int, indices))):
        actual = predictor.reencode(q, predictor.data["counts"].getrow(q), force=True)
        repeat = predictor.reencode(q, predictor.data["counts"].getrow(q), force=True)
        expected = predictor.baseline[q]
        rows.append({"query_index": q, "cell_type": str(predictor.data["obs"].iloc[q].cell_type),
                     "max_abs_error": float(np.max(np.abs(actual - expected))),
                     "repeat_max_abs_error": float(np.max(np.abs(actual - repeat))),
                     "passed": bool(np.allclose(actual, expected, atol=2e-5, rtol=2e-4)
                                    and np.array_equal(actual, repeat))})
    return {"passed": all(v["passed"] for v in rows), "queries": rows,
            "unchanged_row_cache_bypassed": True, "atol": 2e-5, "rtol": 2e-4}


def _rng_state(rng):
    return {"numpy_sampler": rng.bit_generator.state, "numpy_global": np.random.get_state(),
            "python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(value, rng):
    rng.bit_generator.state = value["numpy_sampler"]
    np.random.set_state(value["numpy_global"])
    random.setstate(value["python"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    if value.get("torch_cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([v.cpu() for v in value["torch_cuda"]])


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
             scgae_scale=True, scgae_initialization_seed=int(seed), tf_threads=int(threads))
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
    if len(data["obs"]) != 97412 or set(data["obs"].context.astype(str)) != {"50", "100", "150"}:
        raise ValueError("P2 full-Perez requires exactly all 97,412 singlets and all three DIVs.")
    _attach_context_lookup(data)
    split, donors, types, y, pools, rng, sample, eligibility = full_split_sampler(
        data, split_id, seed, c["loss_bag_size"])
    pd.DataFrame(eligibility).to_csv(out / "loss_bag_eligibility.tsv", sep="\t", index=False)
    metadata = {"pipeline": "P2", "protocol": PROTOCOL, "model": model, "dataset": "perez",
                "split_id": split_id, "seed": int(seed), "requested_updates": int(updates),
                "prepared": str(prepared), "config": c, "device": device, "threads": int(threads),
                "train_donors": donors, "test_donors": list(map(str, split["test"])),
                "cells": len(data["obs"]), "all_cell_types": list(data["manifest"]["cell_types"]),
                "diagnosis_cell_types": types, "excluded_diagnosis_types": ["AST"],
                "excluded_diagnosis_type_reason": "AST lacks >=20 cells in each of the six lines; cells remain in encoder graph and every output",
                "diagnosis_training_type_denominator": len(types), "input_genes": len(data["feature_genes"]),
                "scope": "all-DIV full-cohort-expression transductive diagnosis-label holdout",
                "architecture_track": "same compact encoders and priors; full-Perez cohort; bounded disconnected-context execution",
                "loss": "equal ten types; class-balanced donor BCE + all within-type disease/control donor-pair logit margin ranking",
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
                "cpu_canonical_embedding": True, "encoder_backend": SCGAE_BACKEND if model == "scgae" else "perez_full_context_microbatch_v1"}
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
                   "fit_scope": "all97,412 full-cohort singlets, label-free", "ddof": 1,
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
                                   "rng": _rng_state(rng)})
        write_json(out / "status.json", metadata)
        write_json(metadata_path, metadata)

    # A rolled-back interrupted update must not leave a second copy of its log.
    log_path = out / "training.tsv"
    if log_path.exists():
        lines = log_path.read_text().splitlines()
        kept = lines[:1] + [v for v in lines[1:] if v.strip() and int(v.split("\t", 1)[0]) <= start_step]
        log_path.write_text("\n".join(kept) + "\n")
    y_tensor = torch.as_tensor(y, dtype=torch.long, device=device)
    last_step = start_step
    try:
        with log_path.open("a", buffering=1) as log:
            writer = csv.writer(log, delimiter="\t")
            if log_path.stat().st_size == 0:
                writer.writerow(["update", "loss", "diagnosis_loss", "ranking_loss", "active_hinge_fraction",
                                 "elapsed_seconds", "loss_cells", "touched_contexts"])
            for step in range(start_step, int(updates)):
                bags = sample()
                selected = np.unique(np.concatenate([idx for row in bags for idx in row]))
                inverse = np.full(len(data["obs"]), -1, np.int64)
                inverse[selected] = np.arange(len(selected))
                encoder.train()
                head.train()
                optimizer.zero_grad(set_to_none=True)
                z = encode_selected(encoder, model, data["x"], selected, data, c, device, training=True)
                bank = torch.stack([torch.stack([
                    z[torch.as_tensor(inverse[idx], dtype=torch.long, device=device)].mean(0)
                    for idx in row]) for row in bags])
                logits = head(bank).squeeze(-1)
                loss, diag, rank, hinge = torch_common_loss(logits, y_tensor)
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
                    print(f"P2-full {model} {split_id} seed={seed} update={last_step}/{updates} "
                          f"loss={values[1]:.6g} sec={elapsed:.1f}", flush=True)
                metadata["last_loss"] = float(loss.detach())
                if last_step % int(c.get("checkpoint_interval", 100)) == 0 or last_step == updates or requested_stop["signal"]:
                    save_checkpoint(last_step, "interrupted_resumable" if requested_stop["signal"] else "running")
                if requested_stop["signal"]:
                    return metadata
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
                                                "cpu_canonicalization.json", "frozen_reencoding_validation.json"]})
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
        raise ValueError("Not a full-Perez P2 run.")
    if manifest.get("source_sha256") != source_hashes():
        raise ValueError("Full-Perez encoder/trainer source changed since this run.")
    verify_prepared_artifacts(prepared_dir or manifest["prepared"])
    data = load_execution_data(prepared_dir or manifest["prepared"])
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
