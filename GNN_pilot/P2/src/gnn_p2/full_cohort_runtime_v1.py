"""Dataset-independent exact context runtime copied from the qualified Perez P2.

Lineage: Perez trainer SHA6051fa3aea646804b8da28985e01042c5575f6190ff1169bb1aa49e65e981d6c.
The protected mathematical functions below are AST-identical copies. The frozen
Perez implementation remains unchanged and continues running independently.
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


PROJECT = Path(__file__).resolve().parents[4]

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
