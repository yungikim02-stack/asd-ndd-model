"""Pre-registered resource adaptation shared by both GNN pipelines.

The complete primary cell cohort is preserved. Training features are a fixed
512-gene panel containing the pre-specified eight C4 targets; fixed 256-cell
contexts use unique filler cells only for the final incomplete block.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .data import load_dataset, sha256_file, write_json

C4_TARGETS = ["CHD8", "SHANK3", "SYNGAP1", "ARID1B", "UBE3A", "GABRB3", "GABRA5", "GABRG3"]


def prepare_execution_features(path, feature_cap=512, context_size=256, seed=20261111):
    path = Path(path)
    manifest_path = path / "execution_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["feature_cap"] != feature_cap or existing["context_size"] != context_size:
            raise ValueError("Execution artifact settings changed; prepare a separate output.")
        for name, digest in existing["artifact_sha256"].items():
            if sha256_file(path / name) != digest:
                raise ValueError(f"Changed execution artifact {name}")
        return path
    data = load_dataset(path)
    genes = data["genes"]
    hvg = np.asarray(data["hvg_indices"])
    variance = np.var(data["x_hvg"], axis=0, dtype=np.float64)
    ranked = hvg[np.argsort(-variance, kind="stable")]
    lookup = {gene: i for i, gene in enumerate(genes)}
    reserved = [lookup[g] for g in C4_TARGETS if g in lookup]
    selected = list(reserved)
    for gene in ranked:
        if int(gene) not in selected:
            selected.append(int(gene))
        if len(selected) >= feature_cap:
            break
    selected = np.sort(np.array(selected, np.int64))
    x = data["expression"][:, selected].toarray().astype(np.float32)
    np.save(path / "execution_gene_indices.npy", selected)
    np.save(path / "x512.npy", x)
    table = pd.DataFrame({"feature_index": np.arange(len(selected)), "gene_index": selected,
                          "gene_symbol": genes[selected],
                          "selection_reason": ["predeclared_C4_target" if g in reserved else "label_free_HVG_variance"
                                               for g in selected]})
    table.to_csv(path / "execution_genes.tsv", sep="\t", index=False)
    order = np.argsort(np.asarray(data["pca15"])[:, 0], kind="stable")
    if len(order) < context_size:
        raise ValueError("Context exceeds the prepared cohort.")
    chunks, valid, context_edges = [], [], {}
    for block_id, start in enumerate(range(0, len(order), context_size)):
        real = order[start:start + context_size]
        if len(real) < context_size:
            fillers = order[~np.isin(order, real)][:context_size - len(real)]
            rows = np.r_[real, fillers]
        else:
            rows = real
        mask = np.arange(context_size) < len(real)
        with threadpool_limits(limits=2):
            fit = NearestNeighbors(n_neighbors=min(26, context_size), metric="euclidean", n_jobs=2).fit(data["pca15"][rows])
            index = fit.kneighbors(data["pca15"][rows], return_distance=False)
        source, target = [], []
        for i, neigh in enumerate(index):
            neigh = neigh[neigh != i][:25]
            source.extend([i] * len(neigh)); target.extend(neigh)
        a = sparse.csr_matrix((np.ones(len(source), np.int8), (source, target)), shape=(context_size, context_size))
        a = a.maximum(a.T)
        a.setdiag(1)
        context_edges[f"edges_{block_id:03d}"] = np.vstack(a.nonzero()).astype(np.int64)
        chunks.append(rows); valid.append(mask)
    np.savez_compressed(path / "contexts256.npz", rows=np.stack(chunks), valid=np.stack(valid), **context_edges)
    artifacts = ["execution_gene_indices.npy", "x512.npy", "execution_genes.tsv", "contexts256.npz"]
    write_json(manifest_path, {
        "status": "prepared", "dataset": data["manifest"]["dataset"], "feature_cap": feature_cap,
        "context_size": context_size, "contexts": len(chunks), "cells": len(data["obs"]),
        "feature_selection": "predeclared_C4_targets_plus_full_cohort_HVG_variance_ranking",
        "reserved_targets_present": [g for g in C4_TARGETS if g in lookup],
        "diagnosis_or_outcome_used": False, "context_order": "stable_PCA15_first_component",
        "tail_fillers": "unique_global_order_cells_not_in_tail; excluded_from_loss_and_output",
        "cell_graph": "within_fixed_context_PCA15_25_neighbors_undirected_union_with_self_edges",
        "original_full_cohort_graph_retained_in": "cell_edges.npy",
        "fit_scope": "full_cohort_label_free_transductive_resource_adaptation",
        "seed": seed, "builder_sha256": sha256_file(Path(__file__)),
        "artifact_sha256": {name: sha256_file(path / name) for name in artifacts},
    })
    return path


def load_execution_data(path):
    data = load_dataset(path)
    path = Path(path)
    with np.load(path / "contexts256.npz") as archive:
        contexts = [{"indices": archive["rows"][i].copy(), "valid_mask": archive["valid"][i].copy(),
                     "edge_index": archive[f"edges_{i:03d}"].copy()}
                    for i in range(len(archive["rows"]))]
    data["execution_gene_indices"] = np.load(path / "execution_gene_indices.npy")
    data["gene_indices"] = data["execution_gene_indices"]
    data["x"] = np.load(path / "x512.npy", mmap_mode="r")
    data["execution_genes"] = pd.read_csv(path / "execution_genes.tsv", sep="\t").gene_symbol.astype(str).to_numpy()
    data["feature_genes"] = data["execution_genes"]
    data["contexts"] = contexts
    data["execution_manifest"] = json.loads((path / "execution_manifest.json").read_text())
    return data
