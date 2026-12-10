"""Read-only singlet preparation with explicit transductive fitting scope.

All matrices have exactly the order of obs.tsv and genes.tsv.  Raw counts are
aggregated by the fixed common symbol universe before log normalization; the
library denominator remains the sum over ALL original source features.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from asd_ndd.model_io import CountReader, normalize_counts

PROJECT = Path(__file__).resolve().parents[4]
SETTINGS = {
    "velmeshev": {
        "input": "velmeshev2019_singlets.h5ad", "metadata": "velmeshev",
        "types": ["L2/3", "L4", "L5/6"], "disease": "ASD", "context_key": "brain_region",
        "context": "PFC", "expected_cells": 12608, "expected_groups": 21,
    },
    "perez": {
        "input": "perez2025_organoid_singlets.h5ad", "metadata": "dup15q",
        "types": ["L2-3", "L4", "L5-6"], "disease": "Dup15q", "context_key": "days_in_vitro",
        "context": "150", "expected_cells": 10148, "expected_groups": 6,
    },
}


def write_json(path: Path | str, value: Any) -> None:
    """Atomically replace small metadata, without leaving a partial manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _selected_counts(reader: CountReader, rows: np.ndarray, block_rows: int = 1024):
    """Read contiguous HDF5 spans once; do not perform thousands of tiny reads."""
    order = np.argsort(rows, kind="stable")
    sorted_rows = rows[order]
    blocks = []
    for block_id in np.unique(sorted_rows // block_rows):
        first = int(block_id * block_rows)
        last = min(first + block_rows, reader.shape[0])
        local = sorted_rows[(sorted_rows >= first) & (sorted_rows < last)] - first
        blocks.append(reader.block(np.arange(first, last))[local])
    sorted_x = sparse.vstack(blocks, format="csr")
    inverse = np.argsort(order, kind="stable")
    return sorted_x[inverse].astype(np.float32)


def prepare_dataset(dataset: str, output: Path | str | None = None, seed: int = 20261111,
                    n_hvg: int = 2000, force: bool = False) -> Path:
    import anndata as ad
    import scanpy as sc

    dataset = "perez" if dataset == "dup15q" else dataset
    setting = SETTINGS[dataset]
    output = Path(output or PROJECT / "Common/data/metadata/gnn_benchmark_v1" / dataset)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not force:
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") == "prepared" and previous.get("n_hvg_requested") == n_hvg:
            for name, digest in previous["artifact_sha256"].items():
                if not (output / name).exists() or sha256_file(output / name) != digest:
                    raise ValueError(f"Prepared artifact changed: {output / name}")
            return output
        raise ValueError("Existing prepared output has different settings; use a new output directory.")

    metadata = PROJECT / "Common/data/metadata/pilot_protocol_singlets_v01"
    cells_file = metadata / f"{setting['metadata']}_primary_cells.tsv"
    genes_file = metadata / "common_gene_symbols.tsv"
    requested_cells = pd.read_csv(cells_file, sep="\t").cell_id.astype(str)
    symbols = pd.read_csv(genes_file, sep="\t").gene_symbol.astype(str).to_numpy()
    reader = CountReader(PROJECT / "Common/data/processed" / setting["input"])
    source_stat = reader.path.stat()
    try:
        rows = reader.obs.index.astype(str).get_indexer(requested_cells)
        if (rows < 0).any() or len(set(rows)) != len(rows):
            raise ValueError("The exact common cohort is not present once in the source H5AD.")
        obs = reader.obs.iloc[rows].copy()
        obs.index = requested_cells.to_numpy()
        obs.index.name = "cell_id"
        for key in ("donor_id", "condition", "cell_type"):
            obs[key] = obs[key].astype(str)
        obs["group_id"] = obs.donor_id
        obs["context"] = obs[setting["context_key"]].astype(str)
        obs["y"] = obs.condition.eq(setting["disease"]).astype(int)
        if set(obs.condition) != {"control", setting["disease"]}:
            raise ValueError("Unexpected diagnosis labels.")
        if len(obs) != setting["expected_cells"] or obs.donor_id.nunique() != setting["expected_groups"]:
            raise ValueError("Prepared cohort does not equal the approved primary singlet cohort.")
        group_sizes = obs.groupby(["donor_id", "cell_type"], observed=True).size()
        if group_sizes.min() < 20 or set(obs.cell_type) != set(setting["types"]):
            raise ValueError("Primary cell type coverage is incomplete.")
        if not obs.groupby("donor_id").condition.nunique().eq(1).all():
            raise ValueError("A donor has inconsistent diagnosis labels.")
        raw = _selected_counts(reader, rows)
        libraries = np.asarray(raw.sum(axis=1)).ravel().astype(np.float64)
        detected_full = np.asarray((raw > 0).sum(axis=1)).ravel()
        if (libraries <= 0).any():
            raise ValueError("Zero source library; no cells have been silently removed.")
        gene_position = {g: i for i, g in enumerate(symbols)}
        source_symbols = reader.var.gene_symbol.astype(object).fillna("").astype(str).str.strip().to_numpy()
        source_columns = np.array([i for i, symbol in enumerate(source_symbols) if symbol in gene_position])
        target_columns = np.array([gene_position[source_symbols[i]] for i in source_columns])
        mapping = sparse.csr_matrix((np.ones(len(source_columns), np.float32),
                                     (source_columns, target_columns)), shape=(raw.shape[1], len(symbols)))
        counts = (raw @ mapping).tocsr()
        del raw
        expression = normalize_counts(counts, library_sizes=libraries).astype(np.float32)
        obs["source_row"] = rows
        obs["source_library_size"] = libraries
        obs["log1p_total_counts"] = np.log1p(libraries)
        obs["log1p_n_genes"] = np.log1p(detected_full)
        obs["common_count_coverage"] = np.asarray(counts.sum(axis=1)).ravel() / libraries
        for key in ["batch_capture", "batch_sequencing", "batch"]:
            if key not in obs:
                obs[key] = "not_available"
            obs[key] = obs[key].astype(object).fillna("not_available").astype(str)

        # This is explicitly full-cohort, label-free HVG/PCA, not an inductive fit.
        data = ad.AnnData(expression.copy())
        sc.pp.highly_variable_genes(data, flavor="seurat", n_top_genes=min(n_hvg, len(symbols)))
        dispersions = np.nan_to_num(data.var.dispersions_norm.to_numpy(), nan=-np.inf)
        hvg = np.flatnonzero(data.var.highly_variable.to_numpy())
        if len(hvg) > n_hvg:
            hvg = np.sort(hvg[np.argsort(-dispersions[hvg], kind="stable")[:n_hvg]])
        if len(hvg) < min(15, n_hvg):
            raise ValueError("Too few HVGs for the planned PCA graph.")
        x_hvg = expression[:, hvg].toarray().astype(np.float32)
        components = min(15, x_hvg.shape[0] - 1, x_hvg.shape[1] - 1)
        with threadpool_limits(limits=4):
            pca = PCA(n_components=components, svd_solver="randomized", random_state=seed)
            pca15 = pca.fit_transform(x_hvg).astype(np.float32)
            # Include self in the retrieval and explicitly remove it. 25 OTHER neighbors.
            neighbors = NearestNeighbors(n_neighbors=min(26, len(obs)), metric="euclidean", n_jobs=4)
            index = neighbors.fit(pca15).kneighbors(pca15, return_distance=False)
        rr, cc = [], []
        for i, local in enumerate(index):
            other = local[local != i][:25]
            rr.extend([i] * len(other)); cc.extend(other)
        adjacency = sparse.csr_matrix((np.ones(len(rr), np.int8), (rr, cc)), shape=(len(obs), len(obs)))
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.setdiag(0); adjacency.eliminate_zeros()
        edge = np.vstack(adjacency.nonzero()).astype(np.int64)

        gene_table = pd.DataFrame({"gene_symbol": symbols,
                                   "source_feature_count": np.bincount(target_columns, minlength=len(symbols)),
                                   "in_hvg": np.isin(np.arange(len(symbols)), hvg)})
        obs.to_csv(output / "obs.tsv", sep="\t", index=True)
        gene_table.to_csv(output / "genes.tsv", sep="\t", index=False)
        pd.DataFrame({"hvg_position": np.arange(len(hvg)), "gene_index": hvg,
                      "gene_symbol": symbols[hvg]}).to_csv(output / "hvg_genes.tsv", sep="\t", index=False)
        reader.var.assign(source_gene_index=np.arange(len(reader.var))).to_csv(output / "source_genes.tsv", sep="\t")
        sparse.save_npz(output / "counts.npz", counts)
        sparse.save_npz(output / "expression.npz", expression)
        np.save(output / "x_hvg.npy", x_hvg)
        np.save(output / "hvg_indices.npy", hvg)
        np.save(output / "pca15.npy", pca15)
        np.save(output / "library_sizes.npy", libraries)
        np.save(output / "source_rows.npy", rows)
        np.save(output / "cell_edges.npy", edge)
        np.savez_compressed(output / "pca_transform.npz", mean=pca.mean_, components=pca.components_,
                            explained_variance_ratio=pca.explained_variance_ratio_, hvg_indices=hvg)
        split_manifest = json.loads((metadata / f"{setting['metadata']}_primary_splits.json").read_text())
        splits = split_manifest["splits"]
        if dataset == "velmeshev":
            splits = [s for s in splits if s.get("seed") == 20261105]
        groups = set(obs.donor_id)
        for split in splits:
            if set(split["train"]) & set(split["test"]) or set(split["train"]) | set(split["test"]) != groups:
                raise ValueError("Invalid donor partition.")
        write_json(output / "splits.json", {"dataset": dataset, "splits": splits})
        artifacts = [p for p in output.iterdir() if p.is_file() and p.name != "manifest.json"]
        manifest = {
            "status": "prepared", "dataset": dataset, "source_input": str(reader.path),
            "source_size_bytes": source_stat.st_size, "source_mtime_ns": source_stat.st_mtime_ns,
            "source_shape": list(reader.shape), "cells": len(obs), "groups": obs.donor_id.nunique(),
            "groups_by_condition": obs[["donor_id", "condition"]].drop_duplicates().condition.value_counts().to_dict(),
            "cell_types": setting["types"], "condition_labels": ["control", setting["disease"]],
            "context": setting["context"], "common_gene_count": len(symbols),
            "n_hvg_requested": n_hvg, "n_hvg": len(hvg), "split_count": len(splits),
            "fitting_scope": "full_cohort_label_free_transductive", "graph_n_other_neighbors": 25,
            "graph_symmetrization": "union", "self_edges": False, "seed": seed,
            "normalization": "sum duplicate raw symbols, CP10K using ALL original source counts, log1p",
            "common_gene_list_sha256": sha256_file(genes_file), "cohort_list_sha256": sha256_file(cells_file),
            "builder_sha256": sha256_file(Path(__file__)),
            "artifact_sha256": {p.name: sha256_file(p) for p in artifacts},
            "source_after_read_unchanged": reader.path.stat().st_mtime_ns == source_stat.st_mtime_ns,
        }
        write_json(manifest_path, manifest)
        return output
    finally:
        reader.close()


def load_dataset(path: Path | str, mmap: bool = True) -> dict[str, Any]:
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    obs = pd.read_csv(path / "obs.tsv", sep="\t", dtype={"donor_id": str, "group_id": str, "cell_id": str})
    genes = pd.read_csv(path / "genes.tsv", sep="\t")
    result = {"root": path, "manifest": manifest, "obs": obs, "genes": genes.gene_symbol.astype(str).to_numpy(),
              "gene_table": genes, "counts": sparse.load_npz(path / "counts.npz"),
              "expression": sparse.load_npz(path / "expression.npz"),
              "splits": json.loads((path / "splits.json").read_text())["splits"]}
    for key in ["x_hvg", "hvg_indices", "pca15", "library_sizes", "cell_edges", "source_rows"]:
        result[key] = np.load(path / f"{key}.npy", mmap_mode="r" if mmap else None)
    result["X"] = result["x_hvg"]
    return result


def transform_common_count_row(data: dict[str, Any], query_index: int, count_row,
                               normalization: str = "library_fixed", hvg: bool = True) -> np.ndarray:
    """Shared adapter transform for a modified row, preserving unrepresented RNA."""
    count_row = sparse.csr_matrix(count_row, dtype=np.float32)
    if count_row.shape != (1, len(data["genes"])):
        raise ValueError("Modified row must retain the complete common-gene order.")
    library = float(data["library_sizes"][query_index])
    if normalization in {"recompute", "recompute_library", "recompute_cell_library_size"}:
        delta = float(count_row.sum() - data["counts"].getrow(query_index).sum())
        library += delta
    elif normalization not in {"library_fixed", "original_cell_library_size_fixed"}:
        raise ValueError(f"Unknown normalization: {normalization}")
    transformed = normalize_counts(count_row, library_sizes=np.array([library]))
    if hvg:
        transformed = transformed[:, data["hvg_indices"]]
    return transformed.toarray().ravel().astype(np.float32)
