"""Stream QC-passed count shards into one union-gene H5AD, without normalization.

``merge_h5ad_shards(shard_paths, output, metadata_dir, chunk_rows=1024)`` uses
integer CSR append datasets, including int64 indptr for >2**31 stored counts.
Obs metadata is concatenated, but the expression matrix is never concatenated
in RAM. Output becomes visible only after metadata sidecars and a backed H5AD
readability check succeed. Existing final/partial output is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata._io.specs import read_elem, write_elem

from source_readers import inspect_h5ad, read_h5ad_rows, validate_count_values


CORE_OBS = ["dataset", "study_id", "source_cell_id", "source_row", "library_id", "library_resolution",
    "donor_id", "donor_mapping_status", "diagnosis_original", "diagnosis", "label_known",
    "cell_type_original", "region", "sex", "qc_n_counts", "qc_n_genes", "qc_pct_mito",
    "qc_mito_evaluated", "qc_doublet_score", "qc_pass"]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat(path):
    value = Path(path).stat()
    return {"size_bytes": int(value.st_size), "mtime_ns": int(value.st_mtime_ns), "inode": int(value.st_ino)}


def _json(path, value):
    Path(path).write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _writeable_frame(frame):
    """Categorical string columns preserve missing values in AnnData0.9 HDF5."""
    frame = frame.copy()
    for column in frame:
        if frame[column].dtype == object or isinstance(frame[column].dtype, pd.StringDtype):
            values = frame[column].dropna()
            if not values.map(lambda v: isinstance(v, (str, bytes))).all():
                raise TypeError(f"non-scalar/non-string object metadata column {column!r}")
            frame[column] = pd.Categorical(frame[column])
    return frame


def _iter_csr_row_chunks(indptr, n_rows, *, max_rows, max_nnz):
    """Yield contiguous whole-cell blocks within both row and stored-NNZ limits.

    Only a bounded indptr window is read to choose each block. Expression
    values are left to the existing count reader and its validation rules.
    """
    if max_rows < 1 or max_nnz < 1:
        raise ValueError("streaming chunk limits must be positive")
    if len(indptr) != n_rows + 1:
        raise ValueError("invalid CSR indptr length")
    start = 0
    while start < n_rows:
        limit = min(n_rows, start + max_rows)
        pointers = np.asarray(indptr[start:limit + 1], dtype=np.int64)
        if len(pointers) != limit - start + 1 or pointers[0] < 0 or (np.diff(pointers) < 0).any():
            raise ValueError("invalid CSR indptr")
        offsets = pointers - pointers[0]
        rows_fit = int(np.searchsorted(offsets, max_nnz, side="right")) - 1
        if rows_fit < 1:
            raise ValueError(
                f"one CSR row at index {start} has {int(offsets[1])} stored values, "
                f"exceeding max_chunk_nnz={max_nnz}; cannot split an individual cell"
            )
        stop = start + rows_fit
        yield start, stop
        start = stop


def merge_h5ad_shards(shard_paths, output, metadata_dir, *, chunk_rows=1024,
                     max_chunk_nnz=5_000_000, checksum_inputs=False,
                     checksum_output=False, compression="gzip", obs_transform=None):
    """Merge raw-count CSR shards and return a JSON-compatible audit manifest.

    ``dataset`` and every CORE_OBS field are required. Var requires symbol,
    id_mapping_status, mito; canonical IDs must be unique within a shard.
    Presence means a gene was listed in that source shard's feature axis,
    regardless of expression. Thus union-filled zeros do not imply absence of
    assay coverage. Metadata sidecars record exact source/feature row order.
    """
    output = Path(output); metadata_dir = Path(metadata_dir)
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError("final or partial merge already exists; inspect it before restarting")
    if chunk_rows < 1 or max_chunk_nnz < 1:
        raise ValueError("streaming chunk limits must be positive")
    paths = [Path(path).resolve() for path in shard_paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("supply nonempty distinct shard paths")
    output.parent.mkdir(parents=True, exist_ok=True); metadata_dir.mkdir(parents=True, exist_ok=True)
    prefix = output.stem
    sidecars = {name: metadata_dir / f"{prefix}.{suffix}" for name, suffix in {
        "availability": "gene_availability.npz", "datasets": "gene_availability.datasets.tsv",
        "genes": "gene_availability.genes.tsv", "source_counts": "source_counts.tsv",
        "shard_counts": "shard_counts.tsv", "source_obs": "source_obs", "manifest": "merge_manifest.json"}.items()}
    if any(path.exists() or Path(str(path) + ".partial").exists() for path in sidecars.values()):
        raise FileExistsError("merge metadata sidecars already exist")
    infos = []; observations = []; union = {}; gene_rows = []; dataset_order = []
    source_gene_sets = {}; before_stats = {}; total_cells = 0
    source_obs_partial = Path(str(sidecars["source_obs"]) + ".partial")
    source_obs_partial.mkdir()
    for shard_index, path in enumerate(paths):
        info = inspect_h5ad(path, "X")
        if info["encoding"] != "csr_matrix":
            raise NotImplementedError("QC shards must be CSR before streaming merge")
        obs = info["obs"]; var = info["var"]
        if obs_transform is not None:
            original_index=obs.index.copy()
            obs=obs_transform(obs)
            if not obs.index.equals(original_index):
                raise ValueError("metadata enrichment must preserve every source row and its order")
        missing = set(CORE_OBS) - set(obs)
        if missing:
            raise ValueError(f"shard {path} missing core obs fields: {sorted(missing)}")
        if not obs.index.is_unique or obs.index.hasnans:
            raise ValueError("cell IDs must be unique and nonmissing within every shard")
        if len(obs) == 0:
            raise ValueError("empty QC shard is not eligible for the master")
        if obs.dataset.isna().any() or obs.dataset.astype(str).str.strip().eq("").any():
            raise ValueError("every cell needs a dataset source")
        if obs.qc_pass.isna().any() or not obs.qc_pass.eq(True).all():
            raise ValueError("only QC-passed cells may enter the master")
        if not {"symbol", "id_mapping_status", "mito"} <= set(var):
            raise ValueError("shard var requires symbol, id_mapping_status, mito")
        genes = var.index.astype(str).tolist()
        if var.index.hasnans or len(set(genes)) != len(genes) or any(not gene.strip() for gene in genes):
            raise ValueError("canonical gene IDs must be nonempty and unique within a shard")
        datasets = list(pd.unique(obs.dataset.astype(str)))
        local_to_union = []
        for gene in genes:
            if gene not in union:
                union[gene] = len(union)
                gene_rows.append({"gene_id": gene, "symbol": "", "id_mapping_status": [], "mito": False})
            index = union[gene]; local_to_union.append(index)
        # Column names are used explicitly; var column ordering is unconstrained.
        for gene, (_, row) in zip(genes, var.iterrows()):
            target = gene_rows[union[gene]]
            symbol = "" if pd.isna(row.symbol) else str(row.symbol)
            if not target["symbol"] and symbol:
                target["symbol"] = symbol
            statuses = [] if pd.isna(row.id_mapping_status) else str(row.id_mapping_status).split("|")
            target["id_mapping_status"].extend(v for v in statuses if v and v not in target["id_mapping_status"])
            if pd.isna(row.mito) or not isinstance(row.mito, (bool, np.bool_)):
                raise ValueError("mito flags must be nonmissing booleans")
            target["mito"] = target["mito"] or bool(row.mito)
        for dataset in datasets:
            if dataset not in source_gene_sets:
                dataset_order.append(dataset); source_gene_sets[dataset] = set()
            source_gene_sets[dataset].update(local_to_union)
        with h5py.File(path, "r") as handle:
            provenance = read_elem(handle["uns"]).get("integration_source", {}) if "uns" in handle else {}
        source_obs_path = None
        if set(obs.columns) - set(CORE_OBS):
            source_obs_name = f"{shard_index:06d}.tsv.gz"
            obs.to_csv(source_obs_partial / source_obs_name, sep="\t", index=True,
                index_label="cell_id", compression="gzip")
            source_obs_path = str((sidecars["source_obs"] / source_obs_name).resolve())
        info.update(path=str(path), local_to_union=np.asarray(local_to_union, dtype=np.int64),
            datasets=datasets, integration_source=provenance,
            source_obs_sidecar=source_obs_path, source_obs_columns=obs.columns.tolist())
        info.pop("obs"); info.pop("var")
        # A source-specific clinical review flag controls downstream supervision,
        # while retaining every approved QC row and original diagnosis.
        if 'clinical_metadata_review_required' not in obs:obs['clinical_metadata_review_required']=False
        if obs['clinical_metadata_review_required'].isna().any() or not obs['clinical_metadata_review_required'].isin([True,False]).all():
            raise ValueError('clinical metadata review flags must be explicit booleans')
        infos.append(info); observations.append(obs[CORE_OBS+['clinical_metadata_review_required']].copy())
        before_stats[str(path)] = _stat(path); total_cells += len(obs)
    obs = pd.concat(observations, axis=0, sort=False)
    if not obs.index.is_unique:
        raise ValueError("duplicate experimental cell IDs across shards; do not merge duplicate/reformatted datasets")
    if len(union) > np.iinfo(np.int32).max:
        raise NotImplementedError("union gene axis exceeds int32 column index range")
    var = pd.DataFrame(gene_rows).set_index("gene_id")
    var["id_mapping_status"] = var.id_mapping_status.map("|".join)
    availability_rows = []; availability_columns = []
    for i, dataset in enumerate(dataset_order):
        columns = sorted(source_gene_sets[dataset])
        availability_rows.extend([i] * len(columns)); availability_columns.extend(columns)
    availability = sparse.csr_matrix((np.ones(len(availability_rows), dtype=bool),
        (availability_rows, availability_columns)), shape=(len(dataset_order), len(union)))
    var["n_datasets"] = np.asarray(availability.sum(axis=0)).ravel().astype(np.int32)
    var["mito"] = var.mito.astype(bool)
    source_counts = obs.groupby("dataset", observed=True, sort=False).size().rename("cells").reset_index()
    source_counts["feature_axis_genes"] = [len(source_gene_sets[str(v)]) for v in source_counts.dataset]
    source_counts["diagnosis_known_cells"] = [int(obs.loc[obs.dataset.eq(v), "label_known"].eq(True).sum()) for v in source_counts.dataset]
    source_counts["library_count"] = [int(obs.loc[obs.dataset.eq(v), "library_id"].nunique()) for v in source_counts.dataset]
    source_counts["known_donor_ids"] = [int(obs.loc[obs.dataset.eq(v), "donor_id"].dropna().astype(str).loc[lambda values: values.str.strip().ne("")].nunique()) for v in source_counts.dataset]
    metadata_temps = {key: Path(str(path) + ".partial") for key, path in sidecars.items()}
    written = 0; nnz = 0; total_count = 0; shard_counts = []; source_files = []
    with h5py.File(partial, "w") as handle:
        handle.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        x = handle.create_group("X")
        x.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.asarray([total_cells, len(union)], dtype=np.int64)})
        kwargs = {"compression": compression, "shuffle": True} if compression else {}
        if compression == "gzip":
            kwargs["compression_opts"] = 1
        data = x.create_dataset("data", (0,), maxshape=(None,), chunks=(262144,), dtype=np.int32, **kwargs)
        indices = x.create_dataset("indices", (0,), maxshape=(None,), chunks=(262144,), dtype=np.int64, **kwargs)
        indptr = x.create_dataset("indptr", (1,), maxshape=(None,), chunks=(65536,), dtype=np.int64, **kwargs)
        indptr[0] = 0
        for info in infos:
            path = Path(info["path"]); count = 0; source_nnz = 0
            with h5py.File(path, "r") as source_handle:
                row_chunks = _iter_csr_row_chunks(
                    source_handle["X/indptr"], info["shape"][0],
                    max_rows=min(chunk_rows, 8192), max_nnz=max_chunk_nnz)
                for start, stop in row_chunks:
                    block = read_h5ad_rows(path, "X", np.arange(start, stop),
                        max_rows=min(chunk_rows, 8192), max_read_nnz=max_chunk_nnz)
                    values = validate_count_values(block.data)
                    block_count_sum = int(values.sum(dtype=np.int64))
                    if values.size and int(values.max()) > np.iinfo(np.int32).max:
                        raise OverflowError("individual count exceeds int32; master refuses lossy downcast")
                    mapped = info["local_to_union"][block.indices]
                    block = sparse.csr_matrix((values, mapped, block.indptr.copy()), shape=(stop - start, len(union)))
                    block.sum_duplicates(); block.sort_indices(); block.eliminate_zeros()
                    if int(block.data.sum(dtype=np.int64)) != block_count_sum:
                        raise RuntimeError("raw count sum changed during union-column remapping")
                    if block.data.size and int(block.data.max()) > np.iinfo(np.int32).max:
                        raise OverflowError("remapped count exceeds int32")
                    end = nnz + block.nnz
                    data.resize((end,)); indices.resize((end,))
                    data[nnz:end] = block.data.astype(np.int32)
                    indices[nnz:end] = block.indices.astype(np.int64)
                    indptr.resize((written + block.shape[0] + 1,))
                    indptr[written + 1:written + block.shape[0] + 1] = np.asarray(block.indptr[1:], dtype=np.int64) + nnz
                    written += block.shape[0]; nnz = end; source_nnz += block.nnz
                    count += int(block.data.sum(dtype=np.int64))
            if _stat(path) != before_stats[str(path)]:
                raise RuntimeError("source shard changed during merge")
            total_count += count
            record = {"path": str(path), "cells": info["shape"][0], "genes": info["shape"][1],
                "nnz": source_nnz, "raw_count_sum": count, **before_stats[str(path)]}
            shard_counts.append(record)
            record_with_provenance = {**record, "datasets": info["datasets"],
                "integration_source": info["integration_source"],
                "source_obs_sidecar": info["source_obs_sidecar"],
                "source_obs_columns": info["source_obs_columns"]}
            if checksum_inputs:
                record_with_provenance["sha256"] = _sha(path)
            source_files.append(record_with_provenance)
        if written != total_cells or len(indptr) != total_cells + 1 or int(indptr[-1]) != nnz:
            raise RuntimeError("streamed CSR row/nnz accounting failed")
        write_elem(handle, "obs", _writeable_frame(obs))
        write_elem(handle, "var", _writeable_frame(var))
        for name in ["layers", "obsm", "varm", "obsp", "varp"]:
            write_elem(handle, name, {})
        write_elem(handle, "uns", {"integration": {"counts_location": "X", "normalization": "none",
            "batch_correction": "none", "feature_join": "union", "raw_count_sum": str(total_count),
            "gene_availability_sidecar": str(sidecars["availability"].resolve()),
            "source_manifest_sidecar": str(sidecars["manifest"].resolve())}})
        handle.flush()
    # A backed load checks AnnData compatibility without materializing X.
    import anndata
    check = anndata.read_h5ad(partial, backed="r")
    try:
        if check.shape != (total_cells, len(union)) or check.X.dtype != np.dtype("int32"):
            raise RuntimeError("merged H5AD failed backed shape/dtype validation")
        if len(check.layers) or not check.obs_names.is_unique or not check.var_names.is_unique:
            raise RuntimeError("merged metadata/layer validation failed")
    finally:
        check.file.close()
    with metadata_temps["availability"].open("wb") as stream:
        sparse.save_npz(stream, availability, compressed=True)
    pd.DataFrame({"dataset_index": np.arange(len(dataset_order)), "dataset": dataset_order}).to_csv(metadata_temps["datasets"], sep="\t", index=False)
    pd.DataFrame({"gene_index": np.arange(len(var)), "gene_id": var.index}).to_csv(metadata_temps["genes"], sep="\t", index=False)
    source_counts.to_csv(metadata_temps["source_counts"], sep="\t", index=False)
    pd.DataFrame(shard_counts).to_csv(metadata_temps["shard_counts"], sep="\t", index=False)
    manifest = {"schema_version": 1, "complete": True, "output": str(output.resolve()),
        "shape": [total_cells, len(union)], "nnz": nnz, "raw_count_sum": total_count,
        "X_dtype": "int32", "indices_dtype": "int64", "indptr_dtype": "int64", "counts_location": "X", "layers": [],
        "normalization": "none", "batch_correction": "none", "feature_join": "union",
        "gene_availability_semantics": "gene listed in original source shard feature axis, including zero-expression genes",
        "dataset_order": dataset_order, "source_shards": source_files,
        "sidecars": {key: str(path.resolve()) for key, path in sidecars.items()},
        "metadata_core_columns": CORE_OBS+['clinical_metadata_review_required'], "chunk_rows": min(chunk_rows, 8192),
        "max_chunk_nnz": max_chunk_nnz, "anndata_backed_read_verified": True,
        "obs_order_sha256": hashlib.sha256("\n".join(obs.index.astype(str)).encode()).hexdigest(),
        "var_order_sha256": hashlib.sha256("\n".join(var.index).encode()).hexdigest()}
    if checksum_output:
        manifest["output_sha256"] = _sha(partial)
    manifest = _jsonable(manifest)
    _json(metadata_temps["manifest"], manifest)
    for key in sidecars:
        os.replace(metadata_temps[key], sidecars[key])
    os.replace(partial, output)
    return manifest
