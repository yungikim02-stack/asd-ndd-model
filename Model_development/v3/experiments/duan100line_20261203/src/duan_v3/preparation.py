"""Bounded, read-only preparation of the Duan 100-line RNA CSC H5AD.

All source genes contribute to library size and the logCP10K denominator.
Ambiguous gene symbols receive no invented prior; their aligned vector is zero.
The existing v3 prior is never retrained or modified here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import socket
import time

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


CERTAIN_TYPES = {"GABA", "NEFM+ glut", "NEFM- glut"}
TIME_MAP = {"0hr": "0h", "1hr": "1h", "6hr": "6h"}
MISSING = {"", "na", "nan", "none", "not_available", "<na>"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def order_sha(values):
    return hashlib.sha256("\n".join(map(str, values)).encode()).hexdigest()


def identity(path):
    path = Path(path).resolve()
    s = path.stat()
    return {"path": str(path), "size_bytes": s.st_size, "mtime_ns": s.st_mtime_ns}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_vector(node):
    if isinstance(node, h5py.Dataset):
        if node.ndim != 1:
            raise ValueError(f"Expected metadata vector at {node.name}")
        return node.asstr()[()] if node.dtype.kind in "OSU" else node[()]
    if "codes" in node and "categories" in node:
        categories = np.asarray(read_vector(node["categories"]), dtype=object)
        codes = np.asarray(node["codes"][()])
        if codes.ndim != 1 or codes.dtype.kind not in "iu" or (codes < -1).any() or (codes >= len(categories)).any():
            raise ValueError(f"Invalid categorical encoding at {node.name}")
        result = np.full(codes.shape, None, dtype=object)
        valid = codes >= 0
        result[valid] = categories[codes[valid]]
        return result
    if "values" in node and "mask" in node:
        values = np.asarray(read_vector(node["values"]), dtype=object)
        mask = node["mask"][()]
        if len(mask) != len(values):
            raise ValueError(f"Nullable metadata length mismatch at {node.name}")
        values[np.asarray(mask, dtype=bool)] = None
        return values
    raise ValueError(f"Unsupported metadata encoding at {node.name}")


def build_mapping(feature_symbols, prior_ids, prior_vectors, symbol_to_ids):
    """Use exact stable IDs or exact unambiguous reference symbols, no aliases."""
    symbols = np.asarray(feature_symbols, dtype=str)
    ids = np.asarray(prior_ids, dtype=str)
    vectors = np.asarray(prior_vectors, dtype=np.float32)
    if len(set(ids)) != len(ids) or vectors.shape[0] != len(ids):
        raise ValueError("Frozen prior must have a unique, aligned gene axis")
    lookup = {gene: i for i, gene in enumerate(ids)}
    rows, resolved, statuses = [], [], []
    for symbol in symbols:
        candidates = symbol_to_ids.get(symbol, [])
        if symbol in lookup:
            target, status = symbol, "exact_prior_id"
        elif len(candidates) == 1 and candidates[0] in lookup:
            target, status = candidates[0], "exact_unambiguous_reference_symbol"
        elif "SYMBOL:" + symbol in lookup:
            target, status = "SYMBOL:" + symbol, "exact_literal_symbol_prior"
        else:
            target = ""
            status = "ambiguous_reference_symbol" if len(candidates) > 1 else "unmatched_symbol"
        rows.append(lookup.get(target, -1))
        resolved.append(target)
        statuses.append(status)
    assigned = [value for value in resolved if value]
    if len(set(assigned)) != len(assigned):
        raise ValueError("Multiple source features map to one prior node; explicit count aggregation is required")
    rows = np.asarray(rows, dtype=np.int64)
    aligned = np.zeros((len(symbols), vectors.shape[1]), dtype=np.float32)
    valid = rows >= 0
    aligned[valid] = vectors[rows[valid]]
    table = pd.DataFrame({"source_gene_row": np.arange(len(symbols)), "source_symbol": symbols,
                          "mapped_prior_gene_id": resolved, "prior_row": rows,
                          "mapping_status": statuses, "prior_available": valid})
    return aligned, table


def stage_prior_assets(output_dir, feature_symbols, *, project_root="/workspace/asd-ndd-model"):
    """Run on d6: preserve original v3 buffers and export a compact RNA prior."""
    project, output = Path(project_root), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    v3 = project / "Model_development/v3/results/no_gnn_prior_20261201"
    prior = v3 / "no_gnn"
    reference_path = project / "Data/metadata/frozen_gene_reference_20261126.json"
    axis_path = project / "Model_development/v0/assets/full_master_prior_20261126/frozen_gene_prior.npz"
    disease_path = project / "Model_development/v1/assets/disease_prior_20261201/disease_nodes.tsv"
    protocol = json.loads((v3 / "protocol_identity.json").read_text())
    with np.load(axis_path, allow_pickle=False) as bundle:
        ids = bundle["gene_ids"].astype(str)
    if order_sha(ids) != protocol["canonical_gene_order_sha256"]:
        raise ValueError("Original v3 canonical gene order does not match axis source")
    manifest = json.loads((prior / "prior_manifest.json").read_text())
    for name in ("gene_embeddings.npy", "disease_embeddings.npy"):
        if sha(prior / name) != manifest["outputs_sha256"][name]:
            raise ValueError(f"Frozen v3 asset changed: {name}")
    vectors = np.load(prior / "gene_embeddings.npy", allow_pickle=False)
    disease_vectors = np.load(prior / "disease_embeddings.npy", allow_pickle=False)
    diseases = pd.read_csv(disease_path, sep="\t", keep_default_na=False)
    positions = np.flatnonzero(diseases.class_label.eq("SCZ").to_numpy())
    if len(positions) != 1 or disease_vectors.shape[0] != len(diseases):
        raise ValueError("SCZ disease prior axis is not uniquely identified")
    aligned, table = build_mapping(feature_symbols, ids, vectors, json.loads(reference_path.read_text())["symbol_to_ids"])
    compact = output / "source_aligned_prior.npz"
    np.savez_compressed(compact, gene_ids=np.asarray(feature_symbols, dtype=str), embeddings=aligned,
                        mapped_prior_gene_ids=table.mapped_prior_gene_id.to_numpy(dtype=str),
                        mapping_status=table.mapping_status.to_numpy(dtype=str),
                        prior_rows=table.prior_row.to_numpy(dtype=np.int64))
    np.save(output / "original_gene_ids.npy", ids, allow_pickle=False)
    shutil.copyfile(prior / "gene_embeddings.npy", output / "original_gene_embeddings.npy")
    np.save(output / "scz_disease_embeddings.npy", disease_vectors[positions], allow_pickle=False)
    table.to_csv(output / "genes.tsv", sep="\t", index=False)
    result = {"complete": True, "version": "v3", "E1_retrained": False,
              "source_features": len(table), "matched_features": int(table.prior_available.sum()),
              "unmatched_features": int((~table.prior_available).sum()),
              "mapping_status_counts": dict(Counter(table.mapping_status)),
              "canonical_gene_order_sha256": order_sha(ids), "frozen_prior_genes": len(ids),
              "disease_class": "SCZ", "disease_id": str(diseases.iloc[positions[0]].disease_id),
              "disease_original_row": int(positions[0]),
              "source_aligned_prior_path": str(compact.resolve()),
              "gene_ids_path": str((output / "original_gene_ids.npy").resolve()),
              "gene_embeddings_path": str((output / "original_gene_embeddings.npy").resolve()),
              "disease_embeddings_path": str((output / "scz_disease_embeddings.npy").resolve()),
              "mapping_policy": "exact unique reference symbol; no guessed ambiguous mapping; zero aligned feature for unresolved genes",
              "readout_denominator": "all source genes, including unresolved genes",
              "source_hashes": {str(path): sha(path) for path in [axis_path, reference_path, disease_path, prior / "gene_embeddings.npy", prior / "disease_embeddings.npy", prior / "prior_manifest.json"]},
              "files": {p.name: {"path": str(p.resolve()), "sha256": sha(p)} for p in output.iterdir() if p.is_file() and p.name != "prior_manifest.json"}}
    write_json(output / "prior_manifest.json", result)
    return result


def fixed_group_split(donors, *, seed=20261203, ratios=(0.7, 0.2, 0.1), attempts=10000):
    """Stratify known diagnoses while keeping connected co-cultures together."""
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError("Expected three positive train/val/test ratios summing to one")
    donor_table = donors[["donor_id", "diagnosis", "pool_id"]].drop_duplicates()
    if donor_table.groupby("donor_id").diagnosis.nunique().gt(1).any():
        raise ValueError("Donor clinical labels conflict")
    labels = ["Control", "SCZ"]
    if set(donor_table.diagnosis) != set(labels):
        raise ValueError("Expected verified Control and SCZ labels")
    parent = {d: d for d in donor_table.donor_id.unique()}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, part in donor_table.groupby("pool_id", sort=True):
        members = sorted(part.donor_id.unique())
        for member in members[1:]:
            parent[find(member)] = find(members[0])
    components = defaultdict(list)
    for donor in sorted(parent):
        components[find(donor)].append(donor)
    components = {f"culture_component_{i:03d}": members for i, members in enumerate(sorted(components.values()), 1)}
    diagnosis = donor_table.drop_duplicates("donor_id").set_index("donor_id").diagnosis.to_dict()
    groups = sorted(components)
    if len(groups) < 3:
        raise ValueError("Need at least three independent culture components")
    support = np.asarray([[sum(diagnosis[d] == label for d in components[g]) for label in labels] for g in groups])
    expected = support.sum(axis=0)[:, None] * np.asarray(ratios)[None, :]
    counts = np.floor(len(groups) * np.asarray(ratios)).astype(int)
    for i in np.argsort(-(len(groups) * np.asarray(ratios) - counts), kind="stable")[:len(groups) - counts.sum()]:
        counts[i] += 1
    if min(counts) < 1:
        raise ValueError("Too few culture components for requested split")
    rng, best = np.random.default_rng(seed), None
    for _ in range(attempts):
        permutation = rng.permutation(len(groups))
        partitions = np.split(permutation, np.cumsum(counts)[:-1])
        observed = np.stack([support[part].sum(axis=0) for part in partitions], axis=1)
        if observed.min() < 2:
            continue
        score = float(np.square(observed - expected).sum())
        key = (score, tuple(permutation.tolist()))
        if best is None or key < best[0]:
            best = (key, partitions, observed)
    if best is None:
        raise ValueError("No culture-disjoint split supports at least two donors per class in every split")
    mapping, rows = {}, []
    for split, partition in zip(("train", "val", "test"), best[1]):
        for index in partition:
            group = groups[index]
            for donor in components[group]:
                mapping[donor] = (split, group)
                rows.append({"donor_id": donor, "diagnosis": diagnosis[donor], "heldout_split": split, "split_group_id": group})
    table = pd.DataFrame(rows).sort_values("donor_id").reset_index(drop=True)
    report = {"seed": seed, "ratios": list(ratios), "search_attempts": attempts,
              "selection_uses": "known diagnosis counts and culture membership only; no expression or model outcomes",
              "culture_components": len(groups), "groups_per_split": dict(zip(("train", "val", "test"), map(int, counts))),
              "donors_per_split_diagnosis": pd.crosstab(table.heldout_split, table.diagnosis).to_dict(orient="index"),
              "donor_splits_cross_times": "same donor remains in one split", "shared_culture_cross_split": False}
    return table, report


def normalize_metadata(frame, *, split_seed=20261203, split_ratios=(0.7, 0.2, 0.1)):
    required = {"cell_id", "donor", "diagnosis_label", "activation_time", "cell_subtype", "batch", "coculture_batch", "library_group"}
    if not required.issubset(frame):
        raise ValueError(f"Missing source metadata: {sorted(required - set(frame))}")
    result = frame.copy()
    for key in required:
        if result[key].isna().any() or result[key].astype(str).str.strip().str.lower().isin(MISSING).any():
            raise ValueError(f"Missing values in {key}")
        result[key] = result[key].astype(str)
    if not result.cell_id.is_unique:
        raise ValueError("Cell IDs are not unique")
    if not set(result.diagnosis_label).issubset({"control", "Control", "SCZ"}):
        raise ValueError("Unknown diagnosis mapping")
    if not set(result.activation_time).issubset(TIME_MAP):
        raise ValueError("Unknown activation time")
    result["master_row"] = np.arange(len(result), dtype=np.int64)
    result["donor_id"] = result.donor
    result["diagnosis"] = result.diagnosis_label.replace({"control": "Control"})
    result["class_index"] = result.diagnosis.map({"Control": 0, "SCZ": 1}).astype(int)
    result["pool_id"] = result.coculture_batch
    result["condition"] = result.activation_time.map(TIME_MAP)
    result["cell_type_original"] = result.cell_subtype
    result["cell_type"] = result.cell_subtype
    result["broad_cell_type"] = result.cell_type
    result["cell_type_source"] = "author_annotation"
    result["donor_assignment_verified"] = True
    result["sample_id"] = result.library_group
    splits, policy = fixed_group_split(result, seed=split_seed, ratios=split_ratios)
    split_lookup = splits.set_index("donor_id")
    result["heldout_split"] = result.donor_id.map(split_lookup.heldout_split)
    result["split_group_id"] = result.donor_id.map(split_lookup.split_group_id)
    size = result.groupby(["donor_id", "condition", "cell_type"], observed=True).cell_id.transform("size")
    result["supervised_eligible"] = result.cell_type.isin(CERTAIN_TYPES) & size.ge(3)
    result["supcon_eligible"] = result.supervised_eligible & size.ge(20)
    result["diagnosis_eligible"] = result.supervised_eligible
    result["model_split"] = result.heldout_split.where(result.supervised_eligible, "readout_only")
    result["supervision_exclusion_reason"] = np.where(result.supervised_eligible, "", "ambiguous_or_unidentified_author_type_or_insufficient_cells")
    result["coarse_region"] = result.condition
    result["region"] = "iPSC_neuron"
    policy.update(supervised_types=sorted(CERTAIN_TYPES),
                  readout_only_types=sorted(set(result.cell_type) - CERTAIN_TYPES),
                  all_cells_preserved=len(result), supervised_cells=int(result.supervised_eligible.sum()),
                  readout_only_cells=int((~result.supervised_eligible).sum()),
                  singlet_status="upstream_doublet_removal_unknown_no_new_filter_applied")
    return result, splits, policy


def csc_blocks(node, *, max_nnz=4000000, max_genes=128):
    if max_nnz < 1 or max_genes < 1:
        raise ValueError("CSC chunk limits must be positive")
    encoding = node.attrs.get("encoding-type", "")
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    if encoding != "csc_matrix":
        raise ValueError("Expected explicitly declared CSC counts layer")
    n_rows, n_genes = map(int, node.attrs["shape"])
    pointers = np.asarray(node["indptr"][()], dtype=np.int64)
    if pointers.shape != (n_genes + 1,) or pointers[0] != 0 or np.any(np.diff(pointers) < 0):
        raise ValueError("Invalid CSC indptr")
    if pointers[-1] != len(node["data"]) or len(node["data"]) != len(node["indices"]):
        raise ValueError("CSC component lengths disagree")
    start = 0
    while start < n_genes:
        stop = min(n_genes, start + max_genes)
        stop = min(stop, max(start + 1, int(np.searchsorted(pointers, pointers[start] + max_nnz, side="right") - 1)))
        first, last = int(pointers[start]), int(pointers[stop])
        data = np.asarray(node["data"][first:last], dtype=np.float64)
        indices = np.asarray(node["indices"][first:last], dtype=np.int32)
        if data.size and (not np.isfinite(data).all() or (data < 0).any() or (data != np.rint(data)).any()):
            raise ValueError(f"Invalid raw count values in source columns {start}:{stop}")
        if indices.size and (indices.min() < 0 or indices.max() >= n_rows):
            raise ValueError("CSC row index out of range")
        yield start, stop, data, indices, pointers[start:stop + 1] - first, (n_rows, n_genes)
        start = stop


def stream_readout(node, vectors, totals, output_path, *, max_nnz=4000000, max_genes=128, progress=None):
    """Use metadata totals, then require exact full-count agreement before commit."""
    vectors = np.asarray(vectors, dtype=np.float32)
    totals = np.asarray(totals, dtype=np.float64)
    shape = tuple(map(int, node.attrs["shape"]))
    if vectors.ndim != 2 or vectors.shape[0] != shape[1] or totals.shape != (shape[0],):
        raise ValueError("Counts, gene vectors and cell library totals are misaligned")
    if not np.isfinite(totals).all() or (totals <= 0).any() or (totals != np.rint(totals)).any():
        raise ValueError("Every cell needs a positive integer nCount_RNA normalization total")
    if not np.isfinite(vectors).all():
        raise ValueError("Prior has nonfinite values")
    numerator = np.zeros((shape[0], vectors.shape[1]), dtype=np.float64)
    denominator = np.zeros(shape[0], dtype=np.float64)
    observed_totals = np.zeros(shape[0], dtype=np.float64)
    matched_totals = np.zeros(shape[0], dtype=np.float64)
    known = np.linalg.norm(vectors, axis=1) > 0
    scales = np.asarray(10000.0 / totals, dtype=np.float32)
    started, observed_nnz = time.monotonic(), 0
    for start, stop, data, rows, ptr, _ in csc_blocks(node, max_nnz=max_nnz, max_genes=max_genes):
        observed_totals += np.bincount(rows, weights=data, minlength=shape[0])
        selected = np.repeat(known[start:stop], np.diff(ptr))
        matched_totals += np.bincount(rows[selected], weights=data[selected], minlength=shape[0])
        weights = np.log1p(data.astype(np.float32) * scales[rows])
        denominator += np.bincount(rows, weights=weights, minlength=shape[0])
        block = sparse.csc_matrix((weights, rows, ptr), shape=(shape[0], stop - start))
        numerator += block @ vectors[start:stop]
        observed_nnz += len(data)
        if progress:
            progress({"stage": "full_gene_readout", "completed_genes": stop, "total_genes": shape[1],
                      "processed_stored_counts": observed_nnz, "elapsed_seconds": time.monotonic() - started})
    if not np.array_equal(observed_totals, totals):
        raise ValueError(f"nCount_RNA differs from full raw counts in {int((observed_totals != totals).sum())} cells; no readout was committed")
    if (denominator <= 0).any() or (matched_totals <= 0).any():
        raise ValueError("Some cells have zero full or mapped expression mass")
    output_path = Path(output_path)
    partial = output_path.with_name(output_path.name + ".partial")
    values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=numerator.shape)
    for start in range(0, shape[0], 16384):
        stop = min(shape[0], start + 16384)
        values[start:stop] = numerator[start:stop] / denominator[start:stop, None]
        if not np.isfinite(values[start:stop]).all():
            raise ValueError("Nonfinite expression-weighted readout")
    values.flush()
    del values
    partial.replace(output_path)
    fraction = matched_totals / totals
    return {"all_source_count_values_validated": True, "stored_values": observed_nnz,
            "raw_count_sum": int(observed_totals.sum()), "nCount_RNA_matches_full_counts_exactly": True,
            "all_gene_denominator": True, "matched_gene_count": int(known.sum()),
            "source_gene_count": shape[1], "matched_raw_mass_fraction": float(matched_totals.sum() / totals.sum()),
            "cell_matched_raw_mass_fraction_quantiles": {str(q): float(np.quantile(fraction, q)) for q in [0, .01, .25, .5, .75, .99, 1]},
            "elapsed_seconds": time.monotonic() - started}


def prepare(source_h5ad, prior_npz, output_dir, *, seed=20261203, split_ratios=(.7, .2, .1),
            max_nnz=4000000, max_genes=128, progress=None):
    source_h5ad, prior_npz, output = Path(source_h5ad), Path(prior_npz), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "preparation.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_identity, prior_sha = identity(source_h5ad), sha(prior_npz)
    completed = output / "preparation_manifest.json"
    if completed.exists():
        cached = json.loads(completed.read_text())
        if not cached.get("complete") or cached["source_identity"] != source_identity or cached["aligned_prior_sha256"] != prior_sha:
            raise ValueError("Completed preparation identity changed; refusing to overwrite")
        if cached["split_policy"]["seed"] != seed or cached["split_policy"]["ratios"] != list(split_ratios):
            raise ValueError("Completed preparation split policy changed")
        for name, record in cached["files"].items():
            if sha(output / name) != record["sha256"]:
                raise ValueError(f"Prepared artifact changed: {name}")
        return cached
    with np.load(prior_npz, allow_pickle=False) as bundle:
        genes, vectors = bundle["gene_ids"].astype(str), bundle["embeddings"]
        mapping = pd.DataFrame({"source_gene_row": np.arange(len(genes)), "source_symbol": genes,
                                "mapped_prior_gene_id": bundle["mapped_prior_gene_ids"].astype(str),
                                "mapping_status": bundle["mapping_status"].astype(str), "prior_row": bundle["prior_rows"]})
    with h5py.File(source_h5ad, "r") as handle:
        obs = handle["obs"]
        index = obs.attrs.get("_index", "_index")
        if isinstance(index, bytes):
            index = index.decode()
        keys = ["donor", "diagnosis_label", "activation_time", "cell_subtype", "batch", "coculture_batch", "library_group", "fine.cell.type", "sex", "age"]
        frame = pd.DataFrame({key: read_vector(obs[key]) for key in keys if key in obs})
        frame.insert(0, "cell_id", read_vector(obs[index]))
        source_genes = np.asarray(read_vector(handle["var/_index"]), dtype=str)
        if not np.array_equal(source_genes, genes):
            raise ValueError("Aligned frozen prior does not follow all source genes in exact order")
        metadata, splits, policy = normalize_metadata(frame, split_seed=seed, split_ratios=split_ratios)
        metadata.to_csv(output / "metadata.tsv.gz", sep="\t", index=False)
        splits.to_csv(output / "donor_splits.tsv", sep="\t", index=False)
        mapping.to_csv(output / "genes.tsv", sep="\t", index=False)
        write_json(output / "split_policy.json", policy)
        if "layers/counts" not in handle or "nCount_RNA" not in obs:
            raise ValueError("Raw counts and original nCount_RNA are required for verified one-pass preparation")
        raw = handle["layers/counts"]
        count_shape = tuple(map(int, raw.attrs["shape"]))
        if count_shape != (len(metadata), len(genes)):
            raise ValueError("Raw count axes differ from metadata")
        totals = np.asarray(read_vector(obs["nCount_RNA"]), dtype=np.float64)
        count_report = stream_readout(raw, vectors, totals, output / "readouts.npy", max_nnz=max_nnz, max_genes=max_genes, progress=progress)
    if identity(source_h5ad) != source_identity:
        raise ValueError("Source H5AD changed during preparation")
    np.save(output / "cell_library_totals.npy", totals, allow_pickle=False)
    report = {"schema_version": 1, "complete": True, "version": "v3", "task": "SCZ_vs_Control_all_times",
              "host": socket.gethostname(), "completed_at": datetime.now().astimezone().isoformat(),
              "source_identity": source_identity, "aligned_prior_sha256": prior_sha,
              "cells": len(metadata), "genes": len(genes), "readout_dim": vectors.shape[1],
              "num_classes": 2, "class_to_index": {"Control": 0, "SCZ": 1},
              "readouts_path": str((output / "readouts.npy").resolve()), "metadata_path": str((output / "metadata.tsv.gz").resolve()),
              "cell_order_sha256": order_sha(metadata.cell_id), "source_gene_order_sha256": order_sha(genes),
              "normalization": "full-source raw counts log1p(CP10K); expression-weighted fixed v3 gene vectors divided by ALL-source logweight sum",
              "standardization": "not fitted; downstream training must use eligible training groups only",
              "all_source_cells_preserved": True, "split_policy": policy, "counts_validation": count_report,
              "mapping_status_counts": dict(Counter(mapping.mapping_status)),
              "unresolved_gene_policy": "zero aligned vector, retain original counts in library-size and logweight denominator; no invented E1 vector",
              "source_modified": False, "singlet_status": "upstream_unknown_no_new_doublet_filter",
              "files": {name: {"path": str((output / name).resolve()), "sha256": sha(output / name)} for name in ["readouts.npy", "metadata.tsv.gz", "donor_splits.tsv", "genes.tsv", "split_policy.json", "cell_library_totals.npy"]}}
    write_json(completed, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split-seed", type=int, default=20261203)
    parser.add_argument("--max-nnz", type=int, default=4000000)
    parser.add_argument("--max-genes", type=int, default=128)
    args = parser.parse_args()
    def progress(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)
        write_json(args.output_dir / "preparation_progress.json", event)
    result = prepare(args.input, args.prior, args.output_dir, seed=args.split_seed,
                     max_nnz=args.max_nnz, max_genes=args.max_genes, progress=progress)
    print(json.dumps({key: result[key] for key in ["complete", "cells", "genes", "readout_dim", "counts_validation"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
