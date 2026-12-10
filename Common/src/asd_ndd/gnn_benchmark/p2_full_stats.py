"""Predeclared pseudobulk association and conditional heldout inference.

This module is independent of the frozen P1/Perez encoders and environments.
Raw source counts are aggregated once, with no cell or source-feature removal.
Training-only descriptive marker profiles are distinct from full-cohort NB
association estimates.  Nothing here interprets observational RNA direction as
the causal consequence of a disease-associated genetic perturbation.
"""
from __future__ import annotations

from functools import lru_cache
import gzip
import fcntl
import hashlib
import itertools
import json
import re
import warnings
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from .data import PROJECT, sha256_file, write_json


DATASETS = {
    "velmeshev": {"source": "velmeshev2019_singlets.h5ad", "shape": (99634, 65217),
                  "context_key": "brain_region", "contexts": ["ACC", "PFC"],
                  "disease": "ASD", "groups": 31, "types": 17,
                  "targets": ["CHD8", "SHANK3", "SYNGAP1", "ARID1B"]},
    "perez": {"source": "perez2025_organoid_singlets.h5ad", "shape": (97412, 36601),
              "context_key": "days_in_vitro", "contexts": ["50", "100", "150"],
              "disease": "Dup15q", "groups": 6, "types": 11,
              "targets": ["UBE3A", "GABRB3", "GABRA5", "GABRG3"]},
}
MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
SEEDS = (20261111, 20261112, 20261113)
CLINICAL = ("age", "sex", "pmi_hours", "rin")
BATCHES = ("batch_capture", "batch_sequencing")
MIN_CELLS = 20


def default_pb_root(dataset: str) -> Path:
    return PROJECT / "Common/data/metadata/p2_full_pseudobulk_v1" / dataset


def _progress(output, stage, **details):
    record = {"status": "running", "stage": stage, "updated_unix": time.time(), **details}
    write_json(Path(output) / "progress.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def _write_frame(frame: pd.DataFrame, path: Path | str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    compression = "gzip" if path.name.endswith(".gz") else None
    frame.to_csv(temporary, sep="\t", index=False, compression=compression)
    temporary.replace(path)


def _metadata_value(values, numeric=False):
    if numeric:
        data = pd.to_numeric(values, errors="coerce").to_numpy(float)
        known = data[np.isfinite(data)]
        if not len(known):
            return np.nan, "all_missing"
        if np.ptp(known) > 1e-8:
            return np.nan, "conflicting_within_pseudobulk"
        return float(known[0]), "observed"
    known = sorted({str(v).strip() for v in values if pd.notna(v) and str(v).strip()})
    if not known:
        return None, "all_missing"
    if len(known) > 1:
        return None, "conflicting_within_pseudobulk"
    return known[0], "observed"


def prepare_pseudobulk(dataset: str, output=None, source=None, threads=2):
    """Sum original counts by donor/line x original type x region/DIV.

    Positive-cell counts are aggregated AFTER summing duplicate gene symbols
    within each cell, so marker detection fractions do not double count cells.
    The NB feature matrix nevertheless retains every original unique feature ID.
    """
    from asd_ndd.model_io import CountReader
    from threadpoolctl import threadpool_limits

    setting = DATASETS[dataset]
    output = Path(output or default_pb_root(dataset))
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "prepare.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("status") == "complete" and previous.get("dataset") == dataset:
            for name, digest in previous["artifact_sha256"].items():
                if sha256_file(output / name) != digest:
                    raise ValueError(f"Pseudobulk artifact changed: {name}")
            return output
        raise ValueError("Existing pseudobulk manifest has an incompatible contract.")
    source = Path(source or PROJECT / "Common/data/processed" / setting["source"]).resolve()
    owner_path = output / "owner.json"
    owner = {"kind": "p2_full_pseudobulk_v1", "dataset": dataset, "source": str(source)}
    if owner_path.exists() and json.loads(owner_path.read_text()) != owner:
        raise ValueError("Cannot overwrite a different pseudobulk workspace.")
    if not owner_path.exists():
        unexpected = [p.name for p in output.iterdir() if p.name != "prepare.lock"]
        if unexpected:
            raise ValueError(f"New pseudobulk directory is not empty: {unexpected[:5]}")
        write_json(owner_path, owner)
    _progress(output, "read_metadata", dataset=dataset)
    source_stat = source.stat()
    source_digest = sha256_file(source)
    reader = CountReader(source)
    try:
        if reader.shape != setting["shape"]:
            raise ValueError("The complete original singlet source is required.")
        obs = reader.obs.copy()
        for field in ("donor_id", "condition", "cell_type", setting["context_key"]):
            if obs[field].isna().any():
                raise ValueError(f"Missing grouping metadata: {field}")
        obs["donor_id"] = obs.donor_id.astype(str)
        obs["cell_type"] = obs.cell_type.astype(str)
        obs["context"] = obs[setting["context_key"]].astype(str)
        obs["condition"] = obs.condition.astype(str)
        if (obs.donor_id.nunique() != setting["groups"] or
                obs.cell_type.nunique() != setting["types"] or
                set(obs.context) != set(setting["contexts"]) or
                set(obs.condition) != {"control", setting["disease"]} or
                obs.groupby("donor_id").condition.nunique().gt(1).any()):
            raise ValueError("Original donor/line, annotation or context scope changed.")
        keys = pd.MultiIndex.from_frame(obs[["donor_id", "cell_type", "context"]])
        codes, units = pd.factorize(keys, sort=True)
        units.names = ["donor_id", "cell_type", "context"]
        samples = units.to_frame(index=False)
        samples.insert(0, "sample_index", np.arange(len(samples)))
        samples.insert(0, "sample_id", [f"PB_{i:05d}" for i in range(len(samples))])
        counts_by_unit = np.bincount(codes, minlength=len(samples))
        samples["n_cells"] = counts_by_unit
        labels = obs[["donor_id", "condition"]].drop_duplicates().set_index("donor_id").condition
        samples["condition"] = samples.donor_id.map(labels)
        samples["y"] = samples.condition.eq(setting["disease"]).astype(int)
        sample_metadata_audit = []
        for field in CLINICAL:
            values, statuses = [], []
            for index in range(len(samples)):
                local = obs.loc[codes == index, field] if field in obs else pd.Series([], dtype=object)
                value, status = _metadata_value(local, numeric=field != "sex")
                values.append(value); statuses.append(status)
                sample_metadata_audit.append({"sample_id": samples.iloc[index].sample_id,
                                              "field": field, "status": status})
            samples[field] = values
            samples[field + "_status"] = statuses
        for field in BATCHES:
            mixtures = []
            for index in range(len(samples)):
                if field not in obs:
                    fractions = {"not_available": 1.0}
                else:
                    values = obs.loc[codes == index, field].astype(object).fillna("not_available").astype(str)
                    fractions = (values.value_counts() / len(values)).to_dict()
                mixtures.append(json.dumps(fractions, sort_keys=True))
            samples[field + "_fractions"] = mixtures
        gene_ids = reader.var.index.astype(str).to_numpy()
        symbols = reader.var.gene_symbol.astype(object).fillna("").astype(str).str.strip().to_numpy()
        valid_symbols = sorted({s for s in symbols if s.lower() not in {"", "nan", "none"}})
        symbol_lookup = {s: i for i, s in enumerate(valid_symbols)}
        source_columns = np.array([i for i, s in enumerate(symbols) if s in symbol_lookup], np.int64)
        symbol_columns = np.array([symbol_lookup[symbols[i]] for i in source_columns], np.int64)
        symbol_map = sparse.csr_matrix((np.ones(len(source_columns), np.int8),
                                      (source_columns, symbol_columns)),
                                     shape=(len(gene_ids), len(valid_symbols)))
        summed = sparse.csr_matrix((len(samples), len(gene_ids)), dtype=np.int64)
        detected = sparse.csr_matrix((len(samples), len(valid_symbols)), dtype=np.int32)
        source_library_sum = 0
        with threadpool_limits(limits=int(threads)):
            for first in range(0, len(obs), 1024):
                last = min(first + 1024, len(obs))
                block = reader.block(np.arange(first, last)).tocsr()
                if not np.array_equal(block.data, np.rint(block.data)):
                    raise ValueError("Pseudobulk requires integer raw source counts.")
                block = block.astype(np.int64)
                group = sparse.csr_matrix((np.ones(last-first, np.int64),
                                          (codes[first:last], np.arange(last-first))),
                                         shape=(len(samples), last-first))
                summed = summed + group @ block
                positive = ((block @ symbol_map) > 0).astype(np.int32)
                detected = detected + group.astype(np.int32) @ positive
                source_library_sum += int(block.sum())
                if first == 0 or last == len(obs) or first % (1024 * 16) == 0:
                    _progress(output, "aggregate_raw_counts", dataset=dataset,
                              cells_done=last, source_cells=len(obs))
        summed = summed.tocsr(); summed.eliminate_zeros(); summed.sort_indices()
        detected = detected.tocsr(); detected.eliminate_zeros(); detected.sort_indices()
        libraries = np.asarray(summed.sum(axis=1)).ravel().astype(np.int64)
        if libraries.min() <= 0 or int(libraries.sum()) != source_library_sum:
            raise ValueError("Pseudobulk count conservation failed.")
        max_detect = np.asarray(detected.max(axis=1).toarray()).ravel()
        if np.any(max_detect > samples.n_cells.to_numpy()):
            raise ValueError("A symbol detection fraction exceeds the source cell count.")
        samples["source_library_size"] = libraries
        _progress(output, "write_pseudobulk", dataset=dataset, samples=len(samples))
        for name, matrix in [("pseudobulk_counts.npz", summed), ("detected_cells_by_symbol.npz", detected)]:
            temporary = output / (name + ".tmp.npz")
            sparse.save_npz(temporary, matrix)
            temporary.replace(output / name)
        _write_frame(samples, output / "samples.tsv")
        _write_frame(pd.DataFrame({"gene_index": np.arange(len(gene_ids)), "gene_id": gene_ids,
                                  "gene_symbol": symbols}), output / "genes.tsv")
        _write_frame(pd.DataFrame({"symbol_index": np.arange(len(valid_symbols)),
                                  "gene_symbol": valid_symbols}), output / "symbols.tsv")
        _write_frame(pd.DataFrame(sample_metadata_audit), output / "covariate_metadata_audit.tsv")
        unchanged = (source.stat().st_mtime_ns == source_stat.st_mtime_ns and
                     source.stat().st_size == source_stat.st_size and sha256_file(source) == source_digest)
        if not unchanged:
            raise ValueError("The original read-only H5AD changed.")
        artifacts = ["pseudobulk_counts.npz", "detected_cells_by_symbol.npz", "samples.tsv",
                     "genes.tsv", "symbols.tsv", "covariate_metadata_audit.tsv", "owner.json"]
        manifest = {"status": "complete", "kind": "p2_full_pseudobulk_v1", "dataset": dataset,
                    "source_input": str(source), "source_shape": list(reader.shape),
                    "source_sha256": source_digest, "source_unchanged": unchanged,
                    "source_cells": len(obs), "source_features": len(gene_ids),
                    "all_source_cells_and_features_preserved": True,
                    "groups": obs.donor_id.nunique(), "original_types": sorted(obs.cell_type.unique()),
                    "contexts": setting["contexts"], "samples": len(samples),
                    "source_total_counts": source_library_sum,
                    "count_aggregation": "raw integer sum by donor_or_line x original_type x region_or_DIV",
                    "pooled_rule": "sum contexts within each donor/type before normalization; never treat contexts as independent people",
                    "detection_aggregation": "sum positive CELLS after within-cell duplicate-symbol count summation",
                    "normalization_inputs": "all original source features; no logCP10K/HVG counts supplied to NB",
                    "builder_sha256": sha256_file(Path(__file__)),
                    "artifact_sha256": {name: sha256_file(output/name) for name in artifacts},
                    "finished_unix": time.time()}
        write_json(manifest_path, manifest)
        write_json(output / "progress.json", {"status": "complete", "dataset": dataset,
                                               "samples": len(samples), "finished_unix": time.time()})
        return output
    finally:
        reader.close()
        lock.close()


@lru_cache(maxsize=2)
def _load_pseudobulk_cached(root_string: str, manifest_digest: str):
    root = Path(root_string)
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["artifact_sha256"].items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Pseudobulk input changed: {name}")
    genes = pd.read_csv(root / "genes.tsv", sep="\t", keep_default_na=False)
    symbols = pd.read_csv(root / "symbols.tsv", sep="\t", keep_default_na=False)
    samples = pd.read_csv(root / "samples.tsv", sep="\t", dtype={"context": str, "donor_id": str})
    return {"root": root, "manifest": manifest, "genes": genes, "symbols": symbols,
            "samples": samples, "counts": sparse.load_npz(root / "pseudobulk_counts.npz"),
            "detection": sparse.load_npz(root / "detected_cells_by_symbol.npz"),
            "symbol_lookup": {s: int(i) for s, i in zip(symbols.gene_symbol, symbols.symbol_index)},
            "feature_lookup": {str(s): np.asarray(rows, int) for s, rows in
                               genes.groupby("gene_symbol", sort=False).indices.items()}}


def load_pseudobulk(root):
    root = Path(root).resolve()
    return _load_pseudobulk_cached(str(root), sha256_file(root / "manifest.json"))


@lru_cache(maxsize=8)
def _profile_panel_cached(root_string, manifest_digest, requested):
    data = _load_pseudobulk_cached(root_string, manifest_digest)
    features, destinations, symbol_rows, symbol_destinations = [], [], [], []
    for i, symbol in enumerate(requested):
        indices = data["feature_lookup"].get(symbol, np.array([], int))
        features.extend(indices); destinations.extend([i] * len(indices))
        if symbol in data["symbol_lookup"]:
            symbol_rows.append(data["symbol_lookup"][symbol]); symbol_destinations.append(i)
    mapping = sparse.csr_matrix((np.ones(len(features), np.int8), (features, destinations)),
                                shape=(data["counts"].shape[1], len(requested)))
    detected_mapping = sparse.csr_matrix((np.ones(len(symbol_rows), np.int8),
                                         (symbol_rows, symbol_destinations)),
                                        shape=(data["detection"].shape[1], len(requested)))
    return ((data["counts"] @ mapping).toarray().astype(float),
            (data["detection"] @ detected_mapping).toarray().astype(float))


def train_pseudobulk_profiles(pb_root, train_ids, context, cell_type, symbols=None,
                             pseudocount_cp10k=0.01):
    """Equal-training-donor expression/detection profiles, never full-cohort DE.

    `training_log2FC` is log2((mean disease CP10K + .01)/(mean control CP10K
    + .01)); detection is the equal-donor fraction of positive source cells.
    This is a descriptive marker-ranking score, not an NB/Wald test statistic.
    """
    data = load_pseudobulk(pb_root)
    metadata, genes = data["samples"], data["genes"]
    donors = sorted(set(map(str, train_ids)))
    if not donors or not set(donors) <= set(metadata.donor_id):
        raise ValueError("Training donor list is empty or not present in pseudobulk.")
    selection = metadata.donor_id.isin(donors) & metadata.cell_type.eq(str(cell_type))
    if str(context) not in {"all", "pooled", "all_DIV"}:
        selection &= metadata.context.eq(str(context))
    indices = np.flatnonzero(selection)
    requested = sorted(set(map(str, symbols))) if symbols is not None else data["symbols"].gene_symbol.tolist()
    feature_lookup = {s: data["feature_lookup"].get(s, np.array([], int)) for s in requested}
    panel_counts, panel_detection = _profile_panel_cached(
        str(data["root"]), sha256_file(data["root"] / "manifest.json"), tuple(requested))
    profiles = {0: [], 1: []}
    detections = {0: [], 1: []}
    contributing = {0: [], 1: []}
    for donor in donors:
        rows = indices[metadata.iloc[indices].donor_id.eq(donor).to_numpy()]
        if not len(rows):
            continue
        cells = int(metadata.iloc[rows].n_cells.sum())
        if cells < MIN_CELLS:
            continue
        labels = metadata.iloc[rows].y.unique()
        if len(labels) != 1:
            raise ValueError("Training line has conflicting pseudobulk diagnoses.")
        y = int(labels[0])
        library = float(metadata.iloc[rows].source_library_size.sum())
        vector = panel_counts[rows].sum(axis=0) / library * 10000
        detect = panel_detection[rows].sum(axis=0) / cells
        profiles[y].append(vector); detections[y].append(detect); contributing[y].append(donor)
    n0, n1 = len(profiles[0]), len(profiles[1])
    zero = np.zeros(len(requested), float)
    control = np.mean(profiles[0], axis=0) if n0 else zero.copy()
    disease = np.mean(profiles[1], axis=0) if n1 else zero.copy()
    control_detection = np.mean(detections[0], axis=0) if n0 else zero.copy()
    disease_detection = np.mean(detections[1], axis=0) if n1 else zero.copy()
    detected_donors = sum((p > 0).astype(int) for p in profiles[0] + profiles[1]) if n0+n1 else zero.copy()
    logfc = np.log2((disease+float(pseudocount_cp10k))/(control+float(pseudocount_cp10k)))
    eligible = ((n0 >= 2) & (n1 >= 2) & (detected_donors >= 2) &
                (np.maximum(control_detection, disease_detection) > 0))
    frame = pd.DataFrame({"gene_symbol": requested,
                          "gene_id": [";".join(genes.iloc[feature_lookup[s]].gene_id.astype(str)) for s in requested],
                          "source_feature_count": [len(feature_lookup[s]) for s in requested],
                          "control_mean_cp10k": control, "disease_mean_cp10k": disease,
                          "control_detection": control_detection, "disease_detection": disease_detection,
                          "training_log2FC": logfc, "log2FC": logfc,
                          "n_control": n0, "n_disease": n1,
                          "detected_training_donors": detected_donors, "eligible": eligible,
                          "observed_direction": np.where(logfc > 0, "up", np.where(logfc < 0, "down", "unchanged")),
                          "context": str(context), "cell_type": str(cell_type),
                          "training_ids": "|".join(donors),
                          "contributing_control_ids": "|".join(contributing[0]),
                          "contributing_disease_ids": "|".join(contributing[1]),
                          "direction_source": "training_only_equal_donor_CP10K_pseudobulk_mean",
                          "pseudocount_cp10k": float(pseudocount_cp10k)})
    frame.attrs["pseudobulk_manifest_sha256"] = sha256_file(Path(pb_root)/"manifest.json")
    frame.attrs["profiler_source_sha256"] = sha256_file(Path(__file__))
    return frame


def read_frozen_protocol(path):
    path = Path(path)
    spec = json.loads(path.read_text())
    if spec.get("status") != "frozen":
        raise ValueError("Inference requires the root-frozen statistical protocol.")
    required = {"target_nb_primary", "target_nb_adjusted_secondary",
                "heldout_macro_AUROC_primary", "heldout_type_AUROC_secondary"}
    if not required <= set(spec.get("statistical_families", {})):
        raise ValueError("The four predeclared statistical families are required.")
    return spec


def adjust_planned_family(pvalues, method="BH"):
    """Keep the fixed family denominator; nonestimable tests remain reported NA."""
    p = np.asarray(pvalues, float)
    finite = np.isfinite(p)
    if np.any((p[finite] < 0) | (p[finite] > 1)):
        raise ValueError("Invalid p-value.")
    values = np.where(finite, p, 1.)
    n = len(values)
    if not n:
        return values
    order = np.argsort(values, kind="stable")
    correction = sum(1./i for i in range(1, n+1)) if method.upper() == "BY" else 1.
    ranked = values[order] * n * correction / np.arange(1, n+1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(0, 1)
    result = np.empty(n); result[order] = adjusted
    result[~finite] = np.nan
    return result


@lru_cache(maxsize=2)
def _nb_gene_units(root_string, manifest_digest):
    """Every source feature contributes to one NB unit, with no gene loss."""
    data = _load_pseudobulk_cached(root_string, manifest_digest)
    genes = data["genes"]
    keys = ["symbol:" + str(symbol) if str(symbol).lower() not in {"", "nan", "none"}
            else "feature:" + str(gene_id)
            for symbol, gene_id in zip(genes.gene_symbol, genes.gene_id)]
    units = sorted(set(keys)); lookup = {key: i for i, key in enumerate(units)}
    mapping = sparse.csr_matrix((np.ones(len(keys), np.int8),
                                (np.arange(len(keys)), [lookup[k] for k in keys])),
                               shape=(len(keys), len(units)))
    records = []
    groups = pd.Series(np.arange(len(keys))).groupby(keys, sort=True)
    for key, positions in groups:
        rows = positions.to_numpy(int)
        records.append({"nb_gene_id": key,
                        "gene_symbol": key[len("symbol:"):] if key.startswith("symbol:") else "",
                        "source_gene_ids": ";".join(genes.iloc[rows].gene_id.astype(str)),
                        "source_feature_count": len(rows)})
    table = pd.DataFrame(records)
    if table.nb_gene_id.tolist() != units:
        raise ValueError("NB gene-unit mapping order changed.")
    counts = (data["counts"] @ mapping).tocsr()
    if int(counts.sum()) != int(data["counts"].sum()):
        raise ValueError("Duplicate-symbol aggregation lost original counts.")
    return counts, table


def _unit_slice(data, nb_counts, context, cell_type):
    samples = data["samples"]
    selected = samples.cell_type.eq(str(cell_type))
    if str(context) != "all":
        selected &= samples.context.eq(str(context))
    indices = np.flatnonzero(selected)
    records, matrices = [], []
    for donor in sorted(set(samples.iloc[indices].donor_id)):
        rows = indices[samples.iloc[indices].donor_id.eq(donor).to_numpy()]
        part = samples.iloc[rows]
        record = {"sample_id": str(donor), "donor_id": str(donor),
                  "condition": str(part.condition.iloc[0]), "y": int(part.y.iloc[0]),
                  "n_cells": int(part.n_cells.sum()),
                  "source_library_size": int(part.source_library_size.sum())}
        for field in CLINICAL:
            value, status = _metadata_value(part[field], numeric=field != "sex")
            record[field] = value; record[field+"_status"] = status
        for field in BATCHES:
            mixture = {}
            for _, row in part.iterrows():
                for level, fraction in json.loads(row[field+"_fractions"]).items():
                    mixture[level] = mixture.get(level, 0.) + float(fraction) * row.n_cells
            record[field+"_fractions"] = json.dumps({k: v/record["n_cells"] for k, v in mixture.items()}, sort_keys=True)
        records.append(record)
        matrices.append(sparse.csr_matrix(nb_counts[rows].sum(axis=0)))
    if not records:
        # An absent type/context is an explicit nonestimable stratum. Retain
        # the metadata schema so its empty sample-ID audit can still be saved.
        columns = ["sample_id", "donor_id", "condition", "y", "n_cells", "source_library_size",
                   *CLINICAL, *[field+"_status" for field in CLINICAL],
                   *[field+"_fractions" for field in BATCHES]]
        return pd.DataFrame(columns=columns), sparse.csr_matrix((0, nb_counts.shape[1]), dtype=np.int64)
    return pd.DataFrame(records), sparse.vstack(matrices, format="csr")


def _design_matrix(metadata, fields):
    """Omit only constant terms. Missing/nonidentifiable designs are explicit NA."""
    n = len(metadata)
    design = {"Intercept": np.ones(n)}
    audit = []
    errors = []
    for field in fields:
        if field == "condition":
            continue
        if field in BATCHES:
            mixtures = [json.loads(v) for v in metadata[field+"_fractions"]]
            levels = sorted({key for row in mixtures for key in row})
            if any("not_available" in row for row in mixtures):
                errors.append("missing_covariate:" + field)
                audit.append({"field": field, "status": "missing_not_estimable"}); continue
            if len(levels) == 1:
                audit.append({"field": field, "status": "constant_omitted", "levels": levels}); continue
            for level in levels[1:]:
                values = np.array([row.get(level, 0.) for row in mixtures], float)
                if np.ptp(values) > 0:
                    design[field+"::"+level] = values
            audit.append({"field": field, "status": "included_cell_fraction_levels",
                          "reference": levels[0], "levels": levels}); continue
        if field == "sex":
            if metadata.sex.isna().any():
                errors.append("missing_covariate:sex"); audit.append({"field": field, "status": "missing_not_estimable"}); continue
            values = metadata.sex.astype(str)
            levels = sorted(set(values))
            if len(levels) == 1:
                audit.append({"field": field, "status": "constant_omitted", "levels": levels}); continue
            for level in levels[1:]:
                design["sex::"+level] = values.eq(level).to_numpy(float)
            audit.append({"field": field, "status": "included", "reference": levels[0]}); continue
        values = pd.to_numeric(metadata[field], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            errors.append("missing_covariate:" + field)
            audit.append({"field": field, "status": "missing_not_estimable"}); continue
        if np.ptp(values) <= 1e-8:
            audit.append({"field": field, "status": "constant_omitted"}); continue
        design[field] = (values-values.mean()) / values.std(ddof=0)
        audit.append({"field": field, "status": "included_standardized"})
    design["condition"] = metadata.y.to_numpy(float)
    frame = pd.DataFrame(design, index=metadata.sample_id.astype(str))
    rank = np.linalg.matrix_rank(frame.to_numpy())
    if rank < frame.shape[1]:
        errors.append("rank_deficient_or_condition_confounded")
    residual_df = n-rank
    return frame, {"terms": audit, "columns": list(frame.columns), "rank": int(rank),
                   "samples": n, "residual_df": int(residual_df), "errors": errors,
                   "covariate_terms_dropped_after_pvalues": False}


def _nb_fit(counts, genes, metadata, design, threads, independent_filter=False):
    """Run the official PyDESeq2 NB/Wald engine in its isolated environment."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    from pydeseq2.default_inference import DefaultInference
    from threadpoolctl import threadpool_limits
    frame = pd.DataFrame(counts.toarray().astype(np.int64),
                         index=metadata.sample_id.astype(str), columns=genes.nb_gene_id.astype(str))
    obs = metadata.set_index("sample_id")[["condition"]].copy()
    inference = DefaultInference(n_cpus=int(threads))
    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        dds = DeseqDataSet(counts=frame, metadata=obs, design=design,
                          size_factors_fit_type="poscounts", refit_cooks=False,
                          inference=inference, quiet=True, low_memory=True)
        dds.deseq2()
        contrast = np.zeros(design.shape[1]); contrast[list(design.columns).index("condition")] = 1.
        stats = DeseqStats(dds, contrast=contrast, alpha=.05, cooks_filter=True,
                           independent_filter=bool(independent_filter), inference=inference, quiet=True)
        stats.summary()
    result = stats.results_df.copy().reset_index().rename(columns={"index": "nb_gene_id"})
    if "nb_gene_id" not in result:
        result = result.rename(columns={result.columns[0]: "nb_gene_id"})
    # Released PyDESeq2 stores this sample-level vector in obs; some older
    # documented versions expose obsm instead.  Both represent the same fit.
    size_factors = np.asarray(dds.obs["size_factors"] if "size_factors" in dds.obs
                              else dds.obsm["size_factors"]).ravel()
    audit = {"normalization": "DESeq2_poscounts", "size_factors": size_factors.tolist(),
             "size_factor_sample_ids": metadata.sample_id.astype(str).tolist(),
             "refit_cooks": False, "cooks_filter": True, "independent_filter": bool(independent_filter),
             "LFC_shrinkage": False, "fit_type": getattr(dds, "fit_type", "parametric"),
             "warnings": [str(v.message) for v in captured]}
    return result, audit


def fit_pseudobulk_associations(dataset, pb_root, output, protocol, threads=2):
    """Full-cohort association; never supplies full-cohort directions to holdouts."""
    import importlib.metadata
    spec = read_frozen_protocol(protocol)
    data = load_pseudobulk(pb_root)
    if data["manifest"]["dataset"] != dataset:
        raise ValueError("Wrong pseudobulk dataset.")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    protocol_digest = sha256_file(protocol)
    counts, genes = _nb_gene_units(str(data["root"]), sha256_file(data["root"] / "manifest.json"))
    _write_frame(genes, output / "nb_gene_units.tsv.gz")
    targets = DATASETS[dataset]["targets"]
    contexts = spec["statistical_families"]["target_nb_primary"]["primary_contexts"][dataset]
    types = data["manifest"]["original_types"]
    collected = {"target_nb_primary": [], "target_nb_adjusted_secondary": [],
                 "target_nb_pooled_descriptive": []}
    identity_base = {"protocol_sha256": protocol_digest,
                     "pb_manifest_sha256": sha256_file(data["root"] / "manifest.json"),
                     "source_sha256": sha256_file(Path(__file__)),
                     "pydeseq2": importlib.metadata.version("pydeseq2")}
    designs, all_gene_paths, direction_tables = [], [], []
    for family in collected:
        family_spec = spec["statistical_families"][family] if family in spec["statistical_families"] else spec["statistical_families"]["target_nb_primary"]
        local_contexts = contexts if family != "target_nb_pooled_descriptive" else ["all"]
        for context in local_contexts:
            for typ in types:
                token = re.sub(r"[^A-Za-z0-9_.-]", "_", typ) + "_" + hashlib.sha256(typ.encode()).hexdigest()[:8]
                folder = output / "fits" / family / str(context) / token
                folder.mkdir(parents=True, exist_ok=True)
                identity = {**identity_base, "dataset": dataset, "family": family,
                            "context": str(context), "cell_type": typ}
                marker = folder / "completion.json"
                if marker.exists():
                    cached = json.loads(marker.read_text())
                    if cached["identity"] != identity:
                        raise ValueError("Pseudobulk fit source/protocol changed; preserve prior outputs.")
                    for name, digest in cached["artifact_sha256"].items():
                        if sha256_file(folder/name) != digest:
                            raise ValueError("Completed NB output changed.")
                    collected[family].append(pd.read_csv(folder/"targets.tsv", sep="\t"))
                    designs.append(cached["design_audit"])
                    all_gene_paths.append(folder/"all_genes.tsv.gz")
                    continue
                _progress(output, "fit_negative_binomial", dataset=dataset, family=family,
                          context=str(context), cell_type=typ)
                metadata, local_counts = _unit_slice(data, counts, str(context), typ)
                keep = metadata.n_cells.ge(int(family_spec["minimum_cells_per_pseudobulk"])).to_numpy() if len(metadata) else np.zeros(0, bool)
                metadata = metadata.loc[keep].reset_index(drop=True); local_counts = local_counts[keep]
                class_counts = metadata.y.value_counts().to_dict() if len(metadata) else {}
                fields = family_spec.get("design", "condition")
                if family != "target_nb_adjusted_secondary":
                    fields = ["condition"]
                else:
                    fields = fields[dataset]
                design, design_audit = _design_matrix(metadata, fields) if len(metadata) else (pd.DataFrame(), {"errors": ["no_pseudobulk"], "residual_df": 0})
                reasons = list(design_audit["errors"])
                if min(class_counts.get(0, 0), class_counts.get(1, 0)) < int(family_spec["minimum_groups_per_condition"]):
                    reasons.append("fewer_than_three_independent_groups_per_condition")
                if design_audit["residual_df"] < int(family_spec["minimum_residual_df"]):
                    reasons.append("fewer_than_three_residual_degrees_of_freedom")
                gene_keep = np.asarray((local_counts >= int(family_spec["prefilter_min_count"])).sum(axis=0)).ravel() >= int(family_spec["prefilter_min_samples"])
                if not gene_keep.any():
                    reasons.append("no_genes_pass_label_blind_low_count_filter")
                result = genes.copy()
                for column in ["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]:
                    result[column] = np.nan
                result["status"] = "low_count_not_tested"
                if reasons:
                    result["status"] = "not_estimable:" + ";".join(sorted(set(reasons)))
                    fit_audit = {"fitted": False, "reasons": sorted(set(reasons))}
                else:
                    tested, fit_audit = _nb_fit(local_counts[:, gene_keep], genes.loc[gene_keep].reset_index(drop=True),
                                                metadata, design, threads,
                                                independent_filter=family_spec["independent_filtering"])
                    position = result.set_index("nb_gene_id").index.get_indexer(tested.nb_gene_id)
                    for column in ["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]:
                        result.loc[position, column] = tested[column].to_numpy()
                    result.loc[position, "status"] = np.where(np.isfinite(tested.pvalue), "estimated", "cooks_filtered_or_nonconverged")
                    fit_audit["fitted"] = True
                result["wald_ci_low"] = result.log2FoldChange-1.959963984540054*result.lfcSE
                result["wald_ci_high"] = result.log2FoldChange+1.959963984540054*result.lfcSE
                result["observed_direction"] = np.where(result.log2FoldChange.gt(0), "up", np.where(result.log2FoldChange.lt(0), "down", "unknown_or_unchanged"))
                for field, value in [("dataset", dataset), ("family", family), ("context", str(context)), ("cell_type", typ),
                                     ("n_control", class_counts.get(0, 0)), ("n_disease", class_counts.get(1, 0))]:
                    result[field] = value
                result["model_based_independent_line_assumption_unverified"] = dataset == "perez"
                result["prior_direction"] = "unknown"
                if family == "target_nb_pooled_descriptive":
                    result["pvalue"] = np.nan; result["padj"] = np.nan
                    result["formal_family"] = False
                else:
                    result["formal_family"] = True
                selected = []
                for target in targets:
                    hit = result.loc[result.gene_symbol.eq(target)]
                    if len(hit) > 1:
                        raise ValueError("Duplicate symbols were not aggregated before NB inference.")
                    if len(hit):
                        selected.append(hit)
                    else:
                        row = {column: np.nan for column in result.columns}
                        row.update(dataset=dataset, family=family, context=str(context), cell_type=typ,
                                   gene_symbol=target, status="target_not_in_original_feature_annotation",
                                   n_control=class_counts.get(0, 0), n_disease=class_counts.get(1, 0), prior_direction="unknown")
                        selected.append(pd.DataFrame([row]))
                target_frame = pd.concat(selected, ignore_index=True)
                _write_frame(result, folder/"all_genes.tsv.gz")
                _write_frame(target_frame, folder/"targets.tsv")
                design_audit.update(dataset=dataset, family=family, context=str(context), cell_type=typ,
                                    selected_sample_ids=metadata.sample_id.astype(str).tolist(),
                                    n_control=class_counts.get(0, 0), n_disease=class_counts.get(1, 0),
                                    n_tested_genes=int(gene_keep.sum()), **fit_audit)
                write_json(folder/"completion.json", {"status": "complete", "identity": identity,
                           "design_audit": _json_finite(design_audit),
                           "artifact_sha256": {name: sha256_file(folder/name) for name in ["all_genes.tsv.gz", "targets.tsv"]}})
                collected[family].append(target_frame); designs.append(design_audit)
                all_gene_paths.append(folder/"all_genes.tsv.gz")
    outputs = {}
    for family, frames in collected.items():
        frame = pd.concat(frames, ignore_index=True)
        if family in spec["statistical_families"]:
            expected = spec["statistical_families"][family]["planned_hypotheses"][dataset]
            if len(frame) != expected:
                raise ValueError("The predeclared NB target family denominator changed.")
            frame["q_BH"] = adjust_planned_family(frame.pvalue, "BH")
            frame["q_BY"] = adjust_planned_family(frame.pvalue, "BY")
        else:
            frame["q_BH"] = np.nan; frame["q_BY"] = np.nan
        frame["p"] = frame.pvalue
        frame["model"] = "pseudobulk_NB"
        direction_tables.append(frame)
        _write_frame(frame, output/(family+".tsv")); outputs[family] = {"rows": len(frame), "estimated": int(frame.pvalue.notna().sum())}
    _write_frame(pd.concat(direction_tables, ignore_index=True), output/"tables/target_directions.tsv")
    combined = output/"tables/all_gene_results.tsv.gz"
    temporary = combined.with_name(combined.name+".tmp")
    first = True
    with gzip.open(temporary, "wt", compresslevel=3) as stream:
        for path in all_gene_paths:
            for chunk in pd.read_csv(path, sep="\t", chunksize=10000):
                chunk.to_csv(stream, sep="\t", index=False, header=first)
                first = False
    temporary.replace(combined)
    write_json(output/"design_audits.json", _json_finite(designs))
    _pseudobulk_figures(pd.concat(direction_tables, ignore_index=True), output)
    result = {"status": "complete", "dataset": dataset, "protocol_sha256": protocol_digest,
              "frozen_protocol_core_sha256": spec.get("protocol_sha256"), "source_sha256": sha256_file(Path(__file__)),
              "pseudobulk_manifest_sha256": sha256_file(data["root"]/"manifest.json"),
              "pydeseq2_version": importlib.metadata.version("pydeseq2"), "families": outputs,
              "full_gene_source_features": data["manifest"]["source_features"], "NB_gene_units": len(genes),
              "whole_cohort_effects_not_for_heldout_marker_selection": True,
              "model_based_line_independence_unverified": dataset == "perez", "finished_unix": time.time()}
    result["artifact_sha256"] = {str(path.relative_to(output)): sha256_file(path)
                                  for path in [output/"tables/target_directions.tsv", combined,
                                               output/"design_audits.json", output/"figures/target_expression_direction.png",
                                               output/"figures/target_expression_direction.pdf"]}
    write_json(output/"completion.json", result)
    return result


def _pseudobulk_figures(directions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    primary = directions.loc[directions.family.eq("target_nb_primary")]
    contexts = sorted(primary.context.astype(str).unique())
    types = sorted(primary.cell_type.unique())
    genes = DATASETS[str(primary.dataset.iloc[0])]["targets"]
    finite = primary.log2FoldChange.to_numpy(float)
    limit = max(float(np.nanmax(np.abs(finite))) if np.isfinite(finite).any() else 1., .1)
    fig, axes = plt.subplots(1, len(contexts), figsize=(5*len(contexts), max(5, .35*len(types))), squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#dddddd")
    for ax, context in zip(axes[0], contexts):
        part = primary.loc[primary.context.astype(str).eq(context)]
        matrix = part.pivot(index="cell_type", columns="gene_symbol", values="log2FoldChange").reindex(index=types, columns=genes)
        im = ax.imshow(matrix.to_numpy(float), cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
        for _, row in part.iterrows():
            if pd.notna(row.q_BY) and row.q_BY <= .05:
                ax.text(genes.index(row.gene_symbol), types.index(row.cell_type), "•", ha="center", va="center", color="black")
        ax.set_xticks(range(len(genes)), genes, rotation=35, ha="right")
        ax.set_yticks(range(len(types)), types); ax.set_title(context)
    fig.colorbar(im, ax=list(axes[0]), label="NB condition log2 fold change (disease/control)", shrink=.7)
    fig.suptitle("Donor/line pseudobulk; gray = not estimable; dot = target-family BY q ≤ 0.05")
    fig.subplots_adjust(left=.12, right=.84, bottom=.15, top=.9, wspace=.65)
    folder = Path(output)/"figures"; folder.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "pdf"]:
        fig.savefig(folder/("target_expression_direction."+suffix), dpi=170, bbox_inches="tight")
    plt.close(fig)


def _json_finite(value):
    if isinstance(value, dict):
        return {str(k): _json_finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def monte_carlo_pvalue(exceedances, draws):
    """For a future authorized sampled null; current small folds use exact nulls."""
    if draws < 1 or not 0 <= exceedances <= draws:
        raise ValueError("Invalid Monte Carlo permutation counts.")
    return (int(exceedances)+1.)/(int(draws)+1.)


class ConditionalHeldoutNull:
    """Exact current-fold label null conditional on split AND type selection.

    Other-fold trained predictors are never evaluated under shuffled labels.
    Their overlapping training labels are consequently not treated as a frozen
    independent global-CV null. The original selection event is retained.
    """
    def __init__(self, dataset, prepared):
        self.dataset, self.prepared = dataset, Path(prepared)
        obs = pd.read_csv(self.prepared/"obs.tsv", sep="\t", low_memory=False,
                          dtype={"donor_id": str, "cell_type": str, "context": str})
        groups = obs[["donor_id", "y"]].drop_duplicates().sort_values("donor_id")
        if groups.donor_id.duplicated().any():
            raise ValueError("Conflicting donor labels.")
        self.donors = groups.donor_id.tolist()
        self.y = groups.y.to_numpy(int)
        self.lookup = {d: i for i, d in enumerate(self.donors)}
        split_value = json.loads((self.prepared/"splits.json").read_text())
        self.splits = split_value["splits"]
        self.contexts = ["all", *DATASETS[dataset]["contexts"]]
        self.types = sorted(obs.cell_type.unique())
        self.panels = np.zeros((len(self.contexts), len(self.types), len(self.donors)), bool)
        for ci, context in enumerate(self.contexts):
            local = obs if context == "all" else obs.loc[obs.context.eq(context)]
            counts = local.groupby(["donor_id", "cell_type"], observed=True).size()
            for ti, typ in enumerate(self.types):
                self.panels[ci, ti] = [int(counts.get((d, typ), 0)) >= MIN_CELLS for d in self.donors]
        self.split_indices = {s["id"]: {side: np.array([self.lookup[str(d)] for d in s[side]], int)
                                        for side in ["train", "test"]} for s in self.splits}
        self.observed_signature = self.signature(self.y)
        self.reconstruction_status = "valid"
        if dataset == "velmeshev":
            from sklearn.model_selection import KFold
            generator_path = self.prepared/"split_generator.json"
            generator = (json.loads(generator_path.read_text()) if generator_path.exists()
                         else split_value.get("split_generator", {}))
            if not isinstance(generator, dict):
                generator = {}
            if (generator.get("split_generator") != "KFold_label_blind" or
                    generator.get("label_dependent_selection") is not False or
                    generator.get("ordered_donor_ids") != self.donors):
                self.reconstruction_status = "unreconstructible_label_blind_split_generator"
            else:
                expected = list(KFold(n_splits=int(generator["n_splits"]), shuffle=bool(generator["shuffle"]),
                                      random_state=int(generator["random_state"])).split(np.zeros(len(self.donors))))
                if len(expected) != len(self.splits) or any(
                        set(self.donors[i] for i in test) != set(map(str, split["test"]))
                        for (_, test), split in zip(expected, self.splits)):
                    self.reconstruction_status = "stored_KFold_membership_not_reproduced"
        else:
            self.observed_pairs = {frozenset(map(str, s["test"])) for s in self.splits}
            if len(self.observed_pairs) != 9 or self._pair_membership(self.y) != self.observed_pairs:
                self.reconstruction_status = "historical_pair_selection_not_reproduced"

    def signature(self, y):
        if self.dataset == "perez":
            # The frozen Perez model requires complete six-line support;
            # zero/missing AST observations do not disappear from its encoder.
            return self.panels.all(axis=2)
        eligible = np.ones(self.panels.shape[:2], bool)
        for split in self.split_indices.values():
            for side in ["train", "test"]:
                idx = split[side]
                positive = (self.panels[:, :, idx]*y[idx]).sum(axis=2)
                negative = (self.panels[:, :, idx]*(1-y[idx])).sum(axis=2)
                eligible &= (positive >= 1) & (negative >= 1)
        return eligible

    def _pair_membership(self, y):
        return {frozenset((self.donors[a], self.donors[b]))
                for a in np.flatnonzero(y == 0) for b in np.flatnonzero(y == 1)}

    def legal_labels(self, split_id):
        import math
        test = self.split_indices[split_id]["test"]
        positives = int(self.y[test].sum())
        total = math.comb(len(test), positives)
        if self.reconstruction_status != "valid":
            return None, {"status": self.reconstruction_status, "candidate_assignments": total}
        if total > 1000000:
            return None, {"status": "exact_null_exceeds_predeclared_safety_cap_no_formal_MC_authorized",
                          "candidate_assignments": total}
        legal = []
        for positive_positions in itertools.combinations(range(len(test)), positives):
            candidate = self.y.copy(); candidate[test] = 0
            candidate[test[list(positive_positions)]] = 1
            if not np.array_equal(self.signature(candidate), self.observed_signature):
                continue
            if self.dataset == "perez" and self._pair_membership(candidate) != self.observed_pairs:
                continue
            legal.append(candidate[test])
        matrix = np.asarray(legal, dtype=np.int8)
        if not len(matrix) or not np.any(np.all(matrix == self.y[test], axis=1)):
            raise ValueError("Observed heldout labels must belong to the conditioned null.")
        return matrix, {"status": "exact_singleton_null" if len(matrix) == 1 else "exact_conditional_null",
                        "candidate_assignments": total, "legal_assignments": len(matrix),
                        "heldout_donors": [self.donors[i] for i in test], "heldout_cases": positives,
                        "conditioned_on_entire_type_selection_signature": True,
                        "conditioned_on_entire_historical_pair_membership": self.dataset == "perez",
                        "legal_label_sha256": hashlib.sha256(matrix.tobytes()).hexdigest()}


def _collect_prediction_tables(dataset, prepared, run_root, spec):
    root = Path(run_root)
    splits = json.loads((Path(prepared)/"splits.json").read_text())["splits"]
    rows, sources = [], []
    for model in MODELS:
        seeds = SEEDS if model != "pca50" else (SEEDS[0],)
        labels = [s["id"] for s in splits] if model != "pca50" else ["all_splits"]
        for seed in seeds:
            for label in labels:
                folder = root/dataset/model/label/f"seed_{seed}"
                completed = folder/"completion.json"
                if not completed.exists() or json.loads(completed.read_text()).get("status") != "complete":
                    raise ValueError(f"Formal inference waits for every completed model: {folder}")
                manifest = json.loads((folder/"manifest.json").read_text())
                if model != "pca50":
                    split = next(s for s in splits if s["id"] == label)
                    if (set(manifest["train_donors"]) != set(split["train"]) or
                            set(manifest["test_donors"]) != set(split["test"])):
                        raise ValueError("Saved predictor training/heldout label mask changed.")
                available = 0
                for name in ["donor_predictions.tsv", "per_context_predictions.tsv",
                             "per_region_predictions.tsv", "per_div_predictions.tsv"]:
                    path = folder/"evaluation/tables"/name
                    if not path.exists():
                        continue
                    frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str, "context": str})
                    frame = frame.loc[frame.predictor.eq("embedding")].copy()
                    if "context" not in frame:
                        frame["context"] = "all"
                    frame["context"] = frame.context.astype(str)
                    frame["model"] = model; frame["seed"] = seed
                    rows.append(frame); available += len(frame)
                    sources.append({"path": str(path), "sha256": sha256_file(path),
                                    "manifest_sha256": sha256_file(folder/"manifest.json")})
                if not available:
                    raise ValueError("Completed evaluation has no frozen heldout prediction table.")
    frame = pd.concat(rows, ignore_index=True)
    keys = ["model", "seed", "split", "context", "cell_type", "donor_id"]
    if frame.groupby(keys).probability.nunique().gt(1).any():
        raise ValueError("Conflicting duplicate heldout prediction rows.")
    return frame.drop_duplicates(keys), sources


def _fold_auc_statistics(predictions, null, labels, model, split_id, context, typ=None):
    ci = null.contexts.index(context)
    eligible = [t for t, use in zip(null.types, null.observed_signature[ci]) if use]
    if typ is not None and typ not in eligible:
        return None, None, "unsupported_type_or_context_under_frozen_selection"
    types = eligible if typ is None else [typ]
    if not types:
        return None, None, "no_supported_types"
    test = null.split_indices[split_id]["test"]
    position = {null.donors[g]: i for i, g in enumerate(test)}
    current = predictions.loc[predictions.model.eq(model) & predictions.split.eq(split_id)
                              & predictions.context.eq(context)]
    seeds = SEEDS if model != "pca50" else (SEEDS[0],)
    observed, statistics = [], []
    for cell_type in types:
        ti = null.types.index(cell_type)
        expected = [null.donors[g] for g in test if null.panels[ci, ti, g]]
        ranks = []
        for seed in seeds:
            part = current.loc[current.seed.eq(seed) & current.cell_type.eq(cell_type)].set_index("donor_id")
            if set(part.index) != set(expected) or len(part) != len(expected):
                raise ValueError("A seed/fold/type prediction denominator is missing or includes a train donor.")
            part = part.loc[expected]
            actual_y = np.array([null.y[null.lookup[d]] for d in expected])
            if not np.array_equal(part.y.to_numpy(int), actual_y) or not np.isfinite(part.probability).all():
                raise ValueError("Heldout labels/probabilities disagree with immutable source metadata.")
            ranks.append(rankdata(part.probability.to_numpy(float), method="average"))
        mean_ranks = np.mean(ranks, axis=0)
        local_positions = np.array([position[d] for d in expected], int)
        local_labels = labels[:, local_positions]
        n1 = local_labels.sum(axis=1).astype(float); n0 = len(expected)-n1
        if np.any((n1 == 0) | (n0 == 0)):
            raise ValueError("Conditioned eligibility allowed an undefined type AUROC.")
        values = (local_labels @ mean_ranks - n1*(n1+1)/2)/(n1*n0)
        y0 = null.y[[null.lookup[d] for d in expected]]
        p1 = float(y0.sum()); p0 = len(expected)-p1
        observed.append(float((y0 @ mean_ranks-p1*(p1+1)/2)/(p1*p0)))
        statistics.append(values)
    return float(np.mean(observed)), np.mean(statistics, axis=0), None


def formal_tests(dataset, prepared, run_root, pseudobulk_results, output, protocol, threads=2):
    """Four fixed families; exact per-fold tests never relabel a trained encoder."""
    spec = read_frozen_protocol(protocol)
    output = Path(output); (output/"tables").mkdir(parents=True, exist_ok=True)
    null = ConditionalHeldoutNull(dataset, prepared)
    predictions, sources = _collect_prediction_tables(dataset, prepared, run_root, spec)
    hypotheses, folds = [], []
    legal = {}
    for split in null.splits:
        matrix, info = null.legal_labels(split["id"])
        legal[split["id"]] = matrix, info
        if matrix is not None:
            table = pd.DataFrame(matrix, columns=info["heldout_donors"])
            table["is_observed_assignment"] = np.all(matrix == null.y[null.split_indices[split["id"]]["test"]], axis=1)
            _write_frame(table, output/"tables"/("conditional_null_"+split["id"]+".tsv.gz"))
    for family in ["heldout_macro_AUROC_primary", "heldout_type_AUROC_secondary"]:
        contexts = spec["statistical_families"][family]["contexts"][dataset]
        for model in MODELS:
            for context in contexts:
                registry = [None] if family == "heldout_macro_AUROC_primary" else null.types
                for typ in registry:
                    values, observed_values, reasons = [], [], []
                    for split in null.splits:
                        split_id = split["id"]
                        matrix, info = legal[split_id]
                        if matrix is None:
                            observed, p, reason = np.nan, np.nan, info["status"]
                        else:
                            observed, statistics, reason = _fold_auc_statistics(
                                predictions, null, matrix, model, split_id, str(context), typ)
                            p = (float(np.mean(statistics >= observed-1e-12)) if reason is None else np.nan)
                        values.append(p); observed_values.append(observed)
                        if reason:
                            reasons.append(reason)
                        folds.append({"dataset": dataset, "family": family, "model": model,
                                      "cell_type": "__macro__" if typ is None else typ,
                                      "context": str(context), "gene_symbol": "", "split": split_id,
                                      "statistic": observed, "p": p, "method": info["status"],
                                      "candidate_assignments": info["candidate_assignments"],
                                      "legal_assignments": info.get("legal_assignments", 0),
                                      "status": "estimated" if np.isfinite(p) else "not_estimable",
                                      "reason": reason or ("null_singleton_after_selection_conditioning" if matrix is not None and len(matrix) == 1 else ""),
                                      "other_fold_models_used_under_permutation": False,
                                      "training_labels_or_weights_permuted": False})
                    finite = np.isfinite(values)
                    if finite.any():
                        combined = min(1., len(null.splits)*float(np.nanmin(values)))
                        status = "estimated"; reason = ""
                    else:
                        combined = np.nan; status = "not_estimable"; reason = ";".join(sorted(set(reasons)))
                    hypotheses.append({"dataset": dataset, "family": family, "model": model,
                                       "cell_type": "__macro__" if typ is None else typ,
                                       "context": str(context), "gene_symbol": "", "p": combined,
                                       "statistic": float(np.mean([v for v in observed_values if v is not None and np.isfinite(v)])) if finite.any() else np.nan,
                                       "fold_p_combination": "Bonferroni_min_over_all_planned_folds",
                                       "planned_folds": len(null.splits), "estimable_folds": int(finite.sum()),
                                       "status": status, "reason": reason,
                                       "null": "no_heldout_association_in_all_folds_conditional_on_training_and_selection",
                                       "not_global_mean_CV_AUROC_null": True})
    for family in ["target_nb_primary", "target_nb_adjusted_secondary"]:
        frame = pd.read_csv(Path(pseudobulk_results)/(family+".tsv"), sep="\t", dtype={"context": str})
        if len(frame) != spec["statistical_families"][family]["planned_hypotheses"][dataset]:
            raise ValueError("Pseudobulk target family denominator changed.")
        for _, row in frame.iterrows():
            hypotheses.append({"dataset": dataset, "family": family, "model": "pseudobulk_NB",
                               "cell_type": row.cell_type, "context": str(row.context),
                               "gene_symbol": row.gene_symbol, "p": row.pvalue,
                               "statistic": row.log2FoldChange, "status": row.status,
                               "reason": "" if np.isfinite(row.pvalue) else row.status,
                               "null": "condition_log2_fold_change_equals_zero",
                               "not_global_mean_CV_AUROC_null": True})
    table = pd.DataFrame(hypotheses)
    for family, index in table.groupby("family").groups.items():
        expected = spec["statistical_families"][family]["planned_hypotheses"][dataset]
        if len(index) != expected:
            raise ValueError(f"Formal family {family} has {len(index)} instead of {expected} planned hypotheses.")
        table.loc[index, "q_BH"] = adjust_planned_family(table.loc[index, "p"], "BH")
        table.loc[index, "q_BY"] = adjust_planned_family(table.loc[index, "p"], "BY")
    _write_frame(table, output/"tables/hypothesis_tests.tsv")
    _write_frame(pd.DataFrame(folds), output/"tables/fold_tests.tsv")
    write_json(output/"conditional_null_audit.json", _json_finite({
        "dataset": dataset, "ordered_donor_ids": null.donors, "contexts": null.contexts,
        "types": null.types, "observed_selection_signature": null.observed_signature.tolist(),
        "reconstruction_status": null.reconstruction_status,
        "folds": {key: info for key, (_, info) in legal.items()},
        "assumptions": "donor/line labels exchangeable under sharp heldout association null, conditional on outside-fold labels, count/annotation panels, case counts and the full recorded selection event",
        "causal_or_confounder_adjusted_null": False,
        "PERE_line_to_person_independence_unverified": dataset == "perez"}))
    result = {"status": "complete", "dataset": dataset, "families": table.groupby("family").size().to_dict(),
              "protocol_sha256": sha256_file(protocol), "frozen_protocol_core_sha256": spec.get("protocol_sha256"),
              "source_sha256": sha256_file(Path(__file__)), "prediction_sources": sources,
              "label_selection_reconstruction": null.reconstruction_status,
              "C3_C4_and_axis_decomposition": "descriptive_conditional_effects_no_formal_exchangeability_claim",
              "BH_requires_independence_or_PRDS": True, "BY_arbitrary_dependence_sensitivity_reported": True,
              "artifact_sha256": {str(path.relative_to(output)): sha256_file(path)
                                    for path in [output/"tables/hypothesis_tests.tsv", output/"tables/fold_tests.tsv",
                                                 output/"conditional_null_audit.json"]}, "finished_unix": time.time()}
    write_json(output/"completion.json", _json_finite(result))
    return result
