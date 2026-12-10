"""Audited raw or original HJL scVI input preparation for the merged model.

Stored SysVI coordinates are never read.  The corrected mode reuses the
original HJL 3,000-gene scVI log1p CP10k matrix in both model branches and uses
count-h5ad metadata only to establish exact cell/gene identity.  The legacy raw
mode remains available under its own immutable preparation folder.  The local
v3 external-only E1 is frozen and canonical IDs are matched explicitly.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp


CLASSES = ("Control", "ASD", "Dup15q")
DEFAULT_EXCLUDED = ("D_EXAMPLE001", "D_EXAMPLE002", "D_EXAMPLE003")
SELECTION = "train_log1p_cp10k_variance_with_protected_external_risk"
CORRECTED_MODE = "hjl_scvi_corrected"
CORRECTED_SELECTION = "fixed_original_HJL_genes_txt_order_no_new_HVG"
SCHEMA_VERSION = 1


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _identity(path, *, contents=False):
    p = Path(path).resolve()
    s = p.stat()
    result = {"path": str(p), "bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "inode": s.st_ino}
    if contents:
        result["sha256"] = _sha(p)
    return result


def _json_write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(p)


def _emit(progress, stage, **detail):
    if progress is not None:
        progress(stage, **detail)
    else:
        print(json.dumps({"stage": stage, **detail}, ensure_ascii=False), flush=True)


def _bool_values(values):
    return values.astype(str).str.strip().str.lower().isin(("true", "1", "1.0"))


def align_gene_indices(source_genes, canonical_genes):
    """Return exact canonical rows, rejecting duplicate or missing identities."""
    source = [str(g) for g in source_genes]
    canonical = [str(g) for g in canonical_genes]
    if len(set(source)) != len(source) or len(set(canonical)) != len(canonical):
        raise ValueError("Gene IDs must be unique in both source and canonical prior")
    positions = {g: i for i, g in enumerate(canonical)}
    missing = [g for g in source if g not in positions]
    if missing:
        raise ValueError(f"{len(missing)} source genes have no exact frozen-prior ID: {missing[:10]}")
    return np.asarray([positions[g] for g in source], dtype=np.int64)


def validate_metadata(metadata: pd.DataFrame, split_table: pd.DataFrame, excluded=DEFAULT_EXCLUDED):
    """Validate a donor-disjoint retained cohort without inferring diagnoses."""
    required = {"cell_id", "donor_id", "dataset", "broad_cell_type", "coarse_region", "model_split", "diagnosis", "source_row"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Reference metadata missing columns: {sorted(required - set(metadata))}")
    meta = metadata.copy()
    if meta[list(required)].isna().any().any() or meta.cell_id.duplicated().any() or meta.source_row.duplicated().any():
        raise ValueError("Cell IDs/source rows must be unique and required metadata cannot be missing")
    if set(meta.donor_id.astype(str)) & set(excluded):
        raise ValueError("Reference metadata still contains predeclared mixed-diagnosis donors")
    if not set(meta.diagnosis.astype(str)).issubset(CLASSES):
        raise ValueError("Unexpected diagnosis; labels are never guessed or silently dropped")
    if not set(meta.model_split.astype(str)).issubset({"train", "val", "test"}):
        raise ValueError("Unexpected split name")
    by_donor = meta.groupby("donor_id", observed=True)
    if by_donor.diagnosis.nunique().max() != 1 or by_donor.model_split.nunique().max() != 1:
        raise ValueError("Every retained donor must have exactly one diagnosis and split")
    if not {"donor", "split"}.issubset(split_table.columns) or split_table.donor.astype(str).duplicated().any():
        raise ValueError("Source split table requires a unique donor column and split")
    expected = split_table.assign(donor=split_table.donor.astype(str)).set_index("donor")["split"].astype(str)
    observed = meta.donor_id.astype(str).map(expected)
    if observed.isna().any() or not np.array_equal(observed.values, meta.model_split.astype(str).values):
        raise ValueError("Reference split differs from the immutable donor split table")
    # Source h5ad IDs are used rather than a reconstruction of barcodes.
    meta["source_row"] = meta.source_row.astype(np.int64)
    return meta.reset_index(drop=True)


def log_cp10k(counts):
    """Normalize using the complete source-gene library before gene selection."""
    x = sp.csr_matrix(counts, dtype=np.float32, copy=True)
    if not np.isfinite(x.data).all() or (x.data < 0).any():
        raise ValueError("Raw RNA counts must be finite and nonnegative")
    totals = np.asarray(x.sum(axis=1)).ravel().astype(np.float32)
    if (totals <= 0).any():
        raise ValueError("Every retained cell needs positive full-library RNA counts")
    x.data *= np.repeat(10000.0 / totals, np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    return x


def select_genes(gene_ids, train_mean, train_variance, n_genes, protected=(), eligible=None):
    """Keep protected external risk genes and fill by train-only log variance."""
    ids = np.asarray(gene_ids).astype(str)
    mean = np.asarray(train_mean, dtype=np.float64)
    variance = np.asarray(train_variance, dtype=np.float64)
    if mean.shape != ids.shape or variance.shape != ids.shape or len(set(ids)) != len(ids):
        raise ValueError("Gene statistics and unique source IDs must have the same shape")
    if not np.isfinite(mean).all() or not np.isfinite(variance).all() or (variance < 0).any():
        raise ValueError("Training-only gene moments must be finite with nonnegative variance")
    ok = np.ones(len(ids), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if ok.shape != ids.shape or int(n_genes) <= 0 or int(n_genes) > int(ok.sum()):
        raise ValueError("Requested gene count exceeds eligible source genes")
    protected_set = set(map(str, protected))
    keep = [i for i, g in enumerate(ids) if ok[i] and g in protected_set]
    if len(keep) > int(n_genes):
        raise ValueError("Protected risk genes exceed the selected-gene budget")
    already = set(keep)
    candidates = [i for i in np.lexsort((ids, -variance)) if ok[i] and i not in already]
    chosen = keep + candidates[:int(n_genes) - len(keep)]
    # Stable source/canonical ordering, not a label- or variance-dependent token rank.
    return np.asarray(sorted(chosen), dtype=np.int64)


def standardize_readouts(readout, is_train):
    """Return train-fitted mean/std; never fit on validation or test rows."""
    is_train = np.asarray(is_train, dtype=bool)
    if is_train.shape != (len(readout),) or is_train.sum() < 2:
        raise ValueError("At least two training cells are needed for readout scaling")
    train = np.asarray(readout[is_train], dtype=np.float64)
    mean = train.mean(axis=0)
    std = np.maximum(train.std(axis=0), 1e-3)
    return mean.astype(np.float32), std.astype(np.float32)


class _RawMatrix:
    """Read contiguous raw h5ad rows, restoring reference metadata order."""
    def __init__(self, path):
        import h5py
        self.handle = h5py.File(path, "r")
        self.group = self.handle["X"]
        self.sparse = hasattr(self.group, "keys")
        if self.sparse:
            encoding = self.group.attrs.get("encoding-type", "")
            if isinstance(encoding, bytes):
                encoding = encoding.decode()
            if encoding != "csr_matrix":
                self.close()
                raise ValueError("Only raw CSR h5ad X is supported without materializing the source")
            self.shape = tuple(int(v) for v in self.group.attrs["shape"])
            self.indptr = self.group["indptr"][:]
        else:
            self.shape = self.group.shape

    def rows(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        lo, hi = int(indices.min()), int(indices.max()) + 1
        if self.sparse:
            start, end = int(self.indptr[lo]), int(self.indptr[hi])
            values = self.group["data"][start:end]
            columns = self.group["indices"][start:end]
            pointers = self.indptr[lo:hi + 1] - start
            block = sp.csr_matrix((values, columns, pointers), shape=(hi - lo, self.shape[1]))
        else:
            block = sp.csr_matrix(self.group[lo:hi])
        return block[indices - lo]

    def close(self):
        self.handle.close()


def _corrected_input(config, meta, source_genes, source_cell_ids):
    """Validate original corrected columns and map cells by exact source ID."""
    import anndata as ad
    genes = [line.strip() for line in Path(config["corrected_genes"]).read_text().splitlines() if line.strip()]
    if len(genes) != int(config.get("n_genes", 3000)) or len(set(genes)) != len(genes):
        raise ValueError("Corrected gene list must be the complete unique original HJL gene order")
    source_columns = align_gene_indices(genes, source_genes)
    expression = np.load(config["corrected_expression_npy"], mmap_mode="r", allow_pickle=False)
    if expression.ndim != 2 or expression.shape[1] != len(genes):
        raise ValueError("Original corrected expression columns do not match HJL genes.txt")
    original = ad.read_h5ad(config["corrected_source_h5ad"], backed="r")
    try:
        cell_ids = original.obs_names.to_numpy().astype(str)
        if expression.shape[0] != len(cell_ids) or len(set(cell_ids)) != len(cell_ids):
            raise ValueError("Corrected expression rows require the unique complete original HJL h5ad cell order")
        source_positions = {cell: i for i, cell in enumerate(cell_ids)}
        missing = [cell for cell in meta.cell_id.astype(str) if cell not in source_positions]
        if missing:
            raise ValueError(f"Retained cells missing from original corrected expression: {missing[:5]}")
        corrected_rows = np.asarray([source_positions[cell] for cell in meta.cell_id.astype(str)], dtype=np.int64)
        original_obs = original.obs.iloc[corrected_rows]
        for source_col, reference_col in (("donor", "donor_id"), ("dataset", "dataset"), ("cell_type", "broad_cell_type"),
                                          ("region", "coarse_region"), ("diagnosis", "diagnosis")):
            if source_col not in original_obs or not np.array_equal(original_obs[source_col].astype(str).to_numpy(), meta[reference_col].astype(str).to_numpy()):
                raise ValueError(f"Original HJL corrected-expression metadata mismatch: {source_col}")
        if not set(genes).issubset(set(original.var_names.astype(str))):
            raise ValueError("HJL corrected gene list is not contained in its source count h5ad")
    finally:
        original.file.close()
    if config.get("corrected_expression_meta"):
        record = json.loads(Path(config["corrected_expression_meta"]).read_text())
        if record.get("method") != "scvi":
            raise ValueError("Requested HJL scVI input has different integration-method provenance")
    if config.get("corrected_graph"):
        with np.load(config["corrected_graph"], allow_pickle=False) as graph:
            if list(graph["genes"].astype(str)) != genes:
                raise ValueError("HJL graph gene order disagrees with original corrected genes.txt")
    audit = {"source_rows": expression.shape[0], "corrected_columns": expression.shape[1],
             "source_cell_order_matches_current_h5ad": bool(np.array_equal(cell_ids, np.asarray(source_cell_ids).astype(str))),
             "retained_cell_ids_explicitly_mapped": True,
             "gene_order": "unchanged original HJL genes.txt", "additional_normalization": False,
             "original_scvi_fit_scope": "original 96-donor cohort including validation/test; reused transductive integration, no refit"}
    return expression, np.asarray(genes), source_columns, corrected_rows, audit


def _build_corrected_cache(config, output, meta, source_genes, source_cell_ids, source_prior, batch_size, progress):
    expression, genes, source_columns, corrected_rows, audit = _corrected_input(config, meta, source_genes, source_cell_ids)
    n, g = len(meta), len(genes)
    selected_prior = source_prior[source_columns].copy()
    x_cache = np.lib.format.open_memmap(output / "x.npy", mode="w+", dtype=np.float32, shape=(n, g))
    readout = np.lib.format.open_memmap(output / "readout.npy", mode="w+", dtype=np.float32, shape=(n, 128))
    total = np.zeros(g, dtype=np.float64); square = np.zeros(g, dtype=np.float64); count = 0
    is_train = meta.model_split.eq("train").to_numpy()
    negative = 0
    _emit(progress, "building_original_hjl_scvi_inputs", cells=n, genes=g, original_source_cells=expression.shape[0])
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = np.asarray(expression[corrected_rows[start:stop]], dtype=np.float32).copy()
        if not np.isfinite(x).all():
            raise ValueError("Original HJL corrected expression contains nonfinite values")
        negative += int((x < 0).sum())
        np.maximum(x, 0, out=x)  # Exactly the original HJL data loader's treatment.
        sums = x.sum(1, dtype=np.float64)
        if (sums <= 0).any():
            raise ValueError("Original HJL corrected expression has an empty retained cell")
        x_cache[start:stop] = x
        # Both branches use these same corrected values, in the same gene order.
        readout[start:stop] = (x / sums.astype(np.float32)[:, None]) @ selected_prior
        train = x[is_train[start:stop]].astype(np.float64)
        total += train.sum(0); square += np.square(train).sum(0); count += len(train)
        if start == 0 or stop == n or start % (batch_size * 20) == 0:
            _emit(progress, "original_hjl_scvi_inputs", cells_processed=stop, total_cells=n)
    if count < 2:
        raise ValueError("At least two training cells are required for corrected-input statistics")
    train_mean = total / count
    train_variance = np.maximum(square / count - train_mean ** 2, 0)
    x_cache.flush(); readout.flush()
    mean, std = standardize_readouts(readout, is_train)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        readout[start:stop] = (readout[start:stop] - mean) / std
    readout.flush()
    del x_cache, readout, expression
    meta["corrected_source_row"] = corrected_rows
    audit.update(negative_values_clipped=negative, train_moments_are_descriptive_only=True,
                 gene_selection_recomputed=False, readout_genes=g)
    return genes, source_columns, selected_prior, train_mean, train_variance, mean, std, audit


def _protocol(config):
    config = dict(config)
    if not config.get("risk_genes") and config.get("risk_genes_tsv"):
        config["risk_genes"] = config["risk_genes_tsv"]
    mode = config.get("input_expression_mode", "raw_logcp10k")
    if mode not in ("raw_logcp10k", CORRECTED_MODE):
        raise ValueError(f"Unknown input expression mode: {mode}")
    keys = ("source_h5ad", "source_split", "reference_metadata", "gene_nodes", "prior_gene_embeddings",
            "prior_disease_embeddings", "prior_disease_table", "prior_manifest", "risk_genes",
            "corrected_expression_npy", "corrected_genes", "corrected_source_h5ad", "corrected_expression_meta",
            "corrected_generation_code", "corrected_graph")
    missing = [k for k in keys[:7] if not config.get(k)]
    if missing:
        raise ValueError(f"Missing preparation inputs: {missing}")
    if mode == CORRECTED_MODE:
        missing = [k for k in ("corrected_expression_npy", "corrected_genes", "corrected_source_h5ad") if not config.get(k)]
        if missing:
            raise ValueError(f"Missing original HJL scVI expression provenance: {missing}")
    inputs = {}
    for key in keys:
        if config.get(key):
            # The large count h5ad is identified by file identity, not scanned for a full hash.
            inputs[key] = _identity(config[key], contents=key not in ("source_h5ad", "corrected_source_h5ad", "corrected_expression_npy"))
    return {"schema_version": SCHEMA_VERSION, "preparation_code_sha256": _sha(Path(__file__)),
            "inputs": inputs, "n_genes": int(config.get("n_genes", 3000)),
            "class_labels": list(CLASSES), "excluded_donors": list(config.get("excluded_donors", DEFAULT_EXCLUDED)),
            "input_expression_mode": mode,
            "gene_selection": CORRECTED_SELECTION if mode == CORRECTED_MODE else SELECTION,
            "normalization": ("provided original HJL scVI corrected log1p CP10k; clip negative values at zero; no additional log or library normalization"
                              if mode == CORRECTED_MODE else "log1p CP10k using all source genes before selection"),
            "readout": ("row-normalized original HJL 3000-gene corrected expression @ matched frozen local v3 gene prior"
                        if mode == CORRECTED_MODE else "row-normalized log1p CP10k weights @ matched frozen local v3 gene prior"),
            "scaling_fit": "training cells only", "sysvi_coordinates_used": False,
            "expected_cells": config.get("expected_cells", config.get("retained_cells")),
            "expected_donors": config.get("expected_donors", config.get("retained_donors")),
            "expected_source_genes": config.get("expected_source_genes", config.get("retained_genes")),
            "expected_split_donors": config.get("expected_split_donors", config.get("donor_split_counts"))}


def prepare_data(config: dict, output_dir: Path, progress: Callable | None = None):
    """Prepare immutable selected expression/readout caches; existing sources stay read-only."""
    config = dict(config)
    if not config.get("risk_genes") and config.get("risk_genes_tsv"):
        config["risk_genes"] = config["risk_genes_tsv"]
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = _protocol(config)
    binding = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    identity_path = output / "data_identity.json"
    identity = {"binding": binding, "protocol": protocol}
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Existing preparation folder is bound to different inputs or preprocessing")
    else:
        _json_write(identity_path, identity)
    if (output / "manifest.json").exists():
        cached = load_prepared(output)
        if cached["manifest"]["binding"] != binding:
            raise ValueError("Prepared cache binding changed")
        _emit(progress, "prepared_cache_verified", cells=len(cached["metadata"]), genes=cached["x"].shape[1])
        return cached["manifest"]

    import anndata as ad
    meta = validate_metadata(pd.read_csv(config["reference_metadata"], sep="\t", keep_default_na=False),
                             pd.read_csv(config["source_split"], sep="\t", keep_default_na=False),
                             config.get("excluded_donors", DEFAULT_EXCLUDED))
    n = len(meta)
    if protocol["expected_cells"] is not None and n != int(protocol["expected_cells"]):
        raise ValueError("Retained cell count differs from fixed protocol")
    donors = meta.drop_duplicates("donor_id")
    if protocol["expected_donors"] is not None and len(donors) != int(protocol["expected_donors"]):
        raise ValueError("Retained donor count differs from fixed protocol")
    split_counts = {str(k): int(v) for k, v in donors.model_split.value_counts().items()}
    if protocol["expected_split_donors"] is not None and split_counts != protocol["expected_split_donors"]:
        raise ValueError("Donor split counts differ from fixed protocol")
    source_rows = meta.source_row.to_numpy(dtype=np.int64)
    a = ad.read_h5ad(config["source_h5ad"], backed="r")
    try:
        if len(source_rows) == 0 or source_rows.min() < 0 or source_rows.max() >= a.n_obs:
            raise ValueError("Reference source rows are outside the count h5ad")
        source_obs = a.obs.iloc[source_rows]
        source_cell_ids = a.obs_names.to_numpy().astype(str)
        if not np.array_equal(source_cell_ids[source_rows], meta.cell_id.astype(str).to_numpy()):
            raise ValueError("Reference cell IDs and raw h5ad source rows are not exactly aligned")
        for source_col, reference_col in (("donor", "donor_id"), ("dataset", "dataset"), ("cell_type", "broad_cell_type"),
                                          ("region", "coarse_region"), ("diagnosis", "diagnosis")):
            if source_col not in source_obs or not np.array_equal(source_obs[source_col].astype(str).to_numpy(), meta[reference_col].astype(str).to_numpy()):
                raise ValueError(f"Source/reference metadata mismatch: {source_col}")
        genes = a.var_names.to_numpy().astype(str)
        var = a.var.copy()
        if protocol["expected_source_genes"] is not None and len(genes) != int(protocol["expected_source_genes"]):
            raise ValueError("Source gene count differs from fixed protocol")
    finally:
        a.file.close()

    canonical = pd.read_csv(config["gene_nodes"], sep="\t", usecols=["gene_id"], keep_default_na=False).gene_id.astype(str).tolist()
    positions = align_gene_indices(genes, canonical)
    full_prior = np.load(config["prior_gene_embeddings"], mmap_mode="r", allow_pickle=False)
    if full_prior.ndim != 2 or full_prior.shape != (len(canonical), 128):
        raise ValueError("Frozen v3 gene prior must match canonical IDs and 128 dimensions")
    gene_prior = np.asarray(full_prior[positions], dtype=np.float32)
    if not np.isfinite(gene_prior).all():
        raise ValueError("Nonfinite frozen gene knowledge")
    disease_table = pd.read_csv(config["prior_disease_table"], sep="\t", keep_default_na=False)
    disease_full = np.load(config["prior_disease_embeddings"], allow_pickle=False)
    disease_positions = []
    for label in CLASSES[1:]:
        rows = disease_table.loc[disease_table.class_label.eq(label)]
        if len(rows) != 1:
            raise ValueError(f"Expected one exact external disease prior for {label}")
        disease_positions.append(int(rows.class_index.iloc[0]) - 1)
    disease_prior = np.asarray(disease_full[disease_positions], dtype=np.float32)
    if disease_prior.shape != (2, 128) or not np.isfinite(disease_prior).all():
        raise ValueError("Expected finite ASD/Dup15q prior vectors of shape 2×128")
    if config.get("prior_manifest"):
        prior_manifest = json.loads(Path(config["prior_manifest"]).read_text())
        if not prior_manifest.get("complete") or prior_manifest.get("patient_diagnoses_used") is not False or prior_manifest.get("patient_expression_used") is not False:
            raise ValueError("Reused E1 must be complete and trained without patient RNA or diagnoses")
        for key in ("prior_gene_embeddings", "prior_disease_embeddings"):
            path = Path(config[key])
            expected = prior_manifest.get("outputs_sha256", {}).get(path.name)
            if expected is None or _sha(path) != expected:
                raise ValueError(f"Frozen prior hash mismatch or missing provenance: {path.name}")

    protected = []
    if config.get("risk_genes"):
        risks = pd.read_csv(config["risk_genes"], sep="\t", keep_default_na=False)
        if {"ensembl_id", "ASD185_EAGLE"}.issubset(risks.columns):
            select = _bool_values(risks.ASD185_EAGLE)
            if "in_common" in risks:
                select &= _bool_values(risks.in_common)
        elif {"ensembl_id", "risk227"}.issubset(risks.columns):
            select = _bool_values(risks.risk227)
        else:
            raise ValueError("Risk table requires ensembl_id and ASD185_EAGLE or risk227")
        protected = risks.loc[select, "ensembl_id"].astype(str).tolist()

    is_train = meta.model_split.eq("train").to_numpy()
    batch_size = int(config.get("preparation_batch_size", config.get("prepare_batch_size", 512)))
    if batch_size <= 0:
        raise ValueError("Preparation batch size must be positive")
    corrected_audit = None
    if protocol["input_expression_mode"] == CORRECTED_MODE:
        (selected_gene_ids, selected, selected_prior, selected_train_mean, selected_train_variance,
         mean, std, corrected_audit) = _build_corrected_cache(
            config, output, meta, genes, source_cell_ids, gene_prior, batch_size, progress)
        readout_genes = len(selected_gene_ids)
        selection_audit = pd.DataFrame({"gene_id": selected_gene_ids, "source_column": selected,
                                        "corrected_column": np.arange(len(selected)), "selected": True,
                                        "train_log_mean": selected_train_mean, "train_log_variance": selected_train_variance,
                                        "selection_source": CORRECTED_SELECTION})
    else:
        total = np.zeros(len(genes), dtype=np.float64)
        square = np.zeros(len(genes), dtype=np.float64)
        count = 0
        reader = _RawMatrix(config["source_h5ad"])
        try:
            train_rows = source_rows[is_train]
            _emit(progress, "selecting_genes_from_training_donors", train_cells=len(train_rows), source_genes=len(genes))
            for start in range(0, len(train_rows), batch_size):
                x = log_cp10k(reader.rows(train_rows[start:start + batch_size]))
                total += np.asarray(x.sum(axis=0, dtype=np.float64)).ravel()
                sq = x.copy(); sq.data *= sq.data
                square += np.asarray(sq.sum(axis=0, dtype=np.float64)).ravel()
                count += x.shape[0]
                if start == 0 or start + batch_size >= len(train_rows) or start % (batch_size * 20) == 0:
                    _emit(progress, "training_gene_moments", cells_processed=count, total_cells=len(train_rows))
            if count < 2:
                raise ValueError("Not enough training cells for gene selection")
            train_mean = total / count
            train_variance = np.maximum(square / count - train_mean ** 2, 0)
            eligible = np.ones(len(genes), dtype=bool)
            if "chr" in var:
                eligible &= ~var["chr"].astype(str).str.upper().isin(("MT", "M", "CHRM")).to_numpy()
            selected = select_genes(genes, train_mean, train_variance, protocol["n_genes"], protected, eligible)
            selected_prior = gene_prior[selected].copy()
            x_cache = np.lib.format.open_memmap(output / "x.npy", mode="w+", dtype=np.float32, shape=(n, len(selected)))
            readout = np.lib.format.open_memmap(output / "readout.npy", mode="w+", dtype=np.float32, shape=(n, 128))
            _emit(progress, "building_raw_rna_readouts", cells=n, selected_genes=len(selected), all_source_genes=len(genes))
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                x = log_cp10k(reader.rows(source_rows[start:stop]))
                x_cache[start:stop] = x[:, selected].toarray()
                weights = x.copy()
                sums = np.asarray(weights.sum(axis=1)).ravel()
                weights.data /= np.repeat(sums, np.diff(weights.indptr))
                readout[start:stop] = weights @ gene_prior
                if start == 0 or stop == n or start % (batch_size * 20) == 0:
                    _emit(progress, "raw_rna_readouts", cells_processed=stop, total_cells=n)
            x_cache.flush(); readout.flush()
            mean, std = standardize_readouts(readout, is_train)
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                readout[start:stop] = (readout[start:stop] - mean) / std
            readout.flush()
            del x_cache, readout
        finally:
            reader.close()
        selected_gene_ids = genes[selected]
        selected_train_mean, selected_train_variance = train_mean[selected], train_variance[selected]
        readout_genes = len(genes)
        selection_audit = pd.DataFrame({"gene_id": genes, "source_column": np.arange(len(genes)), "eligible": eligible,
                                        "selected": np.isin(np.arange(len(genes)), selected),
                                        "train_log_mean": train_mean, "train_log_variance": train_variance})

    names = {"diagnosis": list(CLASSES)}
    meta["diagnosis_label"] = meta.diagnosis.astype(str)
    meta["diagnosis"] = meta.diagnosis_label.map({s: i for i, s in enumerate(CLASSES)}).astype(np.int64)
    meta["split"] = meta.model_split.astype(str)
    for target, source in (("donor", "donor_id"), ("cell_type", "broad_cell_type"), ("region", "coarse_region")):
        categories = sorted(meta[source].astype(str).unique())
        names[target] = categories
        meta[target] = meta[source].astype(str).map({s: i for i, s in enumerate(categories)}).astype(np.int64)
    meta.to_csv(output / "metadata.tsv", sep="\t", index=False)
    protected_set = set(protected)
    pd.DataFrame({"gene_id": selected_gene_ids, "source_column": selected,
                  "protected_risk": [g in protected_set for g in selected_gene_ids],
                  "train_log_mean": selected_train_mean, "train_log_variance": selected_train_variance}).to_csv(output / "genes.tsv", sep="\t", index=False)
    selection_audit["protected_risk"] = selection_audit.gene_id.isin(protected_set)
    selection_audit.to_csv(output / "gene_selection_audit.tsv", sep="\t", index=False)
    for filename, values in (("gene_prior.npy", selected_prior), ("disease_prior.npy", disease_prior), ("readout_mean.npy", mean), ("readout_std.npy", std)):
        np.save(output / filename, values, allow_pickle=False)
    cell_counts = {str(k): int(v) for k, v in meta.split.value_counts().items()}
    class_counts = {str(s): {str(c): int(v) for c, v in g.diagnosis_label.value_counts().items()} for s, g in meta.groupby("split", observed=True)}
    artifact_names = ("x.npy", "readout.npy", "metadata.tsv", "genes.tsv", "gene_selection_audit.tsv", "gene_prior.npy", "disease_prior.npy", "readout_mean.npy", "readout_std.npy")
    outputs = {name: _identity(output / name, contents=(output / name).stat().st_size < 64 << 20) for name in artifact_names}
    manifest = {"schema_version": SCHEMA_VERSION, "complete": True, "binding": binding, "protocol": protocol,
                "prepared_dir": str(output), "metadata_path": str(output / "metadata.tsv"),
                "cells": n, "selected_genes": len(selected), "source_genes": len(genes), "donors": len(donors),
                "split_donors": split_counts, "split_cells": cell_counts, "class_cell_counts": class_counts,
                "protected_risk_selected": sum(g in protected_set for g in selected_gene_ids), "names": names,
                "source_cell_identity_validated": True, "source_donor_labels_validated": True,
                "input_mode": protocol["input_expression_mode"], "gene_selection": protocol["gene_selection"],
                "readout_genes": readout_genes,
                "train_only_gene_selection": corrected_audit is None,
                "gene_selection_recomputed": corrected_audit is None,
                "train_only_scaling": True, "sysvi_coordinates_used": False,
                "corrected_expression_reused": corrected_audit is not None,
                "corrected_input_audit": corrected_audit,
                "corrected_fit_scope": corrected_audit["original_scvi_fit_scope"] if corrected_audit else None,
                "raw_rna_used_for_model_input": corrected_audit is None,
                "frozen_prior_external_only": True, "readout_standardized": True, "outputs": outputs}
    _json_write(output / "manifest.json", manifest)
    _emit(progress, "data_preparation_complete", cells=n, genes=len(selected), donors=len(donors), protected_risk=manifest["protected_risk_selected"])
    return manifest


def load_prepared(output_dir: Path):
    output = Path(output_dir)
    manifest = json.loads((output / "manifest.json").read_text())
    if not manifest.get("complete") or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Prepared cache is incomplete or has an unknown schema")
    for name, expected in manifest["outputs"].items():
        observed = _identity(output / name, contents="sha256" in expected)
        if observed != expected:
            raise ValueError(f"Immutable prepared artifact changed: {name}")
    x = np.load(output / "x.npy", mmap_mode="r", allow_pickle=False)
    readout = np.load(output / "readout.npy", mmap_mode="r", allow_pickle=False)
    meta = pd.read_csv(output / "metadata.tsv", sep="\t", keep_default_na=False)
    prior = np.load(output / "gene_prior.npy", allow_pickle=False)
    disease = np.load(output / "disease_prior.npy", allow_pickle=False)
    n, g = manifest["cells"], manifest["selected_genes"]
    if x.shape != (n, g) or readout.shape != (n, 128) or len(meta) != n or prior.shape != (g, 128) or disease.shape != (2, 128):
        raise ValueError("Prepared array dimensions disagree with the manifest")
    if meta.cell_id.duplicated().any() or meta.groupby("donor_id").split.nunique().max() != 1:
        raise ValueError("Invalid prepared cell identity or donor split")
    return {"x": x, "readout": readout, "metadata": meta, "gene_prior": prior, "disease_prior": disease,
            "genes": pd.read_csv(output / "genes.tsv", sep="\t"), "manifest": manifest, "names": manifest["names"]}
