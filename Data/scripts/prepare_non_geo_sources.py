"""Bounded, pre-QC conversion queue for non-GEO human brain RNA sources.

Run ``--list`` first. ``--source wamsley2024_ucsc --run`` explicitly starts a
large column-sorted MatrixMarket conversion. No cell-type/region restriction,
donor exclusion, Scrublet or normalization is applied here. Output H5ADs keep
native features for the downstream frozen-reference QC adapter.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata._io.specs import write_elem

from source_readers import validate_count_values


HERE = Path(__file__).resolve().parents[1]
RAW = Path("/inputs/collaborator-rna/data/raw")
ASD_DONOR_MAP = RAW.parents[0] / "processed/donor_id_map_asd_core.tsv"


def _dump(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


@contextlib.contextmanager
def open_text(path, entry=None):
    """Read plain/gzip text or a plain/gzip ZIP member without extracting it."""
    with contextlib.ExitStack() as stack:
        if entry is not None:
            archive = stack.enter_context(zipfile.ZipFile(path))
            binary = stack.enter_context(archive.open(entry))
            if entry.endswith(".gz"):
                binary = stack.enter_context(gzip.GzipFile(fileobj=binary))
        elif str(path).endswith(".gz"):
            binary = stack.enter_context(gzip.open(path, "rb"))
        else:
            binary = stack.enter_context(open(path, "rb"))
        yield stack.enter_context(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))


def read_mtx_header(stream):
    header = stream.readline().strip().lower().split()
    if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"] or header[4] != "general" or header[3] not in ("integer", "real"):
        raise NotImplementedError("requires coordinate integer/real general MatrixMarket")
    for line in stream:
        if line.strip() and not line.lstrip().startswith("%"):
            shape = tuple(map(int, line.split()))
            if len(shape) != 3 or min(shape) < 0:
                raise ValueError("invalid MatrixMarket dimensions")
            return shape
    raise ValueError("missing MatrixMarket dimensions")


def restored_counts(values, transform="identity", *, integer_atol=1e-3):
    """Only documented identity or log2(count+1) inverse; no arbitrary rounding."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("nonfinite/negative expression values")
    if transform == "identity":
        return validate_count_values(values), 0.0
    if transform != "inverse_log2p1":
        raise ValueError("unsupported count transformation")
    with np.errstate(over="raise", invalid="raise"):
        reconstructed = np.exp2(values) - 1.0
    rounded = np.rint(reconstructed)
    error = np.abs(reconstructed - rounded)
    # Always remain well below half an integer; never accept arbitrary log-CPM.
    tolerance = np.minimum(.1, integer_atol + 1e-6 * rounded)
    if not np.isfinite(reconstructed).all() or (error > tolerance).any():
        raise ValueError("log2p1 inverse is not consistent with unique integer counts")
    return validate_count_values(rounded), float(error.max(initial=0))


def iter_mtx_coordinates(path, *, entry=None, chunk_entries=1_000_000, transform="identity"):
    """Yield bounded ``gene_indices, cell_indices, int64_counts`` arrays.

    Indices are zero based. Source column order, declared entry count and all
    raw values are checked. Zeros and duplicate coordinates are retained:
    callers counting detected genes must coalesce/reject duplicate pairs.
    No obs frame or barcode list is needed, including raw-droplet matrices.
    """
    if chunk_entries < 1:
        raise ValueError("chunk_entries must be positive")
    with open_text(path, entry) as stream:
        genes, cells, declared = read_mtx_header(stream)
        loaded = 0; previous = -1
        while True:
            lines = list(itertools.islice(stream, chunk_entries))
            if not lines:
                break
            lines = [line for line in lines if line.strip() and not line.lstrip().startswith("%")]
            if not lines:
                continue
            values = np.fromstring("".join(lines), sep=" ", dtype=np.float64)
            if len(values) != 3 * len(lines):
                raise ValueError("malformed MatrixMarket coordinate line")
            values = values.reshape(-1, 3)
            if not np.isfinite(values).all() or (values[:, :2] != np.floor(values[:, :2])).any():
                raise ValueError("invalid MatrixMarket coordinates")
            gene = values[:, 0].astype(np.int64) - 1; cell = values[:, 1].astype(np.int64) - 1
            if (gene < 0).any() or (gene >= genes).any() or (cell < 0).any() or (cell >= cells).any():
                raise ValueError("MatrixMarket coordinate outside declared axes")
            if (np.diff(cell) < 0).any() or int(cell[0]) < previous:
                raise NotImplementedError("MTX is not column-sorted")
            counts, _ = restored_counts(values[:, 2], transform)
            loaded += len(counts); previous = int(cell[-1])
            if loaded > declared:
                raise ValueError("more coordinates than declared")
            yield gene, cell, counts
        if loaded != declared:
            raise ValueError("MatrixMarket coordinate count differs from header")


def _frame_for_h5ad(frame):
    frame = frame.copy()
    for column in frame:
        if frame[column].dtype == object or isinstance(frame[column].dtype, pd.StringDtype):
            frame[column] = pd.Categorical(frame[column])
    return frame


class CSRCountWriter:
    """Append bounded row blocks to a minimal cell-by-gene H5AD .partial."""
    def __init__(self, output, obs, var, provenance):
        self.output = Path(output); self.partial = Path(str(output) + ".partial")
        if self.output.exists() or self.partial.exists():
            raise FileExistsError("converted final/partial already exists; inspect before restarting")
        if not obs.index.is_unique:
            raise ValueError("converted experimental cell keys must be unique")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.obs = obs; self.var = var; self.provenance = provenance
        self.handle = h5py.File(self.partial, "w")
        self.handle.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        group = self.handle.create_group("X")
        group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.array([len(obs), len(var)], dtype=np.int64)})
        kwargs = dict(maxshape=(None,), compression="gzip", compression_opts=1, shuffle=True)
        self.data = group.create_dataset("data", shape=(0,), chunks=(262144,), dtype=np.int32, **kwargs)
        self.indices = group.create_dataset("indices", shape=(0,), chunks=(262144,), dtype=np.int64, **kwargs)
        self.indptr = group.create_dataset("indptr", shape=(1,), chunks=(65536,), dtype=np.int64, **kwargs)
        self.indptr[0] = 0; self.rows = self.nnz = self.count_sum = 0

    def append(self, block):
        block = sparse.csr_matrix(block)
        values = validate_count_values(block.data)
        block = sparse.csr_matrix((values.copy(), block.indices.copy(), block.indptr.copy()), shape=block.shape)
        block.sum_duplicates(); block.eliminate_zeros(); block.sort_indices()
        validate_count_values(block.data)
        if block.shape[1] != len(self.var) or self.rows + block.shape[0] > len(self.obs):
            raise ValueError("converted row/gene shape accounting mismatch")
        if block.data.size and int(block.data.max()) > np.iinfo(np.int32).max:
            raise OverflowError("integer count exceeds int32")
        end = self.nnz + block.nnz
        self.data.resize((end,)); self.indices.resize((end,))
        self.data[self.nnz:end] = block.data.astype(np.int32)
        self.indices[self.nnz:end] = block.indices.astype(np.int64)
        self.indptr.resize((self.rows + block.shape[0] + 1,))
        self.indptr[self.rows + 1:self.rows + block.shape[0] + 1] = np.asarray(block.indptr[1:], dtype=np.int64) + self.nnz
        self.rows += block.shape[0]; self.nnz = end
        self.count_sum += int(block.data.sum(dtype=np.int64))

    def finish(self):
        if self.rows != len(self.obs):
            raise ValueError("incomplete converted row accounting")
        write_elem(self.handle, "obs", _frame_for_h5ad(self.obs))
        write_elem(self.handle, "var", _frame_for_h5ad(self.var))
        for name in ["layers", "obsm", "varm", "obsp", "varp"]:
            write_elem(self.handle, name, {})
        self.provenance.update(cells=self.rows, genes=len(self.var), nnz=self.nnz,
            raw_count_sum=str(self.count_sum), QC_applied=False, no_region_or_type_filter=True)
        write_elem(self.handle, "uns", {"source_conversion": self.provenance})
        self.handle.close()
        import anndata
        check = anndata.read_h5ad(self.partial, backed="r")
        try:
            if check.shape != (self.rows, len(self.var)):
                raise RuntimeError("converted H5AD read-back mismatch")
        finally:
            check.file.close()
        os.replace(self.partial, self.output)
        return {"complete": True, "output": str(self.output), "cells": self.rows,
            "genes": len(self.var), "nnz": self.nnz, "count_sum": self.count_sum,
            "QC_applied": False}

    def close_failed(self):
        if self.handle:
            self.handle.close()


def convert_column_sorted_mtx(path, obs, var, output, *, entry=None, transform="identity",
                              chunk_entries=1_000_000, max_cell_entries=1_000_000,
                              counts_kind="raw_integer_counts", progress=None):
    """MTX gene×cell -> disk CSR cell×gene using <=chunk_entries coordinates.

    Columns must be nondecreasing; rows within a column may be unsorted. The
    boundary cell is carried across chunks. Zero-count and empty cells are
    preserved as rows; neither clinical labels nor cell types filter input.
    """
    if min(chunk_entries, max_cell_entries) < 1:
        raise ValueError("coordinate chunk limits must be positive")
    writer = None; started = time.perf_counter(); loaded = 0; max_error = 0.0
    with open_text(path, entry) as stream:
        genes, cells, declared = read_mtx_header(stream)
        if (cells, genes) != (len(obs), len(var)):
            raise ValueError("MTX axes disagree with metadata")
        provenance = {"source_paths": [str(path)], "archive_entry": entry or "",
            "counts_kind": counts_kind, "transform": transform, "declared_source_entries": str(declared),
            "chunk_entries": chunk_entries, "source_column_sorted": True}
        writer = CSRCountWriter(output, obs, var, provenance)
        previous = -1; pending_gene = np.array([], dtype=np.int64)
        pending_cell = np.array([], dtype=np.int64); pending_value = np.array([], dtype=np.int64)
        try:
            while True:
                lines = list(itertools.islice(stream, chunk_entries))
                if not lines:
                    break
                lines = [line for line in lines if line.strip() and not line.lstrip().startswith("%")]
                if not lines:
                    continue
                coordinates = np.fromstring("".join(lines), sep=" ", dtype=np.float64)
                if len(coordinates) != 3 * len(lines):
                    raise ValueError("malformed MatrixMarket coordinate line")
                coordinates = coordinates.reshape(-1, 3)
                if not np.isfinite(coordinates).all() or (coordinates[:, :2] != np.floor(coordinates[:, :2])).any():
                    raise ValueError("invalid MatrixMarket coordinates")
                gene = coordinates[:, 0].astype(np.int64) - 1
                cell = coordinates[:, 1].astype(np.int64) - 1
                if (gene < 0).any() or (gene >= genes).any() or (cell < 0).any() or (cell >= cells).any():
                    raise ValueError("MatrixMarket coordinate outside declared axes")
                if (np.diff(cell) < 0).any() or int(cell[0]) < previous:
                    raise NotImplementedError("MTX is not column-sorted; external disk sorting is required")
                previous = int(cell[-1])
                values, error = restored_counts(coordinates[:, 2], transform)
                max_error = max(max_error, error); loaded += len(values)
                if loaded > declared:
                    raise ValueError("more coordinates than declared")
                gene = np.concatenate([pending_gene, gene]); cell = np.concatenate([pending_cell, cell]); values = np.concatenate([pending_value, values])
                boundary = int(cell[-1]); ready = cell < boundary
                if boundary > writer.rows:
                    counts_per_row = np.bincount(cell[ready] - writer.rows, minlength=boundary - writer.rows)
                    pointer = np.r_[0, np.cumsum(counts_per_row, dtype=np.int64)]
                    writer.append(sparse.csr_matrix((values[ready], gene[ready], pointer), shape=(boundary - writer.rows, genes)))
                pending_gene = gene[~ready]; pending_cell = cell[~ready]; pending_value = values[~ready]
                if len(pending_value) > max_cell_entries:
                    raise NotImplementedError("single-cell stored entries exceed bounded carry buffer")
                if progress:
                    progress({"stage": "converting", "source_entries": loaded, "declared_entries": declared,
                        "written_cells": writer.rows, "total_cells": cells, "elapsed_seconds": time.perf_counter() - started})
            if loaded != declared:
                raise ValueError("MatrixMarket coordinate count differs from header")
            tail_rows = cells - writer.rows
            counts_per_row = np.bincount(pending_cell - writer.rows, minlength=tail_rows) if len(pending_cell) else np.zeros(tail_rows, dtype=np.int64)
            writer.append(sparse.csr_matrix((pending_value, pending_gene, np.r_[0, np.cumsum(counts_per_row, dtype=np.int64)]), shape=(tail_rows, genes)))
            writer.provenance["maximum_inverse_rounding_error"] = max_error
            return writer.finish()
        except BaseException:
            writer.close_failed(); raise


def _first_column(path, *, entry=None):
    with open_text(path, entry) as stream:
        return [line.rstrip("\r\n").split("\t")[0] for line in stream]


def standardize_obs(meta, cells, dataset, *, cell_column, donor_column=None,
                    library_column=None, diagnosis_column=None, type_column=None,
                    region_column=None, sex_column=None, donor_map=None,
                    region_default="", library_default=None):
    """Keep every metadata row and unknown clinical label; no diagnosis guesses."""
    if cell_column not in meta:
        raise ValueError(f"missing source cell column {cell_column!r}")
    indexed = meta.set_index(cell_column, drop=False)
    if not indexed.index.is_unique or not pd.Index(cells).is_unique:
        raise ValueError("ambiguous source cell IDs; positional alignment is forbidden")
    if not pd.Index(cells).isin(indexed.index).all():
        raise ValueError("source metadata is missing matrix cell IDs")
    aligned = indexed.loc[cells].copy(); count = len(cells)
    def values(column, default=""):
        return aligned[column].fillna("").astype(str).to_numpy() if column and column in aligned else np.repeat(default, count)
    donor_original = values(donor_column); library = values(library_column, library_default or "")
    diagnosis_original = values(diagnosis_column)
    # Only explicit broad diagnosis terms are harmonized; unresolved terms stay unknown.
    terms = {"control": "Control", "ctl": "Control", "ctr": "Control", "ctrl": "Control", "con": "Control", "healthy control": "Control", "neurotypical": "Control",
        "asd": "ASD", "dup15q": "Dup15q", "als": "ALS", "als-ftd": "ALS-FTD", "ms": "MS", "ppms": "MS", "spms": "MS",
        "pms": "MS", "multiple sclerosis": "MS", "mdd": "MDD", "ptsd": "PTSD", "scz": "SCZ", "schizophrenia": "SCZ", "bd": "BD", "bipolar disorder": "BD"}
    diagnoses = [terms.get(value.strip().lower(), "") for value in diagnosis_original]
    canonical = []; statuses = []; links = []
    lookup = {}
    if donor_map is not None:
        selected = donor_map.loc[donor_map.dataset.eq(dataset)]
        if selected.donor_id.duplicated().any():
            raise ValueError("ambiguous existing ASD donor map")
        lookup = {str(row.donor_id): (str(row.donor_uid), str(row.link)) for row in selected.itertuples()}
    for donor in donor_original:
        if not donor:
            canonical.append(None); statuses.append("unknown"); links.append("")
        elif donor in lookup:
            identifier, link = lookup[donor]
            canonical.append(identifier); statuses.append(link or "existing_map_original"); links.append(link)
        elif donor_map is not None:
            canonical.append(f"{dataset}::{donor}"); statuses.append("source_reported_not_in_existing_map"); links.append("")
        else:
            canonical.append(f"{dataset}::{donor}"); statuses.append("source_reported_id"); links.append("")
    global_library = [f"{dataset}::{value}" if value else "" for value in library]
    keys = [f"{dataset}::{lib or 'unresolved-library'}::{cell}" for lib, cell in zip(library, cells)]
    result = pd.DataFrame({"dataset": dataset, "study_id": dataset, "source_cell_id": cells,
        "source_row": np.arange(count, dtype=np.int64), "source_donor_id": donor_original,
        "donor_id": canonical, "donor_mapping_status": statuses, "donor_link_original": links,
        "library_id": global_library, "library_resolution": "author_sample_or_library" if library_column else ("source_file_library" if library_default else "unresolved"),
        "diagnosis_original": diagnosis_original, "diagnosis": diagnoses,
        "label_known": [bool(value) for value in diagnoses], "cell_type_original": values(type_column),
        "region": values(region_column, region_default), "sex": values(sex_column)}, index=pd.Index(keys, name="cell_id"))
    if not result.index.is_unique:
        raise ValueError("standardized experimental cell keys are not unique")
    return result, aligned


def prepare_ucsc(source_id, output, *, raw_root=RAW, donor_map_path=ASD_DONOR_MAP,
                 chunk_entries=1_000_000, progress=None):
    configs = {
        "wamsley2024_ucsc": dict(dataset="wamsley2024", cell_column="Cell_ID", donor_column="individual_ID", library_column="Channel", diagnosis_column="Diagnosis", type_column="annotation", region_column="Brain_Region", sex_column="Sex_Chromosome", transform="identity"),
        "perez2025_dup15q_ucsc": dict(dataset="perez2025", cell_column="Cell", donor_column="individual", library_column="sample", diagnosis_column="Diagnosis", type_column="cell_type", region_column="region", sex_column="sex", transform="inverse_log2p1"),
    }
    if source_id not in configs:
        raise ValueError("prepare_ucsc supports only the two explicit ASD tissue sources")
    folder = Path(raw_root) / source_id; config = dict(configs[source_id]); transform = config.pop("transform")
    cells = _first_column(folder / "counts_barcodes.tsv.gz")
    features = pd.read_csv(folder / "counts_features.tsv.gz", sep="\t", header=None, dtype=str, keep_default_na=False)
    var = pd.DataFrame({"gene_symbol": features.iloc[:, 1].to_numpy()}, index=pd.Index(features.iloc[:, 0], name="source_gene_id"))
    meta = pd.read_csv(folder / "meta.tsv", sep="\t", dtype=str, keep_default_na=False)
    donor_map = pd.read_csv(donor_map_path, sep="\t", dtype=str, keep_default_na=False)
    obs, original = standardize_obs(meta, cells, donor_map=donor_map, **config)
    original_path = Path(str(output) + ".source_obs.tsv.gz")
    if original_path.exists():
        raise FileExistsError(original_path)
    original_path.parent.mkdir(parents=True, exist_ok=True)
    original.to_csv(original_path, sep="\t", index=False, compression="gzip")
    obs["counts_kind"] = "restored_log2p1_integer_counts" if transform != "identity" else "raw_integer_counts"
    result = convert_column_sorted_mtx(folder / "counts_matrix.mtx.gz", obs, var, output,
        transform=transform, chunk_entries=chunk_entries, counts_kind=obs.counts_kind.iloc[0], progress=progress)
    result["source_obs_sidecar"] = str(original_path)
    return result


def safe_extract_members(archive_path, members, staging_dir, *, reuse_verified=False):
    """Extract only explicit regular-file members below a staging directory."""
    staging = Path(staging_dir).resolve(); staging.mkdir(parents=True, exist_ok=True)
    ledger_path = staging / ".archive_extraction.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    archive_path = Path(archive_path).resolve(); archive_stat = archive_path.stat()
    outputs = []
    with zipfile.ZipFile(archive_path) as archive:
        for member in members:
            relative = Path(member)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe archive path")
            info = archive.getinfo(member)
            if info.is_dir() or ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("only regular file extraction is supported")
            output = staging / relative
            if not output.resolve().is_relative_to(staging):
                raise ValueError("archive path escapes staging")
            if output.exists():
                record = ledger.get(member, {})
                stat = output.stat()
                if reuse_verified and record == {"archive": str(archive_path), "archive_size": archive_stat.st_size,
                        "archive_mtime_ns": archive_stat.st_mtime_ns, "CRC": info.CRC,
                        "size": info.file_size, "target_mtime_ns": stat.st_mtime_ns} and stat.st_size == info.file_size:
                    outputs.append(output); continue
                raise FileExistsError(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            temp = Path(str(output) + ".partial")
            with archive.open(info) as source, temp.open("xb") as target:
                shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
            if temp.stat().st_size != info.file_size:
                raise RuntimeError("extracted file size mismatch")
            os.replace(temp, output); outputs.append(output)
            ledger[member] = {"archive": str(archive_path), "archive_size": archive_stat.st_size,
                "archive_mtime_ns": archive_stat.st_mtime_ns, "CRC": info.CRC,
                "size": info.file_size, "target_mtime_ns": output.stat().st_mtime_ns}
            _dump(ledger_path, ledger)
    return outputs


def prepare_other_mtx(source_id, output, *, raw_root=RAW, chunk_entries=1_000_000, progress=None):
    """ALS-M1, both Macnair cohorts, or Schirmer native full count conversion.

    Macnair corrected integer counts remain explicitly marked; validation's
    published-study component labels remain in the original obs sidecar.
    Schirmer's sample labels are not guessed to be independent donor IDs.
    This conversion itself does not authorize duplicate-cohort inclusion in
    the later QC/master step.
    """
    raw_root = Path(raw_root); entry = None
    if source_id == "als_m1_zenodo":
        folder = raw_root / "als_m1_multiome_zenodo"
        cells = _first_column(folder / "Multiome_Dataset_RNA_barcodes.tsv")
        features = _first_column(folder / "Multiome_Dataset_RNA_features.tsv")
        var = pd.DataFrame({"gene_symbol": features}, index=pd.Index(features, name="source_gene_id"))
        meta = pd.read_csv(folder / "Multiome_Dataset_Metadata.txt", sep="\t", dtype=str, keep_default_na=False)
        obs, original = standardize_obs(meta, cells, "als_m1_zenodo", cell_column="CellId", donor_column="ID",
            library_column="Well", diagnosis_column="Case_Type", type_column="Hist_Layer_CellType", sex_column="Sex", region_default="M1")
        matrix = folder / "Multiome_Dataset_RNA_counts_raw.mtx"; kind = "raw_integer_counts"
    elif source_id in ("macnair2025_ms_main", "macnair2025_ms_validation"):
        folder = raw_root / "macnair2025_ms_zenodo"
        validation = source_id.endswith("validation"); middle = "_validation" if validation else ""
        base = f"ms_lesions_snRNAseq{middle}"
        meta = pd.read_csv(folder / f"{base}_col_data_2023-09-12.txt.gz", dtype=str, keep_default_na=False)
        features = pd.read_csv(folder / f"{base}_row_data_2023-09-12.txt.gz", dtype=str, keep_default_na=False)
        cells = meta.cell_id.tolist()
        var = pd.DataFrame({"gene_symbol": features.symbol.to_numpy(), "source_feature_id": features.gene_id.to_numpy()}, index=pd.Index(features.ensembl, name="source_gene_id"))
        obs, original = standardize_obs(meta, cells, source_id, cell_column="cell_id",
            donor_column="donor_id" if validation else "individual_id_anon",
            library_column="sample_id" if validation else "sample_id_anon",
            diagnosis_column="diagnosis", type_column="type_broad", sex_column="sex")
        # Main/validation are distributions from one study, not new people
        # merely because the file suffix changes. Only exact author IDs link.
        known = obs.source_donor_id.astype(str).str.strip().ne("")
        obs.loc[known, "donor_id"] = "macnair2025_ms::" + obs.loc[known, "source_donor_id"].astype(str)
        obs.loc[known, "donor_mapping_status"] = "source_reported_common_study_ID"
        obs["study_id"] = "macnair2025_ms"
        matrix = folder / f"{base}_cleaned_counts_matrix_2023-09-12.mtx.gz"
        kind = "ambient_corrected_integer_counts"
    elif source_id == "schirmer2019_ms":
        folder = raw_root / "schirmer2019_ms_ucsc"; matrix = folder / "rawMatrix.zip"; entry = "matrix.mtx"
        cells = _first_column(matrix, entry="barcodes.tsv")
        with open_text(matrix, "genes.tsv") as stream:
            features = pd.read_csv(stream, sep="\t", header=None, dtype=str, keep_default_na=False)
        var = pd.DataFrame({"gene_symbol": features.iloc[:, 1].to_numpy()}, index=pd.Index(features.iloc[:, 0], name="source_gene_id"))
        with open_text(matrix, "meta.txt") as stream:
            meta = pd.read_csv(stream, sep="\t", dtype=str, keep_default_na=False)
        obs, original = standardize_obs(meta, cells, source_id, cell_column="cell", library_column="sample",
            diagnosis_column="diagnosis", type_column="cell_type", region_column="region", sex_column="sex")
        kind = "raw_integer_counts"
    else:
        raise ValueError("unsupported simple MTX source")
    original_path = Path(str(output) + ".source_obs.tsv.gz")
    if original_path.exists():
        raise FileExistsError(original_path)
    original_path.parent.mkdir(parents=True, exist_ok=True)
    original.to_csv(original_path, sep="\t", index=False, compression="gzip")
    obs["counts_kind"] = kind
    result = convert_column_sorted_mtx(matrix, obs, var, output, entry=entry,
        counts_kind=kind, chunk_entries=chunk_entries, progress=progress)
    result["source_obs_sidecar"] = str(original_path)
    return result


def _convert_unsorted_coo(cell_map, gene_map, value_map, obs, var, output, *, staging_dir,
                          source_path, bucket_cells=2048, max_bucket_nnz=25_000_000,
                          chunk_entries=1_000_000, progress=None):
    """External cell buckets; at most one bounded sparse bucket in memory."""
    directory = Path(staging_dir) / "external_cell_buckets"
    directory.mkdir(exist_ok=False)
    if max(len(obs), len(var)) > np.iinfo(np.int32).max:
        raise NotImplementedError("external COO bucket axes exceed int32")
    for start in range(0, len(value_map), chunk_entries):
        stop = min(len(value_map), start + chunk_entries)
        cell = np.asarray(cell_map[start:stop], dtype=np.int64)
        gene = np.asarray(gene_map[start:stop], dtype=np.int64)
        value = validate_count_values(value_map[start:stop])
        if (cell < 0).any() or (cell >= len(obs)).any() or (gene < 0).any() or (gene >= len(var)).any():
            raise ValueError("COO coordinate out of bounds")
        if value.size and int(value.max()) > np.iinfo(np.int32).max:
            raise OverflowError("COO count exceeds int32")
        bucket = cell // bucket_cells; order = np.argsort(bucket, kind="stable")
        ordered = bucket[order]; starts = np.r_[0, np.flatnonzero(np.diff(ordered) != 0) + 1, len(ordered)]
        for a, b in zip(starts[:-1], starts[1:]):
            if a == b:
                continue
            selected = order[a:b]
            triples = np.column_stack((cell[selected], gene[selected], value[selected])).astype(np.int32)
            with (directory / f"{int(ordered[a]):06d}.bin").open("ab") as stream:
                triples.tofile(stream)
        if progress:
            progress({"stage": "spooling_unsorted_coo", "entries": stop, "total_entries": len(value_map)})
    writer = CSRCountWriter(output, obs, var, {"source_paths": [str(source_path)], "counts_kind": "provided_integer_counts",
        "NPZ_format": "coo", "external_cell_buckets": True, "bucket_cells": bucket_cells})
    try:
        for start in range(0, len(obs), bucket_cells):
            stop = min(len(obs), start + bucket_cells)
            path = directory / f"{start // bucket_cells:06d}.bin"
            if path.exists():
                entries, residual = divmod(path.stat().st_size, 12)
                if residual or entries > max_bucket_nnz:
                    raise NotImplementedError("COO bucket invalid/oversized; reduce bucket_cells")
                triples = np.fromfile(path, dtype=np.int32).reshape(-1, 3)
                matrix = sparse.coo_matrix((triples[:, 2].astype(np.int64), (triples[:, 0] - start, triples[:, 1])), shape=(stop - start, len(var))).tocsr()
            else:
                matrix = sparse.csr_matrix((stop - start, len(var)), dtype=np.int64)
            writer.append(matrix)
            if progress:
                progress({"stage": "converting_coo_buckets", "written_cells": stop, "total_cells": len(obs)})
        result = writer.finish()
    except BaseException:
        writer.close_failed(); raise
    # Only our scratch bucket files are removed, after final output read-back.
    for path in directory.glob("*.bin"):
        path.unlink()
    directory.rmdir()
    return result


def convert_npz_arrays(npz_path, cells, genes, obs, var, output, *, staging_dir,
                       chunk_rows=1024, max_chunk_nnz=5_000_000, chunk_entries=1_000_000, progress=None):
    """Stage/mmap sparse NPZ arrays; stream CSR, transpose CSC or sorted COO.

    Hwang's COO has2,845,595,416 entries. Virtual mmap size exceeds32GiB while
    resident expression buffers remain bounded. A16GiB AS cap is unsuitable.
    """
    staging = Path(staging_dir)
    with zipfile.ZipFile(npz_path) as archive:
        format_value = np.load(io.BytesIO(archive.read("format.npy")), allow_pickle=False).item()
    fmt = format_value.decode() if isinstance(format_value, bytes) else str(format_value)
    members = ["data.npy", "shape.npy", "format.npy"] + (["row.npy", "col.npy"] if fmt == "coo" else ["indices.npy", "indptr.npy"])
    safe_extract_members(npz_path, members, staging, reuse_verified=True)
    shape = tuple(map(int, np.load(staging / "shape.npy", allow_pickle=False)))
    if fmt == "coo":
        if shape == (len(cells), len(genes)):
            row_file, col_file = "row.npy", "col.npy"
        elif shape == (len(genes), len(cells)):
            row_file, col_file = "col.npy", "row.npy"
        else:
            raise ValueError("COO axes disagree with source cell/gene metadata")
        cell_map = np.load(staging / row_file, mmap_mode="r", allow_pickle=False)
        gene_map = np.load(staging / col_file, mmap_mode="r", allow_pickle=False)
        values_map = np.load(staging / "data.npy", mmap_mode="r", allow_pickle=False)
        if len(cell_map) != len(gene_map) or len(cell_map) != len(values_map):
            raise ValueError("COO component lengths differ")
        first = np.asarray(cell_map[:min(chunk_entries, len(cell_map))], dtype=np.int64)
        if (np.diff(first) < 0).any():
            return _convert_unsorted_coo(cell_map, gene_map, values_map, obs, var, output,
                staging_dir=staging, source_path=npz_path, chunk_entries=chunk_entries, progress=progress)
        writer = CSRCountWriter(output, obs, var, {"source_paths": [str(npz_path)], "counts_kind": "provided_integer_counts", "NPZ_format": fmt, "component_mmap": True})
        pending_cell = pending_gene = pending_value = np.array([], dtype=np.int64); previous = -1
        try:
            for start in range(0, len(values_map), chunk_entries):
                stop = min(len(values_map), start + chunk_entries)
                cell = np.asarray(cell_map[start:stop], dtype=np.int64)
                gene = np.asarray(gene_map[start:stop], dtype=np.int64)
                value = validate_count_values(values_map[start:stop])
                if (cell < 0).any() or (cell >= len(cells)).any() or (gene < 0).any() or (gene >= len(genes)).any():
                    raise ValueError("COO coordinate out of bounds")
                if (np.diff(cell) < 0).any() or int(cell[0]) < previous:
                    writer.close_failed(); writer.partial.unlink()
                    return _convert_unsorted_coo(cell_map, gene_map, values_map, obs, var, output,
                        staging_dir=staging, source_path=npz_path, chunk_entries=chunk_entries, progress=progress)
                previous = int(cell[-1])
                cell = np.concatenate([pending_cell, cell]); gene = np.concatenate([pending_gene, gene]); value = np.concatenate([pending_value, value])
                boundary = int(cell[-1]); ready = cell < boundary
                if boundary > writer.rows:
                    n = boundary - writer.rows
                    ptr = np.r_[0, np.cumsum(np.bincount(cell[ready] - writer.rows, minlength=n), dtype=np.int64)]
                    writer.append(sparse.csr_matrix((value[ready], gene[ready], ptr), shape=(n, len(genes))))
                pending_cell = cell[~ready]; pending_gene = gene[~ready]; pending_value = value[~ready]
                if len(pending_value) > max_chunk_nnz:
                    raise NotImplementedError("one COO cell exceeds carry buffer limit")
                if progress:
                    progress({"stage": "converting_coo_npz", "stored_entries": stop, "total_entries": len(values_map), "written_cells": writer.rows, "total_cells": len(cells)})
            n = len(cells) - writer.rows
            ptr = np.r_[0, np.cumsum(np.bincount(pending_cell - writer.rows, minlength=n), dtype=np.int64)] if len(pending_cell) else np.zeros(n + 1, dtype=np.int64)
            writer.append(sparse.csr_matrix((pending_value, pending_gene, ptr), shape=(n, len(genes))))
            return writer.finish()
        except BaseException:
            writer.close_failed(); raise
    direct = shape == (len(cells), len(genes)) and fmt == "csr"
    transpose = shape == (len(genes), len(cells)) and fmt == "csc"
    if not (direct or transpose):
        raise NotImplementedError("NPZ needs native cell×gene CSR or gene×cell CSC; disk transposition required")
    values = np.load(staging / "data.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(staging / "indices.npy", mmap_mode="r", allow_pickle=False)
    pointer = np.load(staging / "indptr.npy", mmap_mode="r", allow_pickle=False)
    writer = CSRCountWriter(output, obs, var, {"source_paths": [str(npz_path)], "counts_kind": "provided_integer_counts", "transform": "none", "NPZ_format": fmt})
    try:
        for start in range(0, len(cells), chunk_rows):
            stop = min(len(cells), start + chunk_rows); a, b = int(pointer[start]), int(pointer[stop])
            if a < 0 or b < a or b > len(values) or b - a > max_chunk_nnz:
                raise NotImplementedError("NPZ row chunk invalid or exceeds max_chunk_nnz; reduce chunk_rows")
            data = validate_count_values(values[a:b])
            writer.append(sparse.csr_matrix((data, np.asarray(indices[a:b]), np.asarray(pointer[start:stop + 1]) - a), shape=(stop - start, len(genes))))
            if progress:
                progress({"stage": "converting_npz", "written_cells": stop, "total_cells": len(cells)})
        return writer.finish()
    except BaseException:
        writer.close_failed(); raise


def prepare_hwang_snrna(output, *, raw_root=RAW, staging_dir, progress=None):
    """All935371 supplied RNA cells; author prefix identifies sample, not donor."""
    archive = Path(raw_root) / "hwang2025_ptsd_mdd_zenodo/snRNA-seq.zip"
    staging = Path(staging_dir)
    safe_extract_members(archive, ["RNA_cellnames.txt", "RNA_genenames.txt", "RNA_count_mat.npz"], staging, reuse_verified=True)
    cells = _first_column(staging / "RNA_cellnames.txt")
    # This author file is headerless CSV: ENSG ID plus QC statistics, not a
    # plain one-symbol-per-line file despite its name.
    gene_table = pd.read_csv(staging / "RNA_genenames.txt", header=None, dtype=str, keep_default_na=False)
    genes = gene_table.iloc[:, 0].tolist()
    samples = [cell.split("-", 1)[0] if "-" in cell else "" for cell in cells]
    meta = pd.DataFrame({"cell_id": cells, "author_sample_prefix": samples})
    partial_metadata = HERE / "metadata/hwang_partial_author_sample_metadata_20261126.tsv"
    if partial_metadata.exists():
        known = pd.read_csv(partial_metadata, sep="\t", dtype=str, keep_default_na=False)
        if known.author_sample_id.duplicated().any():
            raise ValueError("ambiguous partial author sample metadata")
        lookup = known.set_index("author_sample_id")
        for target, source in [("diagnosis_original", "diagnosis_original"), ("sex", "sex"), ("region", "region")]:
            meta[target] = meta.author_sample_prefix.map(lookup[source]).fillna("")
    obs, _ = standardize_obs(meta, cells, "hwang2025_snrna", cell_column="cell_id", library_column="author_sample_prefix",
        diagnosis_column="diagnosis_original" if "diagnosis_original" in meta else None,
        sex_column="sex" if "sex" in meta else None, region_default="DLPFC")
    obs["library_resolution"] = "author_cellname_sample_prefix"
    obs["counts_kind"] = "provided_integer_counts"
    obs["clinical_metadata_status"] = np.where(obs.label_known, "explicit_partial_author_notebook_sample_match", "not_distributed_in_count_archive")
    var = pd.DataFrame({"gene_symbol": ["" if gene.startswith("ENSG") else gene for gene in genes]}, index=pd.Index(genes, name="source_gene_id"))
    for column in range(1, gene_table.shape[1]):
        var[f"author_gene_annotation_{column}"] = gene_table.iloc[:, column].to_numpy()
    return convert_npz_arrays(staging / "RNA_count_mat.npz", cells, genes, obs, var,
        output, staging_dir=staging / "npz_components", progress=progress)


def prepare_hwang_multiome_library(library, output, *, raw_root=RAW, staging_dir, progress=None):
    """One of26 explicit RT*/outs/raw_feature_bc_matrix RNA libraries."""
    archive = Path(raw_root) / "hwang2025_ptsd_mdd_zenodo/snMultiome.zip"
    prefix = f"{library}/outs/raw_feature_bc_matrix"
    members = [f"{prefix}/{name}" for name in ["barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"]]
    safe_extract_members(archive, members, staging_dir, reuse_verified=True)
    folder = Path(staging_dir) / prefix
    cells = _first_column(folder / "barcodes.tsv.gz")
    features = pd.read_csv(folder / "features.tsv.gz", sep="\t", header=None, dtype=str, keep_default_na=False)
    if features.shape[1] > 2 and not features.iloc[:, 2].eq("Gene Expression").all():
        raise NotImplementedError("mixed-assay10x matrix needs explicit GeneExpression-only streaming; ATAC/ADT not included automatically")
    meta = pd.DataFrame({"cell_id": cells})
    obs, _ = standardize_obs(meta, cells, "hwang2025_snmultiome", cell_column="cell_id", library_default=library, region_default="DLPFC")
    obs["clinical_metadata_status"] = "not_distributed_in_count_archive"
    obs["counts_kind"] = "raw_integer_counts"
    var = pd.DataFrame({"gene_symbol": features.iloc[:, 1].to_numpy(), "feature_type": "Gene Expression"}, index=pd.Index(features.iloc[:, 0], name="source_gene_id"))
    return convert_column_sorted_mtx(folder / "matrix.mtx.gz", obs, var, output, progress=progress)


def prepare_brainscope_entry(entry, output, *, raw_root=RAW, max_entry_nnz=20_000_000,
                            max_columns=100_000, progress=None):
    """Stream one nested-gzip annotated dense gene×cell matrix into sparse RNA.

    Header fields are cell types, NOT unique barcodes. Positional source keys
    are honest file-local identifiers, explicitly marked as such. An entry's
    sparse payload is bounded by max_entry_nnz; the dense matrix never exists.
    No cohort is dropped by folder name. Origin/capture dedup remains required
    before a later combined master includes alternative public distributions.
    """
    folder = Path(raw_root) / "brainscope"; archive = folder / "snrna_expr_matrices.zip"
    cohort = Path(entry).parent.name
    sample = Path(entry).name.removesuffix("-annotated_matrix.txt.gz")
    clinical = pd.read_csv(folder / "PEC2_sample_metadata.txt", sep="\t", dtype=str, keep_default_na=False)
    matches = clinical.loc[clinical.Individual_ID.eq(sample)]
    if "Cohort" in clinical and matches.Cohort.eq(cohort).any():
        matches = matches.loc[matches.Cohort.eq(cohort)]
    clinical_row = matches.iloc[0] if len(matches) == 1 else None
    genes = []; values = []; rows = []; columns = []; nnz = 0
    with open_text(archive, entry) as stream:
        reader = csv.reader(stream, delimiter="\t")
        header = next(reader); annotations = header[1:]
        if not header or header[0].strip().lower() != "featurekey":
            raise ValueError("expected brainSCOPE featurekey + cell-type annotation header")
        if not annotations or len(annotations) > max_columns:
            raise ValueError("invalid/oversized brainSCOPE annotation header")
        for gene_index, fields in enumerate(reader):
            if len(fields) != len(annotations) + 1 or not fields[0]:
                raise ValueError("malformed brainSCOPE annotated expression row")
            data = validate_count_values(np.asarray(fields[1:], dtype=np.float64))
            positions = np.flatnonzero(data); nnz += len(positions)
            if nnz > max_entry_nnz:
                raise NotImplementedError("entry sparse counts exceed max_entry_nnz; use external sparse spooling")
            genes.append(fields[0]); values.append(data[positions]); rows.append(positions)
            columns.append(np.full(len(positions), gene_index, dtype=np.int64))
            if progress and (gene_index + 1) % 1024 == 0:
                progress({"stage": "brainscope_sparse_stream", "entry": entry, "genes_read": gene_index + 1, "nnz": nnz})
    cells = [f"column_{i:06d}" for i in range(len(annotations))]
    meta = pd.DataFrame({"cell_id": cells, "cell_type": annotations})
    donor_column = diagnosis_column = sex_column = None
    if clinical_row is not None:
        for field in ["Individual_ID", "Disorder", "Biological_Sex"]:
            meta[field] = str(clinical_row.get(field, ""))
        donor_column = "Individual_ID"; diagnosis_column = "Disorder"; sex_column = "Biological_Sex"
    dataset = f"brainscope::{cohort}"
    obs, _ = standardize_obs(meta, cells, dataset, cell_column="cell_id", donor_column=donor_column,
        diagnosis_column=diagnosis_column, type_column="cell_type", sex_column=sex_column, library_default=sample)
    obs["cell_identity_status"] = "file_column_position_only_no_original_barcode"
    obs["source_archive_entry"] = entry
    obs["clinical_metadata_status"] = "exact_unique_sample_match" if clinical_row is not None else "unresolved_author_sample_match"
    obs["counts_kind"] = "provided_integer_counts_ambient_status_unknown"
    var = pd.DataFrame({"gene_symbol": genes}, index=pd.Index(genes, name="source_gene_id"))
    matrix = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(len(cells), len(genes))) if genes else sparse.csr_matrix((len(cells), 0), dtype=np.int64)
    writer = CSRCountWriter(output, obs, var, {"source_paths": [str(archive), str(folder / "PEC2_sample_metadata.txt")], "archive_entry": entry,
        "counts_kind": "provided_integer_counts_ambient_status_unknown", "cell_identity": "position_only_annotation_header", "clinical_exact_unique_match": clinical_row is not None})
    writer.provenance["clinical_original_row"] = clinical_row.to_dict() if clinical_row is not None else {}
    try:
        for start in range(0, len(cells), 1024):
            writer.append(matrix[start:start + 1024])
        return writer.finish()
    except BaseException:
        writer.close_failed(); raise


def build_source_queue(raw_root=RAW):
    """Source-complete queue; unresolved metadata/overlap is explicit, never dropped."""
    raw_root = Path(raw_root)
    definitions = [
        ("wamsley2024_ucsc", "wamsley2024_ucsc", "column_sorted_mtx", "identity", "ready", ["counts_matrix.mtx.gz", "counts_barcodes.tsv.gz", "counts_features.tsv.gz", "meta.tsv"]),
        ("perez2025_dup15q_ucsc", "perez2025_dup15q_ucsc", "column_sorted_mtx", "inverse_log2p1", "ready", ["counts_matrix.mtx.gz", "counts_barcodes.tsv.gz", "counts_features.tsv.gz", "meta.tsv"]),
        ("als_m1_zenodo", "als_m1_multiome_zenodo", "column_sorted_mtx", "identity", "ready", ["Multiome_Dataset_RNA_counts_raw.mtx", "Multiome_Dataset_RNA_barcodes.tsv", "Multiome_Dataset_RNA_features.tsv", "Multiome_Dataset_Metadata.txt"]),
        ("macnair2025_ms_main", "macnair2025_ms_zenodo", "column_sorted_mtx", "identity", "ready", ["ms_lesions_snRNAseq_cleaned_counts_matrix_2023-09-12.mtx.gz", "ms_lesions_snRNAseq_row_data_2023-09-12.txt.gz", "ms_lesions_snRNAseq_col_data_2023-09-12.txt.gz"]),
        ("macnair2025_ms_validation", "macnair2025_ms_zenodo", "column_sorted_mtx", "identity", "pending_same_study_cell_overlap_audit", ["ms_lesions_snRNAseq_validation_cleaned_counts_matrix_2023-09-12.mtx.gz", "ms_lesions_snRNAseq_validation_row_data_2023-09-12.txt.gz", "ms_lesions_snRNAseq_validation_col_data_2023-09-12.txt.gz"]),
        ("schirmer2019_ms", "schirmer2019_ms_ucsc", "zip_column_sorted_mtx", "identity", "pending_velmeshev_control_overlap_audit", ["rawMatrix.zip", "meta.tsv"]),
        ("hwang2025_snrna", "hwang2025_ptsd_mdd_zenodo", "nested_sparse_npz", "identity", "ready_conversion_author_sample_prefix_clinical_unknown", ["snRNA-seq.zip", "PTSDsnDLPFC-code.zip"]),
        ("hwang2025_snmultiome", "hwang2025_ptsd_mdd_zenodo", "zip_10x_mtx_libraries", "identity", "ready_per_library_conversion_clinical_unknown", ["snMultiome.zip", "PTSDsnDLPFC-code.zip"]),
        ("brainscope", "brainscope", "zip_nested_gzip_annotated_gene_by_cell", "identity_if_all_values_integer", "pending_per_entry_count_type_and_origin_audit", ["snrna_expr_matrices.zip", "PEC2_sample_metadata.txt"]),
    ]
    sources = []
    for source_id, folder, kind, transform, status, names in definitions:
        files = [{"path": str(raw_root / folder / name), "exists": (raw_root / folder / name).is_file(),
            "bytes": (raw_root / folder / name).stat().st_size if (raw_root / folder / name).is_file() else None} for name in names]
        source = {"source_id": source_id, "folder": str(raw_root / folder), "format": kind,
            "transform": transform, "status": status, "files": files,
            "human_brain_all_regions_and_cell_types": True, "QC_applied": False}
        if source_id == "schirmer2019_ms":
            overlap_audit = HERE / "metadata/schirmer_velmeshev_cell_overlap_20261126.json"
            if overlap_audit.exists():
                evidence = json.loads(overlap_audit.read_text())
                source["control_capture_overlap_audit"] = str(overlap_audit)
                if evidence.get("exact_shared_cell_barcodes") == 0 and not evidence.get("exact_shared_sample_labels"):
                    source["status"] = "ready_no_verified_velmeshev_capture_overlap"
        if source_id.startswith("macnair"):
            source["counts_kind"] = "ambient_corrected_integer_counts"
            source["overlap_notes"] = "Validation includes published a2021/j2019/s2019 cohorts; s2019 may duplicate Schirmer. Audit source capture/cell keys before combined QC."
        if source_id == "als_m1_zenodo":
            source["relationship_to_cellxgene_als_motor"] = "Do not exclude by model/study label: CELLxGENE has75583cells/12ALS_2-HC_4-styledonors and DOI10.1093/brain/awaf426; Zenodo has180016cells/ALS29-style IDs. Exact barcode intersection0; relationship unresolved."
        archives = []
        for item in files:
            if item["exists"] and item["path"].endswith(".zip"):
                with zipfile.ZipFile(item["path"]) as archive:
                    members = [{"name": m.filename, "bytes": m.file_size, "compressed_bytes": m.compress_size} for m in archive.infolist() if not m.is_dir() and not m.filename.startswith("__MACOSX/")]
                archives.append({"path": item["path"], "members": members})
        source["archives"] = archives
        converter_names = {"wamsley2024_ucsc": "prepare_ucsc", "perez2025_dup15q_ucsc": "prepare_ucsc",
            "als_m1_zenodo": "prepare_other_mtx", "macnair2025_ms_main": "prepare_other_mtx",
            "macnair2025_ms_validation": "prepare_other_mtx", "schirmer2019_ms": "prepare_other_mtx",
            "hwang2025_snrna": "prepare_hwang_snrna", "hwang2025_snmultiome": "prepare_hwang_multiome_library",
            "brainscope": "prepare_brainscope_entry"}
        source["converter_function"] = converter_names[source_id]
        matrix_file = next((item["path"] for item in files if ".mtx" in item["path"]), None)
        matrix_entry = None
        if source_id == "schirmer2019_ms":
            matrix_file = str(raw_root / folder / "rawMatrix.zip"); matrix_entry = "matrix.mtx"
        if matrix_file and Path(matrix_file).exists():
            with open_text(matrix_file, matrix_entry) as stream:
                dimensions = read_mtx_header(stream)
            source["matrix_shape_gene_by_cell"] = list(dimensions[:2])
            source["declared_stored_entries"] = dimensions[2]
        if source_id == "hwang2025_snmultiome":
            member_names = archives[0]["members"] if archives else []
            libraries = sorted({Path(m["name"]).parts[0] for m in member_names if "/outs/raw_feature_bc_matrix/" in m["name"]})
            source["library_ids"] = libraries; source["library_count"] = len(libraries)
            source["clinical_policy"] = "Retain unknown donor/diagnosis; RT directory IDs are capture libraries, not inferred people."
        if source_id == "hwang2025_snrna":
            source["observed_source_cells"] = 935371
            source["observed_gene_annotation_rows"] = 27982
            source["observed_author_sample_prefixes"] = 105
            source["gene_file_semantics"] = "headerless CSV, first column ENSG ID, remaining columns author QC statistics"
            source["clinical_policy"] = "No authorclinical metadata in providedcount archive; author cellname sampleprefix defines library only."
        if source_id == "brainscope":
            source["cell_identity"] = "Header columns are repeated cell-type annotations, not barcodes. Use explicit file-local column-position IDs with cell_identity_status=position_only; preserve annotations. Never call these canonical original cell barcodes."
            source["cohort_policies"] = {"Velmeshev_et_al": "historical catalog flags shared origin; compare entry sample/capture labels to original full source; exclude only verified alternate captures and keep unmatched entries pending identity evidence",
                "UCLA-ASD": "source relationship to Wamsley requires capture/identity evidence; not blanket excluded based only on ASD label",
                "Girgenti-multiome": "check Hwang snMultiome same capture IDs before double counting",
                "other_cohorts": "retain pending per-entry integer-count and clinical metadata validation; no disease inferred from filename"}
            counts = {}
            for archive in archives:
                for member in archive["members"]:
                    if member["name"].endswith("-annotated_matrix.txt.gz"):
                        cohort = Path(member["name"]).parent.name
                        counts[cohort] = counts.get(cohort, 0) + 1
            source["matrix_files_per_cohort"] = counts
        sources.append(source)
    return {"schema_version": 1, "date_KST": "2026-11-26", "source_scope": "collaborator-inputs non-GEO RNA expression sources",
        "raw_root": str(raw_root), "donor_map": str(ASD_DONOR_MAP), "sources": sources,
        "implementation": {"column_sorted_MTX": "convert_column_sorted_mtx: bounded coordinate stream, no scipy.mmread",
            "UCSC_ASD_metadata": "prepare_ucsc with existing HJL donor map; no historical donor/sample exclusion",
            "NPZ": "convert_npz_arrays stages mmap .npy components; never scipy.load_npz whole giant matrix",
            "archive_extraction": "safe_extract_members only explicit regular files below Data/staging",
            "pending_adapters": "All pending entries remain in queue; not described as processed or silently excluded"}}


def build_converted_h5ad_queue(source_queue, output_dir):
    """Expected converted files and exact metadata hints for generic H5AD QC.

    Missing files are queued, never called complete. No clinical missingness
    excludes cells. Origin-audit flags must be resolved before final master
    inclusion; they are independent of basic count QC.
    """
    output_dir = Path(output_dir); entries = []
    columns = {"library": "library_id", "library_resolution": "library_resolution", "donor": "donor_id",
        "source_donor": "source_donor_id", "donor_mapping_status": "donor_mapping_status",
        "diagnosis": "diagnosis", "diagnosis_original": "diagnosis_original", "label_known": "label_known",
        "cell_type": "cell_type_original", "region": "region", "sex": "sex", "source_cell_id": "source_cell_id", "source_row": "source_row"}
    for source in source_queue["sources"]:
        source_id = source["source_id"]
        variants = [(source_id, output_dir / f"{source_id}.h5ad", {})]
        if source_id == "hwang2025_snmultiome":
            variants = [(f"{source_id}::{library}", output_dir / source_id / f"{library}.h5ad", {"library": library}) for library in source.get("library_ids", [])]
        elif source_id == "brainscope":
            variants = []
            for archive in source["archives"]:
                for member in archive["members"]:
                    name = member["name"]
                    if name.endswith("-annotated_matrix.txt.gz"):
                        token = hashlib.sha256(name.encode()).hexdigest()[:16]
                        cohort = Path(name).parent.name
                        variants.append((f"brainscope::{cohort}::{token}", output_dir / "brainscope" / f"{token}.h5ad", {"entry": name, "cohort": cohort}))
        for key, path, extra in variants:
            entries.append({"source_id": key, "parent_source_id": source_id, "path": str(path),
                "matrix_key": "X", "counts_only": True, "feature_symbol_column": "gene_symbol",
                "metadata_strategy": "already_standardized_non_geo", "metadata_adapter": "standardized_h5ad", "metadata_columns": columns,
                "experimental_cell_key": "obs_names already dataset/library/source_cell qualified",
                "canonical_donor_ids_preserved": True, "unknown_donor_or_diagnosis_allowed": True,
                "conversion_complete": path.is_file(), "QC_applied": False,
                "requires_origin_audit": source_id in ("brainscope", "macnair2025_ms_validation"),
                "source_state": source["status"], "converter_function": source["converter_function"], **extra})
    return {"schema_version": 1, "date_KST": "2026-11-26", "converted_output_root": str(output_dir),
        "state_semantics": "expected files may not yet exist; QC only atomic final H5AD with conversion_complete",
        "native_features": "QC adapter must use frozen_gene_reference.load_frozen_reference(); no per-source symbol remapping inference",
        "entries": entries}


def load_source_metadata(source):
    """Read a converted queue entry (or path) for generic H5AD QC integration.

    Returns a dict with obs, var, matrix_key='X', source_conversion and source
    paths. Donor IDs and original clinical labels are already standardized;
    they must not be remapped by filename or treated as independent libraries.
    Native var must be harmonized by the downstream frozen reference.
    """
    from anndata._io.specs import read_elem
    path = Path(source["path"]) if isinstance(source, dict) else Path(source)
    with h5py.File(path, "r") as handle:
        obs = read_elem(handle["obs"]); var = read_elem(handle["var"])
        provenance = read_elem(handle["uns"]).get("source_conversion", {})
        shape = tuple(map(int, handle["X"].attrs["shape"]))
    if shape != (len(obs), len(var)) or not obs.index.is_unique:
        raise ValueError("converted H5AD metadata/axes mismatch")
    required = {"dataset", "study_id", "library_id", "library_resolution", "source_row", "source_cell_id",
        "source_donor_id", "donor_id", "donor_mapping_status", "diagnosis_original", "diagnosis", "label_known", "cell_type_original", "region", "sex"}
    if not required <= set(obs):
        raise ValueError("converted source lacks standardized metadata columns")
    return {"path": str(path), "obs": obs, "var": var, "matrix_key": "X",
        "source_conversion": provenance, "source_paths": list(provenance.get("source_paths", [str(path)])),
        "metadata_adapter": "standardized_h5ad", "donor_ids_already_canonical": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--source", choices=["wamsley2024_ucsc", "perez2025_dup15q_ucsc", "als_m1_zenodo", "macnair2025_ms_main", "macnair2025_ms_validation", "schirmer2019_ms", "hwang2025_snrna", "hwang2025_snmultiome", "brainscope"])
    parser.add_argument("--sequence", action="store_true", help="run approved Wamsley then Perez conversions sequentially")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--output-dir")
    parser.add_argument("--status-path")
    parser.add_argument("--staging-dir")
    parser.add_argument("--library", help="explicit snMultiome RT* archive library")
    parser.add_argument("--entry", help="explicit brainSCOPE ZIP member")
    parser.add_argument("--raw-root", default=str(RAW))
    parser.add_argument("--chunk-entries", type=int, default=1_000_000)
    args = parser.parse_args()
    if not args.run:
        manifest = build_source_queue(args.raw_root)
        _dump(HERE / "manifests/non_geo_sources_20261126.json", manifest)
        _dump(HERE / "manifests/h5ad_non_geo_converted_20261126.json",
            build_converted_h5ad_queue(manifest, HERE / "staging/non_geo_converted"))
        print(json.dumps({"sources": [{"source_id": s["source_id"], "status": s["status"]} for s in manifest["sources"]]}, ensure_ascii=False, indent=2))
        return
    if args.sequence:
        if not args.output_dir:
            parser.error("--sequence --run requires --output-dir")
        output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
        sequence_status = Path(args.status_path) if args.status_path else output_dir / "sequence_status.json"
        completed = []
        for source in ["wamsley2024_ucsc", "perez2025_dup15q_ucsc"]:
            output = output_dir / f"{source}.h5ad"
            _dump(sequence_status, {"status": "initializing", "pid": os.getpid(), "active_source": source, "completed_sources": completed})
            def sequence_progress(record):
                _dump(sequence_status, {"status": "running", "pid": os.getpid(), "active_source": source, "completed_sources": completed, **record})
                print(json.dumps({"source": source, **record}), flush=True)
            try:
                result = prepare_ucsc(source, output, raw_root=args.raw_root,
                    chunk_entries=args.chunk_entries, progress=sequence_progress)
                completed.append({"source_id": source, **result})
            except BaseException as error:
                _dump(sequence_status, {"status": "failed", "pid": os.getpid(), "active_source": source, "completed_sources": completed, "error": str(error)})
                raise
        _dump(sequence_status, {"status": "complete", "pid": os.getpid(), "completed_sources": completed})
        print(json.dumps({"status": "complete", "completed_sources": completed}), flush=True)
        return
    if not args.source or not args.output:
        parser.error("--run requires --source and --output")
    status = Path(str(args.output) + ".status.json")
    def progress(record):
        _dump(status, {"source_id": args.source, "status": "running", **record})
        print(json.dumps(record), flush=True)
    _dump(status, {"source_id": args.source, "status": "initializing", "pid": os.getpid()})
    try:
        staging = Path(args.staging_dir) if args.staging_dir else Path(str(args.output) + ".extract")
        if args.source == "hwang2025_snrna":
            result = prepare_hwang_snrna(args.output, raw_root=args.raw_root, staging_dir=staging, progress=progress)
        elif args.source == "hwang2025_snmultiome":
            if not args.library:
                parser.error("snMultiome requires --library")
            result = prepare_hwang_multiome_library(args.library, args.output, raw_root=args.raw_root, staging_dir=staging, progress=progress)
        elif args.source == "brainscope":
            if not args.entry:
                parser.error("brainSCOPE requires --entry")
            result = prepare_brainscope_entry(args.entry, args.output, raw_root=args.raw_root, progress=progress)
        else:
            prepare = prepare_ucsc if args.source in ("wamsley2024_ucsc", "perez2025_dup15q_ucsc") else prepare_other_mtx
            result = prepare(args.source, args.output, raw_root=args.raw_root,
                chunk_entries=args.chunk_entries, progress=progress)
        _dump(status, {"source_id": args.source, "status": "complete", **result})
        print(json.dumps(result), flush=True)
    except BaseException as error:
        _dump(status, {"source_id": args.source, "status": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
