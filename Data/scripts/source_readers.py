"""Bounded raw-RNA readers used by brain-data preparation.

No normalization, gene-name remapping, QC, or diagnosis inference occurs here.
H5AD row reads return CSR counts; 10x readers return ``counts, obs, var``.
ZIP delimited matrices are yielded in bounded file-row chunks, never loaded as
a dense expression DataFrame. Explicit limits fail before oversized reads.
"""
from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Iterator
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import io as scipy_io
from scipy import sparse
from anndata._io.specs import read_elem


DEFAULT_MAX_NNZ = 100_000_000


def validate_count_values(values) -> np.ndarray:
    """Return int64 raw counts; fractions, negatives and nonfinite values fail."""
    values = np.asarray(values)
    if values.dtype.kind not in "biuf":
        raise ValueError("raw counts must be numeric")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("raw counts must be finite and nonnegative")
    if values.dtype.kind == "f":
        if (values != np.floor(values)).any():
            raise ValueError("non-integer expression is not raw counts; specify a genuine counts matrix")
        if values.size and float(values.max()) >= float(2**63):
            raise OverflowError("count exceeds signed int64 range")
    elif values.size and int(values.max()) > np.iinfo(np.int64).max:
        raise OverflowError("count exceeds signed int64 range")
    return values.astype(np.int64, copy=False)


def _text(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def _encoding(node) -> str:
    value = node.attrs.get("encoding-type", "")
    return value.decode() if isinstance(value, bytes) else str(value)


def _matrix_shape(node) -> tuple[int, int]:
    if isinstance(node, h5py.Dataset):
        shape = tuple(node.shape)
    else:
        shape = tuple(node.attrs.get("shape", ()))
    if len(shape) != 2 or any(int(v) < 0 for v in shape):
        raise ValueError("expression matrix must declare a two-dimensional shape")
    return tuple(map(int, shape))


def _matrix_and_var(handle, matrix_key):
    key = str(matrix_key).strip("/")
    allowed = key in ("X", "raw/X") or (key.startswith("layers/") and key.count("/") == 1)
    if not allowed:
        raise ValueError("matrix_key must be X, raw/X, or layers/<name>")
    if key not in handle:
        raise KeyError(f"matrix {key!r} does not exist; no fallback or inverse normalization is performed")
    var_key = "raw/var" if key == "raw/X" else "var"
    if var_key not in handle:
        raise ValueError(f"{key} requires matching {var_key} metadata")
    return handle[key], var_key


def inspect_h5ad(path, matrix_key="X") -> dict:
    """Read obs/var and matrix descriptors without loading expression values.

    ``raw/X`` uses ``raw/var``; root ``obs`` remains the cell metadata.
    The result explicitly records that counts have not yet been validated.
    """
    with h5py.File(path, "r") as handle:
        matrix, var_key = _matrix_and_var(handle, matrix_key)
        obs = read_elem(handle["obs"])
        var = read_elem(handle[var_key])
        shape = _matrix_shape(matrix)
        if shape != (len(obs), len(var)):
            raise ValueError("expression shape disagrees with the selected obs/var")
        encoding = _encoding(matrix) or ("dense" if isinstance(matrix, h5py.Dataset) else "unknown")
        if encoding not in ("csr_matrix", "csc_matrix", "array", "dense"):
            raise NotImplementedError(f"unsupported H5AD matrix encoding {encoding!r}")
        is_sparse = isinstance(matrix, h5py.Group)
        if is_sparse and not {"data", "indices", "indptr"} <= set(matrix):
            raise ValueError("incomplete sparse matrix storage")
        return {
            "path": str(Path(path).resolve()), "matrix_key": str(matrix_key).strip("/"),
            "var_key": var_key, "shape": shape, "encoding": encoding,
            "dtype": str(matrix["data"].dtype if is_sparse else matrix.dtype),
            "stored_entries": int(len(matrix["data"])) if is_sparse else int(np.prod(shape)),
            "layers": list(handle.get("layers", {}).keys()), "obs": obs, "var": var,
            "raw_counts_validated": False,
        }


def _row_indices(indices, rows, max_rows):
    requested = np.asarray(indices)
    if requested.ndim != 1 or requested.dtype.kind not in "iu":
        if requested.size == 0 and requested.ndim == 1:
            requested = requested.astype(np.int64)
        else:
            raise ValueError("row indices must be a one-dimensional integer sequence")
    if len(requested) > max_rows:
        raise ValueError(f"request exceeds max_rows={max_rows}; split into bounded row chunks")
    if requested.size and ((requested < 0).any() or (requested >= rows).any()):
        raise IndexError("requested row is outside expression matrix")
    return requested.astype(np.int64, copy=False)


def read_h5ad_rows(path, matrix_key, indices, *, max_rows=8192,
                    max_read_nnz=DEFAULT_MAX_NNZ, csc_column_chunk=256,
                    max_csc_scan_nnz=20_000_000, max_dense_elements=10_000_000):
    """Return requested rows, in requested order (including repeats), as CSR.

    CSR reads only contiguous runs of requested rows. CSC scans bounded column
    chunks; very large CSC input must first be converted to CSR once, rather
    than accidentally scanning billions of entries for every row block.
    """
    if min(max_rows, max_read_nnz, csc_column_chunk, max_dense_elements, max_csc_scan_nnz) < 1:
        raise ValueError("read limits and chunk sizes must be positive")
    with h5py.File(path, "r") as handle:
        node, _ = _matrix_and_var(handle, matrix_key)
        rows, columns = _matrix_shape(node)
        requested = _row_indices(indices, rows, max_rows)
        if not len(requested) or not columns:
            return sparse.csr_matrix((len(requested), columns), dtype=np.int64)
        unique, inverse = np.unique(requested, return_inverse=True)
        encoding = _encoding(node)
        if isinstance(node, h5py.Dataset):
            if len(unique) * columns > max_dense_elements:
                raise NotImplementedError("dense row request exceeds max_dense_elements; use smaller chunks")
            result = sparse.csr_matrix(validate_count_values(node[unique, :]))
        elif encoding == "csr_matrix":
            boundaries = np.r_[0, np.flatnonzero(np.diff(unique) != 1) + 1, len(unique)]
            parts = []; loaded = 0
            for a, b in zip(boundaries[:-1], boundaries[1:]):
                start, stop = int(unique[a]), int(unique[b - 1]) + 1
                indptr = np.asarray(node["indptr"][start:stop + 1], dtype=np.int64)
                begin, end = int(indptr[0]), int(indptr[-1])
                if len(indptr) != stop - start + 1 or begin < 0 or end < begin or end > len(node["data"]) or (np.diff(indptr) < 0).any():
                    raise ValueError("invalid CSR indptr")
                loaded += end - begin
                if loaded > max_read_nnz:
                    raise ValueError("row request exceeds max_read_nnz; use smaller chunks")
                values = validate_count_values(node["data"][begin:end])
                col = np.asarray(node["indices"][begin:end])
                if col.size and ((col < 0).any() or (col >= columns).any()):
                    raise ValueError("CSR column index is out of bounds")
                parts.append(sparse.csr_matrix((values, col, indptr - begin), shape=(stop - start, columns)))
            result = sparse.vstack(parts, format="csr")
        elif encoding == "csc_matrix":
            if len(node["data"]) > max_csc_scan_nnz:
                raise NotImplementedError("large CSC row streaming would repeatedly scan the entire matrix; convert once to CSR")
            output_data = []; output_rows = []; output_columns = []
            kept = 0
            for start in range(0, columns, csc_column_chunk):
                stop = min(columns, start + csc_column_chunk)
                indptr = np.asarray(node["indptr"][start:stop + 1], dtype=np.int64)
                begin, end = int(indptr[0]), int(indptr[-1])
                if len(indptr) != stop - start + 1 or begin < 0 or end < begin or end > len(node["data"]) or (np.diff(indptr) < 0).any():
                    raise ValueError("invalid CSC indptr")
                if end - begin > max_read_nnz:
                    raise NotImplementedError("one CSC column chunk exceeds max_read_nnz; reduce csc_column_chunk or convert to CSR")
                # All values loaded for a CSC chunk are validated, even outside selected rows.
                values = validate_count_values(node["data"][begin:end])
                row = np.asarray(node["indices"][begin:end], dtype=np.int64)
                if row.size and ((row < 0).any() or (row >= rows).any()):
                    raise ValueError("CSC row index is out of bounds")
                pos = np.searchsorted(unique, row)
                mask = (pos < len(unique)) & (unique[pos.clip(max=len(unique) - 1)] == row)
                kept += int(mask.sum())
                if kept > max_read_nnz:
                    raise ValueError("selected CSC values exceed max_read_nnz")
                output_data.append(values[mask]); output_rows.append(pos[mask])
                col = np.repeat(np.arange(start, stop), np.diff(indptr))
                output_columns.append(col[mask])
            result = sparse.csr_matrix((np.concatenate(output_data),
                (np.concatenate(output_rows), np.concatenate(output_columns))), shape=(len(unique), columns))
        else:
            raise NotImplementedError(f"unsupported H5AD matrix encoding {encoding!r}")
        result = result[inverse].tocsr()
        result.sum_duplicates(); result.eliminate_zeros()
        # This catches overflow or malformed duplicate storage after summation.
        validate_count_values(result.data)
        return result


def aggregate_duplicate_genes(counts, var):
    """Sum exact duplicate gene IDs, retaining stable first-occurrence order."""
    counts = sparse.csr_matrix(counts)
    if counts.shape[1] != len(var):
        raise ValueError("gene metadata length disagrees with expression columns")
    values = validate_count_values(counts.data)
    counts = sparse.csr_matrix((values, counts.indices.copy(), counts.indptr.copy()), shape=counts.shape)
    genes = pd.Index(_text(var.index), name="gene_id")
    if any(not x.strip() or x.lower() == "nan" for x in genes):
        raise ValueError("missing gene identifiers cannot be aggregated")
    codes, unique = pd.factorize(genes, sort=False)
    multiplicities = np.bincount(codes)
    if len(values) and int(values.max()) * int(multiplicities.max()) > np.iinfo(np.int64).max:
        raise OverflowError("duplicate-gene aggregation could overflow int64")
    projection = sparse.csr_matrix((np.ones(len(genes), dtype=np.int64),
        (np.arange(len(genes)), codes)), shape=(len(genes), len(unique)))
    result = (counts @ projection).tocsr()
    result.sum_duplicates(); result.eliminate_zeros()
    validate_count_values(result.data)
    first = np.flatnonzero(~genes.duplicated())
    meta = var.iloc[first].copy(); meta.index = pd.Index(unique, name="gene_id")
    meta["source_feature_count"] = multiplicities
    if "gene_symbol" in var:
        symbols = pd.Series(_text(var.gene_symbol), index=genes)
        aliases = symbols.groupby(level=0, sort=False).agg(lambda s: "|".join(dict.fromkeys(s)))
        meta["gene_symbol_aliases"] = aliases.reindex(meta.index).to_numpy()
    return result, meta


def _finish_10x(gene_by_cell, barcodes, gene_ids, gene_symbols, feature_types):
    ids = _text(gene_ids); names = _text(gene_symbols); types = _text(feature_types)
    barcodes = _text(barcodes)
    if gene_by_cell.shape != (len(ids), len(barcodes)) or len(names) != len(ids) or len(types) != len(ids):
        raise ValueError("10x matrix shape disagrees with features/barcodes")
    if len(set(barcodes)) != len(barcodes) or any(not b.strip() for b in barcodes):
        raise ValueError("10x barcodes must be nonempty and unique within a library")
    keep = np.asarray([x == "Gene Expression" for x in types])
    if not keep.any():
        raise ValueError("10x library contains no Gene Expression features")
    values = validate_count_values(gene_by_cell.data)
    gene_by_cell = sparse.csc_matrix((values, gene_by_cell.indices, gene_by_cell.indptr), shape=gene_by_cell.shape)
    matrix = gene_by_cell[keep].T.tocsr()
    var = pd.DataFrame({"gene_symbol": np.asarray(names)[keep],
        "feature_type": np.asarray(types)[keep]}, index=pd.Index(np.asarray(ids)[keep], name="gene_id"))
    matrix, var = aggregate_duplicate_genes(matrix, var)
    obs = pd.DataFrame(index=pd.Index(barcodes, name="cell_id"))
    return matrix, obs, var


def read_10x_h5(path, *, genome=None, max_nnz=DEFAULT_MAX_NNZ, max_cells=1_000_000):
    """Read one bounded 10x v2/v3 library; keep only Gene Expression features."""
    with h5py.File(path, "r") as handle:
        if "matrix" in handle:
            matrix = handle["matrix"]; features = matrix["features"]
            ids = features["id"][()]; names = features["name"][()]
            types = features["feature_type"][()] if "feature_type" in features else np.repeat("Gene Expression", len(ids))
        else:
            groups = [key for key in handle if isinstance(handle[key], h5py.Group) and "data" in handle[key]]
            if genome is None:
                if len(groups) != 1:
                    raise ValueError("10x v2 file needs an explicit genome when multiple groups exist")
                genome = groups[0]
            if genome not in groups:
                raise KeyError(f"10x genome {genome!r} not available")
            matrix = handle[genome]
            ids = matrix["genes"][()]; names = matrix["gene_names"][()]
            types = np.repeat("Gene Expression", len(ids))
        shape = tuple(map(int, matrix["shape"][()]))
        if len(shape) != 2 or shape[1] > max_cells or len(matrix["data"]) > max_nnz:
            raise NotImplementedError("10x library exceeds max_cells/max_nnz; stream or split the library first")
        values = validate_count_values(matrix["data"][()])
        indices = np.asarray(matrix["indices"][()]); indptr = np.asarray(matrix["indptr"][()])
        if len(indptr) != shape[1] + 1 or indptr[0] != 0 or indptr[-1] != len(values) or (np.diff(indptr) < 0).any():
            raise ValueError("invalid 10x CSC indptr")
        if indices.size and ((indices < 0).any() or (indices >= shape[0]).any()):
            raise ValueError("10x gene index out of bounds")
        gene_by_cell = sparse.csc_matrix((values, indices, indptr), shape=shape)
        return _finish_10x(gene_by_cell, matrix["barcodes"][()], ids, names, types)


def _open_text(path):
    return gzip.open(path, "rt", encoding="utf-8-sig", newline="") if str(path).endswith(".gz") else open(path, encoding="utf-8-sig", newline="")


def _choose_file(directory, choices, explicit):
    if explicit is not None:
        path = Path(explicit)
        return path if path.is_absolute() else directory / path
    matches = [directory / name for name in choices if (directory / name).is_file()]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one of {choices}; specify the file explicitly")
    return matches[0]


def read_mtx_directory(path, *, matrix_path=None, features_path=None, barcodes_path=None,
                       max_nnz=DEFAULT_MAX_NNZ, max_cells=1_000_000):
    """Read a standard 10x MTX library, including .gz and two-column genes.tsv."""
    directory = Path(path)
    matrix_path = _choose_file(directory, ["matrix.mtx", "matrix.mtx.gz"], matrix_path)
    features_path = _choose_file(directory, ["features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"], features_path)
    barcodes_path = _choose_file(directory, ["barcodes.tsv", "barcodes.tsv.gz"], barcodes_path)
    with _open_text(matrix_path) as stream:
        header = stream.readline().strip().lower().split()
        if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"] or header[3] not in ("integer", "real") or header[4] != "general":
            raise NotImplementedError("only coordinate integer/real general MatrixMarket count storage is supported")
        line = stream.readline()
        while line.startswith("%") or not line.strip():
            if not line:
                raise ValueError("MatrixMarket dimensions are missing")
            line = stream.readline()
        dimensions = tuple(map(int, line.split()))
        if len(dimensions) != 3 or min(dimensions) < 0:
            raise ValueError("invalid MatrixMarket dimensions")
        if dimensions[2] > max_nnz or dimensions[1] > max_cells:
            raise NotImplementedError("MTX library exceeds max_cells/max_nnz; split or stream it first")
    with _open_text(matrix_path) as stream:
        matrix = scipy_io.mmread(stream)
    # Validate COO entries before CSC conversion sums duplicate coordinates.
    matrix.data = validate_count_values(matrix.data)
    matrix = sparse.csc_matrix(matrix)
    validate_count_values(matrix.data)
    features = pd.read_csv(features_path, sep="\t", header=None, dtype=str, keep_default_na=False)
    barcodes = pd.read_csv(barcodes_path, sep="\t", header=None, dtype=str, keep_default_na=False)
    ids = features.iloc[:, 0].to_numpy()
    names = features.iloc[:, 1].to_numpy() if features.shape[1] > 1 else ids
    types = features.iloc[:, 2].to_numpy() if features.shape[1] > 2 else np.repeat("Gene Expression", len(ids))
    return _finish_10x(matrix, barcodes.iloc[:, 0].to_numpy(), ids, names, types)


def read_brainscope_zip(path, entry, *, orientation, delimiter=",", rows_per_chunk=256,
                       max_chunk_nnz=5_000_000, max_columns=1_000_000,
                       max_seen_cell_ids=2_000_000) -> Iterator[tuple]:
    """Yield ``CSR file_rows x file_columns, row_ids, column_ids`` from a ZIP CSV.

    The first row must be an ID/header row and the first column contains row
    identifiers. ``orientation`` must explicitly be ``cells_by_genes`` or
    ``genes_by_cells``; no axis is inferred from names. Each chunk is sparse.
    Gene IDs remain exact (including duplicates); the caller may use
    ``aggregate_duplicate_genes`` after aligning the chosen gene axis. Cell IDs
    must be unique. This iterator does not imply donor or diagnosis metadata.
    """
    import io
    if orientation not in ("cells_by_genes", "genes_by_cells"):
        raise ValueError("orientation must explicitly be cells_by_genes or genes_by_cells")
    if min(rows_per_chunk, max_chunk_nnz, max_columns, max_seen_cell_ids) < 1:
        raise ValueError("streaming limits must be positive")
    with zipfile.ZipFile(path) as archive:
        try:
            binary = archive.open(entry)
        except KeyError as error:
            raise FileNotFoundError(f"ZIP entry {entry!r} does not exist") from error
        with binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text:
            reader = csv.reader(text, delimiter=delimiter)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("empty expression ZIP entry") from error
            columns = header[1:]
            if not columns or len(columns) > max_columns or any(not x.strip() for x in columns):
                raise ValueError("invalid or oversized expression header")
            if orientation == "genes_by_cells" and len(set(columns)) != len(columns):
                raise ValueError("cell column IDs must be unique")
            row_ids = []; data = []; col_indices = []; indptr = [0]; seen_cells = set()
            for line_number, fields in enumerate(reader, start=2):
                if len(fields) != len(columns) + 1:
                    raise ValueError(f"expression row {line_number} has the wrong number of columns")
                identifier = fields[0]
                if not identifier.strip():
                    raise ValueError(f"missing row ID on line {line_number}")
                if orientation == "cells_by_genes":
                    if identifier in seen_cells:
                        raise ValueError("cell row IDs must be unique")
                    seen_cells.add(identifier)
                    if len(seen_cells) > max_seen_cell_ids:
                        raise NotImplementedError("cell-row metadata exceeds max_seen_cell_ids; split the entry first")
                try:
                    try:
                        raw_values = np.asarray(fields[1:], dtype=np.int64)
                    except (ValueError, OverflowError):
                        raw_values = np.asarray(fields[1:], dtype=np.float64)
                    values = validate_count_values(raw_values)
                except (ValueError, OverflowError) as error:
                    raise ValueError(f"invalid raw counts on expression line {line_number}: {error}") from error
                nz = np.flatnonzero(values)
                if len(nz) > max_chunk_nnz:
                    raise NotImplementedError("one expression row exceeds max_chunk_nnz")
                if row_ids and indptr[-1] + len(nz) > max_chunk_nnz:
                    yield sparse.csr_matrix((np.concatenate(data), np.concatenate(col_indices), np.asarray(indptr)), shape=(len(row_ids), len(columns))), row_ids, columns
                    row_ids = []; data = []; col_indices = []; indptr = [0]
                row_ids.append(identifier); data.append(values[nz]); col_indices.append(nz)
                indptr.append(indptr[-1] + len(nz))
                if len(row_ids) == rows_per_chunk:
                    yield sparse.csr_matrix((np.concatenate(data), np.concatenate(col_indices), np.asarray(indptr)), shape=(len(row_ids), len(columns))), row_ids, columns
                    row_ids = []; data = []; col_indices = []; indptr = [0]
            if row_ids:
                yield sparse.csr_matrix((np.concatenate(data), np.concatenate(col_indices), np.asarray(indptr)), shape=(len(row_ids), len(columns))), row_ids, columns


iter_brainscope_zip_rows = read_brainscope_zip
