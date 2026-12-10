"""Conservative human gene-ID harmonization with count-preserving aggregation.

``load_reference_maps(paths, feature_frames=())`` accepts HJL TSVs with
gene_symbol/ensembl_id columns and optional CELLxGENE-style var DataFrames with
Ensembl IDs in their index and symbols in feature_name. Only exact, unique
symbol matches are resolved. ``harmonize_counts`` never drops unknown genes,
case-folds symbols, or invents an Ensembl correspondence.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse

from source_readers import validate_count_values


_ENSG = re.compile(r"^(ENSG\d{11})(?:\.(\d+))?$")


def canonical_ensembl(value):
    """Return versionless human ENSG, or None for an unrecognized identifier."""
    match = _ENSG.fullmatch(str(value).strip())
    return match.group(1) if match else None


def _clean(value):
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "null", "<na>") else text


@dataclass(frozen=True)
class GeneReference:
    symbol_to_ids: dict[str, tuple[str, ...]]
    id_to_symbols: dict[str, tuple[str, ...]]
    mitochondrial_ids: frozenset[str]
    sources: tuple[str, ...] = ()


def _feature_pairs(frame):
    symbol_column = next((c for c in ("gene_symbol", "symbol", "feature_name", "gene_name", "gene_symbols") if c in frame), None)
    id_column = next((c for c in ("ensembl_id", "gene_id", "feature_id") if c in frame), None)
    for index, row in frame.iterrows():
        identifier = canonical_ensembl(row[id_column]) if id_column else None
        identifier = identifier or canonical_ensembl(index)
        symbol = _clean(row[symbol_column]) if symbol_column else ""
        if identifier and symbol and not canonical_ensembl(symbol):
            yield symbol, identifier


def load_reference_maps(paths=(), *, feature_frames=()) -> GeneReference:
    """Build exact symbol-to-ENSG sets; ambiguity is retained across all sources.

    A path may be one TSV or a directory containing gene_id_map_*.tsv. Empty
    reference input is valid: direct ENSG IDs still resolve, symbols remain
    explicitly unresolved. ``feature_frames`` may be one var or an iterable.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    expanded = []
    for path in paths:
        path = Path(path)
        expanded.extend(sorted(path.glob("gene_id_map_*.tsv")) if path.is_dir() else [path])
    symbol_ids = defaultdict(set); id_symbols = defaultdict(list); sources = []
    frames = []
    for path in expanded:
        frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if "ensembl_id" not in frame or not any(c in frame for c in ("gene_symbol", "symbol", "feature_name")):
            raise ValueError(f"reference {path} requires ensembl_id and symbol columns")
        frames.append(frame); sources.append(str(path.resolve()))
    if isinstance(feature_frames, pd.DataFrame):
        feature_frames = [feature_frames]
    frames.extend(feature_frames)
    for frame in frames:
        for symbol, identifier in _feature_pairs(frame):
            symbol_ids[symbol].add(identifier)
            if symbol not in id_symbols[identifier]:
                id_symbols[identifier].append(symbol)
    mito = {identifier for symbol, ids in symbol_ids.items() if symbol.startswith("MT-") for identifier in ids}
    return GeneReference(
        {key: tuple(sorted(values)) for key, values in symbol_ids.items()},
        {key: tuple(values) for key, values in id_symbols.items()},
        frozenset(mito), tuple(sources))


def harmonize_counts(counts, var, source_id, reference):
    """Return ``CSR int64 counts, standardized var, per-input-feature mapping``.

    Standard var index is the canonical feature key. Unknown/ambiguous symbols
    use SYMBOL::<original symbol>, retain counts, and carry an explicit flag.
    Duplicate canonical keys sum before any later QC/normalization. No disease
    metadata is used to resolve genes.
    """
    if not isinstance(reference, GeneReference):
        raise TypeError("reference must come from load_reference_maps")
    matrix = sparse.csr_matrix(counts)
    if matrix.shape[1] != len(var):
        raise ValueError("counts columns and var rows differ")
    raw = validate_count_values(matrix.data)
    matrix = sparse.csr_matrix((raw, matrix.indices.copy(), matrix.indptr.copy()), shape=matrix.shape)
    id_columns = [c for c in ("ensembl_id", "gene_id", "feature_id") if c in var]
    symbol_columns = [c for c in ("symbol", "gene_symbol", "feature_name", "gene_name", "gene_symbols") if c in var]
    records = []
    for position, (original_index, row) in enumerate(var.iterrows()):
        original = _clean(original_index)
        candidates = [original] + [_clean(row[c]) for c in id_columns]
        explicit = [(value, canonical_ensembl(value)) for value in candidates if canonical_ensembl(value)]
        different_ids = {identifier for _, identifier in explicit}
        if len(different_ids) > 1:
            raise ValueError(f"conflicting direct Ensembl IDs for source feature position {position}")
        symbol = next((_clean(row[c]) for c in symbol_columns if _clean(row[c]) and not canonical_ensembl(_clean(row[c]))), "")
        version_removed = False
        if explicit:
            chosen, canonical = explicit[0]
            version_removed = chosen != canonical
            status = "ensembl_version_stripped" if version_removed else "ensembl_id"
            if not symbol:
                symbol = next(iter(reference.id_to_symbols.get(canonical, ())), "")
                if not symbol and original and not canonical_ensembl(original):
                    symbol = original
            matched = len(reference.symbol_to_ids.get(symbol, ()))
        else:
            symbol = symbol or original
            if not symbol:
                raise ValueError(f"missing identifier and symbol at source feature position {position}")
            matches = reference.symbol_to_ids.get(symbol, ())
            matched = len(matches)
            if matched == 1:
                canonical = matches[0]; status = "unique_symbol_reference"
            else:
                canonical = "SYMBOL::" + symbol
                status = "ambiguous_symbol" if matched > 1 else "unmapped_symbol"
        mitochondrial = canonical in reference.mitochondrial_ids or symbol.startswith("MT-")
        records.append({"source_id": str(source_id), "source_feature_index": position,
            "source_feature_id": original, "source_symbol": symbol,
            "canonical_gene_id": canonical, "id_mapping_status": status,
            "reference_match_count": matched, "ensembl_version_removed": version_removed,
            "mito": mitochondrial})
    mapping = pd.DataFrame(records, columns=["source_id", "source_feature_index", "source_feature_id", "source_symbol",
        "canonical_gene_id", "id_mapping_status", "reference_match_count", "ensembl_version_removed", "mito"])
    if not records:
        return matrix, pd.DataFrame(columns=["symbol", "id_mapping_status", "mito", "source_feature_count"], index=pd.Index([], name="gene_id")), mapping
    codes, unique = pd.factorize(mapping.canonical_gene_id, sort=False)
    multiplicities = np.bincount(codes)
    if len(raw) and int(raw.max()) * int(multiplicities.max()) > np.iinfo(np.int64).max:
        raise OverflowError("canonical feature aggregation could overflow int64")
    projection = sparse.csr_matrix((np.ones(len(var), dtype=np.int64), (np.arange(len(var)), codes)), shape=(len(var), len(unique)))
    result = (matrix @ projection).tocsr()
    result.sum_duplicates(); result.eliminate_zeros(); validate_count_values(result.data)
    grouped = mapping.groupby("canonical_gene_id", sort=False)
    standard = grouped.agg(symbol=("source_symbol", "first"),
        id_mapping_status=("id_mapping_status", lambda values: "|".join(dict.fromkeys(values))),
        mito=("mito", "any"), source_feature_count=("source_feature_index", "size"))
    standard = standard.reindex(unique)
    standard.index.name = "gene_id"
    before = int(raw.sum(dtype=np.int64)); after = int(result.data.sum(dtype=np.int64))
    if before != after:
        raise RuntimeError("count mass changed during gene-ID aggregation")
    return result, standard, mapping
