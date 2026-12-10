#!/usr/bin/env python3
"""Prepare the pinned MAP-KG graph and all ordered HJL gene descriptions.

Reads only HJL var metadata; never reads expression or modifies HJL/GenePT.
Existing derived files require --overwrite. --check reproduces the complete
outputs from cached pinned sources and checks their exact bytes without writes
or network access. This script does not encode descriptions or train a model.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, NamedTuple
import urllib.request

import h5py
import numpy as np
from anndata._io.specs import read_elem
from scipy import sparse
from scipy.sparse.csgraph import connected_components


PROJECT = Path(__file__).resolve().parents[1]
ASD_PROJECT = PROJECT.parents[2]
DEFAULT_HJL = Path(
    "/inputs/collaborator-rna/"
    "data/processed/integrated/v0a_neurons.h5ad"
)
DEFAULT_SUMMARIES = ASD_PROJECT / "LLM_pilot/assets/GenePT/official/NCBI_UniProt_summary_of_genes.json"
DEFAULT_REVISION = "2a9af1bd2645fef86fab495b85a1b08a52356e26"
REPOSITORY = "RainGate/MAP-KG"
SOURCE_NAME = "GENE-GENE_filtered_by_existing_genes.csv"
ENDPOINT_COLUMNS = ("Gene stable ID 1", "Gene stable ID 2")
SHORT_RELATIONS = {
    "is in the same protein complex or physically associated with",
    "directly interacts with",
    "colocalizes with",
}
PPI_RELATION = "encodes a protein that engages with high confidence (<confidence>) in a protein–protein interaction with the protein encoded by"
SUFFIX_PATTERN = re.compile(r"^(.*?)\s*\(with confidence:\s*([^()]*)\)\s*$")
PPI_PATTERN = re.compile(
    r"^encodes a protein that engages with high confidence \(([^()]*)\) "
    r"in a protein–protein interaction with the protein encoded by$"
)
ENSEMBL_PATTERN = re.compile(r"ENSG[0-9]{11}\Z")


class Edge(NamedTuple):
    line: int
    source: str
    target: str
    relation: str
    family: str
    confidence_text: str
    weight: float
    confidence_missing: bool


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def tsv_bytes(columns: list[str], rows: Any) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def pinned_sources(directory: Path, revision: str, check: bool) -> tuple[Path, dict[str, Any]]:
    """Resolve an immutable revision through HF API; verify official LFS hash."""
    require(bool(re.fullmatch(r"[0-9a-f]{40}", revision)), "revision must be a full immutable HF commit SHA")
    metadata_path = directory / "source/hf_dataset_metadata.json"
    source_path = directory / "source" / SOURCE_NAME
    api_url = f"https://huggingface.co/api/datasets/{REPOSITORY}/revision/{revision}?blobs=true"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        require(not check, "--check requires the cached official HF API metadata")
        with urllib.request.urlopen(api_url, timeout=60) as response:
            metadata = json.load(response)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_bytes(json_bytes(metadata))
    require(metadata.get("sha") == revision, "cached HF metadata does not match the pinned revision")
    require(metadata.get("id") == REPOSITORY, "cached HF metadata identifies a different repository")
    matches = [entry for entry in metadata["siblings"] if entry["rfilename"] == SOURCE_NAME]
    require(len(matches) == 1, "official HF revision must contain exactly one declared gene-gene source")
    entry = matches[0]
    require("lfs" in entry and "sha256" in entry["lfs"], "official source has no verifiable LFS SHA256")
    resolve_url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/{SOURCE_NAME}?download=true"
    if not source_path.exists():
        require(not check, "--check requires the cached original MAP-KG CSV")
        source_path.parent.mkdir(parents=True, exist_ok=True)
        partial = source_path.with_suffix(".csv.partial")
        try:
            with urllib.request.urlopen(resolve_url, timeout=60) as response, partial.open("wb") as destination:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    destination.write(block)
            require(partial.stat().st_size == entry["lfs"]["size"], "downloaded MAP-KG size differs from official LFS metadata")
            require(file_sha256(partial) == entry["lfs"]["sha256"], "downloaded MAP-KG SHA256 differs from official LFS metadata")
            partial.replace(source_path)
        finally:
            partial.unlink(missing_ok=True)
    require(source_path.stat().st_size == entry["lfs"]["size"], "cached MAP-KG size mismatch")
    require(file_sha256(source_path) == entry["lfs"]["sha256"], "cached MAP-KG SHA256 mismatch")
    provenance = {
        "repository": REPOSITORY, "revision": revision,
        "api_url": api_url, "resolve_url": resolve_url,
        "dataset_page": f"https://huggingface.co/datasets/{REPOSITORY}",
        "source_filename": SOURCE_NAME, "source_size_bytes": entry["lfs"]["size"],
        "source_sha256": entry["lfs"]["sha256"], "git_blob_id": entry["blobId"],
        "official_api_sha256": file_sha256(metadata_path),
        "license_from_dataset_card": metadata.get("cardData", {}).get("license"),
    }
    return source_path, provenance


def parse_relation(text: str) -> tuple[str, str, float, bool]:
    match = SUFFIX_PATTERN.fullmatch(text)
    if match and match.group(1) in SHORT_RELATIONS:
        family, confidence_text = match.groups()
    else:
        match = PPI_PATTERN.fullmatch(text)
        if match:
            family, confidence_text = PPI_RELATION, match.group(1)
        elif text in SHORT_RELATIONS:
            return text, "", 1.0, True
        else:
            raise ValueError(f"unknown or potentially directed relation template: {text!r}")
    try:
        confidence = float(confidence_text)
    except ValueError as error:
        raise ValueError(f"nonnumeric source confidence: {confidence_text!r}") from error
    require(math.isfinite(confidence) and 0 <= confidence <= 1,
            f"source confidence outside documented audited [0,1] range; do not mix units: {confidence_text!r}")
    return family, confidence_text, confidence, False


def profile_source(path: Path) -> tuple[list[Edge], dict[str, Any]]:
    edges = []
    errors = []
    ids = set()
    by_family = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == [*ENDPOINT_COLUMNS, "relation"], "unrecognized MAP-KG source columns")
        for row in reader:
            try:
                require(None not in row and all(value is not None for value in row.values()), "malformed CSV row")
                source, target = row[ENDPOINT_COLUMNS[0]], row[ENDPOINT_COLUMNS[1]]
                require(bool(ENSEMBL_PATTERN.fullmatch(source)) and bool(ENSEMBL_PATTERN.fullmatch(target)),
                        "malformed or unknown source gene-ID namespace")
                family, confidence_text, weight, missing = parse_relation(row["relation"])
                edge = Edge(reader.line_num, source, target, row["relation"], family, confidence_text, weight, missing)
                edges.append(edge)
                ids.update((source, target))
                by_family[family].append(edge)
            except ValueError as error:
                errors.append({"line": reader.line_num, "error": str(error),
                               "fields": {str(key): value for key, value in row.items()}})
    family_profile = {}
    for family, records in sorted(by_family.items()):
        values = np.asarray([edge.weight for edge in records], dtype=np.float64)
        family_profile[family] = {
            "rows": len(records), "confidence_min": float(values.min()), "confidence_max": float(values.max()),
            "confidence_quantiles_0_25_50_75_100": np.quantile(values, [0, .25, .5, .75, 1]).tolist(),
            "zero_confidence_rows": int((values == 0).sum()),
            "missing_confidence_rows": sum(edge.confidence_missing for edge in records),
            "confidence_pattern": "parenthesized_suffix" if family in SHORT_RELATIONS else "parenthesized_inside_PPI_sentence",
            "directionality_interpretation": "undirected physical association / interaction / colocalization, inferred from the original relation wording",
            "confidence_calibration_assumed": False,
        }
    profile = {
        "source_columns": [*ENDPOINT_COLUMNS, "relation"],
        "source_rows": len(edges) + len(errors), "parsed_rows": len(edges), "unique_source_gene_ids": len(ids),
        "self_interaction_rows": sum(edge.source == edge.target for edge in edges),
        "relation_families": family_profile, "unrecognized_or_malformed_rows": errors,
        "conversion_allowed": not errors,
        "confidence_scale": "original numerical values in [0,1]; no normalization or cross-source calibration",
    }
    return edges, profile


def node_table(hjl: Path, summaries: Path, expected_genes: int):
    before = fingerprint(hjl)
    with h5py.File(hjl, "r") as handle:
        var = read_elem(handle["var"])
    require(len(var) == expected_genes, f"HJL gene count changed: expected {expected_genes}, found {len(var)}")
    genes = var.index.astype(str).tolist()
    require(var.index.is_unique and all(ENSEMBL_PATTERN.fullmatch(gene) for gene in genes), "HJL var_names must be unique stable Ensembl gene IDs")
    require("symbol" in var, "HJL var requires the exact symbol column")
    symbols = var["symbol"].astype(object).fillna("").astype(str).tolist()
    summary_bytes = summaries.read_bytes()
    source = json.loads(summary_bytes)
    require(isinstance(source, dict) and all(isinstance(value, str) for value in source.values()), "summary source must be a symbol-to-text JSON object")
    rows, available, categories = [], [], Counter()
    for gene, symbol in zip(genes, symbols):
        value = source.get(symbol) if symbol else None
        functional = value is not None and bool(value.strip()) and value.strip() != f"Gene Symbol {symbol}"
        if functional:
            description, origin = value, "GenePT_official_NCBI_UniProt_summary_exact_symbol"
            categories["functional_summary_exact_symbol"] += 1
        else:
            category = "missing_exact_symbol_summary" if value is None or not value.strip() else "source_symbol_only"
            categories[category] += 1
            description = f"Gene ID {gene}" + (f" Gene Symbol {symbol}" if symbol else "") + " [functional description unavailable]"
            origin = category + "; literal identifiers only"
        available.append(functional)
        rows.append([gene, description, symbol, str(functional).lower(), origin])
    require(fingerprint(hjl) == before, "HJL source changed while reading metadata")
    profile = {
        "hjl": before, "genes": len(genes), "all_HJL_genes_retained": True,
        "hjl_var_order_sha256_newline": sha256_bytes("\n".join(genes).encode()),
        "hjl_gene_id_symbol_metadata_sha256": sha256_bytes(compact_json(list(zip(genes, symbols))).encode()),
        "hjl_full_file_sha256_computed": False,
        "gene_order_sha256": sha256_bytes(compact_json(genes).encode()),
        "summary_source_path": str(summaries.resolve()), "summary_source_size_bytes": len(summary_bytes),
        "summary_source_sha256": sha256_bytes(summary_bytes),
        "summary_source_doi": "10.5281/zenodo.10833191",
        "summary_source_url": "https://zenodo.org/records/10833191",
        "summary_lookup": "exact HJL symbol only; no alias mapping, case folding, or generated functional text",
        "functional_description_genes": sum(available), "identifier_only_genes": len(genes) - sum(available),
        "description_categories": dict(categories),
        "duplicate_HJL_symbol_rows_after_first": int(var["symbol"].duplicated().sum()),
        "missing_HJL_symbols": sum(not symbol for symbol in symbols),
        "expression_read": False, "source_modified": False,
    }
    payload = tsv_bytes(["gene_id", "description", "symbol", "description_available", "description_source"], rows)
    return genes, available, payload, profile


def graph_tables(edges: list[Edge], genes: list[str], descriptions_available: list[bool], provenance: dict[str, Any]):
    index = {gene: position for position, gene in enumerate(genes)}
    grouped = defaultdict(list)
    counts = Counter()
    evidence_rows = []
    origin = f"{REPOSITORY}@{provenance['revision']}/{SOURCE_NAME}"
    for edge in edges:
        known = edge.source in index and edge.target in index
        self_edge = edge.source == edge.target
        if not known:
            status = "outside_HJL_gene_universe"
        elif self_edge:
            status = "source_self_interaction_not_a_prediction_edge"
        elif edge.weight == 0:
            status = "zero_confidence_not_a_positive_weighted_edge"
        else:
            status = "positive_evidence_for_canonical_graph"
        counts[status] += 1
        if known and not self_edge:
            pair = tuple(sorted((index[edge.source], index[edge.target])))
            grouped[pair].append(edge)
        evidence_rows.append([
            edge.line, edge.source, edge.target, edge.relation, edge.family,
            edge.confidence_text, repr(edge.weight), str(edge.confidence_missing).lower(),
            "unit_default_not_source_certainty" if edge.confidence_missing else "original_source_confidence",
            str(known).lower(), str(self_edge).lower(), status, origin,
        ])
    canonical = []
    connected = set()
    maximum_weights = []
    positive_source_records = 0
    zero_rows_on_positive_pairs = 0
    for (u, v), records in sorted(grouped.items()):
        positive = [edge for edge in records if edge.weight > 0]
        if not positive:
            continue
        confidence = max(edge.weight for edge in positive)
        connected.update((u, v))
        maximum_weights.append(confidence)
        positive_source_records += len(positive)
        zero_rows_on_positive_pairs += sum(edge.weight == 0 for edge in records)
        evidence = [{
            "source_csv_line": edge.line, "source_gene_id_1": edge.source,
            "source_gene_id_2": edge.target, "relation": edge.relation,
            "relation_family": edge.family, "confidence_text": edge.confidence_text,
            "confidence": edge.weight, "confidence_missing": edge.confidence_missing,
            "origin": origin,
        } for edge in records]
        canonical.append([
            genes[u], genes[v], repr(confidence), compact_json(sorted({edge.family for edge in records})),
            origin, repr(confidence), "maximum_positive_source_confidence_no_rescaling",
            len(records), compact_json(evidence),
        ])
    pairs = np.asarray([(index[row[0]], index[row[1]]) for row in canonical], dtype=np.int64).reshape(-1, 2)
    if len(pairs):
        adjacency = sparse.csr_matrix((np.ones(2 * len(pairs)),
            (np.concatenate([pairs[:, 0], pairs[:, 1]]), np.concatenate([pairs[:, 1], pairs[:, 0]]))),
            shape=(len(genes), len(genes)))
        components, assignment = connected_components(adjacency, directed=False)
        component_sizes = np.bincount(assignment)
    else:
        components, component_sizes = len(genes), np.ones(len(genes), dtype=np.int64)
    require(sum(counts.values()) == len(edges), "source-row conversion accounting mismatch")
    profile = {
        "node_count": len(genes), "canonical_undirected_edges": len(canonical),
        "source_row_status_counts": dict(counts),
        "all_source_self_interaction_rows": sum(edge.source == edge.target for edge in edges),
        "all_source_zero_confidence_rows": sum(edge.weight == 0 for edge in edges),
        "positive_source_records_in_graph": positive_source_records,
        "duplicate_positive_records_merged": positive_source_records - len(canonical),
        "zero_confidence_records_preserved_on_positive_pairs": zero_rows_on_positive_pairs,
        "connected_genes": len(connected), "isolated_genes": len(genes) - len(connected),
        "functional_description_and_connected_genes": sum(descriptions_available[node] for node in connected),
        "identifier_only_and_connected_genes": sum(not descriptions_available[node] for node in connected),
        "functional_description_and_isolated_genes": sum(value for node, value in enumerate(descriptions_available) if node not in connected),
        "identifier_only_and_isolated_genes": sum(not value for node, value in enumerate(descriptions_available) if node not in connected),
        "connected_components_including_isolates": int(components),
        "largest_component_nodes": int(component_sizes.max()),
        "edge_weight_min": min(maximum_weights) if maximum_weights else None,
        "edge_weight_max": max(maximum_weights) if maximum_weights else None,
        "edge_policy": "all audited undirected physical/colocalization families; both endpoints exact HJL stable IDs; retain every HJL node",
        "weight_policy": "strictly positive original confidence, canonical maximum over positive evidence, no normalization; no arbitrary .5/.9 threshold",
        "missing_confidence_policy": "unit weight one with missing flag, never labeled source certainty",
        "self_interaction_policy": "retain original self-PPI evidence in raw/provenance; omit from relation-prediction graph; encoder adds separate computational self loops",
        "provenance_policy": "edge_evidence.tsv preserves every original source row; each canonical edges.tsv evidence JSON preserves all records for its pair, including any zero-confidence evidence",
        "canonical_order": "u < v by unchanged HJL var order; rows lexicographically sorted by (u,v)",
        "isolated_genes_removed": False,
    }
    graph = tsv_bytes(["source", "target", "weight", "relation", "origin", "confidence",
                       "weight_basis", "evidence_record_count", "evidence"], canonical)
    evidence = tsv_bytes(["source_csv_line", "source_gene_id_1", "source_gene_id_2", "relation",
        "relation_family", "confidence_text", "parsed_weight", "confidence_missing", "weight_basis",
        "both_endpoints_in_HJL", "source_self_interaction", "conversion_status", "origin"], evidence_rows)
    return graph, evidence, profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_HJL)
    parser.add_argument("--summaries", type=Path, default=DEFAULT_SUMMARIES)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "assets/mapkg_20261126")
    parser.add_argument("--report", type=Path, default=PROJECT / "reports/mapkg_asset_profile_20261126.json")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--expected-genes", type=int, default=30031)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    paths = {
        "nodes": args.output_dir / "nodes.tsv",
        "edges": args.output_dir / "edges.tsv",
        "evidence": args.output_dir / "edge_evidence.tsv",
        "raw_profile": args.output_dir / "source/raw_profile.json",
        "report": args.report,
    }
    if not args.check and not args.overwrite:
        existing = [str(path) for path in paths.values() if path.exists()]
        require(not existing, f"outputs already exist; use --check or --overwrite: {existing}")
    source_path, provenance = pinned_sources(args.output_dir, args.revision, args.check)
    edges, raw_profile = profile_source(source_path)
    # Report relation families/ranges before descriptions or graph conversion.
    print(json.dumps({"source_rows": raw_profile["source_rows"],
                      "relation_families": raw_profile["relation_families"]}, ensure_ascii=False), flush=True)
    if not raw_profile["conversion_allowed"]:
        failure = {"schema_version": 1, "status": "conversion_stopped_unknown_or_malformed_source",
                   "source": provenance, "raw_profile": raw_profile}
        if not args.check:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_bytes(json_bytes(failure))
        raise ValueError("MAP-KG conversion stopped; inspect raw_profile errors in the report")
    genes, available, nodes, node_profile = node_table(args.input, args.summaries, args.expected_genes)
    graph, evidence, graph_profile = graph_tables(edges, genes, available, provenance)
    outputs = {paths["nodes"]: nodes, paths["edges"]: graph,
               paths["evidence"]: evidence, paths["raw_profile"]: json_bytes(raw_profile)}
    profile = {
        "schema_version": 1, "status": "assets_prepared_and_audited_no_encoding_or_training",
        "preparation_script_sha256": file_sha256(Path(__file__)),
        "source": provenance, "raw_profile": raw_profile,
        "nodes": node_profile, "graph": graph_profile,
        "outputs": {str(path.resolve()): {"size_bytes": len(payload), "sha256": sha256_bytes(payload)}
                    for path, payload in outputs.items()},
        "generated_functional_descriptions": False, "BioBERT_download_or_encoding_run": False,
        "training_run": False, "HJL_source_modified": False,
    }
    outputs[paths["report"]] = json_bytes(profile)
    if args.check:
        for path, payload in outputs.items():
            require(path.exists(), f"missing output during --check: {path}")
            require(path.stat().st_size == len(payload) and file_sha256(path) == sha256_bytes(payload),
                    f"output differs from reproduction: {path}")
        print("All MAP-KG/HJL asset bytes reproduce exactly; no writes or downloads.")
    else:
        for path, payload in outputs.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size == len(payload) and file_sha256(path) == sha256_bytes(payload):
                continue
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(payload)
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        print(json.dumps({"nodes": len(genes), "functional_descriptions": sum(available),
                          "graph": graph_profile, "report": str(args.report)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
