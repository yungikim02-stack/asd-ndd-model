#!/usr/bin/env python3
"""Select externally supported genes for full-master SysVI without patient data.

Only the frozen v1 Open Targets direct human-genetics snapshot is used. Each
disease receives one turn per round, ranked by its original association weight
(descending), then stable canonical gene ID. Previously selected genes are
skipped and exhausted diseases contribute no invented replacements. Exactly
the requested number of distinct genes is required; HVG filling is forbidden.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


DISEASES = ["ASD", "Dup15q", "AD", "ALS", "BD", "DLB", "Dementia",
            "FTD", "MDD", "MS", "PD", "PSP", "SCZ"]


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "inode": stat.st_ino, "sha256": _sha(path)}


def _json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def _tsv(path, frame):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    frame.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def _balanced_round_robin(candidates, class_order, n_genes):
    """One highest-score unselected gene per supported disease per round."""
    if not isinstance(n_genes, int) or isinstance(n_genes, bool) or n_genes < 1:
        raise ValueError("n_genes must be a positive integer")
    if candidates.gene_id.nunique() < n_genes:
        raise ValueError(f"Only {candidates.gene_id.nunique()} externally supported common genes; "
                         f"cannot select {n_genes} without unsupported filling")
    if candidates.duplicated(["class_label", "gene_id"]).any():
        raise ValueError("Disease/gene candidates must be unique before ranking")
    queues, offsets = {}, {}
    for label in class_order:
        frame = candidates.loc[candidates.class_label.eq(label)].sort_values(
            ["weight", "gene_id"], ascending=[False, True], kind="stable")
        queues[label] = frame.to_dict(orient="records")
        offsets[label] = 0
    selected, rows, round_number = set(), [], 0
    while len(selected) < n_genes:
        round_number += 1
        progressed = False
        for label in class_order:
            queue = queues[label]
            offset = offsets[label]
            while offset < len(queue) and queue[offset]["gene_id"] in selected:
                offset += 1
            offsets[label] = offset
            if offset == len(queue):
                continue
            row = queue[offset]
            offsets[label] += 1
            selected.add(row["gene_id"])
            rows.append({"selection_rank": len(rows) + 1, "gene_id": row["gene_id"],
                         "selection_class_label": label,
                         "selection_class_index": int(row["class_index"]),
                         "selection_score": float(row["weight"]),
                         "selection_disease_rank": offset + 1,
                         "selection_round": round_number})
            progressed = True
            if len(selected) == n_genes:
                break
        if not progressed:
            raise RuntimeError("All supported disease queues exhausted before requested gene count")
    return pd.DataFrame(rows)


def _validated_assets(edges_path, nodes_path):
    edges_path, nodes_path = Path(edges_path).resolve(), Path(nodes_path).resolve()
    assets = edges_path.parent
    if nodes_path.parent != assets:
        raise ValueError("Frozen disease edges and ontology nodes must share an asset directory")
    evidence_path, source_manifest_path = assets / "disease_gene_evidence.tsv", assets / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text())
    if source_manifest.get("complete") is not True:
        raise ValueError("Frozen external disease snapshot is incomplete")
    for flag in ["patient_expression_read", "patient_differential_expression_read", "validation_or_test_data_used"]:
        if source_manifest.get(flag) is not False:
            raise ValueError(f"External selector forbids patient-derived inputs: {flag}")
    if source_manifest.get("source") != "Open Targets Platform GraphQL":
        raise ValueError("Expected the frozen v1 Open Targets snapshot")
    paths = [edges_path, nodes_path, evidence_path]
    for path in paths:
        if _sha(path) != source_manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Frozen external snapshot changed: {path.name}")
    nodes = pd.read_csv(nodes_path, sep="\t", keep_default_na=False)
    edges = pd.read_csv(edges_path, sep="\t", keep_default_na=False)
    evidence = pd.read_csv(evidence_path, sep="\t", keep_default_na=False)
    if nodes.sort_values("class_index").class_label.tolist() != DISEASES:
        raise ValueError("All 13 original non-Control disease classes must remain explicit")
    if nodes.sort_values("class_index").class_index.tolist() != list(range(1, 14)):
        raise ValueError("Original disease class indices changed")
    if not set(edges.class_label) <= set(DISEASES) or not set(evidence.class_label) <= set(DISEASES):
        raise ValueError("Control or an unsupported disease entered the external candidates")
    if edges.duplicated(["class_label", "gene_id"]).any():
        raise ValueError("Frozen disease/gene edges are duplicated")
    if evidence.duplicated(["class_label", "gene_id", "datasource_id"]).any():
        raise ValueError("Frozen disease/gene/source evidence is duplicated")
    if not evidence.association_scope.eq("direct_only").all():
        raise ValueError("Indirect disease associations are not allowed")
    allowed = set(source_manifest["allowed_datasources"])
    if not set(evidence.datasource_id) <= allowed:
        raise ValueError("Evidence outside frozen human-genetics datasource policy")
    for values in [edges.weight.to_numpy(), evidence.datasource_score.to_numpy()]:
        if not np.isfinite(values).all() or not ((values > 0) & (values <= 1)).all():
            raise ValueError("External confidence scores must be finite in (0,1]")
    node_map = nodes.set_index("class_label")
    for frame in [edges, evidence]:
        for label, group in frame.groupby("class_label", sort=False):
            expected = node_map.loc[label]
            if (not group.class_index.eq(expected.class_index).all()
                    or not group.disease_id.eq(expected.disease_id).all()
                    or not str(expected.disease_id).strip()):
                raise ValueError(f"Disease ontology or class-index mismatch for {label}")
    source_scores = evidence.groupby(["class_label", "gene_id"]).datasource_score.max()
    edge_scores = edges.set_index(["class_label", "gene_id"]).weight
    if set(source_scores.index) != set(edge_scores.index):
        raise ValueError("External edge and source-evidence pairs do not agree")
    if not np.allclose(source_scores.sort_index().to_numpy(), edge_scores.sort_index().to_numpy(),
                       rtol=0, atol=1e-12):
        raise ValueError("Edge confidence is not the maximum original allowed source score")
    return nodes, edges, evidence, source_manifest, paths + [source_manifest_path]


def select_disease_genes(common_gene_table, edges_path, nodes_path, out_dir, n_genes=3000):
    """Write disease_genes.tsv and evidence/coverage plus return its manifest.

    ``common_gene_table`` is the audited intersection of every QC library axis,
    with ``gene_id`` and original master ``gene_index``/``source_gene_index``.
    No expression matrix, patient labels, DE results, or HVG tables are read.
    """
    common_gene_table, out_dir = Path(common_gene_table).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes, edges, evidence, source_manifest, source_paths = _validated_assets(edges_path, nodes_path)
    source_paths.insert(0, common_gene_table)
    sources = {str(path): _identity(path) for path in source_paths}
    code_sha = _sha(__file__)
    manifest_path = out_dir / "disease_gene_selection_manifest.json"
    settings = {"n_genes": n_genes, "disease_class_order": DISEASES,
                "ranking": "original per-disease association weight descending, canonical gene_id ascending",
                "allocation": "one unselected gene per disease per round; exhausted queues skip; duplicates count once"}
    if manifest_path.exists():
        cached = json.loads(manifest_path.read_text())
        if (not cached.get("complete") or cached.get("sources") != sources
                or cached.get("settings") != settings or cached.get("code_sha256") != code_sha):
            raise ValueError("Existing disease selection belongs to different code, inputs or settings")
        for name, record in cached["files"].items():
            if _sha(out_dir / name) != record["sha256"]:
                raise ValueError(f"Selected disease-gene artifact changed: {name}")
        return cached
    common = pd.read_csv(common_gene_table, sep="\t", keep_default_na=False)
    index_name = "gene_index" if "gene_index" in common else "source_gene_index"
    if "gene_id" not in common or index_name not in common:
        raise ValueError("Audited common genes require gene_id and original master gene index")
    if common.gene_id.duplicated().any() or common[index_name].duplicated().any():
        raise ValueError("Audited common gene IDs and master indices must be unique")
    positions = pd.to_numeric(common[index_name], errors="raise").to_numpy()
    if not np.isfinite(positions).all() or not ((positions >= 0) & (positions == positions.astype(np.int64))).all():
        raise ValueError("Original master gene indices must be nonnegative integers")
    gene_positions = dict(zip(common.gene_id, positions.astype(np.int64).tolist()))
    candidates = edges.loc[edges.gene_id.isin(gene_positions)].copy()
    selected = _balanced_round_robin(candidates, DISEASES, n_genes)
    selected_ids = set(selected.gene_id)
    candidates["gene_index"] = candidates.gene_id.map(gene_positions)
    candidates["selected"] = candidates.gene_id.isin(selected_ids)
    candidates = candidates.sort_values(["class_index", "weight", "gene_id"], ascending=[True, False, True])
    candidates["rank_within_disease_common_candidates"] = candidates.groupby("class_label", sort=False).cumcount() + 1
    selected_evidence = evidence.loc[evidence.gene_id.isin(selected_ids)].copy()
    selected_evidence = selected_evidence.sort_values(["class_index", "gene_id", "datasource_id"])
    evidence_groups = {gene: frame for gene, frame in selected_evidence.groupby("gene_id", sort=False)}
    associated = {gene: frame.sort_values("class_index") for gene, frame in
                  candidates.loc[candidates.selected].groupby("gene_id", sort=False)}
    annotation = []
    for gene in selected.gene_id:
        ev, associations = evidence_groups[gene], associated[gene]
        annotation.append({"gene_id": gene, "gene_index": gene_positions[gene],
            "source_gene_index": gene_positions[gene],
            "symbol": "|".join(sorted(set(ev.symbol) - {""})),
            "max_external_score": float(associations.weight.max()),
            "associated_class_labels": "|".join(associations.class_label),
            "evidence_sources": "|".join(sorted(ev.datasource_id.unique())),
            "evidence_record_count": len(ev),
            "disease_associations_json": json.dumps([
                {"class_label": row.class_label, "disease_id": row.disease_id,
                 "weight": float(row.weight), "raw_response": row.raw_response,
                 "datasource_scores": json.loads(row.datasource_scores)}
                for row in associations.itertuples()], ensure_ascii=False, separators=(",", ":"))})
    selected = selected.merge(pd.DataFrame(annotation), on="gene_id", validate="one_to_one")
    selected = selected.sort_values("selection_rank").reset_index(drop=True)
    coverage = []
    for node in nodes.sort_values("class_index").itertuples():
        all_edges = edges.loc[edges.class_label.eq(node.class_label)]
        eligible = candidates.loc[candidates.class_label.eq(node.class_label)]
        count = int(eligible.gene_id.nunique())
        coverage.append({"class_index": int(node.class_index), "class_label": node.class_label,
            "disease_id": node.disease_id, "mapping_status": node.mapping_status,
            "frozen_direct_candidate_genes": int(all_edges.gene_id.nunique()),
            "common_measured_candidate_genes": count,
            "selection_turn_contributions": int(selected.selection_class_label.eq(node.class_label).sum()),
            "selected_genes_with_direct_support": int(eligible.selected.sum()),
            "all_eligible_genes_included": bool(count > 0 and eligible.selected.all()),
            "status": "supported" if count else "no_direct_edges_in_frozen_snapshot" if len(all_edges) == 0 else "no_common_measured_candidates"})
    coverage = pd.DataFrame(coverage)
    # Hash raw source responses used by the final selection, without querying APIs.
    raw_files = {}
    asset_dir = Path(edges_path).resolve().parent
    for relative in sorted(selected_evidence.raw_response.unique()):
        path = (asset_dir / relative).resolve()
        if not path.is_relative_to(asset_dir) or relative not in source_manifest.get("raw_response_files", {}):
            raise ValueError("Selected source response lacks frozen external provenance")
        expected = source_manifest["raw_response_files"][relative]
        if path.stat().st_size != expected["bytes"] or _sha(path) != expected["sha256"]:
            raise ValueError(f"Frozen raw association response changed: {relative}")
        raw_files[relative] = expected
    for path in source_paths:
        if _identity(path) != sources[str(path)]:
            raise RuntimeError("External selection input changed during processing")
    tables = {"disease_genes.tsv": selected, "disease_gene_candidates.tsv": candidates,
              "disease_gene_selection_evidence.tsv": selected_evidence,
              "disease_gene_coverage.tsv": coverage}
    for name, frame in tables.items():
        _tsv(out_dir / name, frame)
    result = {"complete": True, "created_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "code_sha256": code_sha, "settings": settings, "sources": sources,
        "common_measured_genes": len(common), "candidate_unique_genes": int(candidates.gene_id.nunique()),
        "candidate_disease_gene_pairs": len(candidates), "selected_genes": len(selected),
        "gene_file": str(out_dir / "disease_genes.tsv"),
        "gene_index_semantics": "Original raw-count full-master column index; selection_rank retains disease-balanced score order. Sort gene_index only when constructing model input.",
        "supported_disease_classes": coverage.loc[coverage.common_measured_candidate_genes.gt(0), "class_label"].tolist(),
        "unsupported_disease_classes": coverage.loc[coverage.common_measured_candidate_genes.eq(0), "class_label"].tolist(),
        "disease_coverage": coverage.to_dict(orient="records"),
        "balance_interpretation": "Equal selection turns among diseases with remaining distinct candidates, not identical final associated-gene counts. Sparse diseases exhaust naturally; cross-disease genes remain unique.",
        "patient_expression_read": False, "patient_diagnoses_used": False,
        "patient_differential_expression_read": False, "validation_or_test_data_used": False,
        "HVG_fill_used": False, "new_external_queries": False,
        "external_source": source_manifest["source"], "association_scope": "direct_only",
        "allowed_datasources": source_manifest["allowed_datasources"],
        "limitations": ["Disease association scores rank evidence and are not disease probabilities or causal effect sizes.",
                         "MS has no exact ontology mapping in the frozen v1 snapshot and therefore supplies zero genes; this is a source-mapping limitation, not evidence that MS has no associated genes.",
                         "Only genes present on every audited QC library feature axis are eligible. Sparse disease coverage is not supplemented with inferred neighborhood or HVG genes."],
        "verified_raw_response_files": raw_files,
        "files": {name: {"path": str(out_dir / name), "sha256": _sha(out_dir / name)} for name in tables}}
    _json(manifest_path, result)
    return result
