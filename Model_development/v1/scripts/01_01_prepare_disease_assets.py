#!/usr/bin/env python3
"""Snapshot external Open Targets disease priors; never reads patient expression.

The API is release-versioned by metadata rather than an immutable URL. Exact raw
responses, queries, timestamps and SHA256 hashes pin the downloaded snapshot.
Only direct ontology-term associations and an explicit human-genetics datasource
allowlist contribute edges. Broad dementia is never replaced by Alzheimer disease.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
V0 = ROOT.parent / "v0"
DEFAULT_OUTPUT = ROOT / "assets/disease_prior_20261201"
ENDPOINT = "https://api.platform.opentargets.org/api/v4/graphql"
PAGE_SIZE = 3000
CLASS_MAP = {"Control": 0, "ASD": 1, "Dup15q": 2, "AD": 3,
             "ALS": 4, "BD": 5, "DLB": 6, "Dementia": 7, "FTD": 8,
             "MDD": 9, "MS": 10, "PD": 11, "PSP": 12, "SCZ": 13}
MAPPINGS = {
    "ASD": ("MONDO_0005258", "autism spectrum disorder"),
    "Dup15q": ("MONDO_0012081", "15q11q13 microduplication syndrome"),
    "AD": ("MONDO_0004975", "Alzheimer disease"),
    "ALS": ("MONDO_0004976", "amyotrophic lateral sclerosis"),
    "BD": ("MONDO_0004985", "bipolar disorder"),
    "DLB": ("MONDO_0007488", "Lewy body dementia"),
    "Dementia": ("MONDO_0001627", "dementia"),
    "FTD": ("MONDO_0017276", "frontotemporal dementia"),
    "MDD": ("MONDO_0002009", "major depressive disorder"),
    "MS": (None, "multiple sclerosis"),
    "PD": ("MONDO_0005180", "Parkinson disease"),
    "PSP": ("MONDO_0019037", "progressive supranuclear palsy"),
    "SCZ": ("MONDO_0005090", "schizophrenia"),
}
# Restrict to human genetic/curated Mendelian evidence. In particular, do not use
# Europe PMC text mining, Expression Atlas, animal models, clinical precedence,
# affected pathways, or cell-line functional screens in the disease-gene arm.
ALLOWED_SOURCES = {
    "gwas_credible_sets": "human common-variant genetic association",
    "ot_genetics_portal": "human common-variant genetic association (legacy)",
    "gene_burden": "human rare-variant gene burden association",
    "eva": "ClinVar human genetic variant evidence",
    "eva_somatic": "ClinVar somatic variant evidence",
    "uniprot_variants": "UniProt curated human disease-associated variants",
    "genomics_england": "Genomics England curated disease gene panel",
    "gene2phenotype": "Gene2Phenotype curated gene-disease evidence",
    "clingen": "ClinGen curated gene-disease validity",
    "orphanet": "Orphanet curated rare-disease gene association",
}
META_QUERY = "{meta{dataVersion{year month iteration} dataPrefix enableDataReleasePrefix}}"
SCHEMA_QUERY = """{disease:__type(name:"Disease"){fields{name args{name type{kind name ofType{kind name ofType{kind name}}}}}} associatedTarget:__type(name:"AssociatedTarget"){fields{name type{kind name ofType{kind name ofType{kind name}}}}} scoredComponent:__type(name:"ScoredComponent"){fields{name type{kind name}}}}"""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    return sha_bytes(Path(path).read_bytes())


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(value)
    temporary.replace(path)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2,
                                 sort_keys=True, allow_nan=False) + "\n").encode())


def write_tsv(path, columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode())


class Snapshot:
    def __init__(self, output):
        self.output = output
        self.raw = output / "raw"
        self.raw.mkdir(parents=True, exist_ok=True)

    def query(self, label, query, *, fresh=False):
        token = sha_bytes(query.encode())[:16]
        path = self.raw / f"{label}_{token}.json"
        request_path = path.with_suffix(".request.json")
        if path.exists() and request_path.exists() and not fresh:
            details = json.loads(request_path.read_text())
            if details["query"] != query or details["response_sha256"] != sha_file(path):
                raise ValueError(f"Cached response provenance mismatch: {path}")
            payload = json.loads(path.read_bytes())
        else:
            request = urllib.request.Request(ENDPOINT,
                json.dumps({"query": query}).encode(),
                {"Content-Type": "application/json", "User-Agent": "ASD-NDD-v1-prior-audit/1.0"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=20) as response:
                        content = response.read()
                        headers = dict(response.headers.items())
                    payload = json.loads(content)
                    if payload.get("errors"):
                        raise ValueError(json.dumps(payload["errors"]))
                    break
                except (urllib.error.URLError, TimeoutError) as error:
                    if isinstance(error, urllib.error.HTTPError):
                        body = error.read()
                        atomic_bytes(self.raw / f"{label}_{token}.http_error_{attempt}.json", body)
                        if 400 <= error.code < 500 and error.code != 429:
                            raise RuntimeError(body.decode(errors="replace")) from error
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            atomic_bytes(path, content)
            atomic_json(request_path, {"endpoint": ENDPOINT, "query": query,
                "retrieved_utc": utc_now(), "response_sha256": sha_bytes(content),
                "response_bytes": len(content), "response_headers": headers})
        if payload.get("errors"):
            raise ValueError(json.dumps(payload["errors"]))
        return payload["data"], str(path.relative_to(self.output))


def collect_nodes(snapshot):
    nodes = []
    for label, class_index in CLASS_MAP.items():
        if class_index == 0:
            continue
        disease_id, expected_name = MAPPINGS[label]
        search_query = "{search(queryString:" + json.dumps(expected_name) + ",entityNames:[\"disease\"],page:{index:0,size:100}){hits{id name entity}}}"
        search, search_raw = snapshot.query(f"search_{label}", search_query)
        hits = search["search"]["hits"]
        if disease_id is None:
            exact = [hit for hit in hits if hit["name"].casefold() == expected_name.casefold()]
            if len(exact) == 1:
                disease_id = exact[0]["id"]
        row = {"class_index": class_index, "class_label": label,
               "disease_id": disease_id or "", "name": expected_name,
               "description": label, "mapping_status": "unsupported_no_exact_ontology_mapping_name_only",
               "source_url": ENDPOINT, "mapping_note": "No invented definition or gene edges.",
               "ontology_response": "", "search_response": search_raw}
        if disease_id:
            query = "{disease(efoId:" + json.dumps(disease_id) + "){id name description synonyms{terms relation} dbXRefs parents{id name}}}"
            data, raw_path = snapshot.query(f"disease_{label}", query)
            disease = data["disease"]
            if disease is None or disease["id"] != disease_id or disease["name"].casefold() != expected_name.casefold():
                raise ValueError(f"Ontology mapping changed for {label}: {disease}")
            row.update(name=disease["name"], description=disease.get("description") or disease["name"],
                       mapping_status="mapped_exact_ontology_name", source_url=f"https://platform.opentargets.org/disease/{disease_id}",
                       mapping_note="Fixed class vocabulary mapped to this ontology term; only direct associations used.",
                       ontology_response=raw_path)
            if label == "Dementia":
                row.update(mapping_status="broad_label_direct_ontology_only",
                    mapping_note="Broad dementia class. No Alzheimer-specific substitution, descendant propagation, or inferred patient etiology.")
            if label == "Dup15q":
                row.update(mapping_status="mapped_dup15q_ontology_direct_only",
                    mapping_note="Dup15q mapped to 15q11q13 microduplication syndrome; no region-derived invented gene edges.")
            if not disease.get("description"):
                row["mapping_status"] += ";definition_unavailable_name_only"
        nodes.append(row)
    columns = ["class_index", "class_label", "disease_id", "name", "description", "mapping_status", "source_url", "mapping_note", "ontology_response", "search_response"]
    write_tsv(snapshot.output / "disease_nodes.tsv", columns, nodes)
    print(json.dumps({"stage": "disease_nodes_written", "rows": len(nodes), "path": str(snapshot.output / "disease_nodes.tsv"),
                      "mappings": {r["class_label"]: r["disease_id"] for r in nodes}}, ensure_ascii=False), flush=True)
    return nodes


def collect_edges(snapshot, node, gene_ids):
    edges, evidence, counts = [], [], {}
    coverage = {"class_index": node["class_index"], "class_label": node["class_label"],
        "disease_id": node["disease_id"], "mapping_status": node["mapping_status"],
        "direct_associated_targets": 0, "allowed_source_targets": 0,
        "exact_gene_match_edges": 0, "outside_gene_universe": 0,
        "coverage_status": "no_exact_ontology_mapping", "datasource_counts": "{}", "raw_pages": "[]",
        "initial_pagination_rows": 0, "initial_unique_targets": 0,
        "initial_duplicate_rows": 0, "repair_gene_partitions": 0,
        "repair_targets_recovered": 0, "canonical_gene_partition_complete": False,
        "global_targets_still_unobserved_outside_master": 0}
    if not node["disease_id"]:
        return edges, evidence, coverage
    page, total, rows, raw_pages = 0, None, [], []
    while total is None or len(rows) < total:
        query = "{disease(efoId:" + json.dumps(node["disease_id"]) + "){associatedTargets(enableIndirect:false,page:{index:" + str(page) + ",size:" + str(PAGE_SIZE) + "}){count rows{target{id approvedSymbol} datasourceScores{id score} datatypeScores{id score}}}}}"
        data, raw_path = snapshot.query(f"associations_{node['class_label']}_{page:03d}", query)
        result = data["disease"]["associatedTargets"]
        if total is not None and total != result["count"]:
            raise ValueError("Association count changed while paginating")
        total = result["count"]
        if not result["rows"] and len(rows) < total:
            raise ValueError("Incomplete association pagination")
        for row in result["rows"]:
            row["raw_response"] = raw_path
        rows.extend(result["rows"])
        raw_pages.append(raw_path)
        page += 1
    if len(rows) != total:
        raise ValueError("Association pagination row count differs from declared total")
    # Score ties can reorder targets between offset pages. Merely discarding
    # duplicated IDs would silently lose other targets. Recover every unseen
    # canonical Ensembl gene with disjoint, explicitly ID-filtered queries.
    # Each Bs partition is smaller than the API page limit, so it needs no
    # offset pagination and exhaustively covers that requested ID set.
    observed = {}
    for row in rows:
        gene = row["target"]["id"]
        if gene in observed:
            before = {v["id"]: v["score"] for v in observed[gene]["datasourceScores"]}
            after = {v["id"]: v["score"] for v in row["datasourceScores"]}
            if before != after or observed[gene]["target"] != row["target"]:
                raise ValueError("A duplicated target changed during the fixed-release snapshot")
        else:
            observed[gene] = row
    coverage.update(initial_pagination_rows=len(rows), initial_unique_targets=len(observed),
                    initial_duplicate_rows=len(rows) - len(observed))
    if len(observed) != total:
        unseen = sorted(g for g in gene_ids if re.fullmatch(r"ENSG[0-9]{11}", g) and g not in observed)
        recovered = 0
        for start in range(0, len(unseen), 2000):
            partition = unseen[start:start + 2000]
            query = ("{disease(efoId:" + json.dumps(node["disease_id"])
                + "){associatedTargets(enableIndirect:false,Bs:"
                + json.dumps(partition, separators=(",", ":"))
                + ",page:{index:0,size:3000}){count rows{target{id approvedSymbol} datasourceScores{id score} datatypeScores{id score}}}}}")
            data, raw_path = snapshot.query(f"canonical_repair_{node['class_label']}_{start // 2000:03d}", query)
            result = data["disease"]["associatedTargets"]
            ids = [row["target"]["id"] for row in result["rows"]]
            if (result["count"] != len(ids) or len(ids) != len(set(ids))
                    or result["count"] > len(partition) or not set(ids) <= set(partition)):
                raise ValueError("Explicit canonical-gene partition was incomplete or ignored its Bs filter")
            for row in result["rows"]:
                row["raw_response"] = raw_path
                gene = row["target"]["id"]
                if gene in observed:
                    raise ValueError("Disjoint canonical repair returned an already covered target")
                observed[gene] = row
                recovered += 1
            raw_pages.append(raw_path)
            coverage["repair_gene_partitions"] += 1
        coverage["repair_targets_recovered"] = recovered
    if len(observed) > total:
        raise ValueError("Observed unique associations exceed the fixed-release API count")
    coverage["canonical_gene_partition_complete"] = True
    coverage["global_targets_still_unobserved_outside_master"] = total - len(observed)
    rows = list(observed.values())
    coverage["direct_associated_targets"] = total
    for row in rows:
        gene_id = row["target"]["id"]
        allowed = [entry for entry in row["datasourceScores"] if entry["id"] in ALLOWED_SOURCES and entry["score"] > 0]
        if not allowed:
            continue
        coverage["allowed_source_targets"] += 1
        if not re.fullmatch(r"ENSG[0-9]{11}", gene_id):
            raise ValueError(f"Unexpected target namespace: {gene_id}")
        if gene_id not in gene_ids:
            coverage["outside_gene_universe"] += 1
            continue
        for entry in allowed:
            if not math.isfinite(entry["score"]) or not 0 < entry["score"] <= 1:
                raise ValueError("Invalid source association score")
            counts[entry["id"]] = counts.get(entry["id"], 0) + 1
            evidence.append({"class_index": node["class_index"], "class_label": node["class_label"], "disease_id": node["disease_id"],
                "gene_id": gene_id, "symbol": row["target"]["approvedSymbol"], "datasource_id": entry["id"], "datasource_score": entry["score"],
                "evidence_type": ALLOWED_SOURCES[entry["id"]], "association_scope": "direct_only", "raw_response": row["raw_response"]})
        edges.append({"class_index": node["class_index"], "gene_id": gene_id, "weight": max(e["score"] for e in allowed),
            "class_label": node["class_label"], "disease_id": node["disease_id"], "relation": "has_external_human_genetic_association_with",
            "datasource_scores": json.dumps(allowed, sort_keys=True, separators=(",", ":")), "raw_response": row["raw_response"]})
    coverage.update(exact_gene_match_edges=len(edges), coverage_status="supported_direct_human_genetics" if edges else "unsupported_no_eligible_direct_human_genetic_edges",
                    datasource_counts=json.dumps(counts, sort_keys=True), raw_pages=json.dumps(raw_pages))
    print(json.dumps({"stage": "disease_edges", **{k: coverage[k] for k in ["class_label", "direct_associated_targets", "allowed_source_targets", "exact_gene_match_edges", "coverage_status"]}}), flush=True)
    return edges, evidence, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nodes-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    snapshot = Snapshot(args.output.resolve())
    class_path = V0 / "results/prepared_20261126/preparation_manifest.json"
    gene_path = V0 / "assets/full_master_prior_20261126/nodes.tsv"
    classes = json.loads(class_path.read_text())["class_to_index"]
    if classes != CLASS_MAP:
        raise ValueError("Original v0 class map changed")
    with gene_path.open() as handle:
        gene_ids = [r["gene_id"] for r in csv.DictReader(handle, delimiter="\t")]
    if len(gene_ids) != 78414 or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("Original all-gene whitelist changed")
    metadata_before, before_path = snapshot.query("metadata_before", META_QUERY)
    snapshot.query("schema", SCHEMA_QUERY)
    nodes = collect_nodes(snapshot)
    if args.nodes_only:
        return
    edges, evidence, coverage = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(collect_edges, snapshot, node, set(gene_ids)) for node in nodes]
        for future in as_completed(futures):
            e, v, c = future.result()
            edges.extend(e); evidence.extend(v); coverage.append(c)
    edges.sort(key=lambda r: (r["class_index"], r["gene_id"]))
    evidence.sort(key=lambda r: (r["class_index"], r["gene_id"], r["datasource_id"]))
    coverage.sort(key=lambda r: r["class_index"])
    metadata_after, after_path = snapshot.query("metadata_after", META_QUERY, fresh=True)
    if metadata_before != metadata_after:
        raise ValueError("Open Targets release changed during acquisition")
    write_tsv(snapshot.output / "disease_gene_edges.tsv", ["class_index", "gene_id", "weight", "class_label", "disease_id", "relation", "datasource_scores", "raw_response"], edges)
    write_tsv(snapshot.output / "disease_gene_evidence.tsv", ["class_index", "class_label", "disease_id", "gene_id", "symbol", "datasource_id", "datasource_score", "evidence_type", "association_scope", "raw_response"], evidence)
    write_tsv(snapshot.output / "disease_gene_coverage.tsv", list(coverage[0]), coverage)
    source_index = []
    for path in sorted(snapshot.raw.glob("*.request.json")):
        detail = json.loads(path.read_text())
        source_index.append({"request_file": str(path.relative_to(snapshot.output)), **detail})
    atomic_json(snapshot.output / "source_index.json", source_index)
    artifact_names = ["disease_nodes.tsv", "disease_gene_edges.tsv", "disease_gene_evidence.tsv", "disease_gene_coverage.tsv", "source_index.json"]
    files = {name: {"sha256": sha_file(snapshot.output / name), "bytes": (snapshot.output / name).stat().st_size} for name in artifact_names}
    atomic_json(snapshot.output / "manifest.json", {
        "schema_version": 1, "complete": True, "created_utc": utc_now(), "source": "Open Targets Platform GraphQL", "api_endpoint": ENDPOINT,
        "open_targets_metadata": metadata_after["meta"], "metadata_release_stable_before_after": True,
        "pinning_policy": "API URL is mutable; exact raw HTTP JSON responses and queries are cached with SHA256, and release metadata is checked before/after. No claim of immutable API endpoint.",
        "metadata_responses": [before_path, after_path], "class_to_index": CLASS_MAP, "control_class_included_as_disease_node": False,
        "disease_nodes": len(nodes), "disease_gene_edges": len(edges), "gene_universe_size": len(gene_ids),
        "original_class_manifest": {"path": str(class_path), "sha256": sha_file(class_path)},
        "original_gene_nodes": {"path": str(gene_path), "sha256": sha_file(gene_path)},
        "gene_order_sha256_newline": sha_bytes("\n".join(gene_ids).encode()),
        "association_scope": "enableIndirect:false; direct ontology-term associations only; no child disease propagation",
        "pagination_completeness": "Offset pages are checked for duplicate IDs. If duplicates reveal omitted targets, every not-yet-seen canonical Ensembl ID is covered by disjoint Bs-filtered partitions of at most2000 IDs; each partition is exhaustively validated. Canonical-gene coverage is complete. Missing targets outside the canonical gene universe are reported but not reconstructed or claimed complete.",
        "outside_universe_counts": "Observed associations only if global outside-master targets remain unobserved; retained canonical-gene edges are exhaustive under the allowed-source policy.",
        "allowed_datasources": ALLOWED_SOURCES, "weight_policy": "maximum strictly-positive original allowed datasource association score per disease-gene; no rescaling; confidence is not disease probability",
        "nonedge_policy": "Unknown association; not a proven biological negative", "gene_mapping_policy": "Exact unchanged Ensembl stable gene ID membership only; no symbols/aliases/version-stripping",
        "excluded_sources_policy": "No expression_atlas, europepmc text mining, animal models, clinical drug precedence, pathway associations, functional screens, or unlisted datasource contributes an edge.",
        "broad_dementia_policy": "Keep broad dementia text and only direct dementia ontology associations; do not substitute Alzheimer disease.",
        "dup15q_policy": "Use exact 15q11q13 microduplication ontology and direct evidence only; do not invent region gene edges.",
        "coverage": coverage, "patient_expression_read": False, "patient_differential_expression_read": False,
        "patient_diagnoses_used": "Original class vocabulary/order only; no individual patient labels used", "validation_or_test_data_used": False,
        "patient_test_overlap_audit": "External public genetic studies may overlap public cohorts; individual cohort overlap not audited. No target-cohort expression/DEG or patient labels were queried.",
        "preparation_script_sha256": sha_file(Path(__file__)), "files": files,
        "raw_response_files": {str(p.relative_to(snapshot.output)): {"sha256": sha_file(p), "bytes": p.stat().st_size} for p in sorted(snapshot.raw.glob("*.json"))},
    })
    print(json.dumps({"stage": "complete", "edges": len(edges), "output": str(snapshot.output), "unsupported_classes": [r["class_label"] for r in coverage if not r["exact_gene_match_edges"]]}), flush=True)


if __name__ == "__main__":
    main()
