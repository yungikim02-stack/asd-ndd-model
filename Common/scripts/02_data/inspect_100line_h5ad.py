#!/usr/bin/env python3
"""Read-only H5AD metadata audit; expression values are never read by default.

Requires only h5py and numpy. Optional counts sampling is restricted to the
explicitly named /layers/counts layer and is not a full-matrix validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import socket

import h5py
import numpy as np


ALIASES = {
    "donor": ["donor", "donor_id", "cell.line.ident", "cell_line", "cell_line_id", "line_id", "individual_id", "participant_id", "subject_id"],
    "diagnosis": ["diagnosis_label", "diagnosis", "condition", "aff", "dx", "disease_status", "disease"],
    "type": ["cell_subtype", "fine.cell.type", "cell.type.forplot", "cell.type", "cell_type", "celltype", "annotation"],
    "time": ["activation_time", "time.ident", "stimulation_time", "time_point", "timepoint", "time"],
    "batch": ["batch", "seq.batch.ident", "lib.ident", "library_id", "capture_id", "pool_id", "sample_id", "library", "capture", "pool"],
}
ROLES = ["donor", "time", "type", "batch", "diagnosis"]
GROUP_HEADERS = ["donor", "activation_time", "cell_subtype", "batch", "diagnosis_label"]
MISSING = {"", "na", "n/a", "nan", "none", "null", "<na>", "not_available"}


def text_value(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", errors="replace")
    value = str(value).strip()
    return None if value.lower() in MISSING else value


def attr_text(node, name, default=""):
    value = node.attrs.get(name, default)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def read_vector(node):
    """Decode AnnData vectors, preserving categorical missing values explicitly."""
    problems = []
    if isinstance(node, h5py.Dataset):
        if node.ndim != 1:
            raise ValueError(f"Expected a one-dimensional vector at {node.name}")
        raw = node[()]
        cache = {}
        result = np.empty(len(raw), dtype=object)
        for i, value in enumerate(raw):
            cleaned = text_value(value)
            result[i] = cache.setdefault(cleaned, cleaned)
        return result, problems
    if "codes" in node and "categories" in node:
        codes = np.asarray(node["codes"][()])
        categories, category_problems = read_vector(node["categories"])
        problems.extend(category_problems)
        if codes.ndim != 1 or codes.dtype.kind not in "iu":
            raise ValueError(f"Invalid categorical codes at {node.name}")
        invalid = (codes < -1) | (codes >= len(categories))
        if invalid.any():
            problems.append(f"{node.name}: {int(invalid.sum())} categorical codes out of range")
        result = np.full(len(codes), None, dtype=object)
        valid = (codes >= 0) & ~invalid
        result[valid] = categories[codes[valid]]
        return result, problems
    if "values" in node and "mask" in node:
        values, problems = read_vector(node["values"])
        mask = np.asarray(node["mask"][()])
        if mask.ndim != 1 or len(mask) != len(values) or not np.isin(mask, [False, True]).all():
            raise ValueError(f"Invalid nullable mask at {node.name}")
        values[mask.astype(bool)] = None
        return values, problems
    raise ValueError(f"Unsupported vector encoding {attr_text(node, 'encoding-type')!r} at {node.name}")


def vector_summary(values):
    counts = Counter(values)
    return {"n_values": len(values), "missing": counts.pop(None, 0), "n_distinct_nonmissing": len(counts),
            "most_common": [{"value": key, "n_cells": count} for key, count in counts.most_common(30)]}


def matrix_schema(node):
    result = {"path": node.name, "encoding": attr_text(node, "encoding-type"), "values_read": False}
    if isinstance(node, h5py.Dataset):
        result.update(storage="dense", shape=list(node.shape), dtype=str(node.dtype))
    else:
        shape = node.attrs.get("shape")
        result.update(storage="sparse" if all(k in node for k in ["data", "indices", "indptr"]) else "group",
                      shape=None if shape is None else [int(v) for v in shape],
                      components={k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                  for k, v in node.items() if isinstance(v, h5py.Dataset)})
    return result


def write_tsv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(headers)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])


def sorted_items(counter):
    return sorted(counter.items(), key=lambda item: tuple("" if v is None else str(v) for v in (item[0] if isinstance(item[0], tuple) else (item[0],))))


def duplicate_ids(values):
    return [(key, count) for key, count in Counter(values).items() if key is not None and count > 1]


def provenance_evidence(group, max_depth=3):
    found = []
    visited = 0

    def walk(node, depth):
        nonlocal visited
        if depth > max_depth or visited >= 300:
            return
        for key in node:
            if visited >= 300:
                break
            child = node[key]
            visited += 1
            if any(token in child.name.lower() for token in ["doublet", "singlet", "scrublet", "scdbl", "scvi", "harmony", "log1p", "normaliz", "provenance", "matrix_notes", "inventory", "x_name", "conversion"]):
                item = {"path": child.name, "encoding": attr_text(child, "encoding-type")}
                if isinstance(child, h5py.Dataset) and child.shape == ():
                    value = child[()]
                    if np.asarray(value).nbytes <= 4096:
                        item["scalar_value"] = text_value(value)
                found.append(item)
            if isinstance(child, h5py.Group):
                walk(child, depth + 1)

    walk(group, 0)
    return {"matching_keys": found, "nodes_inspected": visited, "depth_limit": max_depth, "truncated": visited >= 300}


def sample_counts(node, n_values):
    """Bounded storage-value sample, never an assertion of full counts validity."""
    def windows(total):
        count = min(n_values, total)
        n_windows = min(16, count)
        if not n_windows:
            return []
        quotient, remainder = divmod(count, n_windows)
        sizes = [quotient + (i < remainder) for i in range(n_windows)]
        spans, consumed = [], 0
        for i, size in enumerate(sizes):
            gap = i * (total - count) // (n_windows - 1) if n_windows > 1 else (total - count) // 2
            start = consumed + gap
            spans.append([int(start), int(start + size)])
            consumed += size
        return spans

    if isinstance(node, h5py.Group):
        if "data" not in node:
            raise ValueError("Counts layer has no supported data storage")
        data = node["data"]
        total = int(data.size)
        spans = windows(total)
        values = np.concatenate([np.asarray(data[start:stop], dtype=float) for start, stop in spans]) if spans else np.array([], dtype=float)
        sampling_unit = "stored sparse values; implicit zeros not sampled"
    else:
        if node.ndim != 2:
            raise ValueError("Counts layer is not two-dimensional")
        total = int(node.size)
        spans = windows(total)
        pieces = []
        for start, stop in spans:
            cursor = start
            while cursor < stop:
                row, col = divmod(cursor, node.shape[1])
                width = min(stop - cursor, node.shape[1] - col)
                pieces.append(np.asarray(node[row, col:col + width], dtype=float))
                cursor += width
        values = np.concatenate(pieces) if pieces else np.array([], dtype=float)
        sampling_unit = "dense entries"
    finite = np.isfinite(values)
    nonnegative = bool((values >= 0).all())
    integer = bool(np.isclose(values, np.rint(values), atol=1e-6, rtol=0).all())
    return {"path": node.name, "requested_values": n_values, "sampled_values": len(values), "stored_population_values": total,
            "sampling_unit": sampling_unit, "storage_value_windows_start_stop": spans, "finite": bool(finite.all()), "nonnegative": nonnegative, "integer_valued": integer,
            "minimum": float(values.min()) if len(values) and finite.all() else None,
            "maximum": float(values.max()) if len(values) and finite.all() else None,
            "full_matrix_validity": "not_checked", "raw_count_provenance": "layer name only; verify source conversion documentation"}


def audit(input_path, output_dir, qc_table=None, sample_count_values=0):
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_table = Path(qc_table) if qc_table else input_path.with_name("LiangDuan_100line_cell_counts_qc.tsv")
    report = {"schema_version": 1, "host": socket.gethostname(), "inspection_time": datetime.now().astimezone().isoformat(),
              "input": str(input_path.resolve()), "source_access": "read_only", "expression_payload_read_by_default": False,
              "errors": [], "warnings": [], "matrix_value_validation": "not_checked",
              "donor_identity": "distinct metadata IDs; one-to-one identity with independent people is not verified",
              "diagnosis_label_mapping": "original labels preserved; no numeric or disease-label remapping"}
    errors, warnings = report["errors"], report["warnings"]
    arrays, inventory, group_counts = {}, [], Counter()

    def load(node, expected=None):
        try:
            values, issues = read_vector(node)
            errors.extend(issues)
            if expected is not None and len(values) != expected:
                raise ValueError(f"{node.name}: length {len(values)} != n_obs {expected}")
            return values
        except (ValueError, TypeError, KeyError, OSError) as exc:
            errors.append(str(exc))
            return None

    try:
        stat = input_path.stat()
        report["input_stat"] = {"size_bytes": stat.st_size, "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}
        with h5py.File(input_path, "r") as source:
            if "obs" not in source or "var" not in source:
                raise ValueError("H5AD must contain obs and var")
            obs, var = source["obs"], source["var"]
            obs_index, var_index = attr_text(obs, "_index", "_index"), attr_text(var, "_index", "_index")
            cell_ids = load(obs[obs_index]) if obs_index in obs else None
            gene_ids = load(var[var_index]) if var_index in var else None
            if cell_ids is None or gene_ids is None:
                raise ValueError("Unable to read obs or var index")
            n_obs, n_vars = len(cell_ids), len(gene_ids)
            report.update(n_cells=n_obs, n_genes=n_vars)
            for label, values in [("cell", cell_ids), ("gene", gene_ids)]:
                duplicates = duplicate_ids(values)
                missing = sum(value is None for value in values)
                report[f"{label}_ids"] = {"missing": missing, "duplicate_ids": len(duplicates), "duplicate_extra_rows": sum(n - 1 for _, n in duplicates)}
                write_tsv(output_dir / f"duplicate_{label}_ids.tsv", [f"{label}_id", "n_occurrences"], duplicates)
                if duplicates or missing:
                    errors.append(f"{label} IDs contain {len(duplicates)} duplicated IDs and {missing} missing IDs")

            columns = [key for key in obs if key != obs_index]
            report["metadata_columns"] = columns
            candidates = {role: [key for key in aliases if key in columns] for role, aliases in ALIASES.items()}
            chosen = {role: values[0] if values else None for role, values in candidates.items()}
            report["metadata_candidates"], report["selected_columns"] = candidates, chosen
            doublet_columns = [key for key in columns if any(token in key.lower() for token in ["doublet", "singlet", "scrublet", "scdbl", "multiplet"])]
            selected = set(sum(candidates.values(), []) + doublet_columns)
            for key in columns:
                node = obs[key]
                item = {"column": key, "path": node.name, "encoding": attr_text(node, "encoding-type"),
                        "storage": "dataset" if isinstance(node, h5py.Dataset) else "group",
                        "shape": list(node.shape) if isinstance(node, h5py.Dataset) else None}
                if key in selected:
                    values = load(node, n_obs)
                    if values is not None:
                        arrays[key] = values
                        item["summary"] = vector_summary(values)
                inventory.append(item)
            report["metadata_inventory"] = inventory
            report["candidate_summaries"] = {role: {key: vector_summary(arrays[key]) for key in keys if key in arrays} for role, keys in candidates.items()}
            role_arrays = {}
            for role in ROLES:
                key = chosen[role]
                role_arrays[role] = arrays.get(key, np.full(n_obs, None, dtype=object))
                if key not in arrays:
                    (warnings if role == "batch" else errors).append(f"Missing readable {role} metadata column")
                elif any(value is None for value in role_arrays[role]):
                    (warnings if role == "batch" else errors).append(f"Missing values in selected {role} column {key}")
            group_counts = Counter(zip(*(role_arrays[role] for role in ROLES)))
            donor_rows, donor_time_rows = [], []
            donors, donor_times = {}, {}
            donors_per_dx, cells_per_dx = defaultdict(set), Counter()
            for group, count in group_counts.items():
                donor, time, subtype, batch, diagnosis = group
                cells_per_dx[diagnosis] += count
                if donor is None:
                    continue
                if diagnosis is not None:
                    donors_per_dx[diagnosis].add(donor)
                for mapping, key in [(donors, donor), (donor_times, (donor, time))]:
                    entry = mapping.setdefault(key, {"n_cells": 0, "diagnoses": Counter(), "times": set(), "types": set(), "batches": set()})
                    entry["n_cells"] += count
                    entry["diagnoses"][diagnosis] += count
                    entry["times"].add(time)
                    entry["types"].add(subtype)
                    entry["batches"].add(batch)
            conflicts, time_conflicts = [], []
            for mapping, rows, is_time in [(donors, donor_rows, False), (donor_times, donor_time_rows, True)]:
                for key, entry in sorted_items(mapping):
                    labels = [label for label in entry["diagnoses"] if label is not None]
                    conflict = len(labels) > 1
                    if conflict:
                        (time_conflicts if is_time else conflicts).append(list(key) if is_time else key)
                    prefix = list(key) if is_time else [key]
                    rows.append(prefix + [entry["n_cells"], len(labels), json.dumps(sorted(labels)), entry["diagnoses"].get(None, 0), conflict,
                                          json.dumps(sorted(str(v) for v in entry["times"] if v is not None)),
                                          len(entry["types"] - {None}), len(entry["batches"] - {None})])
            report["donors"] = {"distinct_nonmissing_ids": len(donors), "by_original_diagnosis": {key: len(value) for key, value in donors_per_dx.items()},
                                "cells_by_original_diagnosis": {"<MISSING>" if k is None else k: v for k, v in cells_per_dx.items()},
                                "diagnosis_conflicts": conflicts, "donor_time_diagnosis_conflicts": time_conflicts,
                                "n_time_levels_distribution": dict(Counter(str(len(v["times"] - {None})) for v in donors.values()))}
            if conflicts:
                errors.append(f"{len(conflicts)} donor IDs have conflicting diagnosis labels across cells/times")
            if time_conflicts:
                errors.append(f"{len(time_conflicts)} donor/time groups have conflicting diagnosis labels")
            if len(donors_per_dx) < 2:
                errors.append("Fewer than two nonmissing diagnosis labels; clinical comparison not ready")
            if len(donors) != 100:
                warnings.append(f"Observed {len(donors)} donor IDs; filename's 100-line scope is not a verified 100-person count")
            if any(str(label).replace(".", "", 1).lstrip("-").isdigit() for label in donors_per_dx):
                warnings.append("Numeric diagnosis labels require documented coding before clinical interpretation")
            summary_headers = ["n_cells", "n_diagnoses", "diagnosis_labels", "missing_diagnosis_cells", "diagnosis_conflict", "activation_times", "n_cell_types", "n_batches"]
            write_tsv(output_dir / "donor_summary.tsv", ["donor"] + summary_headers, donor_rows)
            write_tsv(output_dir / "donor_time_summary.tsv", ["donor", "activation_time"] + summary_headers, donor_time_rows)

            batch_rows = []
            batch_single_label = {}
            for key in candidates["batch"]:
                if key not in arrays:
                    continue
                groups = Counter(zip(arrays[key], role_arrays["diagnosis"]))
                batch_donors = defaultdict(set)
                for batch, dx, donor in zip(arrays[key], role_arrays["diagnosis"], role_arrays["donor"]):
                    if donor is not None:
                        batch_donors[(batch, dx)].add(donor)
                batch_labels = defaultdict(set)
                for (batch, dx), count in sorted_items(groups):
                    batch_rows.append([key, batch, dx, count, len(batch_donors[(batch, dx)])])
                    if batch is not None and dx is not None:
                        batch_labels[batch].add(dx)
                batch_single_label[key] = {"n_nonmissing_batches": len(batch_labels), "single_diagnosis_batches": sorted(batch for batch, labels in batch_labels.items() if len(labels) == 1)}
            report["batch_diagnosis_coverage"] = batch_single_label
            for key, coverage in batch_single_label.items():
                if coverage["single_diagnosis_batches"]:
                    warnings.append(f"Batch column {key}: {len(coverage['single_diagnosis_batches'])} of {coverage['n_nonmissing_batches']} groups contain one diagnosis only; assess batch/diagnosis confounding")
            write_tsv(output_dir / "batch_diagnosis_counts.tsv", ["metadata_column", "batch", "diagnosis_label", "n_cells", "n_donor_ids"], batch_rows)
            report["doublet_evidence"] = {"columns": {key: vector_summary(arrays[key]) for key in doublet_columns if key in arrays},
                                         "singlet_status": "not_independently_verified" if doublet_columns else "unknown_no_doublet_columns",
                                         "interpretation": "Column names/annotations are evidence, not proof that a singlet filter was applied."}
            if not doublet_columns:
                warnings.append("No doublet/singlet metadata column found; doublet-removal status remains unknown")
            report["provenance_evidence"] = provenance_evidence(source["uns"]) if "uns" in source else {"matching_keys": [], "uns_present": False}
            report["normalization_provenance"] = "No scVI/Harmony/expression-unit inference from filename or matrix existence. Review conversion provenance."

            matrices = []
            if "X" in source:
                matrices.append(matrix_schema(source["X"]))
            if "layers" in source:
                matrices.extend(matrix_schema(node) for node in source["layers"].values())
            if "raw" in source and "X" in source["raw"]:
                matrices.append(matrix_schema(source["raw/X"]))
            report["matrix_schemas"] = matrices
            for schema in matrices:
                shape = schema["shape"]
                if shape is None or len(shape) != 2 or shape[0] != n_obs or (not schema["path"].startswith("/raw/") and shape[1] != n_vars):
                    errors.append(f"Matrix shape mismatch at {schema['path']}: {shape}, obs/var={n_obs}/{n_vars}")
                if schema["storage"] == "sparse":
                    parts = schema["components"]
                    if parts["data"]["shape"] != parts["indices"]["shape"]:
                        errors.append(f"Sparse data/indices length mismatch at {schema['path']}")
                    if shape is not None and len(shape) == 2:
                        pointer_dim = 0 if "csr" in schema["encoding"] else 1 if "csc" in schema["encoding"] else None
                        if pointer_dim is not None and parts["indptr"]["shape"] != [shape[pointer_dim] + 1]:
                            errors.append(f"Sparse indptr length mismatch at {schema['path']}")
            if sample_count_values:
                if "layers/counts" in source:
                    result = sample_counts(source["layers/counts"], sample_count_values)
                    report["counts_value_sample"] = result
                    report["matrix_value_validation"] = "sample_only_layers/counts"
                    if not all(result[key] for key in ["finite", "nonnegative", "integer_valued"]):
                        errors.append("Sample from layers/counts contains invalid count values")
                else:
                    warnings.append("Counts sample requested but /layers/counts absent; X/raw were not assumed to be counts")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append(f"Unable to complete H5AD inspection: {exc}")

    write_tsv(output_dir / "metadata_columns.tsv", ["column", "path", "encoding", "storage", "shape", "n_values", "missing", "n_distinct_nonmissing"],
              [[v["column"], v["path"], v["encoding"], v["storage"], json.dumps(v["shape"]), *[v.get("summary", {}).get(k) for k in ["n_values", "missing", "n_distinct_nonmissing"]]] for v in inventory])
    write_tsv(output_dir / "donor_time_type_batch_diagnosis_counts.tsv", GROUP_HEADERS + ["n_cells"], [list(key) + [count] for key, count in sorted_items(group_counts)])
    qc = {"path": str(qc_table.resolve()), "exists": qc_table.is_file()}
    mismatches = []
    if qc["exists"]:
        try:
            with qc_table.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                qc_columns = reader.fieldnames or []
                qc_roles = {role: next((alias for alias in ALIASES[role] if alias in qc_columns), None) for role in ROLES}
                comparison_roles = [role for role in ROLES if qc_roles[role] and report.get("selected_columns", {}).get(role)]
                qcounts, total, n_rows = Counter(), 0, 0
                for row in reader:
                    raw_count = float(row["n_cells"])
                    if not np.isfinite(raw_count) or raw_count < 0 or raw_count != int(raw_count):
                        raise ValueError("QC n_cells must be nonnegative integers")
                    count = int(raw_count)
                    total += count
                    n_rows += 1
                    qcounts[tuple(text_value(row[qc_roles[role]]) for role in comparison_roles)] += count
                qc.update(n_rows=n_rows, total_n_cells=total, h5ad_n_cells=report.get("n_cells"), total_matches_h5ad=total == report.get("n_cells"),
                          comparison_roles=comparison_roles, selected_qc_columns=qc_roles)
                if not qc["total_matches_h5ad"]:
                    errors.append(f"QC total {total} differs from H5AD n_obs {report.get('n_cells')}")
                if "donor" in comparison_roles and group_counts:
                    projected = Counter()
                    indices = [ROLES.index(role) for role in comparison_roles]
                    for key, count in group_counts.items():
                        projected[tuple(key[i] for i in indices)] += count
                    for key in sorted(set(projected) | set(qcounts), key=str):
                        if projected[key] != qcounts[key]:
                            mismatches.append([json.dumps(dict(zip(comparison_roles, key)), ensure_ascii=False), projected[key], qcounts[key]])
                    qc["mismatching_groups"] = len(mismatches)
                    if mismatches:
                        errors.append(f"QC group counts differ for {len(mismatches)} groups; original labels were not remapped")
                else:
                    qc["group_comparison"] = "not_run_no_shared_donor_key_or_H5AD_groups"
        except (ValueError, TypeError, KeyError, OSError) as exc:
            qc["error"] = str(exc)
            errors.append(f"QC table could not be validated: {exc}")
    else:
        warnings.append("Sibling QC table absent; H5AD/TSV cell counts were not cross-checked")
    report["qc_table"] = qc
    write_tsv(output_dir / "qc_group_mismatches.tsv", ["group_keys", "h5ad_n_cells", "qc_n_cells"], mismatches)
    report["status"] = "needs_correction" if errors else "metadata_checks_passed_with_warnings" if warnings else "metadata_checks_passed"
    report["analysis_ready"] = False if errors else "metadata_only; confirm person identity, singlet and matrix provenance before training"
    (output_dir / "inspection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qc-table", type=Path, help="Default: sibling LiangDuan_100line_cell_counts_qc.tsv")
    parser.add_argument("--sample-count-values", type=int, default=0, help="Optional 0..100000 stored-value sample from /layers/counts only")
    args = parser.parse_args()
    if not 0 <= args.sample_count_values <= 100000:
        parser.error("--sample-count-values must be in 0..100000")
    report = audit(args.input, args.output_dir, args.qc_table, args.sample_count_values)
    print(json.dumps({key: report.get(key) for key in ["status", "host", "n_cells", "n_genes", "donors", "errors", "warnings"]}, ensure_ascii=False, indent=2))
    print(f"Report: {(args.output_dir / 'inspection.json').resolve()}")
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
