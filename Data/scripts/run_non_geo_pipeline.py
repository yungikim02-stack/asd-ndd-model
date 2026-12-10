#!/usr/bin/env python3
"""Restartable non-GEO conversion -> unchanged common per-library QC.

Existing Wamsley/Perez external conversions are reused, never duplicated.
BrainScope QC waits for an explicit capture-unit policy. Known alternate
public distributions are excluded with row accounting, not concatenated.
"""
from pathlib import Path
import argparse
import dataclasses
import datetime
import fcntl
import gc
import hashlib
import json
import os
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False) + "\n")
    os.replace(temp, path)


def safe_key(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:24]


def default_policy():
    return {"schema_version": 2, "date_KST": "2026-11-26",
        "macnair_validation_s2019": "prefer_original_schirmer_raw",
        "macnair_s2019_evidence": str(ROOT / "metadata/macnair_s2019_schirmer_capture_overlap_20261126.json"),
        "brainscope_excluded_cohorts": ["Velmeshev_et_al", "UCLA-ASD"],
        "brainscope_alternative_route_reason": "Original full Velmeshev/Wamsley RNA distributions selected; do not count their alternate brainSCOPE study route as independent cells.",
        "brainscope_qc_mode": "raw_reference",
        "hwang_snrna_qc_mode": "raw_reference",
        "hwang_snrna_reference_reason": "Strict physical-capture policy: author MS-prefix libraries combine HHT/HNT FASTQ aliases whose physical capture correspondence is not public; retain native RNA counts and complete author clinical metadata as reference only.",
        "hwang_snrna_capture_evidence": str(ROOT / "metadata/non_geo_capture_identity_audit_20261126.json"),
        "user_capture_policy": "option1_actual_capture_verified_only_main_master",
        "brainscope_modes": {"raw_reference": "Retain native expression as separate reference, not QC master", "file_level_qc": "User-approved approximate per-provided-file QC; not asserted verified physical capture"}}


def load_policy(path):
    path = Path(path)
    if not path.exists():
        write_json(path, default_policy())
    return json.loads(path.read_text())


def external_conversion_active(status_path):
    path = Path(status_path)
    if not path.exists():
        return False
    state = json.loads(path.read_text())
    if state.get("status") not in ("running", "initializing", "validating"):
        return False
    try:
        os.kill(int(state["pid"]), 0)
        return True
    except (KeyError, ValueError, OSError):
        return False


def entry_input_rows(entry, raw_root):
    """Metadata-only axis accounting for origin-excluded/reference entries."""
    import h5py
    from prepare_non_geo_sources import open_text, read_mtx_header
    path = Path(entry["path"])
    if path.is_file():
        with h5py.File(path, "r") as handle:
            return int(handle["X"].attrs["shape"][0])
    if entry["parent_source_id"] == "brainscope":
        archive = Path(raw_root) / "brainscope/snrna_expr_matrices.zip"
        with open_text(archive, entry["entry"]) as stream:
            first = stream.readline().rstrip("\r\n").split("\t")
        if first[0].lower() != "featurekey":
            raise ValueError("unknown brainSCOPE header semantics")
        return len(first) - 1
    if entry["parent_source_id"] == "hwang2025_snrna":
        archive = Path(raw_root) / "hwang2025_ptsd_mdd_zenodo/snRNA-seq.zip"
        with open_text(archive, "RNA_cellnames.txt") as stream:
            return sum(bool(line.strip()) for line in stream)
    return None


def preserve_brainscope_reference(raw_root, reference_root, progress=None):
    """Byte-preserving, bounded copy of author count archive and metadata."""
    import zipfile
    source = Path(raw_root) / "brainscope"; target = Path(reference_root)
    proof = target / "reference_manifest_20261126.json"
    if proof.exists():
        saved = json.loads(proof.read_text())
        if not saved.get("complete") or any(not Path(r["path"]).is_file() or Path(r["path"]).stat().st_size != r["bytes"] for r in saved["files"]):
            raise ValueError("reference preservation proof no longer matches files")
        return saved
    target.mkdir(parents=True, exist_ok=True); records = []
    for name in ["snrna_expr_matrices.zip", "PEC2_sample_metadata.txt", "raw_sequencing_data_links.xlsx"]:
        original = source / name
        if not original.exists():
            continue
        output = target / name; partial = Path(str(output) + ".partial")
        if output.exists() or partial.exists():
            raise FileExistsError("unverified reference final/partial already exists")
        before = original.stat(); digest = hashlib.sha256(); written = 0
        with original.open("rb") as stream, partial.open("xb") as destination:
            while True:
                block = stream.read(8 * 1024 * 1024)
                if not block:
                    break
                destination.write(block); digest.update(block); written += len(block)
                if progress and (written % (128 * 1024 * 1024) == 0 or written == before.st_size):
                    progress({"stage": "preserving_brainscope_reference", "file": name, "copied_bytes": written, "total_bytes": before.st_size})
        if written != before.st_size or original.stat().st_mtime_ns != before.st_mtime_ns:
            raise RuntimeError("reference source changed or copy size mismatched")
        if name.endswith(".zip"):
            with zipfile.ZipFile(original) as a, zipfile.ZipFile(partial) as b:
                compare = lambda z: [(m.filename, m.file_size, m.CRC) for m in z.infolist()]
                if compare(a) != compare(b):
                    raise RuntimeError("reference ZIP member inventory changed during copy")
        os.replace(partial, output)
        records.append({"source": str(original), "path": str(output), "bytes": written, "sha256_of_copied_bytes": digest.hexdigest()})
    result = {"complete": True, "scope": "native_author_reference_not_uniform_common_QC_master",
        "user_policy": "actual_capture_verified_only_main_master", "files": records,
        "original_source_files_modified": False, "common_QC_applied": False}
    write_json(proof, result)
    return result


def origin_disposition(entry, policy, raw_root):
    parent = entry["parent_source_id"]
    if parent == "hwang2025_snrna" and policy.get("hwang_snrna_qc_mode") == "raw_reference":
        rows = entry_input_rows(entry, raw_root)
        proof_path = ROOT / "reference/hwang_snrna/reference_manifest_20261126.json"
        if not proof_path.is_file():
            raise ValueError("Hwang reference-only disposition requires a completed physical reference manifest")
        proof = json.loads(proof_path.read_text())
        if not proof.get("complete") or not proof.get("files") or any(not Path(r["path"]).is_file() or Path(r["path"]).stat().st_size != r["bytes"] for r in proof["files"]):
            raise ValueError("Hwang physical reference proof is incomplete or no longer matches files")
        if int(proof.get("RNA_cells", -1)) != rows:
            raise ValueError("Hwang reference cell-axis proof differs from the native source")
        archive = next((r for r in proof["files"] if Path(r["path"]).name == "snRNA-seq.zip"), None)
        if archive is None or not archive.get("sha256_of_copied_bytes"):
            raise ValueError("Hwang physical reference proof lacks native archive/hash")
        return {"source_id": entry["source_id"], "parent_source_id": parent,
            "source_input_rows": rows, "QC_source_rows": 0, "origin_excluded_rows": 0,
            "reference_only_rows": rows, "pending_rows": 0, "status": "excluded_source_scope",
            "origin_audit_status": "resolved", "reason": policy["hwang_snrna_reference_reason"],
            "origin_evidence": [policy["hwang_snrna_capture_evidence"], str(proof_path)],
            "raw_reference": archive["path"], "raw_reference_sha256": archive["sha256_of_copied_bytes"],
            "reference_manifest": str(proof_path), "common_QC_applied": False}
    if parent != "brainscope":
        return None
    rows = entry_input_rows(entry, raw_root)
    base = {"source_id": entry["source_id"], "parent_source_id": parent, "source_input_rows": rows,
        "QC_source_rows": 0, "origin_excluded_rows": 0, "reference_only_rows": 0, "pending_rows": 0}
    if entry["cohort"] in policy.get("brainscope_excluded_cohorts", []):
        return {**base, "status": "excluded_duplicate_source", "origin_excluded_rows": rows,
            "origin_audit_status": "resolved", "reason": policy["brainscope_alternative_route_reason"],
            "origin_evidence": [str(ROOT / "metadata/brainscope_ucla_wamsley_capture_audit_20261126.json")]}
    mode = policy.get("brainscope_qc_mode", "pending_user_decision")
    if mode == "raw_reference":
        return {**base, "status": "excluded_source_scope", "reference_only_rows": rows,
            "origin_audit_status": "resolved", "reason": "User selected separate raw reference; physical capture identity unavailable for uniform per-capture Scrublet.",
            "raw_reference": str(ROOT / "reference/brainscope/snrna_expr_matrices.zip")}
    if mode != "file_level_qc":
        return {**base, "status": "pending_user_capture_policy", "pending_rows": rows,
            "origin_audit_status": "pending", "reason": "Do not apply file-level approximation before user answer"}
    return None


def preserve_hwang_snrna_reference(raw_root, reference_root, progress=None):
    """Keep native author count ZIP and official complete clinical metadata physically."""
    import zipfile
    target = Path(reference_root); target.mkdir(parents=True, exist_ok=True)
    proof = target / "reference_manifest_20261126.json"
    if proof.exists():
        saved = json.loads(proof.read_text())
        if not saved.get("complete") or not saved.get("files") or any(not Path(r["path"]).is_file() or Path(r["path"]).stat().st_size != r["bytes"] for r in saved["files"]):
            raise ValueError("Hwang reference proof no longer matches physical files")
        return saved
    sources = [
        Path(raw_root) / "hwang2025_ptsd_mdd_zenodo/snRNA-seq.zip",
        ROOT / "metadata/hwang_public_metadata/Supp_Data_Table_1_Sample_metadata.txt",
        ROOT / "metadata/hwang_complete_author_sample_aliases_20261126.tsv",
        ROOT / "metadata/hwang_complete_clinical_join_20261126.json",
        ROOT / "metadata/non_geo_capture_identity_audit_20261126.json",
    ]
    records = []
    for original in sources:
        if not original.is_file():
            raise FileNotFoundError(f"required Hwang reference source missing: {original}")
        output = target / original.name; partial = Path(str(output) + ".partial")
        if output.exists() or partial.exists():
            raise FileExistsError(f"unverified Hwang reference file exists: {output}")
        before = original.stat(); digest = hashlib.sha256(); written = 0
        with original.open("rb") as stream, partial.open("xb") as destination:
            while True:
                block = stream.read(8 * 1024 * 1024)
                if not block:
                    break
                destination.write(block); digest.update(block); written += len(block)
                if progress and (written % (128 * 1024 * 1024) == 0 or written == before.st_size):
                    progress({"stage": "preserving_hwang_snrna_reference", "file": original.name,
                        "copied_bytes": written, "total_bytes": before.st_size})
        if written != before.st_size or original.stat().st_mtime_ns != before.st_mtime_ns:
            raise RuntimeError("Hwang source changed or reference byte count mismatched")
        if original.suffix == ".zip":
            with zipfile.ZipFile(original) as a, zipfile.ZipFile(partial) as b:
                inventory = lambda z: [(m.filename, m.file_size, m.CRC) for m in z.infolist()]
                if inventory(a) != inventory(b):
                    raise RuntimeError("Hwang reference ZIP inventory changed")
        os.replace(partial, output)
        records.append({"source": str(original), "path": str(output), "bytes": written,
            "sha256_of_copied_bytes": digest.hexdigest(), "source_mtime_ns": before.st_mtime_ns})
    from prepare_non_geo_sources import open_text
    with open_text(sources[0], "RNA_cellnames.txt") as stream:
        source_cells = sum(bool(line.strip()) for line in stream)
    clinical = json.loads((ROOT / "metadata/hwang_complete_clinical_join_20261126.json").read_text())
    if int(clinical["RNA_cells"]) != source_cells or int(clinical["RNA_cells_clinical_match"]) != source_cells:
        raise ValueError("Hwang clinical/source RNA axes do not agree")
    result = {"complete": True, "scope": "native_author_reference_not_uniform_common_QC_master",
        "user_policy": "actual_capture_verified_only_main_master", "files": records,
        "original_source_files_modified": False, "common_QC_applied": False,
        "RNA_cells": source_cells, "clinical_metadata": "complete official Table 1; all native RNA cells exact alias matched",
        "physical_capture_limitation": "HHT/HNT FASTQ aliases are not publicly resolved to one physical capture"}
    write_json(proof, result)
    return result


def prepare_multiome_prescreen(entry, raw_root, staging_root, progress=None):
    """Avoid creating millions of empty-droplet observation strings per library."""
    import h5py
    import numpy as np
    import pandas as pd
    from anndata._io.specs import read_elem
    from prepare_non_geo_sources import safe_extract_members, standardize_obs, CSRCountWriter
    from source_readers import read_h5ad_rows
    from stream_mtx_prescreen import build_prescreen_cache
    library = entry["library"]; prefix = f"{library}/outs/raw_feature_bc_matrix"
    archive = Path(raw_root) / "hwang2025_ptsd_mdd_zenodo/snMultiome.zip"
    extracted = Path(staging_root) / "hwang_multiome"
    names = [f"{prefix}/{key}" for key in ["matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz"]]
    safe_extract_members(archive, names, extracted, reuse_verified=True)
    folder = extracted / prefix
    proof = build_prescreen_cache({"matrix": folder / "matrix.mtx.gz", "features": folder / "features.tsv.gz", "barcodes": folder / "barcodes.tsv.gz"},
        entry["source_id"], cache_root=Path(staging_root) / "multiome_lower_prescreen")
    candidate = Path(proof["candidate_h5ad"])
    with h5py.File(candidate, "r") as handle:
        original = read_elem(handle["obs"]); var = read_elem(handle["var"])
    cells = original.index.astype(str).tolist()
    meta = pd.DataFrame({"cell": cells})
    obs, _ = standardize_obs(meta, cells, "hwang2025_snmultiome", cell_column="cell", library_default=library, region_default="DLPFC")
    obs["source_original_row"] = original.source_original_row.to_numpy()
    obs["counts_kind"] = "raw_integer_counts"
    writer = CSRCountWriter(entry["path"], obs, var, {"source_paths": [str(archive), str(candidate)],
        "counts_kind": "raw_integer_counts", "only_approved_lower_prescreen": True,
        "all_barcode_audit": proof["all_barcode_audit"], "original_barcode_axis": str(proof["source_shape_genes_by_barcodes"][1]),
        "lower_filter_rejected_barcodes": str(proof["lower_filter_rejected_barcodes"])})
    try:
        for start in range(0, len(cells), 1024):
            stop = min(len(cells), start + 1024)
            writer.append(read_h5ad_rows(candidate, "X", np.arange(start, stop)))
        result = writer.finish(); result["lower_prescreen"] = proof
        return result
    except BaseException:
        writer.close_failed(); raise


def convert_entry(entry, raw_root, staging_root, progress=None):
    from prepare_non_geo_sources import (prepare_ucsc, prepare_other_mtx, prepare_hwang_snrna,
        prepare_brainscope_entry)
    parent = entry["parent_source_id"]; output = entry["path"]
    if Path(output).is_file():
        return {"output": output, "reused_conversion": True}
    if parent in ("wamsley2024_ucsc", "perez2025_dup15q_ucsc"):
        return prepare_ucsc(parent, output, raw_root=raw_root, progress=progress)
    if parent == "hwang2025_snrna":
        return prepare_hwang_snrna(output, raw_root=raw_root, staging_dir=Path(staging_root) / "hwang_snrna", progress=progress)
    if parent == "hwang2025_snmultiome":
        return prepare_multiome_prescreen(entry, raw_root, staging_root, progress)
    if parent == "brainscope":
        return prepare_brainscope_entry(entry["entry"], output, raw_root=raw_root, progress=progress)
    return prepare_other_mtx(parent, output, raw_root=raw_root, progress=progress)


def qc_converted_entry(entry, reference, config, output_root, policy, *, processor=None, progress=None):
    """Call frozen QC unchanged; exact source row positions remain count rows."""
    import numpy as np
    import pandas as pd
    from prepare_non_geo_sources import load_source_metadata
    from qc_h5ad_sources import process_library
    loaded = load_source_metadata(entry); obs = loaded["obs"].copy(); var = loaded["var"]
    source_id = entry["source_id"]; source_input_rows = len(obs)
    # Frozen QC concatenates obs without its index; preserve the experimental key.
    obs["cell_id"] = obs.index.astype(str)
    if not np.array_equal(obs.source_row.to_numpy(dtype=np.int64), np.arange(len(obs))):
        raise ValueError("converted source_row must be its physical count-file row; original rows have a separate column")
    excluded = np.zeros(len(obs), dtype=bool); evidence = []
    if entry["parent_source_id"] == "macnair2025_ms_validation" and policy.get("macnair_validation_s2019") == "prefer_original_schirmer_raw":
        excluded = obs.library_id.astype(str).str.rsplit("::", n=1).str[-1].str.startswith("s2019_").to_numpy()
        evidence = [policy["macnair_s2019_evidence"]]
        target = ROOT / "metadata/non_geo_origin_exclusions_20261126/macnair2025_ms_validation.s2019.tsv.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        obs.loc[excluded].to_csv(target, sep="\t", index=False, compression="gzip")
    positions = np.flatnonzero(~excluded)
    available = obs.iloc[positions].library_id.notna() & obs.iloc[positions].library_id.astype(str).ne("")
    if not available.all():
        raise ValueError("a converted RNA cell lacks an author library/sample/file QC unit")
    source_cache = {source_id: ({"source_id": source_id, "path": entry["path"], "matrix_key": "X"}, obs, var)}
    summaries = []; process = process_library if processor is None else processor
    grouped = obs.iloc[positions].groupby("library_id", observed=True, sort=False).indices
    for library, relative in grouped.items():
        selected = positions[relative]
        if progress:
            progress({"stage": "QC", "source_id": source_id, "library_id": str(library), "planned_source_libraries": len(grouped), "completed_source_libraries": len(summaries)})
        directory = Path(output_root) / safe_key(library)
        summary = process(str(library), [(source_id, selected)], source_cache, reference, directory, config)
        summaries.append({"source_id": source_id, "parent_source_id": entry["parent_source_id"], **summary})
    accounted = sum(int(s.get("input_cells", 0)) for s in summaries)
    if accounted != len(positions):
        raise RuntimeError("per-library QC row accounting mismatch")
    failures = [s for s in summaries if str(s.get("status", "")).startswith("blocked") or s.get("status") == "excluded_scrublet_failure"]
    disposition = {"source_id": source_id, "parent_source_id": entry["parent_source_id"],
        "source_input_rows": source_input_rows, "QC_source_rows": len(positions),
        "origin_excluded_rows": int(excluded.sum()), "reference_only_rows": 0, "pending_rows": 0,
        "origin_audit_status": "resolved", "origin_evidence": evidence,
        "status": "QC_complete" if not failures else "unresolved_QC_failure",
        "QC_completed_libraries": len(summaries), "QC_failed_libraries": len(failures),
        "kept_cells": sum(int(s.get("kept_cells", 0)) for s in summaries),
        "reason": "All provided rows covered by frozen common QC or explicit alternate-source exclusion"}
    return disposition, summaries


def main():
    from common_qc import QCConfig
    from frozen_gene_reference import load_frozen_reference
    from prepare_non_geo_sources import RAW, build_source_queue, build_converted_h5ad_queue
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=str(RAW))
    parser.add_argument("--output-root", default=str(ROOT / "processed/libraries_non_geo"))
    parser.add_argument("--policy", default=str(ROOT / "manifests/non_geo_origin_policy_20261126.json"))
    parser.add_argument("--source-ids", nargs="*")
    parser.add_argument("--max-entries", type=int)
    args = parser.parse_args()
    lock = (ROOT / "reports/non_geo_pipeline_20261126.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_queue = build_source_queue(args.raw_root)
    expanded = build_converted_h5ad_queue(source_queue, ROOT / "staging/non_geo_converted")
    write_json(ROOT / "manifests/non_geo_sources_20261126.json", source_queue)
    write_json(ROOT / "manifests/h5ad_non_geo_converted_20261126.json", expanded)
    config = QCConfig(); reference = load_frozen_reference(); started = time.perf_counter()
    state = {"status": "running", "pid": os.getpid(), "started_UTC": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_groups_planned": len(source_queue["sources"]), "entries_planned": len(expanded["entries"]),
        "completed_libraries": 0, "kept_cells": 0, "input_QC_cells": 0, "criteria": dataclasses.asdict(config),
        "CPU_threads": 2, "GPU_used": False}
    dispositions = {}; summaries = []; mutex = threading.RLock(); stop = threading.Event()
    def emit(update=None):
        with mutex:
            if update:
                state.update(update)
            state["elapsed_seconds"] = time.perf_counter() - started
            state["heartbeat_UTC"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            write_json(ROOT / "reports/non_geo_qc_status_20261126.json", state)
    def heartbeat():
        while not stop.wait(30):
            emit()
    thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
    def save_dispositions():
        write_json(ROOT / "reports/non_geo_entry_dispositions_20261126.json", {"schema_version": 1,
            "entries": list(dispositions.values()), "coverage_identity": "input=QC_source+origin_excluded+reference_only+pending",
            "QC_failures_are_not_successful_exclusions": True})
    def progress(update):
        emit(update)
    entries = [entry for entry in expanded["entries"] if not args.source_ids or entry["parent_source_id"] in args.source_ids]
    deferred = []; processed = 0
    try:
        for entry in entries:
            if args.max_entries is not None and processed >= args.max_entries:
                break
            policy = load_policy(args.policy); key = entry["source_id"]
            emit({"active_entry": key, "stage": "planning"})
            if entry["parent_source_id"] == "brainscope" and policy.get("brainscope_qc_mode") == "raw_reference":
                preserve_brainscope_reference(args.raw_root, ROOT / "reference/brainscope", progress)
            if entry["parent_source_id"] == "hwang2025_snrna" and policy.get("hwang_snrna_qc_mode") == "raw_reference":
                preserve_hwang_snrna_reference(args.raw_root, ROOT / "reference/hwang_snrna", progress)
            decision = origin_disposition(entry, policy, args.raw_root)
            if decision is not None:
                dispositions[key] = decision; save_dispositions(); processed += 1
                continue
            path = Path(entry["path"])
            if not path.exists() and entry["parent_source_id"] in ("wamsley2024_ucsc", "perez2025_dup15q_ucsc") and external_conversion_active(ROOT / "reports/non_geo_conversion_status_20261126.json"):
                emit({"stage": "waiting_for_owned_external_conversion", "active_entry": key})
                while not path.exists() and external_conversion_active(ROOT / "reports/non_geo_conversion_status_20261126.json"):
                    time.sleep(30)
            try:
                emit({"stage": "conversion", "active_entry": key})
                converted = convert_entry(entry, args.raw_root, ROOT / "staging/non_geo_extract", progress)
                emit({"stage": "QC", "active_entry": key})
                decision, rows = qc_converted_entry(entry, reference, config, args.output_root, policy, progress=progress)
                decision["conversion"] = converted
                dispositions[key] = decision; summaries.extend(rows)
                state["completed_libraries"] = len(summaries)
                state["kept_cells"] = sum(int(s.get("kept_cells", 0)) for s in summaries)
                state["input_QC_cells"] = sum(int(s.get("input_cells", 0)) for s in summaries)
            except Exception as error:
                try:
                    unresolved_rows = entry_input_rows(entry, args.raw_root)
                except Exception:
                    unresolved_rows = None
                dispositions[key] = {"source_id": key, "parent_source_id": entry["parent_source_id"],
                    "status": "unresolved_processing_failure", "origin_audit_status": "pending",
                    "source_input_rows": unresolved_rows, "QC_source_rows": 0,
                    "origin_excluded_rows": 0, "reference_only_rows": 0,
                    "pending_rows": unresolved_rows, "error": f"{type(error).__name__}: {error}"}
                write_json(ROOT / "reports/non_geo_errors" / f"{safe_key(key)}.json", {"entry": entry, "traceback": traceback.format_exc()})
            processed += 1; save_dispositions(); emit()
            write_json(ROOT / "reports/non_geo_all_conversion_status_20261126.json", {"entries": list(dispositions.values()), "completed_entry_count": processed, "all_source_groups": 9})
            print(json.dumps({"source_id": key, "status": dispositions[key]["status"], "completed_libraries": len(summaries), "kept_cells": state["kept_cells"]}, ensure_ascii=False), flush=True)
            gc.collect()
        if deferred:
            # W/P normally finish while W's74libraries undergo QC. Restartable
            # explicit pending state is safer than a second converter process.
            for entry in deferred:
                dispositions[entry["source_id"]] = {"source_id": entry["source_id"], "parent_source_id": entry["parent_source_id"],
                    "status": "deferred_external_conversion", "origin_audit_status": "pending",
                    "source_input_rows": None, "QC_source_rows": 0, "origin_excluded_rows": 0,
                    "reference_only_rows": 0, "pending_rows": None, "reason": "ExistingexternalW/Pjob owns conversion; reruncoordinatorafteratomicfileexists"}
        unresolved = [row for row in dispositions.values() if row["status"].startswith(("pending", "unresolved", "deferred"))]
        status = "complete" if not unresolved and len(dispositions) == len(entries) else "finished_with_unresolved_sources"
        if args.max_entries is not None and processed < len(entries):
            status = "pilot_limit_completed"
        emit({"status": status, "unresolved_entries": len(unresolved), "entries_accounted": len(dispositions)})
        save_dispositions()
        write_json(ROOT / "reports/non_geo_libraries_20261126.json", {"libraries": summaries})
        write_json(ROOT / "reports/non_geo_all_conversion_status_20261126.json", {"status": status, "entries": list(dispositions.values()), "source_groups_planned": 9})
    finally:
        stop.set(); thread.join(timeout=2)


if __name__ == "__main__":
    main()
