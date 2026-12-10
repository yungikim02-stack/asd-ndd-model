#!/usr/bin/env python
"""Preserve UCSC Dup15q organoid counts and prepare line-grouped model inputs."""
import argparse
import gc
import gzip
import hashlib
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import anndata as ad
from anndata._io.specs import read_elem
import h5py
import numpy as np
import pandas as pd
import requests
from scipy.io import mmread
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.validation import make_donor_folds, validate_obs

BASE = "https://cells.ucsc.edu/dup15q-cortex-organoids/organoids/"
RAW = ROOT / "Common/data/raw/Perez_Dup15q_Organoids"
OUTPUT = ROOT / "Common/data/processed/dup15q_cortical_organoids_counts.h5ad"
PREFIX = "PerezDup15q_organoid:"
TABLES = ROOT / "Common/data/metadata/dup15q_organoids"
REPORT = ROOT / "Common/reports/data/dup15q_organoids_preparation.json"
MAPPING = ROOT / "LLM_pilot/models/LangCell/geneformer_001/geneformer/gene_name_id_dict.pkl"
FILES = ("dataset.json", "desc.json", "counts_features.tsv.gz", "counts_barcodes.tsv.gz",
         "meta.tsv", "counts_matrix.mtx.gz")
SEED = 20261105


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
            md5.update(block)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def download(name):
    target = RAW / name
    if target.is_file():
        return
    partial = target.with_name(name + ".part")
    offset = partial.stat().st_size if partial.exists() and name.endswith(".gz") else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with requests.get(BASE + name, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if response.headers.get("Content-Encoding") not in (None, "identity"):
            raise ValueError("Server ignored identity encoding; cannot verify/resume byte sizes.")
        if response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Unexpected download resume offset.")
            expected = int(response.headers["Content-Range"].split("/")[-1])
            mode = "ab"
        elif response.status_code == 200:
            expected = int(response.headers["Content-Length"])
            mode = "wb"
        else:
            raise ValueError(f"Unexpected HTTP status {response.status_code}")
        print(f"Downloading {name}: {expected:,} bytes", flush=True)
        with partial.open(mode) as handle:
            for block in response.iter_content(4 * 1024 * 1024):
                if block:
                    handle.write(block)
        if partial.stat().st_size != expected:
            raise ValueError(f"Incomplete download: {name}")
        info_path = RAW / "download_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        info[name] = {"url": BASE + name, "bytes": expected, "downloaded_at": now(),
                      "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified")}
        partial.replace(target)
        write_json(info_path, info)


def digest_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def digest_dataset(dataset):
    digest = hashlib.sha256()
    for start in range(0, len(dataset), 2_000_000):
        digest.update(dataset[start:start + 2_000_000].tobytes(order="C"))
    return digest.hexdigest()


def prepare_metadata(barcodes):
    # Preserve original labels, including the author's gene/cell type nomenclature.
    original = pd.read_csv(RAW / "meta.tsv", sep="\t", keep_default_na=False,
                           dtype={"Cell": str, "sample": str, "line": str})
    if not barcodes.is_unique or not original.Cell.is_unique:
        raise ValueError("Source cell IDs are not unique.")
    if set(barcodes) != set(original.Cell):
        raise ValueError("Metadata/barcode sets differ; no cells may be silently removed.")
    original = original.set_index("Cell", drop=False).loc[barcodes].copy()
    original.index = PREFIX + original.index.astype(str)
    original.index.name = "cell_id"
    obs = original.copy()
    aliases = {"cell_line_id": "line", "sample_id": "sample", "batch_capture": "capture_batch",
               "batch_sequencing": "seq_batch", "days_in_vitro": "DIV"}
    for dest, source in aliases.items():
        obs[dest] = obs[source]
    # The browser exposes line IDs, not a verified person-to-line/clone map.
    obs["source_cell_id"] = obs.Cell
    obs["cell_line_id"] = PREFIX + obs.line.astype(str)
    obs["sample_id"] = PREFIX + obs["sample"].astype(str)
    obs["donor_id"] = obs.cell_line_id
    obs["condition"] = obs.diagnosis.map({"Control": "control", "Dup15q": "Dup15q"})
    if obs.condition.isna().any():
        raise ValueError("Unexpected diagnosis labels.")
    obs["batch"] = obs.batch_capture.astype(str) + "|" + obs.batch_sequencing.astype(str)
    obs["study_id"] = "Perez_Dup15q_Organoids"
    obs["assay"] = "scRNA-seq"
    obs["biospecimen_type"] = "cortical_organoid"
    obs["brain_region"] = "dorsal_forebrain_organoid"
    obs["independent_unit"] = "iPSC_line"
    summary = validate_obs(obs)
    groups = obs[["donor_id", "condition"]].drop_duplicates()
    if (len(obs) != 106302 or obs.sample_id.nunique() != 18 or obs.cell_type.nunique() != 11
            or groups.condition.value_counts().to_dict() != {"control": 3, "Dup15q": 3}
            or obs.condition.value_counts().to_dict() != {"Dup15q": 63500, "control": 42802}
            or set(obs.days_in_vitro) != {50, 100, 150}):
        raise ValueError("Source does not match the documented organoid cohort.")
    expected_samples = obs.cell_line_id.astype(str) + "_" + obs.days_in_vitro.astype(str) + "DIV"
    if not np.array_equal(expected_samples, obs.sample_id.astype(str)):
        raise ValueError("Sample identity is inconsistent with line and culture day.")
    for key in ["condition", "sex", "source", "reprograming", "Karyotype"]:
        if obs.groupby("cell_line_id", observed=True)[key].nunique().gt(1).any():
            raise ValueError(f"Inconsistent {key} within a source line.")
    return obs, original, aliases, summary


def prepare_features():
    features = pd.read_csv(RAW / "counts_features.tsv.gz", sep="\t", header=None,
                           dtype=str, keep_default_na=False)
    if features.shape != (36601, 2):
        raise ValueError(f"Unexpected source feature shape: {features.shape}")
    var = pd.DataFrame({"feature_id": features[0], "gene_symbol": features[1],
                        "source_feature_row": np.arange(len(features))})
    var.index = pd.Index(var.feature_id.to_numpy(), name="gene_id")
    # Exact mappings from the installed official LangCell/Geneformer asset only.
    # Unknown symbols stay blank; retain all their count rows in the H5AD.
    with MAPPING.open("rb") as handle:
        mapping = pickle.load(handle)
    var["ensembl_id"] = var.gene_symbol.map(mapping).fillna("")
    var["ensembl_mapping_status"] = np.where(var.ensembl_id.eq(""), "unmapped", "exact_symbol_match")
    return var, {"path": str(MAPPING.relative_to(ROOT)), **hashes(MAPPING),
                 "method": "Exact symbol lookup in the bundled official gene_name_id_dict.pkl; no alias guessing.",
                 "source_feature_identifiers": "gene symbols, not original Ensembl IDs",
                 "mapped_feature_rows": int(var.ensembl_id.ne("").sum()),
                 "unmapped_feature_rows_retained": int(var.ensembl_id.eq("").sum()),
                 "mapped_duplicate_ensembl_rows": int(var.loc[var.ensembl_id.ne(""), "ensembl_id"].duplicated().sum())}


def save_tables(obs, var):
    TABLES.mkdir(parents=True, exist_ok=True)
    folds = make_donor_folds(obs, n_splits=3, seed=SEED)
    folds.to_csv(TABLES / "line_folds.tsv", sep="\t", index=False)
    line_keys = ["line", "cell_line_id", "donor_id", "condition", "sex", "source", "reprograming", "Karyotype"]
    lines = obs[line_keys].drop_duplicates().merge(folds, on=["donor_id", "condition"], validate="one_to_one")
    lines.to_csv(TABLES / "lines.tsv", sep="\t", index=False)
    obs.groupby(["cell_line_id", "condition", "sample_id", "days_in_vitro", "batch_capture", "batch_sequencing"], observed=True).size().rename("cells").reset_index().to_csv(
        TABLES / "samples.tsv", sep="\t", index=False)
    cell_splits = obs[["cell_line_id", "sample_id", "condition", "days_in_vitro", "cell_type"]].copy()
    cell_splits["outer_test_fold"] = obs.donor_id.map(folds.set_index("donor_id").fold).to_numpy()
    if cell_splits.groupby("cell_line_id", observed=True).outer_test_fold.nunique().ne(1).any():
        raise ValueError("A line spans multiple outer test folds.")
    for fold in range(3):
        if set(cell_splits.loc[cell_splits.outer_test_fold.eq(fold), "condition"]) != {"control", "Dup15q"}:
            raise ValueError("Each test fold must contain both conditions.")
    cell_splits.to_csv(TABLES / "cell_folds.tsv.gz", sep="\t", index=True)
    for keys, name in [(["cell_line_id", "condition", "cell_type"], "line_cell_type_counts.tsv"),
                       (["cell_line_id", "condition", "days_in_vitro", "cell_type"], "line_day_cell_type_counts.tsv")]:
        obs.groupby(keys, observed=True).size().rename("cells").reset_index().to_csv(TABLES / name, sep="\t", index=False)
    var.to_csv(TABLES / "gene_mapping.tsv.gz", sep="\t", index=True)
    pd.crosstab(obs.capture_batch, obs.diagnosis).to_csv(TABLES / "capture_batch_condition_counts.tsv", sep="\t")
    # Eligibility under the current evaluation default and an explicitly exploratory relaxation.
    counts = obs.groupby(["cell_type", "donor_id", "condition"], observed=True).size().rename("cells").reset_index()
    eligible = counts[counts.cells.ge(20)].groupby(["cell_type", "condition"], observed=True).donor_id.nunique().unstack(fill_value=0).reindex(obs.cell_type.unique(), fill_value=0)
    eligible.columns = [str(c) + "_lines_ge20cells" for c in eligible.columns]
    eligible["default_min5_per_condition_met"] = eligible.min(axis=1).ge(5)
    eligible["exploratory_min3_per_condition_met"] = eligible.filter(like="_lines_ge20cells").min(axis=1).ge(3)
    eligible.to_csv(TABLES / "cell_type_eligibility.tsv", sep="\t", index=True)
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Replace only this script's processed dataset and derived reports.")
    parser.add_argument("--verify-existing", action="store_true", help="Compare the existing input against all raw counts and annotations without rewriting it.")
    args = parser.parse_args()
    if args.overwrite and args.verify_existing:
        parser.error("Choose either --overwrite or --verify-existing.")
    if args.verify_existing and not OUTPUT.is_file():
        parser.error(f"No existing input to verify: {OUTPUT}")
    if OUTPUT.exists() and not (args.overwrite or args.verify_existing):
        parser.error(f"Already prepared: {OUTPUT}; use --overwrite to regenerate the processed copy.")
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(name)
    snapshot = json.loads((RAW / "dataset.json").read_text())
    versions = snapshot["fileVersions"]
    version_keys = {"counts_matrix.mtx.gz": "outMatrix", "counts_features.tsv.gz": "features",
                    "counts_barcodes.tsv.gz": "barcodes", "meta.tsv": "outMeta"}
    manifest = []
    for name in FILES:
        path = RAW / name
        entry = {"file": str(path.relative_to(ROOT)), "url": BASE + name,
                 "bytes": path.stat().st_size, **hashes(path)}
        if name in version_keys:
            expected = versions[version_keys[name]]
            if entry["bytes"] != expected["size"] or not entry["md5"].startswith(expected["md5"]):
                raise ValueError(f"UCSC size/MD5 prefix mismatch: {name}")
            entry["ucsc_md5_prefix"] = expected["md5"]
        manifest.append(entry)
    print("Source size and UCSC MD5 prefixes verified", flush=True)
    barcodes = pd.read_csv(RAW / "counts_barcodes.tsv.gz", sep="\t", header=None, dtype=str, keep_default_na=False)[0]
    obs, original_obs, aliases, summary = prepare_metadata(barcodes)
    var, mapping_info = prepare_features()
    with gzip.open(RAW / "counts_matrix.mtx.gz", "rt") as handle:
        header = handle.readline().strip()
    if header != "%%MatrixMarket matrix coordinate integer general":
        raise ValueError(f"Expected the author's unnormalized integer matrix, got {header}")
    print("Reading the original sparse integer counts (284,141,104 entries)", flush=True)
    with threadpool_limits(limits=4):
        matrix = mmread(RAW / "counts_matrix.mtx.gz")
    if matrix.shape != (len(var), len(obs)) or matrix.nnz != 284141104:
        raise ValueError(f"Unexpected matrix dimensions/entries: {matrix.shape}, {matrix.nnz}")
    if not np.issubdtype(matrix.data.dtype, np.integer) or matrix.data.min() < 0 or matrix.data.max() > np.iinfo(np.int32).max:
        raise ValueError("Source counts are invalid or cannot be stored losslessly as int32.")
    matrix.data = matrix.data.astype(np.int32)
    counts = matrix.T.tocsr()
    del matrix
    gc.collect()
    counts.sort_indices()
    expected_hashes = {key: digest_array(getattr(counts, key)) for key in ("data", "indices", "indptr")}
    totals = np.asarray(counts.sum(axis=1)).ravel()
    features_per_cell = np.asarray((counts > 0).sum(axis=1)).ravel()
    if not np.array_equal(totals, obs.nCount_RNA.to_numpy()) or not np.array_equal(features_per_cell, obs.nFeature_RNA.to_numpy()):
        raise ValueError("Counts disagree with source nCount_RNA or nFeature_RNA annotations.")
    if counts.nnz != 284141104:
        raise ValueError("Duplicate sparse source coordinates would change stored entries.")
    data = ad.AnnData(counts, obs=obs, var=var)
    duplicate_feature_ids = int(data.var_names.duplicated().sum())
    if duplicate_feature_ids:
        data.var_names_make_unique(join="-duplicate-")
    data.layers["counts"] = data.X
    limitations = [
        "Only 3 iPSC lines per condition; 18 line-by-DIV samples are repeated measurements, not 18 independent donors.",
        "donor_id is a line-ID compatibility alias; a person-to-line/clone mapping is not supplied by the browser and is not independently verified.",
        "Use line-grouped folds across all culture days; never random-split cells or line-by-day samples for independent evaluation.",
        "days_in_vitro is culture duration, not donor age; no donor age or isogenic matching is inferred.",
        "Source cell type, sex, diagnosis, karyotype, reprogramming and capture/sequencing batch annotations are preserved as supplied.",
        "Source cells already passed the author's study-specific selection; no additional QC/filtering/normalization was applied here.",
        "Existing evaluation defaults require 5 donors per condition and will skip these cell types; min-donors=3 is an exploratory line-level analysis only.",
        "Reprogramming, source tissue, batch and maturation can confound diagnosis; 6 lines cannot establish robust donor generalization.",
        "This is an observational Dup15q vs control cohort, not paired isogenic perturbation ground truth.",
        "Ensembl IDs are derived annotations, not source IDs; unmapped feature rows remain present and model vocabulary filtering must be reported.",
    ]
    data.uns.update({"study_id": "Perez_Dup15q_Organoids", "source_url": BASE,
                     "publication_doi": "10.1038/s41467-025-61184-4", "bioproject": "PRJNA1017130",
                     "processing": "Format conversion only; no additional cell/gene filtering, normalization, log transform, subsampling or integration.",
                     "count_storage": "int32 author UMI counts in X and layers/counts",
                     "metadata_aliases_json": json.dumps(aliases), "gene_mapping_json": json.dumps(mapping_info),
                     "source_manifest_json": json.dumps(manifest), "split_group_key": "cell_line_id",
                     "limitations": limitations})
    report = {"status": "author_counts_converted_and_roundtrip_verified", "prepared_at": now(),
              "source_url": BASE, "paper": "https://www.nature.com/articles/s41467-025-61184-4",
              "doi": "10.1038/s41467-025-61184-4", "bioproject": "PRJNA1017130",
              "source_files": manifest, "output": str(OUTPUT.relative_to(ROOT)),
              "cells": data.n_obs, "genes": data.n_vars, "nnz": int(counts.nnz),
              "cells_by_condition": summary["cells_by_condition"], "cells_by_type": summary["cells_by_type"],
              "lines_by_condition": summary["donors_by_condition"], "line_day_samples": int(obs.sample_id.nunique()),
              "culture_days": sorted(map(int, obs.days_in_vitro.unique())), "cell_types": int(obs.cell_type.nunique()),
              "split_group": "cell_line_id", "donor_id_basis": "iPSC line proxy, not verified person ID",
              "additional_cell_filtering": False, "additional_gene_filtering": False, "normalization": False,
              "source_feature_id_duplicates": duplicate_feature_ids,
              "duplicate_gene_symbols_retained": int(var.gene_symbol.duplicated().sum()),
              "zero_library_cells_retained": int((totals == 0).sum()),
              "source_nCount_RNA_mismatch_cells": int((totals != obs.nCount_RNA.to_numpy()).sum()),
              "source_nFeature_RNA_mismatch_cells": int((features_per_cell != obs.nFeature_RNA.to_numpy()).sum()),
              "gene_mapping": mapping_info, "count_storage": "int32 in X and layers/counts",
              "csr_sha256": expected_hashes, "limitations": limitations}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT if args.verify_existing else OUTPUT.with_name(OUTPUT.name + ".part")
    if not args.verify_existing:
        print(f"Writing {OUTPUT}: {data.shape}, {counts.nnz:,} nonzero entries", flush=True)
        data.write_h5ad(temporary, compression="gzip", compression_opts=4)
    del data, counts
    gc.collect()
    print("Verifying every saved count and sparse index, source annotations and cell/feature order", flush=True)
    with h5py.File(temporary, "r") as saved:
        for node in ("X", "layers/counts"):
            for key, expected in expected_hashes.items():
                if digest_dataset(saved[node][key]) != expected:
                    raise ValueError(f"Roundtrip count mismatch: {node}/{key}")
        saved_obs, saved_var = read_elem(saved["obs"]), read_elem(saved["var"])
        pd.testing.assert_frame_equal(saved_obs[original_obs.columns], original_obs,
                                      check_dtype=False, check_categorical=False)
        pd.testing.assert_frame_equal(saved_var.reset_index(drop=True), var.reset_index(drop=True),
                                      check_dtype=False, check_categorical=False)
        pd.testing.assert_frame_equal(saved_obs[obs.columns], obs, check_dtype=False, check_categorical=False)
        if not np.array_equal(saved_obs.source_cell_id, barcodes.to_numpy()) or not np.array_equal(saved_obs.index, PREFIX + barcodes.to_numpy()) or not saved_var.index.is_unique:
            raise ValueError("Invalid saved cell order or feature IDs.")
    if not args.verify_existing:
        temporary.replace(OUTPUT)
    folds = save_tables(obs, var)
    report.update({"all_source_metadata_values_preserved": True, "all_source_features_preserved": True,
                   "full_sparse_count_roundtrip_verified": True, "source_QC_totals_match_all_cells": True,
                   "line_folds": str((TABLES / "line_folds.tsv").relative_to(ROOT)),
                   "folds": folds.to_dict("records"), "fold_seed": SEED, "output_bytes": OUTPUT.stat().st_size})
    write_json(TABLES / "source_manifest.json", {"prepared_at": now(), "files": manifest, "gene_mapping": mapping_info})
    if args.verify_existing:
        report["status"] = "existing_input_independently_verified_against_author_counts"
    write_json(REPORT.with_name("dup15q_organoids_reverification.json") if args.verify_existing else REPORT, report)
    print(json.dumps({key: report[key] for key in ("status", "output", "cells", "genes", "lines_by_condition", "line_day_samples", "cell_types", "output_bytes")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
