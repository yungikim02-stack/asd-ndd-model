#!/usr/bin/env python
"""Download the author-deposited ASD cohort and convert counts without filtering."""
import argparse
import gc
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import zipfile

import anndata as ad
from anndata._io.specs import read_elem
import h5py
import numpy as np
import pandas as pd
import requests
from scipy.io import mmread
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "Common/data/raw/Velmeshev2019"
SOURCE_URL = "https://cells.ucsc.edu/autism/"
ARCHIVE = RAW / "rawMatrix.zip"
OUTPUT = ROOT / "Common/data/processed/velmeshev2019_original_counts.h5ad"
REPORT = ROOT / "Common/reports/data/original_velmeshev_preparation.json"


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def digest_dataset(dataset):
    digest = hashlib.sha256()
    for start in range(0, len(dataset), 2_000_000):
        digest.update(dataset[start : start + 2_000_000].tobytes(order="C"))
    return digest.hexdigest()


def download_archive():
    if ARCHIVE.exists():
        return
    RAW.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with requests.get(SOURCE_URL + ARCHIVE.name, headers=headers, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if offset and response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError("Download resume offset does not match the request.")
            mode = "ab"
            expected = int(response.headers["Content-Range"].split("/")[-1])
        elif response.status_code == 200:
            mode = "wb"
            offset = 0
            expected = int(response.headers["Content-Length"])
        else:
            raise ValueError(f"Unexpected archive response: {response.status_code}")
        print(f"Downloading {expected} bytes from offset {offset}", flush=True)
        with partial.open(mode) as handle:
            for block in response.iter_content(4 * 1024 * 1024):
                if block:
                    handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        if partial.stat().st_size != expected:
            raise ValueError("Archive download size mismatch.")
        info = {"url": SOURCE_URL + ARCHIVE.name, "bytes": expected,
                "etag": response.headers.get("ETag"), "last_modified": response.headers.get("Last-Modified"),
                "downloaded_at": now()}
        (RAW / "download_info.json").write_text(json.dumps(info, indent=2) + "\n")
        partial.replace(ARCHIVE)


def extract_original_files():
    destination = RAW / "rawMatrix"
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        expected = {"matrix.mtx", "barcodes.tsv", "genes.tsv", "meta.txt"}
        if set(archive.namelist()) != expected:
            raise ValueError(f"Unexpected archive structure: {archive.namelist()}")
        for info in archive.infolist():
            target = destination / info.filename
            # Stream to a temporary file. ZipExtFile checks its member CRC at EOF.
            partial = target.with_name(target.name + ".part")
            digest = hashlib.sha256()
            with archive.open(info) as source, partial.open("wb") as sink:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    sink.write(block)
                    digest.update(block)
            if partial.stat().st_size != info.file_size:
                raise ValueError(f"Extracted size mismatch: {info.filename}")
            partial.replace(target)
            manifest.append({"file": str(target.relative_to(ROOT)), "bytes": info.file_size,
                             "zip_crc32": f"{info.CRC:08x}", "sha256": digest.hexdigest()})
            print("Extracted and CRC-verified", info.filename, info.file_size, flush=True)
    return destination, manifest


def preserve_source_descriptions():
    for name in ["desc.json", "downloads.html", "methods.html"]:
        target = RAW / name
        if target.exists():
            continue
        response = requests.get(SOURCE_URL + name, timeout=(20, 60))
        response.raise_for_status()
        target.write_bytes(response.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate this script's processed output.")
    args = parser.parse_args()
    if OUTPUT.exists() and not args.overwrite:
        raise SystemExit(f"Already exists: {OUTPUT}. Use --overwrite only to regenerate the processed copy.")
    download_archive()
    archive_sha = sha256_file(ARCHIVE)
    folder, member_manifest = extract_original_files()
    preserve_source_descriptions()

    barcodes = pd.read_csv(folder / "barcodes.tsv", sep="\t", header=None, dtype=str, keep_default_na=False)[0]
    features = pd.read_csv(folder / "genes.tsv", sep="\t", header=None, dtype=str, keep_default_na=False)
    metadata = pd.read_csv(folder / "meta.txt", sep="\t", dtype={"individual": str, "sample": str, "cell": str})
    if not barcodes.is_unique or not metadata.cell.is_unique:
        raise ValueError("Source barcode or metadata cell IDs are not unique.")
    if set(barcodes) != set(metadata.cell):
        raise ValueError("Matrix and metadata cell ID sets differ; no cells will be silently dropped.")
    obs = metadata.set_index("cell", drop=False).loc[barcodes].copy()
    obs.index.name = "cell_id"
    aliases = {"donor_id": "individual", "sample_id": "sample", "cell_type": "cluster",
               "brain_region": "region", "batch_capture": "Capbatch", "batch_sequencing": "Seqbatch",
               "pmi_hours": "post-mortem interval (hours)", "rin": "RNA Integrity Number"}
    for target, source in aliases.items():
        obs[target] = obs[source]
    obs["condition"] = obs.diagnosis.map({"Control": "control", "ASD": "ASD"})
    if obs.condition.isna().any():
        raise ValueError(f"Unexpected author diagnosis labels: {obs.diagnosis.unique()}")
    if obs[["Capbatch", "Seqbatch"]].isna().any().any():
        raise ValueError("Missing source batch labels; an explicit missing-data policy is required.")
    obs["batch"] = obs.Capbatch.astype(str) + "|" + obs.Seqbatch.astype(str)
    obs["study_id"] = "Velmeshev2019_original"
    donors = obs[["donor_id", "condition"]].drop_duplicates()
    expected_donors = {"ASD": 15, "control": 16}
    if donors.groupby("donor_id").condition.nunique().gt(1).any():
        raise ValueError("Inconsistent diagnosis within a source donor.")
    if len(obs) != 104559 or obs.sample_id.nunique() != 41 or donors.condition.value_counts().to_dict() != expected_donors:
        raise ValueError("Source cohort does not match the paper's 104559 cells / 41 samples / 15 ASD / 16 control donors.")

    var = pd.DataFrame({"feature_id": features[0].to_numpy(), "ensembl_id": features[0].to_numpy(),
                        "gene_symbol": features[1].to_numpy(), "source_feature_row": np.arange(len(features))})
    var.index = pd.Index(var.feature_id.to_numpy(), name="gene_id")
    print("Reading the original sparse count matrix", flush=True)
    with threadpool_limits(limits=4):
        matrix = mmread(folder / "matrix.mtx")
    if matrix.shape != (len(features), len(barcodes)):
        raise ValueError("Matrix dimensions do not match feature and barcode files.")
    for start in range(0, len(matrix.data), 4_000_000):
        values = matrix.data[start : start + 4_000_000]
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.rint(values)).all():
            raise ValueError("The source matrix contains non-integer, negative, or non-finite entries.")
    if matrix.data.max() > np.iinfo(np.int32).max:
        raise ValueError("Counts exceed the planned lossless int32 storage range.")
    original_nnz = int(matrix.nnz)
    matrix.data = matrix.data.astype(np.int32)
    counts = matrix.T.tocsr()
    del matrix
    gc.collect()
    counts.sort_indices()
    expected_hashes = {key: digest_array(getattr(counts, key)) for key in ["data", "indices", "indptr"]}
    data = ad.AnnData(counts, obs=obs, var=var)
    duplicated_feature_ids = int(data.var_names.duplicated().sum())
    if duplicated_feature_ids:
        data.var_names_make_unique(join="-duplicate-")
    # Share the in-memory CSR; standard AnnData serialization stores both fields.
    data.layers["counts"] = data.X
    data.uns["source_url"] = SOURCE_URL + "rawMatrix.zip"
    data.uns["source_archive_sha256"] = archive_sha
    data.uns["publication_doi"] = "10.1126/science.aav8130"
    data.uns["bioproject"] = "PRJNA434002"
    data.uns["processing"] = "Format conversion only; no cell/gene filtering, subsampling, normalization, log transform, or integration."
    data.uns["metadata_aliases_json"] = json.dumps(aliases)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    reported_umis = pd.to_numeric(obs["UMIs"], errors="raise").to_numpy()
    report = {
        "status": "author_counts_converted_and_roundtrip_verified", "prepared_at": now(),
        "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7678724/", "doi": "10.1126/science.aav8130",
        "bioproject": "PRJNA434002", "source_url": SOURCE_URL + "rawMatrix.zip",
        "archive_bytes": ARCHIVE.stat().st_size, "archive_sha256": archive_sha, "archive_members": member_manifest,
        "source_metadata": str((folder / "meta.txt").relative_to(ROOT)),
        "output": str(OUTPUT.relative_to(ROOT)), "cells": data.n_obs, "genes": data.n_vars,
        "source_nnz": original_nnz, "output_nnz": int(counts.nnz),
        "cells_by_condition": obs.condition.value_counts().to_dict(),
        "donors_by_condition": donors.condition.value_counts().to_dict(), "samples": int(obs.sample_id.nunique()),
        "cell_types": int(obs.cell_type.nunique()), "cells_by_type": obs.cell_type.value_counts().to_dict(),
        "regions": obs.brain_region.value_counts().to_dict(),
        "source_feature_id_duplicates": duplicated_feature_ids,
        "duplicate_gene_symbol_rows_preserved": int(var.gene_symbol.duplicated().sum()),
        "source_zero_library_cells_preserved": int((totals == 0).sum()),
        "source_UMI_total_mismatch_cells": int((totals != reported_umis).sum()),
        "extra_filtering": False, "normalization": False, "source_annotations_preserved": True,
        "source_csr_sha256": expected_hashes,
        "count_storage": "int32 raw counts in X and layers/counts",
        "cohort_scope": "Published ASD/control core cohort; separate epilepsy comparison cohort is not added."
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_name(OUTPUT.name + ".part")
    print("Writing", OUTPUT, data.shape, "nnz", counts.nnz, flush=True)
    data.write_h5ad(temporary, compression="gzip", compression_opts=4)
    del data, counts
    gc.collect()
    print("Verifying every saved count, sparse index and metadata cell ID", flush=True)
    with h5py.File(temporary, "r") as saved:
        for name in ["X", "layers/counts"]:
            group = saved[name]
            for key, expected in expected_hashes.items():
                if digest_dataset(group[key]) != expected:
                    raise ValueError(f"Count roundtrip mismatch: {name}/{key}")
        if not np.array_equal(saved["obs/cell_id"].asstr()[:], barcodes.to_numpy()):
            raise ValueError("Cell ID order was not preserved.")
        if len(saved["var/gene_id"]) != len(features):
            raise ValueError("Source feature rows were not preserved.")
        saved_obs = read_elem(saved["obs"])
        expected_metadata = metadata.set_index("cell", drop=False).loc[barcodes]
        pd.testing.assert_frame_equal(
            saved_obs[metadata.columns], expected_metadata,
            check_dtype=False, check_categorical=False, check_index_type=False, check_names=False,
        )
        saved_var = read_elem(saved["var"])
        if not np.array_equal(saved_var.ensembl_id.to_numpy(), features[0].to_numpy()):
            raise ValueError("Original feature ID values or order changed.")
        if not np.array_equal(saved_var.gene_symbol.to_numpy(), features[1].to_numpy()):
            raise ValueError("Original gene symbol values or order changed.")
    report["all_original_metadata_values_preserved"] = True
    report["feature_ids_and_symbols_preserved"] = True
    temporary.replace(OUTPUT)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (ROOT / "Common/data/metadata/velmeshev2019_original_source_manifest.json").write_text(
        json.dumps({"archive_sha256": archive_sha, "files": member_manifest, "prepared_at": now()}, indent=2) + "\n")
    donors.to_csv(ROOT / "Common/data/metadata/velmeshev2019_original_donors.tsv", sep="\t", index=False)
    obs.groupby(["donor_id", "condition", "cell_type"], observed=True).size().rename("cells").reset_index().to_csv(
        ROOT / "Common/data/metadata/velmeshev2019_original_donor_celltype_counts.tsv", sep="\t", index=False)
    print(json.dumps({key: report[key] for key in ["status", "cells", "genes", "donors_by_condition", "samples", "cell_types", "cells_by_condition", "source_UMI_total_mismatch_cells", "output"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
