#!/usr/bin/env python
"""Inventory local candidate data and retain original labels; do not select a cohort."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ATLAS = Path("/inputs/study-sources/BrainAtlas")
SOURCE = ATLAS / "Atlas/BrainAtlas_level1_final_annotated_obs_metadata.20240905.csv"
OUT = ROOT / "Common/data/metadata"
OUT.mkdir(parents=True, exist_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    chunks = []
    for chunk in pd.read_csv(SOURCE, index_col=0, chunksize=100000, low_memory=False):
        selected = chunk.loc[chunk.Study.eq("Velmeshev2019")].copy()
        if len(selected):
            chunks.append(selected)
    metadata = pd.concat(chunks)
    metadata.index.name = "cell_id"
    if not metadata.index.is_unique:
        raise ValueError("Duplicate atlas cell IDs.")
    metadata.to_csv(OUT / "velmeshev2019_local_atlas_cells.tsv.gz", sep="\t", compression="gzip")
    donors = metadata.groupby(["DonorID", "Diagnosis"], observed=True).agg(
        cells=("Study", "size"),
        samples=("SampleID", "nunique"),
        regions=("Region", lambda x: ";".join(sorted(set(x.astype(str))))),
        sexes=("Sex", lambda x: ";".join(sorted(set(x.astype(str))))),
    ).reset_index()
    donors.to_csv(OUT / "velmeshev2019_local_donors.tsv", sep="\t", index=False)
    metadata.groupby(["Diagnosis", "DonorID", "Level 1 cell type"], observed=True).size().rename("cells").reset_index().to_csv(
        OUT / "velmeshev2019_donor_celltype_counts.tsv", sep="\t", index=False
    )
    raw_directory = ATLAS / "Data_PostQC_over500_20240109"
    manifest = []
    covered = set()
    for path in sorted(raw_directory.glob("*Velmeshev*")):
        with h5py.File(path, "r") as handle:
            barcodes = handle["obs/_index"].asstr()[:]
            shape = list(map(int, handle["X"].attrs["shape"]))
            matches = set(barcodes).intersection(metadata.index)
            if covered.intersection(matches):
                raise ValueError("Raw files contain duplicated annotated cells.")
            covered.update(matches)
            values = handle["X/data"]
            probe = values[: min(len(values), 100000)]
            raw_like = bool(np.isfinite(probe).all() and (probe >= 0).all() and np.allclose(probe, np.rint(probe), atol=1e-6, rtol=0))
            manifest.append({"path": str(path), "bytes": path.stat().st_size, "cells": shape[0], "genes": shape[1], "atlas_cell_id_matches": len(matches), "sampled_values_count_like": raw_like})
        # Author-deposited files now occupy Common/data/raw/Velmeshev2019.
        # Keep the lab-reprocessed comparison set separate from the paper cohort.
        target = ROOT / "Common/data/reference/Velmeshev2019_BrainAtlas_QC" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(path)
    pd.DataFrame(manifest).to_csv(OUT / "velmeshev2019_raw_files.tsv", sep="\t", index=False)
    list_paths = list(Path("/inputs/local").glob("brain_data*.xlsx"))
    workbook_entries = []
    for path in list_paths:
        workbook = pd.read_excel(path, sheet_name="실제 뇌 조직")
        match = workbook["데이터명"].astype(str).str.contains("Velmeshev", case=False)
        workbook_entries.extend(workbook.loc[match].fillna("").to_dict(orient="records"))
    (OUT / "existing_dataset_list_matches.json").write_text(json.dumps(workbook_entries, ensure_ascii=False, indent=2) + "\n")
    report = {
        "status": "candidate_only_not_benchmark_ready",
        "annotation_source": str(SOURCE),
        "local_annotation_cells": len(metadata),
        "local_donors_by_diagnosis": donors.groupby("Diagnosis", observed=True).DonorID.nunique().to_dict(),
        "local_cells_by_diagnosis": metadata.Diagnosis.value_counts().to_dict(),
        "local_celltypes": metadata["Level 1 cell type"].value_counts().to_dict(),
        "raw_files": len(manifest),
        "raw_file_bytes": sum(row["bytes"] for row in manifest),
        "raw_cells": sum(row["cells"] for row in manifest),
        "annotated_cells_matched_to_raw": len(covered),
        "annotated_cells_missing_from_raw": len(set(metadata.index) - covered),
        "raw_values_validation": "Sample of at most 100000 nonzero entries per file; not a provenance proof or full-count validation.",
        "workbook_sources": [{"path": str(path), "sha256": sha256(path)} for path in list_paths],
        "unresolved": [
            "Local diagnosis/donor totals differ from original study records; reconcile before final selection.",
            "Keep epilepsy-only diagnoses separate from ASD/control.",
            "Level 1 annotation is coarse and subsampled; inspect original cell annotations.",
            "Brain region, sex, age, sample/batch balance and model pretraining overlap remain to be audited.",
        ],
    }
    (ROOT / "Common/reports/data/dataset_inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
