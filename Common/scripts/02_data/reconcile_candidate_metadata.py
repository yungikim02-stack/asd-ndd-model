#!/usr/bin/env python
"""Compare local atlas metadata against the original UCSC study metadata."""
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "Common/data/metadata"
local_path = OUT / "velmeshev2019_local_atlas_cells.tsv.gz"
original_path = OUT / "ucsc_autism_meta.tsv"
local = pd.read_csv(local_path, sep="\t", index_col=0, dtype={"DonorID": str, "SampleID": str})
original = pd.read_csv(original_path, sep="\t", dtype={"individual": str, "sample": str})
if not original.cell.is_unique:
    raise ValueError("Original cell IDs are not unique.")
parts = local.index.to_series().str.split("__", expand=True)
if parts.shape[1] != 3:
    raise ValueError("Unexpected atlas cell ID format.")
local["original_cell_id"] = parts[2] + "_" + parts[1]
local["local_diagnosis"] = local.Diagnosis
reference = original.set_index("cell").add_prefix("original_")
joined = local.join(reference, on="original_cell_id", validate="many_to_one")
matched = joined.original_diagnosis.notna()
local_normalized = joined.local_diagnosis.map({"normal": "control", "ASD": "ASD"})
original_normalized = joined.original_diagnosis.map({"Control": "control", "ASD": "ASD"})
conflicts = matched & local_normalized.ne(original_normalized)
joined["original_metadata_matched"] = matched
joined["diagnosis_conflict"] = conflicts
joined.to_csv(OUT / "velmeshev2019_metadata_reconciliation.tsv.gz", sep="\t", compression="gzip")
donors = joined.loc[matched, ["DonorID", "local_diagnosis", "original_individual", "original_diagnosis"]].drop_duplicates()
donors.to_csv(OUT / "velmeshev2019_diagnosis_audit.tsv", sep="\t", index=False)
report = {
    "status": "audit_only_no_labels_changed_in_source_data",
    "original_source": "https://cells.ucsc.edu/autism/meta.tsv",
    "original_metadata_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
    "original_cells": len(original),
    "original_samples": original["sample"].nunique(),
    "original_donors_by_diagnosis": original[["individual", "diagnosis"]].drop_duplicates().groupby("diagnosis", observed=True).individual.nunique().to_dict(),
    "local_cells": len(local),
    "matched_local_cells": int(matched.sum()),
    "unmatched_local_cells": int((~matched).sum()),
    "diagnosis_conflict_cells": int(conflicts.sum()),
    "diagnosis_conflict_donors": sorted(joined.loc[conflicts, "DonorID"].unique().tolist()),
    "matched_original_donors_by_diagnosis": donors.groupby("original_diagnosis", observed=True).original_individual.nunique().to_dict(),
    "unmatched_local_samples": sorted(joined.loc[~matched, "SampleID"].astype(str).unique().tolist()),
    "next_step": "Use original diagnosis/sample/donor/technical batches and original cluster annotations when assembling benchmark input. Resolve unmatched cells explicitly; do not copy local diagnosis blindly.",
}
(ROOT / "Common/reports/data/metadata_reconciliation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(report, ensure_ascii=False, indent=2))
