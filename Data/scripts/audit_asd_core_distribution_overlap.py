"""Bounded, read-only shared-donor/DNA-barcode alternate-route checks.

DNA whitelist matches alone are candidates, never proof of reused nuclei.
Only a few count rows are compared, so negative findings are not exhaustive.
"""
from pathlib import Path
import json
import re

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem

from frozen_gene_reference import load_frozen_reference
from gene_harmonization import harmonize_counts
from source_readers import read_h5ad_rows


ROOT = Path(__file__).resolve().parents[1]
ASD = ROOT.parent
PATHS = {
    "velmeshev": ASD / "Common/data/processed/velmeshev2019_original_counts.h5ad",
    "wamsley": ROOT / "staging/non_geo_converted/wamsley2024_ucsc.h5ad",
    "perez": ROOT / "staging/non_geo_converted/perez2025_dup15q_ucsc.h5ad",
}


def metadata(name, path):
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
    if name == "velmeshev":
        mapping = pd.read_csv(
            "/inputs/collaborator-rna/data/processed/donor_id_map_asd_core.tsv",
            sep="\t", dtype=str,
        ).fillna("")
        mapping = mapping[mapping.dataset == "velmeshev2019"]
        donors = obs.individual.astype(str).map(dict(zip(mapping.donor_id, mapping.donor_uid)))
        cells = obs.index.astype(str)
        libraries = obs["sample"].astype(str)
    else:
        donors = obs.donor_id.astype(str)
        cells = obs.source_cell_id.astype(str)
        libraries = obs.library_id.astype(str)
    out = pd.DataFrame({
        "row": np.arange(len(obs)), "donor": donors.to_numpy(),
        "DNA": pd.Series(cells, dtype=str).str.extract(r"([ACGT]{16})", expand=False).to_numpy(),
        "region": obs.region.astype(str).to_numpy(), "library": libraries.to_numpy(),
        "cell_id": obs.index.astype(str).to_numpy(),
    })
    return out, var


def audit_pair(left, right, reference, maximum_checks=5):
    a, avar = metadata(left, PATHS[left])
    b, bvar = metadata(right, PATHS[right])
    shared = sorted((set(a.donor.dropna()) & set(b.donor.dropna())) - {"", "nan", "None"})
    pairs = a[a.donor.isin(shared)].dropna(subset=["DNA"]).merge(
        b[b.donor.isin(shared)].dropna(subset=["DNA"]), on=["donor", "DNA"], suffixes=("_left", "_right")
    )
    checks = []
    common_n = None
    # Prefer matches within the same available author region string. PFC and
    # BA9 are related but the source strings remain unchanged in the audit.
    if len(pairs):
        pairs["same_region_string"] = pairs.region_left.eq(pairs.region_right)
        selected = pairs.sort_values("same_region_string", ascending=False).head(maximum_checks)
        ac = read_h5ad_rows(PATHS[left], "X", selected.row_left.to_numpy())
        bc = read_h5ad_rows(PATHS[right], "X", selected.row_right.to_numpy())
        ac, ag, _ = harmonize_counts(ac, avar, left, reference)
        bc, bg, _ = harmonize_counts(bc, bvar, right, reference)
        common = sorted(set(ag.index[ag.index.str.startswith("ENSG")]) & set(bg.index[bg.index.str.startswith("ENSG")]))
        common_n = len(common)
        ac = ac[:, ag.index.get_indexer(common)]
        bc = bc[:, bg.index.get_indexer(common)]
        for pos, (_, pair) in enumerate(selected.iterrows()):
            delta = (ac[pos] - bc[pos]).tocsr(); delta.eliminate_zeros()
            item = {k: (int(v) if k.startswith("row_") else bool(v) if k == "same_region_string" else str(v)) for k, v in pair.items()}
            item.update(same_common_gene_count_vector=delta.nnz == 0,
                different_gene_entries=int(delta.nnz),
                maximum_abs_count_difference=int(np.abs(delta.data).max()) if delta.nnz else 0,
                left_common_gene_count_sum=int(ac[pos].sum()), right_common_gene_count_sum=int(bc[pos].sum()))
            checks.append(item)
    return {"left_source": left, "right_source": right, "paths": [str(PATHS[left]), str(PATHS[right])],
        "source_cells": [len(a), len(b)], "shared_canonical_donors": shared,
        "shared_donor_DNA_barcode_candidate_pairs": len(pairs), "count_rows_checked": checks,
        "common_canonical_ENSG_features_compared": common_n,
        "verified_identical_count_pairs": sum(c["same_common_gene_count_vector"] for c in checks),
        "policy": "Retain shared canonical donor IDs for later donor-grouped splits. DNA barcode matches alone do not identify the same cell. Negative comparisons cover only the checked candidates; no cells are excluded by this audit."}


def main():
    ref = load_frozen_reference()
    result = {"pairs": [audit_pair("velmeshev", "perez", ref), audit_pair("wamsley", "perez", ref)]}
    out = ROOT / "metadata/asd_core_perez_distribution_overlap_20261126.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(out), "pairs": [{k: v for k,v in p.items() if k not in ("count_rows_checked", "paths")} for p in result["pairs"]]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
