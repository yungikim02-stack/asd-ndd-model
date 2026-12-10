"""Metadata-only exact joins to Hwang's official Supplementary Table 1.

Counts and QC decisions are not read or changed. The RNA/ATAC paired aliases
explicitly describe one author donor. Multiome overlap flags do not specify
the corresponding RNA donor and therefore never create cross-assay links.
"""
from pathlib import Path
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "metadata/hwang_public_metadata/Supp_Data_Table_1_Sample_metadata.txt"
URL = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-025-09083-y/MediaObjects/41586_2025_9083_MOESM3_ESM.zip"


def multiome_alias_map(observed, aliases):
    """Map only unambiguous RT numeric IDs, recording author zero-padding differences."""
    def numeric_key(value):
        match = re.fullmatch(r"RT(\d+)N", str(value))
        return int(match.group(1)) if match else None
    candidates = {}
    for value in aliases.loc[aliases.Dataset.eq("Multiome"), "author_sample_id"]:
        key = numeric_key(value)
        if key is not None:
            candidates.setdefault(key, []).append(value)
    return {str(value): candidates[numeric_key(value)][0] for value in observed
        if numeric_key(value) in candidates and len(candidates[numeric_key(value)]) == 1}


def load_author_aliases(path=TABLE):
    """Explode only the explicit slash-separated aliases, retaining author rows."""
    source = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"Dataset", "Sample", "Condition", "Sex", "Region", "Overlap with RNA/ATAC"}
    if not required.issubset(source.columns):
        raise ValueError(f"missing Hwang author columns: {sorted(required - set(source.columns))}")
    rows = []
    for pos, row in source.iterrows():
        if row.Dataset not in ("RNA/ATAC", "Multiome"):
            continue
        for alias in row.Sample.split("/"):
            alias = alias.strip()
            if not alias:
                continue
            item = row.to_dict()
            item.update(author_sample_id=alias, author_sample_pair=row.Sample,
                author_table_row=int(pos), metadata_evidence="official_supplementary_table_1_exact_alias",
                metadata_source=URL)
            rows.append(item)
    result = pd.DataFrame(rows)
    if result.author_sample_id.duplicated().any():
        raise ValueError("ambiguous author sample alias in Hwang Table 1")
    return result


def enrich_hwang_obs(obs, aliases=None):
    """Return an enriched copy; unresolved Multiome links remain explicitly unknown.

    Recognizes dataset=hwang2025_snrna/hwang2025_snmultiome. For RNA the
    literal cell-name prefix is an author sample alias. For Multiome it is
    the final globally namespaced library component (RT00452N, etc.).
    RNA donor IDs use the table's explicitly paired aliases. A Multiome
    sample with no author-reported RNA overlap gets its author-individual
    ID; an overlapping sample retains an empty donor ID until its exact
    cross-assay correspondence is documented.
    """
    aliases = load_author_aliases() if aliases is None else aliases
    result = obs.copy()
    if "dataset" not in result:
        return result
    dataset = result.dataset.astype(str)
    rna = dataset.eq("hwang2025_snrna")
    multiome = dataset.eq("hwang2025_snmultiome")
    selected = rna | multiome
    if not selected.any():
        return result
    key = pd.Series("", index=result.index, dtype=object)
    key.loc[rna] = result.loc[rna, "source_cell_id"].astype(str).str.split("-", n=1).str[0]
    key.loc[multiome] = result.loc[multiome, "library_id"].astype(str).str.split("::").str[-1]
    observed_key = key.copy()
    rt_map = multiome_alias_map(key.loc[multiome].unique(), aliases)
    key.loc[multiome] = key.loc[multiome].map(rt_map).fillna(key.loc[multiome])
    lookup = aliases.set_index("author_sample_id", drop=False)
    matched = selected & key.isin(lookup.index)
    # Existing partial-table labels must agree with the complete official table.
    mapped_condition = key.map(lookup.Condition).fillna("")
    if "diagnosis_original" in result:
        old = result.diagnosis_original.astype(str).str.strip()
        conflict = matched & ~old.isin(["", "Unknown", "unknown", "nan", "None"]) & old.ne(mapped_condition)
        if conflict.any():
            raise ValueError(f"{int(conflict.sum())} Hwang existing clinical labels disagree with the official table")
    assignments = {
        "diagnosis_original": "Condition", "sex": "Sex", "region": "Region",
        "author_sample_pair": "author_sample_pair", "author_sample_id": "author_sample_id",
        "hwang_rna_atac_overlap": "Overlap with RNA/ATAC", "condition_subtype_original": "Condition-S",
        "age_at_death_original": "AgeDeath", "RIN_original": "RIN", "PMI_original": "PMI",
        "ancestry_original": "Ancestry", "smoking_original": "Smoking", "antidepressant_original": "Antidepressant",
    }
    for target, source in assignments.items():
        if target not in result:
            result[target] = ""
        else:
            result[target] = result[target].astype(object)
        result.loc[matched, target] = key.loc[matched].map(lookup[source]).to_numpy()
    for col in ("diagnosis", "label_known", "source_donor_id", "donor_id", "donor_mapping_status", "clinical_metadata_status"):
        if col not in result:
            result[col] = False if col == "label_known" else ""
        elif col != "label_known":
            result[col] = result[col].astype(object)
    result.loc[matched, "diagnosis"] = mapped_condition.loc[matched].replace({"CON": "Control"}).to_numpy()
    result.loc[matched, "label_known"] = True
    result.loc[matched, "clinical_metadata_status"] = "official_supplementary_table_1_exact_alias"
    normalized = matched & key.ne(observed_key)
    result.loc[normalized, "clinical_metadata_status"] = "official_supplementary_table_1_RT_zero_padding_normalization"
    result.loc[selected & ~matched, "clinical_metadata_status"] = "unresolved_author_sample_alias"
    result["author_sample_alias_observed"] = observed_key
    result.loc[matched, "source_donor_id"] = key.loc[matched].map(lookup.author_sample_pair).to_numpy()
    rna_matched = rna & matched
    first_alias = result.loc[rna_matched, "author_sample_pair"].astype(str).str.split("/").str[0]
    result.loc[rna_matched, "donor_id"] = ("hwang2025::RNA_ATAC::" + first_alias).to_numpy()
    result.loc[rna_matched, "donor_mapping_status"] = "official_table_explicit_paired_author_individual"
    m_matched = multiome & matched
    overlap = m_matched & result.hwang_rna_atac_overlap.astype(str).str.strip().eq("Y")
    independent = m_matched & ~overlap
    result.loc[independent, "donor_id"] = ("hwang2025::Multiome::" + key.loc[independent]).to_numpy()
    result.loc[independent, "donor_mapping_status"] = "official_author_individual_no_reported_RNA_overlap"
    result.loc[overlap, "donor_id"] = ""
    result.loc[overlap, "donor_mapping_status"] = "author_individual_known_cross_assay_donor_link_unresolved"
    return result


def main():
    aliases = load_author_aliases()
    out = ROOT / "metadata/hwang_complete_author_sample_aliases_20261126.tsv"
    aliases.to_csv(out, sep="\t", index=False)
    cells = (ROOT / "staging/non_geo_extract/hwang_snrna/RNA_cellnames.txt").read_text().splitlines()
    prefixes = pd.Series(cells).str.split("-", n=1).str[0]
    lookup = aliases.set_index("author_sample_id")
    matched = prefixes.isin(lookup.index)
    manifest = {
        "official_paper": "https://www.nature.com/articles/s41586-025-09083-y",
        "supplement_URL": URL, "table": str(TABLE), "aliases": str(out),
        "RNA_ATAC_author_donor_rows": int((aliases.Dataset.eq("RNA/ATAC")).sum() // 2),
        "Multiome_author_sample_rows": int(aliases.Dataset.eq("Multiome").sum()),
        "RNA_cells": len(cells), "RNA_sample_prefixes": int(prefixes.nunique()),
        "RNA_cells_clinical_match": int(matched.sum()), "RNA_cells_clinical_unresolved": int((~matched).sum()),
        "RNA_unresolved_prefixes": sorted(prefixes[~matched].unique()),
        "RNA_cell_diagnoses": prefixes.map(lookup.Condition).fillna("unknown").value_counts().to_dict(),
        "Multiome_cross_assay_overlap_samples": aliases.loc[aliases.Dataset.eq("Multiome") & aliases["Overlap with RNA/ATAC"].eq("Y"), "author_sample_id"].tolist(),
        "metadata_only": True, "counts_QC_rerun_required": False,
        "policy": "Exact author aliases only. Preserve original clinical fields. Four flagged Multiome overlaps have no explicit RNA donor correspondence in this table and retain unknown cross-assay donor IDs.",
    }
    target = ROOT / "metadata/hwang_complete_clinical_join_20261126.json"
    queue = ROOT / "manifests/h5ad_non_geo_converted_20261126.json"
    if queue.exists():
        entries = json.loads(queue.read_text())["entries"]
        observed = [e["library"] for e in entries if e["parent_source_id"] == "hwang2025_snmultiome"]
        rt_map = multiome_alias_map(observed, aliases)
        manifest.update(Multiome_actual_libraries=observed,
            Multiome_observed_to_author_alias=rt_map,
            Multiome_unmatched_libraries=sorted(set(observed) - set(rt_map)),
            Multiome_ID_normalization="Only RT + numeric identifier + N; unambiguous leading-zero differences are recorded, not fuzzy sample matching.")
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
