#!/usr/bin/env python3
"""Create the confirmed HJL three-class donor split without loading expression.

Run with the project's Python environment. The default output paths are relative
to this script's prototype directory; input paths can be changed after moving
the data. Existing outputs require --overwrite, or use --check to reproduce and
compare their exact contents without writing. Output bytes contain no run time
or destination-dependent fields and are deterministic for unchanged inputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    "/inputs/collaborator-rna/"
    "data/processed/integrated/v0a_neurons.h5ad"
)
SEED = 20261126
CLASS_NAMES = ("Control", "ASD", "Dup15q")
CLASS_MAPPING = {name: index for index, name in enumerate(CLASS_NAMES)}
SPLITS = ("train", "val", "test")
EXCLUDED_DONORS = ("D_EXAMPLE001", "D_EXAMPLE002", "D_EXAMPLE003")
CLASS_QUOTAS = {
    "Control": {"train": 31, "val": 9, "test": 4},
    "ASD": {"train": 29, "val": 8, "test": 4},
    "Dup15q": {"train": 5, "val": 2, "test": 1},
}
METADATA_COLUMNS = ("cell_id", "donor", "diagnosis", "cell_type", "dataset", "region")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(
        value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False,
    ) + "\n").encode("utf-8")


def order_hash(values: Any) -> str:
    return hashlib.sha256("\n".join(map(str, values)).encode("utf-8")).hexdigest()


def metadata_hash(frame: pd.DataFrame) -> str:
    rows = frame.loc[:, METADATA_COLUMNS].astype(str).values.tolist()
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
    }


def class_counts(values: pd.Series) -> dict[str, int]:
    counts = values.value_counts()
    return {name: int(counts.get(name, 0)) for name in CLASS_NAMES}


def build_split(
    source: Path,
    selection_report: Path,
    historical_split: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reproduce the fixed donor assignment; all source files are read-only."""
    source = source.resolve()
    selection_report = selection_report.resolve()
    historical_split = historical_split.resolve()
    before = {
        "h5ad": file_fingerprint(source),
        "historical_split": file_fingerprint(historical_split),
        "selection_report": file_fingerprint(selection_report),
    }
    selection_bytes = selection_report.read_bytes()
    selection = json.loads(selection_bytes)
    require(selection["class_to_index"] == CLASS_MAPPING, "selection class mapping changed")
    require(
        set(selection["selection"]["excluded_canonical_donor_ids"]) == set(EXCLUDED_DONORS),
        "selection exclusions differ from the three user-confirmed canonical donors",
    )
    require(
        selection["hash_contract"]["metadata_order_columns"] == list(METADATA_COLUMNS),
        "selection metadata hash columns changed",
    )

    # Backed mode reads obs/var metadata without materializing the sparse X matrix.
    data = ad.read_h5ad(source, backed="r")
    try:
        obs = data.obs.copy()
        obs.insert(0, "cell_id", data.obs_names.astype(str))
        for column in METADATA_COLUMNS:
            require(column in obs, f"source metadata lacks {column}")
            require(bool(obs[column].notna().all()), f"source metadata has missing {column}")
            obs[column] = obs[column].astype(str)
            require(bool(obs[column].str.strip().ne("").all()), f"source has empty {column}")
        require(obs.cell_id.is_unique, "source cell IDs are not unique")
        require(data.var_names.is_unique, "source gene IDs are not unique")
        require(list(data.shape) == selection["source"]["shape"], "source shape changed")
        source_cell_hash = order_hash(obs.cell_id)
        source_metadata_hash = metadata_hash(obs)
        gene_hash = order_hash(data.var_names)
        require(
            source_cell_hash == selection["source"]["source_cell_order_sha256"],
            "source cell order differs from the audited selection",
        )
        require(
            source_metadata_hash == selection["source"]["source_metadata_order_sha256"],
            "source metadata differs from the audited selection",
        )
        require(
            gene_hash == selection["source"]["gene_order_sha256"],
            "source gene order differs from the audited selection",
        )
        gene_count = int(data.n_vars)
    finally:
        data.file.close()

    require(set(obs.diagnosis) == set(CLASS_NAMES), "unexpected source diagnosis classes")
    require(set(EXCLUDED_DONORS).issubset(obs.donor), "a confirmed excluded donor is missing")
    selected = obs.loc[~obs.donor.isin(EXCLUDED_DONORS)].copy()
    require(len(selected) == 69740, "selected cell count must be 69,740")
    require(selected.donor.nunique() == 93, "selected donor count must be 93")
    require(
        class_counts(selected.diagnosis) == selection["selection"]["selected"]["cells_by_class"],
        "selected cell class counts differ from the audited selection",
    )
    require(
        order_hash(selected.cell_id) == selection["selection"]["selected_cell_order_sha256"],
        "selected cell order differs from the audited selection",
    )
    require(
        metadata_hash(selected) == selection["selection"]["selected_metadata_order_sha256"],
        "selected metadata differs from the audited selection",
    )
    diagnoses_per_donor = selected.groupby("donor", observed=True).diagnosis.nunique()
    require(bool(diagnoses_per_donor.eq(1).all()), "a retained donor has conflicting diagnoses")
    donor_class = selected.groupby("donor", observed=True).diagnosis.first()
    require(
        class_counts(donor_class) == {name: sum(CLASS_QUOTAS[name].values()) for name in CLASS_NAMES},
        "selected donor class totals do not match the confirmed quotas",
    )

    # The historical file is audited for provenance, never used for assignment.
    historical = pd.read_csv(historical_split, sep="\t", dtype={"donor": str})
    require(historical.donor.is_unique, "historical split repeats a donor")
    require(set(historical.donor) == set(obs.donor), "historical split donor coverage changed")
    source_counts = obs.groupby("donor", observed=True).size()
    require(
        all(int(row.n_cells) == int(source_counts.loc[row.donor]) for row in historical.itertuples()),
        "historical split cell counts disagree with source metadata",
    )

    rng = np.random.default_rng(SEED)
    donor_lists: dict[str, list[str]] = {name: [] for name in SPLITS}
    for diagnosis in CLASS_NAMES:
        donors = sorted(donor_class.loc[donor_class.eq(diagnosis)].index.astype(str).tolist())
        shuffled = rng.permutation(donors).tolist()
        offset = 0
        for split in SPLITS:
            quota = CLASS_QUOTAS[diagnosis][split]
            donor_lists[split].extend(shuffled[offset:offset + quota])
            offset += quota
        require(offset == len(shuffled), f"unassigned donors in class {diagnosis}")
    donor_lists = {name: sorted(donors) for name, donors in donor_lists.items()}
    assigned = [donor for donors in donor_lists.values() for donor in donors]
    require(len(assigned) == len(set(assigned)) == 93, "donor assignments are not disjoint")
    require(set(assigned) == set(selected.donor), "split does not cover all selected donors")
    require(not set(assigned).intersection(EXCLUDED_DONORS), "an excluded donor entered a split")

    split_counts: dict[str, Any] = {}
    validation_splits: dict[str, Any] = {}
    for name in SPLITS:
        donors = donor_lists[name]
        frame = selected.loc[selected.donor.isin(donors)]
        donor_counts = class_counts(donor_class.loc[donors])
        require(
            donor_counts == {diagnosis: CLASS_QUOTAS[diagnosis][name] for diagnosis in CLASS_NAMES},
            f"{name} class quotas were not met",
        )
        require(all(count > 0 for count in donor_counts.values()), f"{name} lacks a class")
        split_counts[name] = {
            "donors": len(donors),
            "cells": len(frame),
            "donors_by_class": donor_counts,
            "donors_by_label": {str(CLASS_MAPPING[label]): count for label, count in donor_counts.items()},
            "cells_by_class": class_counts(frame.diagnosis),
            "cells_by_dataset": {
                str(key): int(value)
                for key, value in frame.dataset.value_counts().sort_index().items()
            },
        }
        validation_splits[name] = {
            **split_counts[name],
            "donor_ids": donors,
            "cell_order_sha256": order_hash(frame.cell_id),
            "metadata_order_sha256": metadata_hash(frame),
        }
    require(
        {name: values["donors"] for name, values in split_counts.items()}
        == {"train": 65, "val": 19, "test": 9},
        "total donor allocation must be 65/19/9",
    )
    require(sum(values["cells"] for values in split_counts.values()) == 69740, "cell coverage differs")
    after = {
        "h5ad": file_fingerprint(source),
        "historical_split": file_fingerprint(historical_split),
        "selection_report": file_fingerprint(selection_report),
    }
    require(before == after, "an input file size or modification time changed during the audit")
    fingerprints = {
        **before,
        "source_cell_order_sha256": source_cell_hash,
        "source_metadata_order_sha256": source_metadata_hash,
        "gene_order_sha256": gene_hash,
        "selection_report_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "full_large_source_file_sha256_computed": False,
    }
    method = (
        "Within Control, ASD, then Dup15q, sort canonical donor IDs and apply "
        "np.random.default_rng(20261126).permutation using one shared generator. "
        "Assign the prescribed train/val/test slices within each class, then sort "
        "the output donor lists. Keep all source datasets, regions, cell types and "
        "samples of a canonical donor in its assigned split."
    )
    config = {
        "schema_version": 1,
        "description": "New HJL three-class donor split at requested 7:2:1 ratio with exact 65/19/9 donor totals.",
        "seed": SEED,
        "requested_ratio": {"train": 7, "val": 2, "test": 1},
        "num_classes": 3,
        "class_names": list(CLASS_NAMES),
        "class_mapping": CLASS_MAPPING,
        "class_donor_quotas": CLASS_QUOTAS,
        **{f"{name}_donors": donors for name, donors in donor_lists.items()},
        "counts": {
            "selected_cells": len(selected),
            "selected_donors": len(donor_class),
            "genes": gene_count,
            **split_counts,
        },
        "donor_diagnoses": {str(donor): str(label) for donor, label in donor_class.items()},
        "excluded_canonical_donor_ids": list(EXCLUDED_DONORS),
        "exclusion_reason": "User confirmed removing all cells of the three canonical donors with mixed ASD/Dup15q source diagnoses.",
        "source_fingerprints": fingerprints,
        "selected_cell_order_sha256": order_hash(selected.cell_id),
        "selected_metadata_order_sha256": metadata_hash(selected),
        "assignment_method": method,
        "historical_split_reused": False,
        "scope": "Existing merged three-neuron pilot subset, capped at 400 cells per canonical donor/cell_type; raw-count X.",
    }
    validation = {
        "schema_version": 1,
        "description": "Read-only metadata validation of the newly requested 7:2:1 three-class donor split.",
        "seed": SEED,
        "class_names": list(CLASS_NAMES),
        "class_mapping": CLASS_MAPPING,
        "class_donor_quotas": CLASS_QUOTAS,
        "selected_cells": len(selected),
        "selected_donors": len(donor_class),
        "selected_donors_by_class": class_counts(donor_class),
        "selected_cells_by_class": class_counts(selected.diagnosis),
        "excluded_canonical_donor_ids": list(EXCLUDED_DONORS),
        "excluded_cells": len(obs) - len(selected),
        "splits": validation_splits,
        "split_config_sha256": hashlib.sha256(json_bytes(config)).hexdigest(),
        "source_fingerprints": fingerprints,
        "selected_cell_order_sha256": order_hash(selected.cell_id),
        "selected_metadata_order_sha256": metadata_hash(selected),
        "assignment_method": method,
        "hash_contract": selection["hash_contract"],
        "checks": {
            "selected_metadata_and_gene_order_match_confirmed_audit": True,
            "all_93_selected_donors_have_exactly_one_class": True,
            "all_three_classes_present_in_every_split": True,
            "donor_class_quotas_exact": True,
            "total_donor_counts_exact_65_19_9": True,
            "train_val_test_donor_sets_disjoint": True,
            "all_93_selected_donors_assigned_exactly_once": True,
            "all_69740_selected_cells_assigned_exactly_once": True,
            "all_samples_regions_and_sources_of_a_donor_share_its_split": True,
            "three_excluded_canonical_donors_absent": True,
            "source_h5ad_size_and_mtime_unchanged": True,
            "historical_split_size_and_mtime_unchanged": True,
            "selection_report_size_and_mtime_unchanged": True,
            "historical_assignment_not_used_to_construct_new_split": True,
        },
        "expression_matrix_materialized": False,
        "training_performed": False,
    }
    return config, validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-h5ad", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--historical-split", type=Path,
        help="Read-only provenance table; defaults to v0a_split.tsv beside the H5AD.",
    )
    parser.add_argument(
        "--selection-report", type=Path,
        default=PROJECT / "reports/hjl_merged_selection_20261126.json",
    )
    parser.add_argument("--output", type=Path, default=PROJECT / "configs/hjl_split_20261126.json")
    parser.add_argument(
        "--validation-output", type=Path,
        default=PROJECT / "reports/hjl_split_validation_20261126.json",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true", help="Replace existing generated outputs.")
    mode.add_argument("--check", action="store_true", help="Reproduce both outputs and compare exact bytes, without writing.")
    args = parser.parse_args()
    source = args.source_h5ad.resolve()
    historical = (args.historical_split or source.with_name("v0a_split.tsv")).resolve()
    selection = args.selection_report.resolve()
    outputs = [args.output.resolve(), args.validation_output.resolve()]
    protected = {source, historical, selection, Path(__file__).resolve()}
    if len(set(outputs)) != 2 or protected.intersection(outputs):
        parser.error("output paths must be distinct and must not overwrite any input or this script")
    if not args.check and not args.overwrite:
        for path in outputs:
            if path.exists():
                parser.error(f"output exists: {path}; use --check or --overwrite")
    config, validation = build_split(source, selection, historical)
    for path, value in zip(outputs, (config, validation)):
        payload = json_bytes(value)
        if args.check:
            require(path.is_file(), f"missing generated output: {path}")
            require(path.read_bytes() == payload, f"generated output differs: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb" if args.overwrite else "xb") as handle:
                handle.write(payload)
    print(json.dumps({
        "mode": "checked" if args.check else "created",
        "split_config": str(outputs[0]),
        "validation_report": str(outputs[1]),
        "seed": SEED,
        "selected_cells": config["counts"]["selected_cells"],
        "selected_donors": config["counts"]["selected_donors"],
        "splits": {name: config["counts"][name] for name in SPLITS},
        "split_config_sha256": validation["split_config_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
