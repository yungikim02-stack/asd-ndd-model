#!/usr/bin/env python
"""Prepare only shared feature/cohort/split specifications; never fit a model."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.model_io import CountReader


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(config_path, output):
    spec = yaml.safe_load(config_path.read_text())
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new/empty output directory; protocol artifacts are never overwritten.")
    threshold = spec["preprocessing"]["min_cells_per_group_celltype_context"]
    symbol_sets, datasets, provenance = {}, {}, {}
    for name, setting in spec["datasets"].items():
        source = (ROOT / setting["input"]).resolve()
        reader = CountReader(source, spec["preprocessing"]["raw_counts_layer"])
        try:
            obs, var = reader.obs.copy(), reader.var.copy()
        finally:
            reader.close()
        symbol = var[setting["gene_symbol_key"]].dropna().astype(str).str.strip()
        symbol_sets[name] = set(symbol[~symbol.str.lower().isin(["", "nan", "none"])])
        cols = [setting[k] for k in ["group_key", "condition_key", "cell_type_key", "context_key"]]
        if obs[cols].isna().any().any():
            raise ValueError(f"Missing grouping metadata in {name}.")
        obs = obs[cols].astype(str)
        obs.columns = ["group_id", "condition", "cell_type", "context"]
        if obs.groupby("group_id").condition.nunique().gt(1).any():
            raise ValueError(f"A group has conflicting conditions in {name}.")
        if set(obs.condition) != {setting["control_label"], setting["disease_label"]}:
            raise ValueError(f"Unexpected condition labels in {name}.")
        datasets[name] = obs
        provenance[name] = {
            "input": str(source), "size_bytes": source.stat().st_size,
            "mtime_ns": source.stat().st_mtime_ns, "source_cells": len(obs),
            "source_unique_nonempty_symbols": len(symbol_sets[name]),
            "grouping_metadata_sha256": hashlib.sha256(obs.to_csv(index=True).encode()).hexdigest(),
            "feature_annotation_sha256": hashlib.sha256(var.to_csv(index=True).encode()).hexdigest(),
        }
    common = sorted(set.intersection(*symbol_sets.values()))
    if not common:
        raise ValueError("The datasets have no common exact gene symbols.")
    output.mkdir(parents=True, exist_ok=True)
    gene_file = output / "common_gene_symbols.tsv"
    pd.DataFrame({"gene_symbol": common}).to_csv(gene_file, sep="\t", index=False)
    all_eligibility, summary = [], {}
    for name, setting in spec["datasets"].items():
        obs = datasets[name]
        anchors = {key: spec["anchors"][key][name] for key in spec["evaluation"]["primary_anchors"]}
        labels = obs[["group_id", "condition"]].drop_duplicates().set_index("group_id").condition
        counts = obs.groupby(["group_id", "context", "cell_type"], observed=True).size()
        records = []
        for context in [setting["primary_context"], *setting["secondary_contexts"]]:
            for group in sorted(labels.index):
                for anchor, cell_type in anchors.items():
                    count = int(counts.get((group, str(context), cell_type), 0))
                    records.append({"dataset": name, "context": str(context), "group_id": group,
                                    "condition": str(labels[group]), "anchor": anchor, "cell_type": cell_type,
                                    "cells": count, "passes_min_cells": count >= threshold})
        eligibility = pd.DataFrame(records)
        all_eligibility.append(eligibility)
        primary = eligibility[eligibility.context.eq(str(setting["primary_context"]))]
        complete = primary.groupby("group_id").passes_min_cells.all()
        groups = labels.loc[complete[complete].index].rename("condition").reset_index().sort_values("group_id").reset_index(drop=True)
        minimum = setting["min_groups_per_condition"]
        if any(groups.condition.value_counts().get(label, 0) < minimum for label in [setting["control_label"], setting["disease_label"]]):
            raise ValueError(f"{name}: insufficient complete primary groups, no silent relaxation allowed.")
        groups["context"] = str(setting["primary_context"])
        groups.to_csv(output / f"{name}_primary_groups.tsv", sep="\t", index=False)
        selected = obs.group_id.isin(groups.group_id) & obs.context.eq(str(setting["primary_context"])) & obs.cell_type.isin(anchors.values())
        pd.DataFrame({"cell_id": obs.index[selected]}).to_csv(output / f"{name}_primary_cells.tsv", sep="\t", index=False)
        splits = []
        if name == "velmeshev":
            seeds = [spec["evaluation"]["velmeshev_splits"]["primary_seed"], *spec["evaluation"]["velmeshev_splits"]["sensitivity_seeds"]]
            for seed in seeds:
                fold_map = groups.copy()
                fold_map["fold"] = -1
                for fold, (train, test) in enumerate(StratifiedKFold(3, shuffle=True, random_state=seed).split(groups, groups.condition)):
                    fold_map.loc[test, "fold"] = fold
                    splits.append({"id": f"seed_{seed}_fold_{fold}", "seed": seed, "fold": fold,
                                   "train": groups.iloc[train].group_id.tolist(), "test": groups.iloc[test].group_id.tolist()})
                fold_map.rename(columns={"group_id": "donor_id"}).to_csv(output / f"velmeshev_PFC_folds_{seed}.tsv", sep="\t", index=False)
        else:
            controls = groups.loc[groups.condition.eq(setting["control_label"]), "group_id"].tolist()
            cases = groups.loc[groups.condition.eq(setting["disease_label"]), "group_id"].tolist()
            for i, pair in enumerate(itertools.product(controls, cases)):
                splits.append({"id": f"pair_{i}", "train": [g for g in groups.group_id if g not in pair], "test": list(pair)})
            expected = spec["evaluation"]["dup15q_splits"]["expected_splits"]
            if len(splits) != expected:
                raise ValueError(f"Expected {expected} Dup15q pairs, obtained {len(splits)}.")
        universe = set(groups.group_id)
        for split in splits:
            if set(split["train"]) & set(split["test"]) or set(split["train"]) | set(split["test"]) != universe:
                raise ValueError("Invalid group split.")
            for side in ["train", "test"]:
                if set(labels.loc[split[side]]) != {setting["control_label"], setting["disease_label"]}:
                    raise ValueError("A train/test partition lacks a condition.")
        write_json(output / f"{name}_primary_splits.json", {"dataset": name, "context": str(setting["primary_context"]), "splits": splits})
        summary[name] = {"context": str(setting["primary_context"]), "groups_by_condition": groups.condition.value_counts().to_dict(), "split_count": len(splits)}
    pd.concat(all_eligibility, ignore_index=True).to_csv(output / "anchor_group_eligibility.tsv", sep="\t", index=False)
    manifest = {"protocol_id": spec["protocol_id"], "status": "design_metadata_prepared_no_models_run",
                "config": str(config_path), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "common_gene_symbols": len(common), "common_gene_file_sha256": hashlib.sha256(gene_file.read_bytes()).hexdigest(),
                "inputs": provenance, "primary_cohorts": summary,
                "anchor_mapping": "candidate_labels_only_marker_maturity_review_required_before_biological_replication_claim"}
    (output / "protocol.yaml").write_text(config_path.read_text())
    manifest["artifact_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in output.iterdir() if p.is_file()}
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.config.expanduser().resolve(), args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
