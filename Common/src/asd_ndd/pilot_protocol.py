"""Opt-in execution of frozen feature, cohort and group-split specifications.

Projection conditions share exact gene symbols and original-library denominators.
LangCell deliberately retains its native gene vocabulary; biolord is transductive.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from .model_io import CountReader

ROOT = Path(__file__).resolve().parents[3]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def add_protocol_arguments(parser):
    parser.add_argument("--protocol", type=Path, help="Opt in to a pilot protocol YAML; native behavior is retained when omitted.")
    parser.add_argument("--dataset", help="Dataset key in the protocol, e.g. velmeshev or dup15q.")
    parser.add_argument("--protocol-metadata", type=Path, help="Frozen metadata directory; defaults to YAML metadata_directory and is prepared if absent.")
    parser.add_argument("--preprocessing-condition", choices=["PP0", "PP1", "PP2"], help="GenePT/scELMo condition; defaults to the YAML reference (PP1).")
    parser.add_argument("--plan-only", action="store_true", help="Validate and print cohort, genes and splits without extracting embeddings.")


def reject_protocol_overrides(argv):
    protected = {"--counts-layer", "--gene-column", "--normalization", "--pooling", "--target-sum", "--max-cells",
                 "--known-attributes", "--n-top-genes", "--n-components", "--donor-key", "--condition-key", "--cell-type-key",
                 "--control-label", "--disease-label", "--region-key", "--region", "--folds", "--folds-file",
                 "--min-cells", "--min-donors", "--seed", "--covariates", "--numeric-covariates"}
    conflicts = protected.intersection(token.split("=", 1)[0] for token in argv)
    if conflicts:
        raise ValueError("Protocol owns these settings; edit the YAML instead of overriding: " + ", ".join(sorted(conflicts)))


class CommonGeneReader:
    """Read-only count view: sum duplicate symbols, preserve original libraries."""
    library_scope = "all_original_feature_counts_before_common_gene_subsetting"

    def __init__(self, reader, symbols, symbol_key):
        self.source = reader
        self.obs = reader.obs
        self.path = reader.path
        self.symbols = list(symbols)
        lookup = {gene: i for i, gene in enumerate(self.symbols)}
        values = reader.var[symbol_key].astype(str).str.strip()
        use = values.isin(lookup).to_numpy()
        self.mapping = sparse.csr_matrix((np.ones(int(use.sum()), dtype=np.float32),
                                         (np.flatnonzero(use), [lookup[g] for g in values[use]])),
                                        shape=(reader.shape[1], len(self.symbols)))
        missing = set(self.symbols) - set(values[use])
        if missing:
            raise ValueError(f"Common gene symbols absent from this input: {sorted(missing)[:10]}")
        self.var = pd.DataFrame({"gene_symbol": self.symbols}, index=pd.Index(self.symbols, name="gene_symbol_id"))
        self.shape = (reader.shape[0], len(self.symbols))

    def block_with_library(self, rows):
        original = self.source.block(rows)
        totals = np.asarray(original.sum(axis=1)).ravel()
        if not np.isfinite(totals).all() or (totals <= 0).any():
            raise ValueError("Zero or invalid original library; no cell was silently removed.")
        return original.dot(self.mapping).tocsr(), totals

    def block(self, rows):
        return self.block_with_library(rows)[0]

    def close(self):
        self.source.close()


class ProtocolPlan:
    def __init__(self, config_path, dataset, metadata=None, input_path=None):
        self.config_path = project_path(config_path)
        self.spec = yaml.safe_load(self.config_path.read_text())
        preprocessing = self.spec["preprocessing"]
        supported_policies = {"symbol_matching": "exact_trimmed_case_sensitive_no_alias_guessing",
                              "duplicate_symbols": "sum_raw_counts_before_log_transform",
                              "gene_universe": "exact_symbol_intersection_of_both_feature_annotations",
                              "library_size_denominator": CommonGeneReader.library_scope,
                              "shared_gene_subsetting": "after_library_size_calculation", "log_transform": "log1p",
                              "zero_library_policy": "stop_and_report_no_silent_cell_deletion"}
        for key, expected in supported_policies.items():
            if preprocessing.get(key) != expected:
                raise ValueError(f"Unsupported protocol policy {key}: expected {expected}.")
        if preprocessing["normalize_target"] <= 0 or preprocessing["min_cells_per_group_celltype_context"] < 1:
            raise ValueError("Invalid normalization target or minimum cell count.")
        if dataset not in self.spec["datasets"]:
            raise ValueError(f"Choose --dataset from {list(self.spec['datasets'])}.")
        self.dataset = dataset
        self.setting = self.spec["datasets"][dataset]
        self.input_path = project_path(self.setting["input"])
        if input_path is not None and project_path(input_path) != self.input_path:
            raise ValueError("--input differs from the protocol source. Create a new YAML and metadata directory for a different input.")
        self.metadata = project_path(metadata or self.spec["metadata_directory"])
        manifest_path = self.metadata / "manifest.json"
        if not manifest_path.exists():
            subprocess.run([sys.executable, str(ROOT / "Common/scripts/07_prepare_pilot_protocol.py"),
                            "--config", str(self.config_path), "--output", str(self.metadata)],
                           cwd=ROOT, check=True, stdout=sys.stderr)
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest["config_sha256"] != sha256(self.config_path):
            raise ValueError("Protocol YAML differs from frozen metadata; choose a new metadata directory.")
        for filename, expected in self.manifest.get("artifact_sha256", {}).items():
            if sha256(self.metadata / filename) != expected:
                raise ValueError(f"Frozen protocol artifact changed: {filename}")
        genes_path = self.metadata / "common_gene_symbols.tsv"
        if sha256(genes_path) != self.manifest["common_gene_file_sha256"]:
            raise ValueError("Common gene file differs from the frozen manifest.")
        self.symbols = pd.read_csv(genes_path, sep="\t", dtype=str).gene_symbol.tolist()
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("The common gene universe must be nonempty and unique.")
        self.anchors = {key: self.spec["anchors"][key][dataset] for key in self.spec["evaluation"]["primary_anchors"]}
        if len(set(self.anchors.values())) != len(self.anchors):
            raise ValueError("Primary anchors must map to distinct cell types.")
        self.groups = pd.read_csv(self.metadata / f"{dataset}_primary_groups.tsv", sep="\t", dtype=str)
        self.splits = json.loads((self.metadata / f"{dataset}_primary_splits.json").read_text())["splits"]
        source = self.manifest["inputs"][dataset]
        stat = self.input_path.stat()
        if Path(source["input"]).resolve() != self.input_path or (stat.st_size, stat.st_mtime_ns) != (source["size_bytes"], source["mtime_ns"]):
            raise ValueError("Input source or file fingerprint changed; rebuild metadata in a new directory.")
        reader = CountReader(self.input_path, self.spec["preprocessing"]["raw_counts_layer"])
        try:
            self.obs = reader.obs.copy()
            cols = [self.setting[key] for key in ["group_key", "condition_key", "cell_type_key", "context_key"]]
            meta = self.obs[cols].astype(str)
            meta.columns = ["group_id", "condition", "cell_type", "context"]
            if hashlib.sha256(meta.to_csv(index=True).encode()).hexdigest() != source["grouping_metadata_sha256"]:
                raise ValueError("Grouping metadata changed since protocol preparation.")
            feature_hash = hashlib.sha256(reader.var.to_csv(index=True).encode()).hexdigest()
            if source.get("feature_annotation_sha256", feature_hash) != feature_hash:
                raise ValueError("Feature annotation changed since protocol preparation.")
            if meta.isin(["", "nan", "None"]).any().any():
                raise ValueError("Missing group, condition, cell type or context.")
            labels = meta.groupby("group_id").condition.agg(lambda x: tuple(set(x)))
            if any(len(x) != 1 for x in labels):
                raise ValueError("Conflicting group labels.")
            select = meta.context.eq(str(self.setting["primary_context"])) & meta.cell_type.isin(self.anchors.values())
            counts = meta.loc[select].groupby(["group_id", "cell_type"]).size().unstack(fill_value=0).reindex(columns=self.anchors.values(), fill_value=0)
            threshold = self.spec["preprocessing"]["min_cells_per_group_celltype_context"]
            eligible = set(counts.index[counts.ge(threshold).all(axis=1)])
            expected = meta.loc[meta.group_id.isin(eligible), ["group_id", "condition"]].drop_duplicates().sort_values("group_id").reset_index(drop=True)
            actual = self.groups[["group_id", "condition"]].sort_values("group_id").reset_index(drop=True)
            if not expected.equals(actual) or self.groups.group_id.duplicated().any():
                raise ValueError("Frozen primary cohort differs from complete-anchor eligibility.")
            self.rows = np.flatnonzero(select & meta.group_id.isin(eligible))
            self.selected_obs = self.obs.iloc[self.rows].copy()
            self.selected_meta = meta.iloc[self.rows].copy()
            cells_path = self.metadata / f"{dataset}_primary_cells.tsv"
            if cells_path.exists() and pd.read_csv(cells_path, sep="\t", dtype=str).cell_id.tolist() != self.selected_obs.index.tolist():
                raise ValueError("Frozen primary cell IDs differ from the selected input.")
            CommonGeneReader(reader, self.symbols, self.setting["gene_symbol_key"])
        finally:
            reader.close()
        self._validate_splits()

    def _validate_splits(self):
        universe = set(self.groups.group_id)
        labels = self.groups.set_index("group_id").condition
        conditions = {self.setting["control_label"], self.setting["disease_label"]}
        minimum = self.setting["min_groups_per_condition"]
        if set(labels) != conditions or labels.value_counts().min() < minimum:
            raise ValueError("Insufficient primary groups per condition.")
        if len({s['id'] for s in self.splits}) != len(self.splits):
            raise ValueError("Duplicate split IDs.")
        for split in self.splits:
            train, test = set(split["train"]), set(split["test"])
            if train & test or train | test != universe or len(train) != len(split["train"]) or len(test) != len(split["test"]):
                raise ValueError("Invalid or overlapping train/test group split.")
            if any(set(labels.loc[list(side)]) != conditions for side in [train, test]):
                raise ValueError("A split lacks both conditions.")
        if self.dataset == "velmeshev":
            seeds = [self.spec["evaluation"]["velmeshev_splits"]["primary_seed"], *self.spec["evaluation"]["velmeshev_splits"]["sensitivity_seeds"]]
            if set(s.get("seed") for s in self.splits) != set(seeds):
                raise ValueError("Frozen split seeds differ from the YAML.")
            for seed in seeds:
                local = [s for s in self.splits if s["seed"] == seed]
                if len(local) != 3 or sorted(g for s in local for g in s["test"]) != sorted(universe):
                    raise ValueError("Each seed must partition all primary groups into three test folds.")
        else:
            c = set(labels[labels.eq(self.setting["control_label"])].index)
            d = universe - c
            observed = {tuple(sorted(s["test"])) for s in self.splits}
            expected = {tuple(sorted([a, b])) for a in c for b in d}
            if observed != expected or len(self.splits) != self.spec["evaluation"]["dup15q_splits"]["expected_splits"]:
                raise ValueError("The frozen splits must contain every control/disease pair once.")

    def projection_condition(self, model, condition=None):
        if model not in {"genept", "scelmo"}:
            if condition is not None:
                raise ValueError("--preprocessing-condition applies only to GenePT/scELMo.")
            return None, {}
        name = condition or self.spec["projection_conditions"]["reference"]
        transform = self.spec["projection_conditions"]["conditions"][name]
        if transform["normalization"] != "log1p_cp10k" or transform["pooling"] not in {"aa", "wa"} or not isinstance(transform["cell_l2"], bool):
            raise ValueError("Unsupported projection condition.")
        return name, transform

    def provenance(self, model, condition=None):
        name, transform = self.projection_condition(model, condition)
        return {"protocol_id": self.spec["protocol_id"], "protocol_config": str(self.config_path),
                "protocol_config_sha256": sha256(self.config_path), "metadata_directory": str(self.metadata),
                "metadata_manifest_sha256": sha256(self.metadata / "manifest.json"), "dataset": self.dataset,
                "condition": name, "transform": transform, "primary_context": str(self.setting["primary_context"]),
                "anchors": self.anchors, "selected_cells": len(self.rows), "source_cells": len(self.obs),
                "groups_by_condition": self.groups.condition.value_counts().to_dict(), "splits": len(self.splits),
                "selected_cell_id_sha256": hashlib.sha256("\n".join(self.selected_obs.index).encode()).hexdigest(),
                "common_genes": len(self.symbols), "common_gene_file_sha256": sha256(self.metadata / "common_gene_symbols.tsv"),
                "gene_track": "native_official_vocabulary_reference" if model == "langcell" else "common_symbol_universe",
                "library_size_denominator": CommonGeneReader.library_scope,
                "evaluation_scope": "explicit_within_split_primary_metrics; secondary_inference_not_implemented",
                "full_protocol_implemented": False}

    def snapshot(self, destination, model, condition=None):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "protocol.yaml").write_text(self.config_path.read_text())
        self.groups.to_csv(destination / "primary_groups.tsv", sep="\t", index=False)
        pd.DataFrame({"cell_id": self.selected_obs.index}).to_csv(destination / "primary_cells.tsv", sep="\t", index=False)
        pd.DataFrame({"gene_symbol": self.symbols}).to_csv(destination / "common_gene_symbols.tsv", sep="\t", index=False)
        (destination / "splits.json").write_text(json.dumps(self.splits, indent=2) + "\n")
        (destination / "application.json").write_text(json.dumps(self.provenance(model, condition), indent=2, ensure_ascii=False) + "\n")
