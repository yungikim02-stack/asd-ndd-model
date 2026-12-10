"""Prepare all Perez singlets without changing the historical compact cohort.

All original cells, DIVs, annotations and line identifiers are retained.  The
diagnosis support tables are eligibility metadata, never cell filters.  Model
inputs retain the existing 512-gene/256-cell resource contract and 128-gene
CGCompass prior recipe.  Expression fitting remains explicitly transductive.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from asd_ndd.model_io import CountReader, normalize_counts
from .data import PROJECT, load_dataset, sha256_file, write_json
from .execution import prepare_execution_features


DEFAULT_OUTPUT = PROJECT / "Common/data/metadata/gnn_benchmark_perez_full_v1/perez"
SOURCE = PROJECT / "Common/data/processed/perez2025_organoid_singlets.h5ad"
EXPECTED_DIV_COUNTS = {"50": 21037, "100": 45275, "150": 31100}
EXPECTED_CELLS = 97412
MIN_CELLS = 20


def _progress(output: Path, stage: str, **details) -> None:
    write_json(output / "preparation_progress.json", {
        "status": "running", "stage": stage, "updated_unix": time.time(),
        **details,
    })
    print(json.dumps({"stage": stage, **details}, ensure_ascii=False), flush=True)


def _support_tables(obs: pd.DataFrame, splits: list[dict], output: Path) -> list[str]:
    """Declare support before model fitting; every original cell stays present."""
    groups = obs[["donor_id", "condition"]].drop_duplicates().sort_values("donor_id")
    group_ids = groups.donor_id.astype(str).tolist()
    labels = groups.set_index("donor_id").condition.to_dict()
    types = sorted(obs.cell_type.astype(str).unique())
    rows, summaries, fold_rows = [], [], []
    for context in ["all", "50", "100", "150"]:
        local = obs if context == "all" else obs.loc[obs.context.eq(context)]
        counts = local.groupby(["donor_id", "cell_type"], observed=True).size()
        for cell_type in types:
            count_by_group = {g: int(counts.get((g, cell_type), 0)) for g in group_ids}
            eligible = {g for g, n in count_by_group.items() if n >= MIN_CELLS}
            by_condition = {c: sum(labels[g] == c for g in eligible)
                            for c in ["control", "Dup15q"]}
            complete = eligible == set(group_ids)
            for group in group_ids:
                rows.append({"context": context, "cell_type": cell_type,
                             "group_id": group, "donor_id": group,
                             "condition": labels[group], "cells": count_by_group[group],
                             "passes_min_cells": group in eligible,
                             "minimum_cells": MIN_CELLS})
            summaries.append({"context": context, "cell_type": cell_type,
                              "cells": sum(count_by_group.values()),
                              "eligible_control_groups": by_condition["control"],
                              "eligible_disease_groups": by_condition["Dup15q"],
                              "eligible_for_diagnosis": complete,
                              "eligibility_rule": "all_six_lines_have_at_least_20_cells",
                              "exclusion_reason": "" if complete else "incomplete_line_cell_type_support"})
            for split in splits:
                supported = {side: [g for g in split[side] if g in eligible]
                             for side in ["train", "test"]}
                support = {f"{side}_{condition}_groups": sum(labels[g] == condition
                           for g in supported[side]) for side in ["train", "test"]
                           for condition in ["control", "Dup15q"]}
                both_conditions = all(support[f"{side}_{condition}_groups"] > 0
                                      for side in ["train", "test"]
                                      for condition in ["control", "Dup15q"])
                all_split_groups = all(len(supported[side]) == len(split[side])
                                       for side in ["train", "test"])
                fold_rows.append({"context": context, "cell_type": cell_type,
                                  "split_id": split["id"], **support,
                                  "both_conditions_in_train_and_test": both_conditions,
                                  "all_split_groups_have_min_cells": all_split_groups,
                                  "eligible_for_diagnosis": both_conditions and all_split_groups,
                                  "train_supported_groups": "|".join(supported["train"]),
                                  "test_supported_groups": "|".join(supported["test"])})
    pd.DataFrame(rows).to_csv(output / "diagnosis_eligibility.tsv", sep="\t", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "diagnosis_type_eligibility.tsv", sep="\t", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "per_fold_eligibility.tsv", sep="\t", index=False)
    return summary.loc[summary.context.eq("all") & summary.eligible_for_diagnosis,
                       "cell_type"].astype(str).tolist()


def _base_artifacts(output: Path, seed: int, n_hvg: int, threads: int) -> None:
    import anndata as ad
    import scanpy as sc

    _progress(output, "read_source_metadata")
    gene_file = PROJECT / "Common/data/metadata/pilot_protocol_singlets_v01/common_gene_symbols.tsv"
    split_file = PROJECT / "Common/data/metadata/gnn_benchmark_v1/perez/splits.json"
    genes = pd.read_csv(gene_file, sep="\t").gene_symbol.astype(str).to_numpy()
    if len(genes) != 22838:
        raise ValueError("The historical common gene universe has changed.")
    split_value = json.loads(split_file.read_text())
    splits = split_value["splits"] if isinstance(split_value, dict) else split_value
    if len(splits) != 9:
        raise ValueError("Expected the same nine historical line leave-pair-out partitions.")
    source_stat = SOURCE.stat()
    source_hash = sha256_file(SOURCE)
    reader = CountReader(SOURCE)
    try:
        obs = reader.obs.copy()
        obs.index = obs.index.astype(str)
        obs.index.name = "cell_id"
        if reader.shape != (EXPECTED_CELLS, 36601) or not obs.index.is_unique:
            raise ValueError("The source must be the complete immutable Perez singlet H5AD.")
        for column in ["donor_id", "condition", "cell_type", "cell_line_id"]:
            obs[column] = obs[column].astype(str)
            if obs[column].isin(["", "nan", "None"]).any():
                raise ValueError(f"Missing original metadata in {column}.")
        if not obs.donor_id.eq(obs.cell_line_id).all():
            raise ValueError("Expected donor_id to be the preserved line identifier.")
        obs["group_id"] = obs.donor_id
        obs["context"] = obs.days_in_vitro.astype(str)
        obs["y"] = obs.condition.eq("Dup15q").astype(int)
        if set(obs.condition) != {"control", "Dup15q"} or obs.donor_id.nunique() != 6:
            raise ValueError("The source must contain exactly three control and three Dup15q lines.")
        if obs.groupby("donor_id").condition.nunique().gt(1).any():
            raise ValueError("Line diagnosis is inconsistent.")
        if obs.groupby("context").size().to_dict() != EXPECTED_DIV_COUNTS:
            raise ValueError("All three original DIV strata must be preserved exactly.")
        if obs.cell_type.nunique() != 11:
            raise ValueError("The eleven original cell annotations must remain unchanged.")
        for split in splits:
            if (set(split["train"]) & set(split["test"]) or
                    set(split["train"]) | set(split["test"]) != set(obs.donor_id)):
                raise ValueError("Historical partition does not match the six original line IDs.")
        rows = np.arange(len(obs), dtype=np.int64)
        np.save(output / "source_rows.npy", rows)
        obs.reset_index()[["cell_id"]].to_csv(output / "full_cohort_cells.tsv", sep="\t", index=False)
        diagnosis_types = _support_tables(obs, splits, output)
        if len(diagnosis_types) != 10 or "AST" in diagnosis_types:
            raise ValueError("Expected ten supported pooled diagnosis types and explicit AST exclusion.")
        symbol = reader.var.gene_symbol.astype(object).fillna("").astype(str).str.strip().to_numpy()
        lookup = {gene: i for i, gene in enumerate(genes)}
        source_columns = np.array([i for i, value in enumerate(symbol) if value in lookup])
        target_columns = np.array([lookup[symbol[i]] for i in source_columns])
        mapping = sparse.csr_matrix((np.ones(len(source_columns), np.float32),
                                    (source_columns, target_columns)),
                                   shape=(reader.shape[1], len(genes)))
        blocks, libraries, detected = [], [], []
        source_total, common_total, nnz = 0.0, 0.0, 0
        for first in range(0, len(obs), 2048):
            last = min(first + 2048, len(obs))
            raw = reader.block(np.arange(first, last)).tocsr()
            if (not np.isfinite(raw.data).all() or (raw.data < 0).any() or
                    not np.allclose(raw.data, np.rint(raw.data), rtol=0, atol=1e-5)):
                raise ValueError("The counts layer must contain finite nonnegative raw integer counts.")
            lib = np.asarray(raw.sum(axis=1), dtype=np.float64).ravel()
            if (lib <= 0).any():
                raise ValueError("Zero original library; no cell can be silently removed.")
            current = (raw @ mapping).tocsr().astype(np.float32)
            blocks.append(current)
            libraries.append(lib)
            detected.append(np.asarray((raw > 0).sum(axis=1)).ravel())
            source_total += float(lib.sum())
            common_total += float(current.data.sum(dtype=np.float64))
            nnz += raw.nnz
            if first == 0 or last == len(obs) or first % (2048 * 8) == 0:
                _progress(output, "read_raw_counts", rows_read=last, rows_total=len(obs))
        counts = sparse.vstack(blocks, format="csr")
        del blocks
        libraries = np.concatenate(libraries)
        detected = np.concatenate(detected)
        expression = normalize_counts(counts, library_sizes=libraries).astype(np.float32)
        obs["source_row"] = rows
        obs["source_library_size"] = libraries
        obs["log1p_total_counts"] = np.log1p(libraries)
        obs["log1p_n_genes"] = np.log1p(detected)
        obs["common_count_coverage"] = np.asarray(counts.sum(axis=1)).ravel() / libraries
        for column in ["batch_capture", "batch_sequencing", "batch"]:
            if column not in obs:
                obs[column] = "not_available"
            obs[column] = obs[column].astype(object).fillna("not_available").astype(str)
        _progress(output, "fit_label_free_hvg_pca")
        temporary = ad.AnnData(expression.copy())
        sc.pp.highly_variable_genes(temporary, flavor="seurat", n_top_genes=min(n_hvg, len(genes)))
        dispersion = np.nan_to_num(temporary.var.dispersions_norm.to_numpy(), nan=-np.inf)
        hvg = np.flatnonzero(temporary.var.highly_variable.to_numpy())
        if len(hvg) > n_hvg:
            hvg = np.sort(hvg[np.argsort(-dispersion[hvg], kind="stable")[:n_hvg]])
        del temporary
        x_hvg = expression[:, hvg].toarray().astype(np.float32)
        with threadpool_limits(limits=threads):
            pca = PCA(n_components=15, svd_solver="randomized", random_state=seed)
            pca15 = pca.fit_transform(x_hvg).astype(np.float32)
            _progress(output, "build_label_free_global_pca_knn")
            nn = NearestNeighbors(n_neighbors=26, metric="euclidean", n_jobs=threads).fit(pca15)
            neighbors = nn.kneighbors(pca15, return_distance=False)
        rr, cc = [], []
        for index, local in enumerate(neighbors):
            other = local[local != index][:25]
            rr.extend([index] * len(other))
            cc.extend(other)
        adjacency = sparse.csr_matrix((np.ones(len(rr), np.int8), (rr, cc)),
                                      shape=(len(obs), len(obs)))
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        edge = np.vstack(adjacency.nonzero()).astype(np.int64)
        del adjacency, neighbors, rr, cc
        _progress(output, "write_base_artifacts")
        obs.to_csv(output / "obs.tsv", sep="\t", index=True)
        pd.DataFrame({"gene_symbol": genes,
                      "source_feature_count": np.bincount(target_columns, minlength=len(genes)),
                      "in_hvg": np.isin(np.arange(len(genes)), hvg)}).to_csv(
                          output / "genes.tsv", sep="\t", index=False)
        pd.DataFrame({"hvg_position": np.arange(len(hvg)), "gene_index": hvg,
                      "gene_symbol": genes[hvg]}).to_csv(output / "hvg_genes.tsv", sep="\t", index=False)
        reader.var.assign(source_gene_index=np.arange(len(reader.var))).to_csv(
            output / "source_genes.tsv", sep="\t")
        sparse.save_npz(output / "counts.npz", counts)
        sparse.save_npz(output / "expression.npz", expression)
        np.save(output / "x_hvg.npy", x_hvg)
        np.save(output / "hvg_indices.npy", hvg)
        np.save(output / "pca15.npy", pca15)
        np.save(output / "library_sizes.npy", libraries)
        np.save(output / "cell_edges.npy", edge)
        np.savez_compressed(output / "pca_transform.npz", mean=pca.mean_, components=pca.components_,
                            explained_variance_ratio=pca.explained_variance_ratio_, hvg_indices=hvg)
        write_json(output / "splits.json", {"dataset": "perez", "splits": splits})
        unchanged = (SOURCE.stat().st_size == source_stat.st_size and
                     SOURCE.stat().st_mtime_ns == source_stat.st_mtime_ns and
                     sha256_file(SOURCE) == source_hash)
        if not unchanged:
            raise ValueError("The source H5AD changed during read-only preparation.")
        write_json(output / "source_count_audit.json", {
            "passed": True, "all_source_rows_retained_once_in_original_order": True,
            "source_shape": list(reader.shape), "source_cells": len(obs),
            "source_genes": reader.shape[1], "common_genes": len(genes),
            "source_nonzero_count_entries": int(nnz),
            "source_total_raw_counts": source_total,
            "common_symbol_total_raw_counts": common_total,
            "full_source_libraries_used_for_normalization": True,
            "raw_count_validation": "all_stored_entries_finite_nonnegative_integer",
            "duplicate_symbol_policy": "sum_raw_counts_before_normalization",
            "original_metadata": "all_97412_original_cell_ids_line_ids_DIVs_and_cell_types_preserved",
            "source_sha256_before": source_hash, "source_sha256_after": source_hash,
            "source_unchanged": unchanged,
        })
        artifacts = [p for p in output.iterdir() if p.is_file() and p.name not in
                     {"manifest.json", "preparation_progress.json", "preparation_complete.json"}]
        write_json(output / "manifest.json", {
            "status": "prepared", "dataset": "perez", "cohort_version": "perez_all_div_all_cell_types_v1",
            "source_input": str(SOURCE.resolve()), "source_size_bytes": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns, "source_sha256": source_hash,
            "source_shape": list(reader.shape), "cells": len(obs), "groups": 6,
            "groups_by_condition": obs[["donor_id", "condition"]].drop_duplicates().condition.value_counts().to_dict(),
            "cell_types": sorted(obs.cell_type.unique()), "diagnosis_cell_types": diagnosis_types,
            "diagnosis_excluded_cell_types": ["AST"], "diagnosis_min_cells_per_line_cell_type": MIN_CELLS,
            "diagnosis_type_eligibility_rule": "all_six_lines_have_at_least_20_cells_in_pooled_DIV_data",
            "condition_labels": ["control", "Dup15q"], "context": "all_DIV",
            "contexts": ["50", "100", "150"], "context_counts": EXPECTED_DIV_COUNTS,
            "common_gene_count": len(genes), "n_hvg_requested": n_hvg, "n_hvg": len(hvg),
            "split_count": len(splits), "same_line_all_DIV_in_same_split": True,
            "split_source": str(split_file), "split_source_sha256": sha256_file(split_file),
            "fitting_scope": "all_Perez_singlets_all_DIV_full_cohort_label_free_transductive",
            "diagnosis_scope": "line_label_holdout_not_unseen_expression_generalization",
            "graph_n_other_neighbors": 25, "graph_symmetrization": "union", "self_edges": False,
            "seed": seed, "normalization": "sum_duplicate_raw_symbols_CP10K_ALL_original_source_library_log1p",
            "common_gene_list_sha256": sha256_file(gene_file),
            "cohort_list_sha256": sha256_file(output / "full_cohort_cells.tsv"),
            "builder_sha256": sha256_file(Path(__file__)),
            "historical_data_unchanged": True,
            "artifact_sha256": {p.name: sha256_file(p) for p in artifacts},
            "source_after_read_unchanged": unchanged,
        })
    finally:
        reader.close()


def _validate_existing(output: Path, n_hvg: int) -> None:
    manifest = json.loads((output / "manifest.json").read_text())
    if (manifest.get("cohort_version") != "perez_all_div_all_cell_types_v1" or
            manifest.get("cells") != EXPECTED_CELLS or manifest.get("n_hvg_requested") != n_hvg):
        raise ValueError("Existing directory is not the requested full Perez preparation.")
    for name, digest in manifest["artifact_sha256"].items():
        if sha256_file(output / name) != digest:
            raise ValueError(f"Prepared base artifact changed: {name}")


def prepare_full_perez(output: Path | str = DEFAULT_OUTPUT, *, seed: int = 20261111,
                       n_hvg: int = 2000, threads: int = 4, prepare_priors: bool = True) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    if (output / "manifest.json").exists():
        _validate_existing(output, n_hvg)
    else:
        allowed = {"preparation_progress.json", "preparation.log"}
        unexpected = [p.name for p in output.iterdir() if p.name not in allowed]
        if unexpected:
            raise ValueError(f"Incomplete preparation already contains outputs; preserve and inspect first: {unexpected[:8]}")
        _base_artifacts(output, seed, n_hvg, threads)
    _progress(output, "prepare_execution_panel_and_contexts")
    prepare_execution_features(output, feature_cap=512, context_size=256, seed=seed)
    if prepare_priors and not (output / "prior_manifest.json").exists():
        _progress(output, "prepare_fixed_official_priors")
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
                    "MKL_NUM_THREADS": str(threads), "CUDA_VISIBLE_DEVICES": "", "DGLBACKEND": "pytorch"})
        subprocess.run([str(PROJECT / ".envs/gnn/bin/python"),
                        str(PROJECT / "GNN_pilot/assets/prepare_priors.py"),
                        "--prepared", str(output.resolve())], check=True, env=env, cwd=PROJECT)
    prior = output / "prior_manifest.json"
    if prepare_priors:
        saved = json.loads(prior.read_text())
        for name, digest in saved["artifact_sha256"].items():
            if sha256_file(output / name) != digest:
                raise ValueError(f"Prepared biological prior changed: {name}")
    write_json(output / "preparation_complete.json", {
        "status": "complete", "cells": EXPECTED_CELLS, "cell_types": 11,
        "diagnosis_cell_types": 10, "contexts": ["50", "100", "150"],
        "manifest_sha256": sha256_file(output / "manifest.json"),
        "execution_manifest_sha256": sha256_file(output / "execution_manifest.json"),
        "prior_manifest_sha256": sha256_file(prior) if prior.exists() else None,
        "builder_sha256": sha256_file(Path(__file__)), "finished_unix": time.time(),
    })
    write_json(output / "preparation_progress.json", {"status": "complete", "stage": "complete",
               "cells": EXPECTED_CELLS, "updated_unix": time.time()})
    return output
