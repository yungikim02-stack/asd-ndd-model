"""Compact, immutable preparation of every Velmeshev singlet and both regions.

The common-symbol counts are stored once. The normalized common matrix and the
2,000-HVG matrix are temporary RAM values, not duplicate on-disk artifacts.
The 512-gene panel, PCA15 and fixed complete 256-cell contexts use the same
label-free equations as the qualified Perez P2 preparation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
import sklearn
from threadpoolctl import threadpool_limits

from asd_ndd.model_io import CountReader, normalize_counts
from .data import PROJECT, sha256_file, write_json
from .execution import C4_TARGETS

DEFAULT_OUTPUT = PROJECT / "Common/data/metadata/gnn_benchmark_velmeshev_full_v1/velmeshev"
SOURCE = PROJECT / "Common/data/processed/velmeshev2019_singlets.h5ad"
EXPECTED_CELLS = 99634
EXPECTED_REGIONS = {"ACC": 40510, "PFC": 59124}
MIN_CELLS = 20
SPLIT_SEED = 20261105


def _progress(output, stage, **details):
    value = {"status": "running", "stage": stage, "updated_unix": time.time(), **details}
    write_json(Path(output) / "preparation_progress.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def _atomic_npz(path, matrix):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    try:
        sparse.save_npz(temporary, matrix)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_array(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.save(stream, value, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def donor_splits(obs, output=None):
    """Predeclared label-blind split of sorted people for heldout inference."""
    groups = obs[["donor_id", "condition", "y"]].drop_duplicates().sort_values("donor_id").reset_index(drop=True)
    if groups.donor_id.duplicated().any() or len(groups) != 31:
        raise ValueError("A donor has conflicting diagnosis or the original 31 donors are missing.")
    sizes = obs.groupby("donor_id", observed=True).size()
    by_region = obs.groupby(["donor_id", "context"], observed=True).size()
    groups["n_cells"] = [int(sizes.get(d, 0)) for d in groups.donor_id]
    for region in ["ACC", "PFC"]:
        groups[region + "_cells"] = [int(by_region.get((d, region), 0)) for d in groups.donor_id]
    splits = []
    for fold, (train, test) in enumerate(KFold(3, shuffle=True, random_state=SPLIT_SEED).split(groups)):
        splits.append({"id": f"seed_{SPLIT_SEED}_fold_{fold}", "seed": SPLIT_SEED, "fold": fold,
                       "train": groups.iloc[train].donor_id.tolist(), "test": groups.iloc[test].donor_id.tolist()})
    generator = {"algorithm": "sklearn.model_selection.KFold", "split_generator": "KFold_label_blind", "n_splits": 3,
                 "shuffle": True, "random_state": SPLIT_SEED, "sklearn_version": sklearn.__version__,
                 "input_order": "lexicographically sorted donor_id; one row per original person",
                 "ordered_donor_ids": groups.donor_id.tolist(), "ordered_conditions": groups.condition.tolist(),
                 "ordered_y": groups.y.astype(int).tolist(),
                 "label_dependent_selection": False,
                 "formal_permutation_note": "Split construction does not inspect diagnosis; conditional heldout inference still respects eligible donor strata and fixed trained predictions."}
    if output is not None:
        output = Path(output)
        groups.to_csv(output / "donor_table.tsv", sep="\t", index=False)
        generator["donor_table_sha256"] = sha256_file(output / "donor_table.tsv")
        write_json(output / "split_generator.json", generator)
        write_json(output / "splits.json", {"dataset": "velmeshev", "split_generator": generator, "splits": splits})
    return groups, splits, generator


def support_tables(obs, splits, output=None):
    groups = obs[["donor_id", "condition"]].drop_duplicates().sort_values("donor_id")
    labels = groups.set_index("donor_id").condition.to_dict()
    donor_ids, types = groups.donor_id.tolist(), sorted(obs.cell_type.unique())
    rows, summaries, fold_rows = [], [], []
    for context in ["all", "ACC", "PFC"]:
        local = obs if context == "all" else obs.loc[obs.context.eq(context)]
        counts = local.groupby(["donor_id", "cell_type"], observed=True).size()
        for typ in types:
            eligible = {d for d in donor_ids if int(counts.get((d, typ), 0)) >= MIN_CELLS}
            condition_counts = {c: sum(labels[d] == c for d in eligible) for c in ["control", "ASD"]}
            valid = []
            for split in splits:
                supported = {side: [d for d in split[side] if d in eligible] for side in ["train", "test"]}
                sizes = {side + "_" + condition + "_groups": sum(labels[d] == condition for d in supported[side])
                         for side in ["train", "test"] for condition in ["control", "ASD"]}
                both = all(v >= 1 for v in sizes.values())
                valid.append(both)
                fold_rows.append({"context": context, "cell_type": typ, "split_id": split["id"], **sizes,
                                  "both_conditions_in_train_and_test": both, "eligible_for_diagnosis": both,
                                  "train_supported_groups": "|".join(supported["train"]),
                                  "test_supported_groups": "|".join(supported["test"])})
            overall = all(valid)
            summaries.append({"context": context, "cell_type": typ, "cells": int(local.cell_type.eq(typ).sum()),
                              "eligible_control_groups": condition_counts["control"],
                              "eligible_disease_groups": condition_counts["ASD"],
                              "eligible_for_diagnosis": overall, "valid_all_primary_folds": overall,
                              "eligibility_rule": "at_least20_cells_per_donor_type_and_both_conditions_in_train_and_test_in_all3_fixed_folds",
                              "exclusion_reason": "" if overall else "insufficient_condition_support_in_at_least_one_fixed_fold"})
            for donor in donor_ids:
                rows.append({"context": context, "cell_type": typ, "group_id": donor, "donor_id": donor,
                             "condition": labels[donor], "cells": int(counts.get((donor, typ), 0)),
                             "passes_min_cells": donor in eligible, "minimum_cells": MIN_CELLS,
                             "type_eligible_all_folds": overall})
    summary = pd.DataFrame(summaries)
    if output is not None:
        output = Path(output)
        pd.DataFrame(rows).to_csv(output / "diagnosis_eligibility.tsv", sep="\t", index=False)
        summary.to_csv(output / "diagnosis_type_eligibility.tsv", sep="\t", index=False)
        pd.DataFrame(fold_rows).to_csv(output / "per_fold_eligibility.tsv", sep="\t", index=False)
    return summary.loc[summary.context.eq("all") & summary.eligible_for_diagnosis, "cell_type"].tolist()


def _execution_artifacts(output, expression, genes, hvg, x_hvg, pca15, seed, threads):
    # These feature-selection and graph equations are copied from the qualified
    # execution.py path, without requiring its unused full-matrix disk loader.
    ranked = hvg[np.argsort(-np.var(x_hvg, axis=0, dtype=np.float64), kind="stable")]
    lookup = {g: i for i, g in enumerate(genes)}
    reserved = [lookup[g] for g in C4_TARGETS if g in lookup]
    selected = list(reserved)
    for index in ranked:
        if int(index) not in selected:
            selected.append(int(index))
        if len(selected) >= 512:
            break
    selected = np.sort(np.asarray(selected, dtype=np.int64))
    _atomic_array(output / "execution_gene_indices.npy", selected)
    _atomic_array(output / "x512.npy", expression[:, selected].toarray().astype(np.float32))
    pd.DataFrame({"feature_index": np.arange(len(selected)), "gene_index": selected,
                  "gene_symbol": genes[selected], "selection_reason": ["predeclared_C4_target" if i in reserved
                          else "label_free_HVG_variance" for i in selected]}).to_csv(output / "execution_genes.tsv", sep="\t", index=False)
    order = np.argsort(pca15[:, 0], kind="stable")
    chunks, valid, edge_values = [], [], {}
    for block, start in enumerate(range(0, len(order), 256)):
        real = order[start:start + 256]
        rows = np.r_[real, order[~np.isin(order, real)][:256 - len(real)]] if len(real) < 256 else real
        mask = np.arange(256) < len(real)
        with threadpool_limits(limits=threads):
            index = NearestNeighbors(n_neighbors=26, metric="euclidean", n_jobs=threads).fit(pca15[rows]).kneighbors(pca15[rows], return_distance=False)
        source, target = [], []
        for i, near in enumerate(index):
            other = near[near != i][:25]
            source.extend([i] * len(other)); target.extend(other)
        a = sparse.csr_matrix((np.ones(len(source), np.int8), (source, target)), shape=(256, 256))
        a = a.maximum(a.T); a.setdiag(1)
        edge_values[f"edges_{block:03d}"] = np.vstack(a.nonzero()).astype(np.int64)
        chunks.append(rows); valid.append(mask)
    temporary = output / f"contexts256.{os.getpid()}.tmp.npz"
    np.savez_compressed(temporary, rows=np.stack(chunks), valid=np.stack(valid), **edge_values)
    temporary.replace(output / "contexts256.npz")
    names = ["execution_gene_indices.npy", "x512.npy", "execution_genes.tsv", "contexts256.npz"]
    write_json(output / "execution_manifest.json", {"status": "prepared", "dataset": "velmeshev", "feature_cap": 512,
               "context_size": 256, "contexts": len(chunks), "cells": len(order),
               "feature_selection": "predeclared_C4_targets_plus_full_cohort_HVG_variance_ranking",
               "reserved_targets_present": [g for g in C4_TARGETS if g in lookup], "diagnosis_or_outcome_used": False,
               "context_order": "stable_PCA15_first_component",
               "tail_fillers": "unique_global_order_cells_not_in_tail; excluded_from_loss_and_output",
               "cell_graph": "within_fixed_context_PCA15_25_neighbors_undirected_union_with_self_edges",
               "global_graph_materialized": False, "global_graph_reason": "unused_by_the_frozen_fixed_context_P2_encoder_contract",
               "fit_scope": "full_cohort_label_free_transductive_resource_adaptation", "seed": seed,
               "builder_sha256": sha256_file(Path(__file__)),
               "reference_equations_source_sha256": sha256_file(PROJECT / "Common/src/asd_ndd/gnn_benchmark/execution.py"),
               "artifact_sha256": {name: sha256_file(output / name) for name in names}})


def _base_artifacts(output, seed, n_hvg, threads):
    import anndata as ad
    import scanpy as sc
    _progress(output, "read_source_metadata")
    gene_file = PROJECT / "Common/data/metadata/pilot_protocol_singlets_v01/common_gene_symbols.tsv"
    genes = pd.read_csv(gene_file, sep="\t").gene_symbol.astype(str).to_numpy()
    if len(genes) != 22838:
        raise ValueError("Historical exact common-symbol universe changed.")
    source_stat, source_hash = SOURCE.stat(), sha256_file(SOURCE)
    reader = CountReader(SOURCE)
    try:
        obs = reader.obs.copy(); obs.index = obs.index.astype(str); obs.index.name = "cell_id"
        if reader.shape != (99634, 65217) or not obs.index.is_unique:
            raise ValueError("Expected every original Velmeshev singlet exactly once.")
        for column in ["donor_id", "condition", "cell_type", "brain_region"]:
            obs[column] = obs[column].astype(str)
            if obs[column].isin(["", "nan", "None"]).any():
                raise ValueError(f"Missing source metadata: {column}")
        obs["group_id"] = obs.donor_id; obs["context"] = obs.brain_region; obs["y"] = obs.condition.eq("ASD").astype(int)
        if (obs.groupby("context").size().to_dict() != EXPECTED_REGIONS or obs.cell_type.nunique() != 17 or
                obs[["donor_id", "condition"]].drop_duplicates().condition.value_counts().to_dict() != {"control": 16, "ASD": 15}):
            raise ValueError("Original regions, all17 annotations and all31 donors must remain intact.")
        donors, splits, generator = donor_splits(obs, output)
        types = support_tables(obs, splits, output)
        if not types:
            raise ValueError("No original cell type supports both diagnoses in all three predeclared folds.")
        rows = np.arange(len(obs), dtype=np.int64)
        _atomic_array(output / "source_rows.npy", rows)
        obs.reset_index()[["cell_id"]].to_csv(output / "full_cohort_cells.tsv", sep="\t", index=False)
        symbols = reader.var.gene_symbol.astype(object).fillna("").astype(str).str.strip().to_numpy()
        lookup = {g: i for i, g in enumerate(genes)}
        source_columns = np.array([i for i, symbol in enumerate(symbols) if symbol in lookup])
        target_columns = np.array([lookup[symbols[i]] for i in source_columns])
        mapping = sparse.csr_matrix((np.ones(len(source_columns), np.float32), (source_columns, target_columns)),
                                   shape=(reader.shape[1], len(genes)))
        blocks, libraries, detected = [], [], []
        total, common_total, nnz = 0., 0., 0
        for first in range(0, len(obs), 2048):
            last = min(first + 2048, len(obs)); raw = reader.block(np.arange(first, last)).tocsr()
            if not np.isfinite(raw.data).all() or (raw.data < 0).any() or not np.allclose(raw.data, np.rint(raw.data), atol=1e-5, rtol=0):
                raise ValueError("Source counts must be finite nonnegative integers.")
            lib = np.asarray(raw.sum(axis=1), dtype=np.float64).ravel()
            if (lib <= 0).any():
                raise ValueError("No silent deletion of a zero-library source cell.")
            current = (raw @ mapping).tocsr().astype(np.float32)
            blocks.append(current); libraries.append(lib); detected.append(np.asarray((raw > 0).sum(axis=1)).ravel())
            total += float(lib.sum()); common_total += float(current.data.sum(dtype=np.float64)); nnz += int(raw.nnz)
            if first == 0 or last == len(obs) or first % 16384 == 0:
                _progress(output, "read_raw_counts", rows_read=last, rows_total=len(obs))
        counts = sparse.vstack(blocks, format="csr"); del blocks
        libraries = np.concatenate(libraries); detected = np.concatenate(detected)
        expression = normalize_counts(counts, library_sizes=libraries).astype(np.float32)
        obs["source_row"] = rows; obs["source_library_size"] = libraries
        obs["log1p_total_counts"] = np.log1p(libraries); obs["log1p_n_genes"] = np.log1p(detected)
        obs["common_count_coverage"] = np.asarray(counts.sum(axis=1)).ravel() / libraries
        for key in ["batch_capture", "batch_sequencing", "batch"]:
            if key not in obs: obs[key] = "not_available"
            obs[key] = obs[key].astype(object).fillna("not_available").astype(str)
        obs.to_csv(output / "obs.tsv", sep="\t", index=True)
        _progress(output, "fit_label_free_HVG_PCA_in_RAM")
        temporary = ad.AnnData(expression.copy())
        sc.pp.highly_variable_genes(temporary, flavor="seurat", n_top_genes=min(n_hvg, len(genes)))
        dispersion = np.nan_to_num(temporary.var.dispersions_norm.to_numpy(), nan=-np.inf)
        hvg = np.flatnonzero(temporary.var.highly_variable.to_numpy())
        if len(hvg) > n_hvg: hvg = np.sort(hvg[np.argsort(-dispersion[hvg], kind="stable")[:n_hvg]])
        del temporary
        x_hvg = expression[:, hvg].toarray().astype(np.float32)
        with threadpool_limits(limits=threads):
            pca = PCA(n_components=15, svd_solver="randomized", random_state=seed)
            pca15 = pca.fit_transform(x_hvg).astype(np.float32)
        _progress(output, "write_compact_base_artifacts")
        _atomic_npz(output / "counts.npz", counts)
        _atomic_array(output / "library_sizes.npy", libraries)
        _atomic_array(output / "pca15.npy", pca15)
        _atomic_array(output / "hvg_indices.npy", hvg)
        pd.DataFrame({"gene_symbol": genes, "source_feature_count": np.bincount(target_columns, minlength=len(genes)),
                      "in_hvg": np.isin(np.arange(len(genes)), hvg)}).to_csv(output / "genes.tsv", sep="\t", index=False)
        pd.DataFrame({"hvg_position": np.arange(len(hvg)), "gene_index": hvg, "gene_symbol": genes[hvg]}).to_csv(output / "hvg_genes.tsv", sep="\t", index=False)
        reader.var.assign(source_gene_index=np.arange(len(reader.var))).to_csv(output / "source_genes.tsv", sep="\t")
        np.savez_compressed(output / "pca_transform.npz", mean=pca.mean_, components=pca.components_,
                            explained_variance_ratio=pca.explained_variance_ratio_, hvg_indices=hvg)
        _execution_artifacts(output, expression, genes, hvg, x_hvg, pca15, seed, threads)
        unchanged = SOURCE.stat().st_size == source_stat.st_size and SOURCE.stat().st_mtime_ns == source_stat.st_mtime_ns and sha256_file(SOURCE) == source_hash
        if not unchanged: raise ValueError("Immutable source H5AD changed during read-only preparation.")
        write_json(output / "source_count_audit.json", {"passed": True, "source_shape": list(reader.shape),
                   "all_source_rows_retained_once_in_original_order": True, "source_nonzero_count_entries": nnz,
                   "source_total_raw_counts": total, "common_symbol_total_raw_counts": common_total,
                   "full_source_libraries_used_for_normalization": True,
                   "raw_count_validation": "all_stored_entries_finite_nonnegative_integer",
                   "duplicate_symbol_policy": "sum_raw_counts_before_normalization",
                   "original_metadata": "all99634_original_cell_IDs_donors_regions_annotations_preserved",
                   "source_sha256_before": source_hash, "source_sha256_after": source_hash, "source_unchanged": unchanged})
        excluded = {"manifest.json", "preparation_progress.json", "preparation_complete.json", "preparation.log", "preparation_parameters.json"}
        artifacts = [p for p in output.iterdir() if p.is_file() and p.name not in excluded and ".tmp" not in p.name]
        write_json(output / "manifest.json", {"status": "prepared", "dataset": "velmeshev", "cohort_version": "velmeshev_all_regions_all_cell_types_v1",
                   "source_input": str(SOURCE.resolve()), "source_size_bytes": source_stat.st_size, "source_mtime_ns": source_stat.st_mtime_ns,
                   "source_sha256": source_hash, "source_shape": list(reader.shape), "cells": len(obs), "groups": 31,
                   "groups_by_condition": {"control": 16, "ASD": 15}, "cell_types": sorted(obs.cell_type.unique()),
                   "diagnosis_cell_types": types, "diagnosis_excluded_cell_types": [], "diagnosis_min_cells_per_donor_cell_type": 20,
                   "diagnosis_type_eligibility_rule": "fixed_types_with_at_least_one_eligible_donor_per_condition_in_each_train_and_test_fold;ragged_donor_type_pools_min20",
                   "condition_labels": ["control", "ASD"], "context": "all_regions", "contexts": ["ACC", "PFC"],
                   "context_counts": EXPECTED_REGIONS, "common_gene_count": len(genes), "n_hvg_requested": n_hvg, "n_hvg": len(hvg),
                   "split_count": 3, "same_donor_all_regions_in_same_split": True, "split_generator": generator,
                   "fitting_scope": "all_Velmeshev_singlets_all_regions_full_cohort_label_free_transductive",
                   "diagnosis_scope": "donor_label_holdout_not_unseen_expression_generalization", "seed": seed,
                   "normalization": "sum_duplicate_raw_symbols_CP10K_ALL_original_source_library_log1p",
                   "storage_contract": "one_common_counts_CSR;X512_mmap;no_duplicate_full_expression_CSR_or_x_hvg_or_unused_global_graph",
                   "common_gene_list_sha256": sha256_file(gene_file), "cohort_list_sha256": sha256_file(output / "full_cohort_cells.tsv"),
                   "builder_sha256": sha256_file(Path(__file__)), "source_after_read_unchanged": unchanged,
                   "artifact_sha256": {p.name: sha256_file(p) for p in artifacts}})
    finally:
        reader.close()


def prepare_full_velmeshev(output=DEFAULT_OUTPUT, *, seed=20261111, n_hvg=2000, threads=2, prepare_priors=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    parameters = {"dataset": "velmeshev", "source": str(SOURCE.resolve()), "seed": seed, "n_hvg": n_hvg,
                  "split_seed": SPLIT_SEED, "builder_sha256": sha256_file(Path(__file__))}
    contract = output / "preparation_parameters.json"
    if contract.exists() and json.loads(contract.read_text()) != parameters:
        raise ValueError("A previous preparation used different source/settings; use a new output directory.")
    write_json(contract, parameters)
    if (output / "manifest.json").exists():
        manifest = json.loads((output / "manifest.json").read_text())
        if manifest.get("cohort_version") != "velmeshev_all_regions_all_cell_types_v1": raise ValueError("Wrong cohort output.")
        for name, digest in manifest["artifact_sha256"].items():
            if sha256_file(output / name) != digest: raise ValueError("Changed immutable prepared artifact: " + name)
    else:
        _base_artifacts(output, seed, n_hvg, threads)
    if prepare_priors and not (output / "prior_manifest.json").exists():
        _progress(output, "prepare_fixed_official_priors")
        env = os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES="", DGLBACKEND="pytorch", OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        subprocess.run([str(PROJECT / ".envs/gnn/bin/python"), str(PROJECT / "GNN_pilot/assets/prepare_priors.py"),
                        "--prepared", str(output.resolve())], cwd=PROJECT, env=env, check=True)
    if prepare_priors:
        prior = json.loads((output / "prior_manifest.json").read_text())
        for name, digest in prior["artifact_sha256"].items():
            if sha256_file(output / name) != digest: raise ValueError("Biological prior changed: " + name)
    write_json(output / "preparation_complete.json", {"status": "complete", "dataset": "velmeshev", "cells": 99634,
               "cell_types": 17, "diagnosis_cell_types": len(json.loads((output / "manifest.json").read_text())["diagnosis_cell_types"]), "contexts": ["ACC", "PFC"],
               "manifest_sha256": sha256_file(output / "manifest.json"),
               "execution_manifest_sha256": sha256_file(output / "execution_manifest.json"),
               "prior_manifest_sha256": sha256_file(output / "prior_manifest.json") if prepare_priors else None,
               "builder_sha256": sha256_file(Path(__file__)), "finished_unix": time.time()})
    _progress(output, "complete", cells=99634)
    return output


def load_full_velmeshev(path, counts=False):
    """Dataset schema for new P2 code, with no unused CSR/dense duplicates."""
    path = Path(path)
    obs = pd.read_csv(path / "obs.tsv", sep="\t", low_memory=False, dtype={"cell_id": str, "donor_id": str, "group_id": str, "context": str})
    genes = pd.read_csv(path / "genes.tsv", sep="\t")
    with np.load(path / "contexts256.npz") as archive:
        contexts = [{"indices": archive["rows"][i].copy(), "valid_mask": archive["valid"][i].copy(),
                     "edge_index": archive[f"edges_{i:03d}"].copy()} for i in range(len(archive["rows"]))]
    indices = np.load(path / "execution_gene_indices.npy")
    feature_genes = pd.read_csv(path / "execution_genes.tsv", sep="\t").gene_symbol.astype(str).to_numpy()
    result = {"root": path, "dataset": "velmeshev", "manifest": json.loads((path / "manifest.json").read_text()),
              "obs": obs, "genes": genes.gene_symbol.astype(str).to_numpy(), "gene_table": genes,
              "splits": json.loads((path / "splits.json").read_text())["splits"], "contexts": contexts,
              "x": np.load(path / "x512.npy", mmap_mode="r"), "library_sizes": np.load(path / "library_sizes.npy", mmap_mode="r"),
              "source_rows": np.load(path / "source_rows.npy", mmap_mode="r"), "pca15": np.load(path / "pca15.npy", mmap_mode="r"),
              "hvg_indices": np.load(path / "hvg_indices.npy"), "execution_gene_indices": indices, "gene_indices": indices,
              "feature_genes": feature_genes, "execution_genes": feature_genes,
              "execution_manifest": json.loads((path / "execution_manifest.json").read_text())}
    result["X"] = result["x"]
    if counts: result["counts"] = sparse.load_npz(path / "counts.npz")
    return result
