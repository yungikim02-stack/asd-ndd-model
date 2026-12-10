#!/usr/bin/env python3
"""Evaluate the fixed 73,340-cell ASD core SysVI integration without refitting it.

SysVI is a transductive integration of all donors.  Only the PCA baseline is
fitted on the original training donors; cell-type classification is train-to-test.
Batch mixing is measured within each cell type on the original test donors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


DEFAULT_SOURCE = Path(
    "/inputs/collaborator-model/"
    "data/processed/integrated/v0_neurons.h5ad"
)
DEFAULT_MODEL_GENES = Path(
    "/inputs/collaborator-model/"
    "model/v0/inputs/genes.txt"
)
N_CELLS, N_GENES, N_MODEL_GENES, N_BATCHES = 73340, 30031, 3000, 3


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest_names(names) -> str:
    return hashlib.sha256(("\n".join(map(str, names)) + "\n").encode()).hexdigest()


def lisi_column(result, column: str = "dataset") -> np.ndarray:
    """Handle both harmonypy ndarray and DataFrame return conventions."""
    if isinstance(result, pd.DataFrame):
        require(column in result.columns, f"LISI result is missing column {column!r}")
        values = result[column].to_numpy(dtype=float)
    else:
        values = np.asarray(result, dtype=float)
        if values.ndim == 2:
            require(values.shape[1] == 1, f"Unexpected LISI array shape: {values.shape}")
            values = values[:, 0]
    require(values.ndim == 1, f"Expected one LISI value per cell, got {values.shape}")
    return values


def close_backed(data) -> None:
    if getattr(data, "isbacked", False):
        data.file.close()


def validate_labels(obs: pd.DataFrame, columns: list[str]) -> None:
    invalid = {"", "nan", "none", "<na>", "nat"}
    for col in columns:
        require(col in obs, f"Missing required observation column: {col}")
        require(not obs[col].isna().any(), f"Missing labels in obs[{col!r}]")
        values = obs[col].astype(str).str.strip()
        require(not values.str.lower().isin(invalid).any(), f"Empty labels in {col}")
        obs[col] = values


def validate_inputs(run_dir: Path, source: Path, model_genes_path: Path):
    obs = pd.read_csv(run_dir / "obs.tsv", sep="\t", index_col=0)
    obs.index = obs.index.astype(str)
    require(len(obs) == N_CELLS, f"Expected {N_CELLS} observations, got {len(obs)}")
    require(obs.index.is_unique, "Duplicate cell identifiers in obs.tsv")
    validate_labels(obs, ["dataset", "cell_type", "donor", "split", "diagnosis", "region"])
    require(set(obs["split"]) == {"train", "val", "test"}, "Unexpected split labels")
    require(obs.groupby("donor")["split"].nunique().max() == 1, "Donor split leakage")
    require(obs["donor"].nunique() == 96, "The original 96 donors were not retained")
    require(obs["dataset"].nunique() == N_BATCHES, "Expected exactly three datasets")
    require(obs["cell_type"].nunique() == 3, "Expected exactly three cell types")

    integrated = ad.read_h5ad(run_dir / "sysvi_integrated.h5ad", backed="r")
    model_input = ad.read_h5ad(run_dir / "model_input.h5ad", backed="r")
    original = ad.read_h5ad(source, backed="r")
    try:
        require(integrated.shape == (N_CELLS, N_GENES), "Unexpected integrated shape")
        require(model_input.shape == (N_CELLS, N_MODEL_GENES), "Unexpected model input shape")
        require(original.shape == integrated.shape, "Source/integrated shape mismatch")
        for label, data in (("integrated", integrated), ("model input", model_input),
                            ("source", original)):
            require(np.array_equal(data.obs_names.astype(str), obs.index),
                    f"Cell order mismatch: {label} versus obs.tsv")
            require(data.var_names.is_unique, f"Duplicate genes in {label}")
        require(np.array_equal(original.var_names, integrated.var_names),
                "Original/integrated gene order mismatch")
        require(model_input.var_names.isin(integrated.var_names).all(),
                "Model genes are not a subset of source genes")
        declared_genes = [line.strip() for line in model_genes_path.read_text().splitlines()
                          if line.strip()]
        require(len(declared_genes) == N_MODEL_GENES and len(set(declared_genes)) == N_MODEL_GENES,
                "The declared 3,000-gene list has missing or duplicate entries")
        require(np.array_equal(model_input.var_names.astype(str), declared_genes),
                "model_input.h5ad gene order differs from the original genes.txt")
        for label, data in (("integrated", integrated), ("model input", model_input)):
            for col in ("dataset", "cell_type", "donor", "split"):
                require(col in data.obs, f"Missing {label} obs[{col}]")
                require(np.array_equal(data.obs[col].astype(str), obs[col]),
                        f"{label} and obs.tsv disagree on {col}")
        require("counts" in model_input.layers, "model_input.h5ad lacks the counts layer")
        require("X_sysvi" in integrated.obsm, "Integrated H5AD lacks X_sysvi")
        z = np.asarray(np.load(run_dir / "embeddings.npy", mmap_mode="r"))
        require(z.shape == (N_CELLS, 30), f"Unexpected SysVI latent shape: {z.shape}")
        require(np.isfinite(z).all(), "Non-finite SysVI latent values")
        require(np.array_equal(np.asarray(integrated.obsm["X_sysvi"]), z),
                "embeddings.npy and H5AD X_sysvi differ")
        provenance = {
            "source_h5ad": str(source), "n_cells": N_CELLS, "n_genes": N_GENES,
            "n_model_genes": N_MODEL_GENES,
            "cell_order_sha256": digest_names(obs.index),
            "source_gene_order_sha256": digest_names(integrated.var_names),
            "model_gene_order_sha256": digest_names(model_input.var_names),
            "model_gene_list": str(model_genes_path),
        }
    except Exception:
        close_backed(model_input)
        raise
    finally:
        close_backed(integrated)
        close_backed(original)
    return obs, model_input, z, provenance


def dense32(values) -> np.ndarray:
    result = values.toarray() if sparse.issparse(values) else np.asarray(values)
    result = np.asarray(result, dtype=np.float32)
    require(np.isfinite(result).all(), "Non-finite normalized expression")
    return result


def train_pca(model_input, obs: pd.DataFrame, seed: int):
    train = np.flatnonzero(obs["split"].to_numpy() == "train")
    pca = PCA(n_components=30, svd_solver="randomized", random_state=seed)
    train_x = dense32(model_input.X[train, :])
    require(train_x.min() >= 0, "Expected nonnegative log1p CP10k expression")
    pca.fit(train_x)
    del train_x
    z = np.empty((len(obs), 30), dtype=np.float32)
    for start in range(0, len(obs), 4096):
        stop = min(start + 4096, len(obs))
        z[start:stop] = pca.transform(dense32(model_input.X[start:stop, :]))
    require(np.isfinite(z).all(), "Non-finite PCA output")
    return z, pca.explained_variance_ratio_.astype(float).tolist()


def evaluate_embedding(name: str, z: np.ndarray, obs: pd.DataFrame, n_jobs: int):
    from harmonypy.lisi import compute_lisi

    require(z.ndim == 2 and len(z) == len(obs), f"{name}: latent row mismatch")
    require(np.isfinite(z).all(), f"{name}: non-finite latent values")
    require(np.all(np.linalg.norm(z, axis=1) > 0), f"{name}: zero-norm embedding")
    z = normalize(z, norm="l2")
    train = obs["split"].to_numpy() == "train"
    test = obs["split"].to_numpy() == "test"
    clf = KNeighborsClassifier(n_neighbors=15, metric="euclidean", algorithm="brute",
                               n_jobs=n_jobs)
    clf.fit(z[train], obs.loc[train, "cell_type"])
    prediction = clf.predict(z[test])
    truth = obs.loc[test, "cell_type"].to_numpy()
    acc = float(accuracy_score(truth, prediction))
    macro_f1 = float(f1_score(truth, prediction, average="macro", zero_division=0))
    rows, raw_scores, same_scores, expected_scores = [], [], [], []
    per_cell = []
    for cell_type in sorted(obs["cell_type"].unique()):
        mask = test & (obs["cell_type"].to_numpy() == cell_type)
        labels = obs.loc[mask, ["dataset"]].copy()
        require(labels["dataset"].nunique() == N_BATCHES,
                f"{cell_type}: expected all three batches among test donors")
        require(len(labels) > 3 * 30, f"{cell_type}: too few cells for perplexity 30")
        local = z[mask]
        lisi = lisi_column(compute_lisi(local, labels, ["dataset"], perplexity=30))
        require(len(lisi) == len(labels), f"{name}/{cell_type}: LISI cell count mismatch")
        require(np.isfinite(lisi).all(), f"{name}/{cell_type}: non-finite iLISI")
        require(np.all((lisi >= 1 - 1e-5) & (lisi <= N_BATCHES + 1e-5)),
                f"{name}/{cell_type}: raw iLISI out of range")
        batches = labels["dataset"].to_numpy()
        nn = NearestNeighbors(n_neighbors=16, metric="euclidean", algorithm="brute",
                              n_jobs=n_jobs).fit(local)
        indices = nn.kneighbors(local, return_distance=False)
        neighbors = np.asarray([row[row != i][:15] for i, row in enumerate(indices)])
        require(neighbors.shape == (len(labels), 15), "Neighbor/self-exclusion error")
        same = (batches[neighbors] == batches[:, None]).mean(axis=1)
        counts = labels["dataset"].value_counts().to_numpy(dtype=float)
        n = len(labels)
        expected = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))
        expected_p2 = float(np.sum((counts / n) ** 2))
        raw_mean = float(lisi.mean())
        rows.append({
            "method": name, "cell_type": cell_type, "n_test_cells": n,
            "ilisi_raw_mean": raw_mean, "ilisi_normalized": (raw_mean - 1) / 2,
            "same_dataset_knn15": float(same.mean()),
            "same_dataset_expected": expected, "same_dataset_expected_sum_p2": expected_p2,
            "same_dataset_minus_expected": float(same.mean() - expected),
            "cell_type_knn15_accuracy": np.nan, "cell_type_knn15_macro_f1": np.nan,
        })
        raw_scores.append(lisi)
        same_scores.append(same)
        expected_scores.append(np.full(n, expected))
        per_cell.append(pd.DataFrame({"cell_id": labels.index, "method": name,
                                     "cell_type": cell_type, "ilisi_raw": lisi,
                                     "ilisi_normalized": (lisi - 1) / 2,
                                     "same_dataset_knn15": same}))
    all_raw, all_same = np.concatenate(raw_scores), np.concatenate(same_scores)
    all_expected = np.concatenate(expected_scores)
    rows.insert(0, {
        "method": name, "cell_type": "all", "n_test_cells": int(test.sum()),
        "ilisi_raw_mean": float(all_raw.mean()),
        "ilisi_normalized": float((all_raw.mean() - 1) / 2),
        "same_dataset_knn15": float(all_same.mean()),
        "same_dataset_expected": float(all_expected.mean()),
        "same_dataset_expected_sum_p2": np.nan,
        "same_dataset_minus_expected": float((all_same - all_expected).mean()),
        "cell_type_knn15_accuracy": acc, "cell_type_knn15_macro_f1": macro_f1,
    })
    return rows, pd.concat(per_cell, ignore_index=True)


def plot_umap(z, obs: pd.DataFrame, run_dir: Path, seed: int):
    import scanpy as sc

    # embeddings.npy is memory-mapped read-only.  pynndescent 0.5.x's explicit
    # Numba signatures require a writable float32 C array for angular trees.
    data = ad.AnnData(X=np.array(z, dtype=np.float32, order="C", copy=True), obs=obs.copy())
    sc.pp.neighbors(data, n_neighbors=30, metric="cosine", random_state=seed)
    sc.tl.umap(data, min_dist=0.3, random_state=seed)
    coords = np.asarray(data.obsm["X_umap"])
    require(coords.shape == (N_CELLS, 2) and np.isfinite(coords).all(), "Invalid UMAP")
    table = pd.DataFrame(coords, columns=["UMAP1", "UMAP2"], index=obs.index)
    table.index.name = "cell_id"
    table.join(obs[["dataset", "cell_type", "diagnosis", "region", "donor", "split"]]).to_csv(
        run_dir / "umap.tsv", sep="\t")
    order = np.random.default_rng(seed).permutation(len(obs))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, key in zip(axes.flat, ("dataset", "cell_type", "diagnosis", "region")):
        cats = sorted(obs[key].unique())
        palette = plt.get_cmap("tab10")
        colors = {cat: palette(i % 10) for i, cat in enumerate(cats)}
        rgba = np.asarray([colors[value] for value in obs[key]])
        ax.scatter(coords[order, 0], coords[order, 1], c=rgba[order], s=1.2,
                   alpha=0.6, linewidths=0, rasterized=True)
        handles = [Line2D([], [], marker="o", linestyle="", color=colors[cat],
                          markersize=5, label=cat) for cat in cats]
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
        ax.set(title=key, xlabel="UMAP1", ylabel="UMAP2", xticks=[], yticks=[])
    fig.suptitle("SysVI integration — all 73,340 cells (transductive)")
    fig.savefig(run_dir / "umap_sysvi_panels.png", dpi=220)
    fig.savefig(run_dir / "umap_sysvi_panels.svg", dpi=180)
    plt.close(fig)
    return coords


def plot_history(run_dir: Path):
    history = pd.read_csv(run_dir / "history.tsv", sep="\t")
    require(len(history) > 0, "Empty training history")
    numeric = history.apply(pd.to_numeric, errors="coerce")
    cols = [c for c in history if any(word in c.lower() for word in
            ("loss", "elbo", "reconstruction", "cycle", "kl_")) and numeric[c].notna().any()]
    require(bool(cols), "history.tsv has no numeric loss/ELBO columns")
    xcol = next((c for c in ("epoch", "step", "index") if c in history), None)
    x = numeric[xcol].to_numpy() if xcol else np.arange(len(history))
    fig, axes = plt.subplots(len(cols), 1, figsize=(10, max(3, 2.4 * len(cols))),
                             squeeze=False, constrained_layout=True)
    for ax, col in zip(axes.flat, cols):
        ok = np.isfinite(x) & np.isfinite(numeric[col].to_numpy())
        ax.plot(x[ok], numeric.loc[ok, col], linewidth=1.1)
        ax.set(title=col, xlabel=xcol or "history row", ylabel=col)
        ax.grid(alpha=0.2)
    fig.savefig(run_dir / "loss_curves.png", dpi=180)
    fig.savefig(run_dir / "loss_curves.svg")
    plt.close(fig)
    return cols


def add_umap_atomic(path: Path, coords: np.ndarray, expected_obs: pd.Index):
    """Opt-in addition, preserving the original until a full reload succeeds."""
    import h5py
    from anndata.io import write_elem

    fd, temporary = tempfile.mkstemp(prefix=path.name + ".umap.", suffix=".h5ad",
                                      dir=path.parent)
    os.close(fd)
    temporary = Path(temporary)
    try:
        shutil.copy2(path, temporary)
        with h5py.File(temporary, "r+") as handle:
            if "X_umap" in handle["obsm"]:
                del handle["obsm"]["X_umap"]
            write_elem(handle["obsm"], "X_umap", coords)
        reloaded = ad.read_h5ad(temporary)
        require(reloaded.shape == (N_CELLS, N_GENES), "UMAP write changed H5AD shape")
        require(np.array_equal(reloaded.obs_names.astype(str), expected_obs),
                "UMAP write changed cell order")
        require(np.array_equal(reloaded.obsm["X_umap"], coords), "UMAP reload mismatch")
        require(np.isfinite(reloaded.obsm["X_sysvi"]).all(), "Invalid reloaded latent")
        del reloaded
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-h5ad", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--model-genes", type=Path, default=DEFAULT_MODEL_GENES)
    parser.add_argument("--scvi-embeddings", type=Path,
                        help="Historical scVI latent in the original source H5AD cell order")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--add-umap-to-h5ad", action="store_true")
    args = parser.parse_args()
    require(args.run_dir.is_dir(), "Run directory does not exist")
    require(args.n_jobs >= 1, "n-jobs must be positive")
    print("Validating observation/gene alignment", flush=True)
    obs, model_input, sysvi_z, provenance = validate_inputs(
        args.run_dir, args.source_h5ad, args.model_genes)
    try:
        with threadpool_limits(limits=args.n_jobs):
            print("Fitting PCA30 on original training donors only", flush=True)
            pca_z, variance = train_pca(model_input, obs, args.seed)
            np.save(args.run_dir / "pca_train_embeddings.npy", pca_z)
            methods = {"SysVI": sysvi_z, "PCA30_train_fit": pca_z}
            if args.scvi_embeddings:
                old_z = np.load(args.scvi_embeddings, mmap_mode="r")
                require(old_z.ndim == 2 and len(old_z) == len(obs),
                        "Historical scVI embedding cell count mismatch")
                methods["scVI_historical"] = np.asarray(old_z)
                provenance["scvi_embeddings"] = str(args.scvi_embeddings)
                provenance["scvi_order_basis"] = (
                    "Original source H5AD row order; source-to-run cell IDs checked exactly. "
                    "The unlabelled NPY order must also be established by baseline provenance."
                )
            rows, cell_scores = [], []
            for name, z in methods.items():
                print(f"Evaluating {name}", flush=True)
                result, scores = evaluate_embedding(name, z, obs, args.n_jobs)
                rows.extend(result)
                cell_scores.append(scores)
            metrics = pd.DataFrame(rows)
            metrics.to_csv(args.run_dir / "metrics.tsv", sep="\t", index=False)
            pd.concat(cell_scores, ignore_index=True).to_csv(
                args.run_dir / "test_cell_metrics.tsv.gz", sep="\t", index=False,
                compression="gzip")
            print("Computing a shared SysVI UMAP for four metadata panels", flush=True)
            coords = plot_umap(sysvi_z, obs, args.run_dir, args.seed)
            loss_columns = plot_history(args.run_dir)
    finally:
        close_backed(model_input)
    if args.add_umap_to_h5ad:
        print("Adding UMAP through a validated atomic H5AD replacement", flush=True)
        add_umap_atomic(args.run_dir / "sysvi_integrated.h5ad", coords, obs.index)
    overall = metrics.loc[metrics.cell_type == "all"].replace({np.nan: None})
    summary = {
        "status": "complete", "provenance": provenance, "seed": args.seed,
        "integration_scope": "SysVI trained on all donors: transductive integration, not held-out mapping",
        "evaluation_scope": "Original test donors; LISI and mixing computed within each cell type",
        "classification": "L2-normalized train-to-test cell-type kNN15; accuracy and macro F1",
        "ilisi": {"implementation": "harmonypy.lisi.compute_lisi", "perplexity": 30,
                   "normalization": "(mean raw LISI - 1) / (3 - 1)",
                   "aggregation": "Cell-weighted mean after within-cell-type computation"},
        "same_dataset_expected": "Within-cell-type random-neighbor expectation without replacement",
        "pca": {"fit_split": "train", "n_components": 30,
                "input": "log1p CP10k, original 3,000 genes; centered PCA without gene scaling",
                "explained_variance_ratio": variance},
        "history_columns_plotted": loss_columns,
        "umap_in_h5ad": args.add_umap_to_h5ad,
        "overall_metrics": overall.to_dict(orient="records"),
    }
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["overall_metrics"], ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
