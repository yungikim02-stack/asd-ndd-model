"""Shared full-cohort PCA50 baseline on the same fixed execution features."""
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .data import load_dataset, transform_common_count_row, write_json
from .execution import load_execution_data


class PCAPredictor:
    def __init__(self, run_dir, prepared_dir):
        self.data = load_dataset(prepared_dir)
        with np.load(Path(run_dir) / "pca_transform.npz") as state:
            self.mean = state["mean"].copy()
            self.components = state["components"].copy()
            self.gene_indices = state["gene_indices"].copy()

    def reencode(self, query_index, modified_count_row, normalization="library_fixed"):
        normalized = transform_common_count_row(self.data, query_index, modified_count_row,
                                               normalization=normalization, hvg=False)
        features = normalized[self.gene_indices]
        return (features - self.mean) @ self.components.T

    __call__ = reencode


def prepare_pca_baseline(prepared_dir, output_dir, n_components=50, seed=20261111):
    data = load_execution_data(prepared_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dimension = min(n_components, data["x"].shape[0] - 1, data["x"].shape[1] - 1)
    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=seed)
    with threadpool_limits(limits=4):
        # Use transform(), not fit_transform(), so original and modified-row
        # readouts have exactly the same numerical computation path.
        pca.fit(np.asarray(data["x"]))
        z = pca.transform(np.asarray(data["x"])).astype(np.float32)
    np.save(output / "embedding.npy", z)
    np.savez_compressed(output / "pca_transform.npz", mean=pca.mean_, components=pca.components_,
                        gene_indices=data["gene_indices"], explained_variance_ratio=pca.explained_variance_ratio_)
    write_json(output / "run.json", {"status": "completed", "model": "pca50", "dataset": data["manifest"]["dataset"],
                                   "fitting_scope": "full_cohort_label_free_transductive", "cells": len(z),
                                   "features": data["x"].shape[1], "components": dimension, "seed": seed,
                                   "feature_rule": "same_execution512_as_GNNs_including_reserved_targets"})
    return z, PCAPredictor(output, prepared_dir)


def load_predictor(run_dir, prepared_dir):
    return PCAPredictor(run_dir, prepared_dir)
