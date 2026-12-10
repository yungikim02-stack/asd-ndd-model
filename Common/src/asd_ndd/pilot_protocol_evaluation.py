"""Shared group classification and training-fold PCA evaluation."""
import hashlib
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .evaluation import write_json

def centroids(z, meta):
    records, vectors = [], []
    for (group, typ), ids in meta.groupby(["group_id", "cell_type"], sort=True, observed=True).indices.items():
        records.append({"group_id": group, "cell_type": typ, "condition": meta.iloc[ids].condition.iloc[0], "cells": len(ids)})
        vectors.append(np.asarray(z[ids], dtype=np.float64).mean(axis=0))
    return pd.DataFrame(records), np.asarray(vectors)


def fit_protocol_pca(x, meta, split, spec, output):
    """Only training groups fit HVGs, mean and loading; test x is transformed."""
    import scanpy as sc
    train = meta.group_id.isin(split["train"]).to_numpy()
    test = meta.group_id.isin(split["test"]).to_numpy()
    if np.any(train & test) or not np.all(train | test):
        raise ValueError("PCA train/test groups do not form a disjoint partition.")
    setting = spec["reference_models"]["pca"]
    data = ad.AnnData(x[train].copy())
    sc.pp.highly_variable_genes(data, flavor=setting["hvg"]["flavor"], n_top_genes=min(setting["hvg"]["n"], x.shape[1]))
    features = np.flatnonzero(data.var.highly_variable.to_numpy())
    dimension = min(setting["components"], int(train.sum()) - 1, len(features) - 1)
    if dimension < 1:
        raise ValueError("Insufficient training cells or HVGs for PCA.")
    data = data[:, features].copy()
    seed = spec["evaluation"]["velmeshev_splits"]["primary_seed"]
    sc.pp.pca(data, n_comps=dimension, random_state=seed, svd_solver="arpack")
    mean = np.asarray(x[train][:, features].mean(axis=0)).ravel()
    loading = data.varm["PCs"]
    # Sparse multiplication keeps the full cell x HVG matrix off dense memory.
    z = np.asarray(x[:, features] @ loading) - mean @ loading
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "transform.npz", features=features, mean=mean, components=loading.T)
    write_json(output / "fit.json", {"train_groups": split["train"], "test_groups": split["test"],
                                    "training_cells": int(train.sum()), "hvg": len(features), "components": dimension,
                                    "fit_scope": "training_groups_only_primary_context_and_anchors"})
    return z


def evaluate_primary(plan, z=None, expression=None, output=None):
    output = Path(output)
    metrics, predictions = [], []
    classifier = plan.spec["evaluation"]["classifier"]
    if classifier["type"] != "logistic_regression" or classifier["preprocessing"] != "train_fold_standard_scaler":
        raise ValueError("Unsupported protocol classifier or preprocessing.")
    fixed = centroids(z, plan.selected_meta) if z is not None else None
    seed = plan.spec["evaluation"]["velmeshev_splits"]["primary_seed"]
    for split in plan.splits:
        fold_dir = output / "artifacts" / split["id"]
        fold_dir.mkdir(parents=True, exist_ok=True)
        if expression is not None:
            transformed = fit_protocol_pca(expression, plan.selected_meta, split, plan.spec, fold_dir)
            groups, values = centroids(transformed, plan.selected_meta)
        else:
            groups, values = fixed
        for anchor, typ in plan.anchors.items():
            keep = groups.cell_type.eq(typ).to_numpy()
            local, features = groups.loc[keep].reset_index(drop=True), values[keep]
            train = local.group_id.isin(split["train"]).to_numpy()
            test = local.group_id.isin(split["test"]).to_numpy()
            if set(local.loc[test, "group_id"]) != set(split["test"]) or set(local.loc[train, "group_id"]) != set(split["train"]):
                raise ValueError("A primary anchor lacks required groups; no incomplete macro score is allowed.")
            y = local.condition.eq(plan.setting["disease_label"]).to_numpy(int)
            estimator = make_pipeline(StandardScaler(), LogisticRegression(
                C=classifier["C"], class_weight=classifier["class_weight"], solver=classifier["solver"],
                max_iter=classifier["max_iter"], random_state=seed))
            estimator.fit(features[train], y[train])
            probability = estimator.predict_proba(features[test])[:, 1]
            metrics.append({"split": split["id"], "seed": split.get("seed", seed), "anchor": anchor,
                            "cell_type": typ, "train_groups": int(train.sum()), "test_groups": int(test.sum()),
                            "auroc": roc_auc_score(y[test], probability),
                            "balanced_accuracy": balanced_accuracy_score(y[test], probability >= classifier["threshold"])})
            for group, condition, actual, score in zip(local.loc[test, "group_id"], local.loc[test, "condition"], y[test], probability):
                predictions.append({"split": split["id"], "seed": split.get("seed", seed), "anchor": anchor,
                                    "cell_type": typ, "group_id": group, "condition": condition, "y_true": int(actual),
                                    "probability": float(score)})
        write_json(fold_dir / "split.json", split)
        print("SPLIT", plan.dataset, split["id"], "completed", flush=True)
    metrics = pd.DataFrame(metrics)
    # Arithmetic mean within each split/anchor, then equal weighting of anchors.
    per_anchor = metrics.groupby(["seed", "anchor", "cell_type"], sort=True, observed=True)[["auroc", "balanced_accuracy"]].mean().reset_index()
    if not per_anchor.groupby("seed").anchor.nunique().eq(len(plan.anchors)).all():
        raise ValueError("Incomplete primary-anchor macro score.")
    per_seed = per_anchor.groupby("seed")[["auroc", "balanced_accuracy"]].mean().reset_index()
    for frame, name in [(metrics, "within_split_metrics"), (pd.DataFrame(predictions), "group_predictions"),
                        (per_anchor, "anchor_metrics"), (per_seed, "seed_metrics")]:
        frame.to_csv(output / "tables" / f"{name}.tsv", sep="\t", index=False)
    primary = per_seed.loc[per_seed.seed.eq(seed)].iloc[0]
    return {"primary_seed": seed, "primary_macro_within_split_auroc": float(primary.auroc),
            "primary_macro_balanced_accuracy": float(primary.balanced_accuracy), "split_count": len(plan.splits),
            "split_anchor_tests": len(metrics), "anchor_count": len(plan.anchors),
            "aggregation": "equal_mean_within_split_AUROC_then_equal_mean_primary_anchors",
            "p_values_and_confidence_intervals": "not_computed_in_this_execution_path"}

