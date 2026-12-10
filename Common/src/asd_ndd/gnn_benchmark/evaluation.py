"""Frozen, donor-level GNN evaluation; no supervised-embedding permutation p-values."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from asd_ndd.metrics.distribution import mixture_geometry, sliced_wasserstein_contrasts
from asd_ndd.metrics.neighborhood import knn_purity, batch_asw
from asd_ndd.metrics.resampling import group_contrasts
from .data import load_dataset, write_json

EVALUATION_PROTOCOL = "shared_supported128_v2"


def _finite_json(value):
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _finite_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def donor_centroids(z, obs):
    rows, vectors = [], []
    for (donor, typ), index in obs.groupby(["donor_id", "cell_type"], observed=True, sort=True).indices.items():
        rows.append({"donor_id": str(donor), "cell_type": str(typ), "condition": str(obs.iloc[index].condition.iloc[0]),
                     "y": int(obs.iloc[index].y.iloc[0]), "cells": len(index)})
        vectors.append(np.asarray(z[index], np.float64).mean(axis=0))
    return pd.DataFrame(rows), np.asarray(vectors)


def _predict(features, y, train, test, seed=20261111):
    estimator = make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed))
    with threadpool_limits(limits=2):
        estimator.fit(features[train], y[train])
        probability = estimator.predict_proba(features[test])[:, 1]
    return probability


def evaluate_primary(z, obs, splits, seed=20261111):
    groups, values = donor_centroids(z, obs)
    scores, predictions, axes, directions = [], [], [], []
    qc = obs.groupby(["donor_id", "cell_type"], observed=True)[["log1p_total_counts", "log1p_n_genes"]].mean()
    batch = pd.get_dummies(obs[["batch_capture", "batch_sequencing"]].astype(str), dtype=float)
    batch["donor_id"] = obs.donor_id.to_numpy(); batch["cell_type"] = obs.cell_type.to_numpy()
    batch_means = batch.groupby(["donor_id", "cell_type"], observed=True).mean()
    for split in splits:
        for typ in sorted(set(obs.cell_type)):
            keep = groups.cell_type.eq(typ).to_numpy()
            local, embeddings = groups.loc[keep].reset_index(drop=True), values[keep]
            train = local.donor_id.isin(split["train"]).to_numpy()
            test = local.donor_id.isin(split["test"]).to_numpy()
            if not train.any() or not test.any() or (train & test).any():
                raise ValueError("Invalid train/test donor partition.")
            if set(local.loc[train, "donor_id"]) != set(split["train"]) or set(local.loc[test, "donor_id"]) != set(split["test"]):
                raise ValueError("A primary type lacks a required donor.")
            y = local.y.to_numpy(int)
            if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
                raise ValueError("Both conditions are required in each primary train/test split.")
            index = pd.MultiIndex.from_frame(local[["donor_id", "cell_type"]])
            candidates = {"embedding": embeddings, "qc_only": qc.loc[index].to_numpy(),
                          "batch_only": batch_means.loc[index].to_numpy()}
            for predictor, features in candidates.items():
                probability = _predict(features, y, train, test, seed)
                scores.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                               "auroc": float(roc_auc_score(y[test], probability)),
                               "balanced_accuracy": float(balanced_accuracy_score(y[test], probability >= .5)),
                               "train_groups": int(train.sum()), "test_groups": int(test.sum())})
                for donor, actual, p in zip(local.loc[test, "donor_id"], y[test], probability):
                    predictions.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                                        "donor_id": donor, "y": int(actual), "probability": float(p)})
            control = embeddings[train & (y == 0)].mean(0)
            disease = embeddings[train & (y == 1)].mean(0)
            axis = disease - control
            squared = float(axis @ axis)
            midpoint = .5 * (control + disease)
            axis_score = ((embeddings[test] - midpoint) @ axis / squared if squared > 1e-20
                          else np.full(test.sum(), np.nan))
            axes.append({"split": split["id"], "cell_type": typ, "axis_norm": float(np.sqrt(squared)),
                         "heldout_axis_auroc": float(roc_auc_score(y[test], axis_score)) if np.isfinite(axis_score).all() else np.nan,
                         "status": "computed" if squared > 1e-20 else "axis_undefined"})
            # Donor halves use the same random assignments for every model.
            rng = np.random.default_rng(seed)
            pos, neg = np.flatnonzero(train & (y == 1)), np.flatnonzero(train & (y == 0))
            for repeat in range(100):
                a, b = rng.permutation(pos), rng.permutation(neg)
                a1, a2 = np.array_split(a, 2); b1, b2 = np.array_split(b, 2)
                if min(len(a1), len(a2), len(b1), len(b2)) == 0:
                    continue
                first = embeddings[a1].mean(0) - embeddings[b1].mean(0)
                second = embeddings[a2].mean(0) - embeddings[b2].mean(0)
                denominator = np.linalg.norm(first) * np.linalg.norm(second)
                directions.append({"split": split["id"], "cell_type": typ, "repeat": repeat,
                                   "cosine": float(first @ second / denominator) if denominator > 1e-20 else np.nan})
    return pd.DataFrame(scores), pd.DataFrame(predictions), pd.DataFrame(axes), pd.DataFrame(directions)


def descriptive_distributions(z, obs, cap=40, seed=20261111):
    """No label p-values: supervised encoder null requires complete retraining."""
    output = []
    for typ in sorted(set(obs.cell_type)):
        rng = np.random.default_rng(seed)
        selected, codes, labels = [], [], []
        part = obs.loc[obs.cell_type.eq(typ)]
        donors = sorted(set(part.donor_id))
        for g, donor in enumerate(donors):
            rows = np.flatnonzero(obs.cell_type.eq(typ) & obs.donor_id.eq(donor))
            chosen = rng.choice(rows, min(cap, len(rows)), replace=False)
            selected.extend(chosen); codes.extend([g] * len(chosen)); labels.append(int(obs.iloc[chosen[0]].y))
        try:
            with threadpool_limits(limits=2):
                scaled, groups, energy, mmd, scale, bandwidth = mixture_geometry(np.asarray(z[selected]), np.asarray(codes))
                contrast = group_contrasts(np.asarray(labels))
                sw = sliced_wasserstein_contrasts(scaled, groups, contrast, 64, np.random.default_rng(seed))[0]
            vals = {"energy": max(float((-contrast @ energy @ contrast.T)[0, 0]), 0),
                    "mmd": max(float((contrast @ mmd @ contrast.T)[0, 0]), 0), "sliced_wasserstein": float(sw)}
            for metric, value in vals.items():
                output.append({"cell_type": typ, "metric": metric, "value": value, "rms_scale": scale,
                               "rbf_bandwidth": bandwidth, "sampled_cells": len(selected), "groups": len(donors),
                               "status": "descriptive", "p": np.nan, "p_status": "not_computed_requires_full_pipeline_null"})
        except ValueError as error:
            output.append({"cell_type": typ, "metric": "all", "value": np.nan, "status": str(error)})
    return pd.DataFrame(output)


def conditional_bootstrap(predictions, repeats=1000, seed=20261111):
    """Fixed probabilities; sample donor blocks, never type/cell/seed replicates."""
    primary = predictions.loc[predictions.predictor.eq("embedding")].copy()
    all_ids = sorted(set(primary.donor_id))
    labels = primary[["donor_id", "y"]].drop_duplicates().set_index("donor_id").y
    # For disjoint Velmeshev folds preserve fold×diagnosis sizes. For overlapping
    # Perez LPO, resample the six line blocks and retain their repeated predictions.
    disjoint = primary.groupby("donor_id").split.nunique().max() == 1
    primary["weight"] = 1.0
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        weights = {d: 0 for d in all_ids}
        if disjoint:
            strata = primary[["donor_id", "y", "split"]].drop_duplicates().groupby(["split", "y"])
            blocks = [part.donor_id.to_numpy() for _, part in strata]
        else:
            blocks = [labels.index[labels.eq(y)].to_numpy() for y in [0, 1]]
        for block in blocks:
            selected = rng.choice(block, len(block), replace=True)
            for donor in selected:
                weights[donor] += 1
        values = []
        for _, part in primary.groupby(["split", "cell_type"], observed=True):
            w = part.donor_id.map(weights).to_numpy()
            active = w > 0
            if len(np.unique(part.y.to_numpy()[active])) != 2:
                continue
            values.append(roc_auc_score(part.y, part.probability, sample_weight=w))
        if values:
            samples.append(float(np.mean(values)))
    return {"low": float(np.quantile(samples, .025)), "high": float(np.quantile(samples, .975)),
            "repeats": len(samples), "scope": "fixed_checkpoint_probe_predictions_and_splits",
            "scheme": "fold_x_condition_donor_blocks" if disjoint else "condition_line_blocks_overlapping_LPO_exploratory"}


def _draw_figures(z, obs, scores, knn, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with threadpool_limits(limits=2):
        coordinates = PCA(n_components=2, random_state=20261111).fit_transform(np.asarray(z))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["cell_type", "condition"]):
        for label in sorted(set(obs[key])):
            use = obs[key].eq(label).to_numpy()
            ax.scatter(coordinates[use, 0], coordinates[use, 1], s=1, alpha=.45, label=label, rasterized=True)
        ax.set_title(key); ax.set_xlabel("Embedding PC1"); ax.set_ylabel("Embedding PC2"); ax.legend(markerscale=5)
    fig.suptitle("Full-cohort transductive representation (descriptive)")
    fig.tight_layout(); fig.savefig(output / "embedding_pca2.png", dpi=160); plt.close(fig)
    primary = scores.loc[scores.predictor.eq("embedding")]
    fig, ax = plt.subplots(figsize=(6, 4))
    groups = list(primary.groupby("cell_type", observed=True, sort=True))
    for i, (typ, part) in enumerate(groups):
        ax.scatter(np.repeat(i, len(part)), part.auroc, s=20)
        ax.plot([i-.2, i+.2], [part.auroc.mean()]*2, color="black")
    ax.axhline(.5, color="gray", linestyle="--"); ax.set_ylim(-.03, 1.03)
    ax.set_xticks(range(len(groups)), [t for t, _ in groups]); ax.set_ylabel("Within-split donor AUROC")
    fig.tight_layout(); fig.savefig(output / "donor_auroc.png", dpi=160); plt.close(fig)
    if not knn.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        for typ, part in knn.loc[knn.k.eq(30)].groupby("cell_type", observed=True, sort=True):
            ax.scatter(np.repeat(typ, len(part)), part.purity, s=12)
        ax.set_ylim(-.03, 1.03); ax.set_ylabel("Cross-donor kNN purity (k=30)")
        fig.tight_layout(); fig.savefig(output / "knn_purity.png", dpi=160); plt.close(fig)


def evaluate_embedding(embedding, prepared_path, output_dir, split_id=None, pipeline="unknown",
                       model="unknown", seed=20261111, distribution=True, bootstrap=1000):
    data = load_dataset(prepared_path)
    z = np.asarray(np.load(embedding) if isinstance(embedding, (str, Path)) else embedding, dtype=np.float32)
    obs = data["obs"]
    if z.ndim != 2 or len(z) != len(obs) or z.shape[1] < 2 or not np.isfinite(z).all():
        raise ValueError("Embedding must be finite N×D in exact prepared cell order.")
    # float32 accumulation can give an exactly constant vector an apparent
    # ~1e-5 std across thousands of copies. Audit in float64 before accepting Z.
    if np.max(np.std(z, axis=0, dtype=np.float64)) <= 1e-12:
        raise ValueError("Constant representation is not a completed valid encoder run.")
    splits = [s for s in data["splits"] if split_id is None or s["id"] == split_id]
    if not splits:
        raise ValueError(f"Unknown split id: {split_id}")
    output = Path(output_dir)
    for sub in ["tables", "metrics", "figures"]:
        (output / sub).mkdir(parents=True, exist_ok=True)
    scores, predictions, axes, directions = evaluate_primary(z, obs, splits, seed)
    purity, panel = knn_purity(z, obs, "context", seed=seed)
    batches = batch_asw(z, obs, "context", seed=seed)
    distributions = descriptive_distributions(z, obs, seed=seed) if distribution else pd.DataFrame()
    for name, frame in [("within_split_metrics", scores), ("donor_predictions", predictions),
                        ("disease_axes", axes), ("split_half_directions", directions),
                        ("knn_purity", purity), ("batch_asw", batches), ("distribution_distances", distributions)]:
        frame.to_csv(output / "tables" / f"{name}.tsv", sep="\t", index=False)
    np.save(output / "tables/knn_reference_panel.npy", panel)
    primary = scores.loc[scores.predictor.eq("embedding")]
    summary = {
        "status": "embedding_evaluated_perturbation_pending", "pipeline": pipeline, "model": model,
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "dataset": data["manifest"]["dataset"], "seed": seed, "split_id": split_id,
        "cells": len(obs), "embedding_dimension": z.shape[1], "splits": len(splits),
        "fitting_scope": "full_cohort_transductive_diagnosis_label_holdout",
        "macro_auroc": float(primary.groupby("cell_type", observed=True).auroc.mean().mean()),
        "macro_balanced_accuracy": float(primary.groupby("cell_type", observed=True).balanced_accuracy.mean().mean()),
        "knn_purity_k30": float(purity.loc[purity.k.eq(30)].groupby("cell_type", observed=True).purity.mean().mean()) if not purity.empty else np.nan,
        "axis_auroc": float(axes.heldout_axis_auroc.mean()),
        "split_half_cosine": float(directions.cosine.mean()) if not directions.empty else np.nan,
        "permutation_p": None, "permutation_status": "not_computed_no_full_supervised_pipeline_null",
        "primary_aggregation": "within_split_mean_then_equal_cell_types",
        "conditional_ci": conditional_bootstrap(predictions, bootstrap, seed)
                          if bootstrap and len(splits) > 1 and data["manifest"]["dataset"] == "velmeshev" else None,
        "conditional_ci_status": ("six_lines_with_one_per_condition_in_each_LPO_no_independent_pair_CI"
                                   if data["manifest"]["dataset"] == "perez"
                                   else "fixed_predictions_if_multiple_splits; aggregate_otherwise"),
    }
    write_json(output / "metrics/evaluation.json", _finite_json(summary))
    _draw_figures(z, obs, scores, purity, output / "figures")
    lines = [f"# {pipeline} · {model} · {data['manifest']['dataset']}", "",
             "학습된 표현의 진단 label holdout 평가. Encoder는 전체 cohort 발현에 조건부이며 새 donor 검증은 아니다.", "",
             f"- 세포: {len(obs):,}; embedding 차원: {z.shape[1]}; 평가 분할: {len(splits)}",
             f"- Macro donor AUROC: **{summary['macro_auroc']:.4f}**",
             f"- Macro balanced accuracy: {summary['macro_balanced_accuracy']:.4f}",
             f"- Cross-donor kNN purity (k=30): {summary['knn_purity_k30']:.4f}",
             "- C3/C4는 별도 perturbation.json 완료 상태를 확인해야 한다.",
             "- 지도학습 encoder의 재학습 순열 검정을 수행하지 않았으므로 p/q를 보고하지 않는다.", "",
             "![표현](figures/embedding_pca2.png)", "", "![질환 분류](figures/donor_auroc.png)", "",
             "[분할별 점수](tables/within_split_metrics.tsv) · [분포 거리](tables/distribution_distances.tsv) · [QC 대조](tables/donor_predictions.tsv)"]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return summary
