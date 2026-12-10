"""Conditional cell-type preservation of unchanged GNN benchmark embeddings.

This is a diagnostic downstream evaluation. Diagnosis is known when selecting
the within-condition reference pool or cell-type classifier; it is never a
prediction target. The encoder and original disease probes remain frozen.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROTOCOL = "conditional_cell_type_preservation_v1"
SAMPLING_SEED = 20261112
CELL_CAP = 30
KS = (10, 30, 50)
PRIMARY_K = 30
MODES = ("all_conditions", "within_condition")
MODEL_ORDER = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
MODEL_LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE",
                "cgc": "CGCompass", "gcn": "GCN", "mlp": "MLP", "pca50": "PCA50"}


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _finite(value):
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return _finite(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(_finite(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def fixed_sample_panel(obs, dataset, cap=CELL_CAP, seed=SAMPLING_SEED):
    """Select a model/seed/pipeline-independent panel once per donor × type.

    A stable hash gives every group its own RNG stream. The panel therefore
    remains identical when a group is a reference in one fold and a query in
    another. Rows are stored in the prepared cell order after sampling.
    """
    required = {"cell_id", "donor_id", "cell_type", "condition"}
    if not required.issubset(obs):
        raise ValueError(f"Missing observation columns: {required - set(obs)}")
    if obs.cell_id.duplicated().any() or obs.cell_id.isna().any():
        raise ValueError("Prepared cell IDs must be complete and unique.")
    if not obs.groupby("donor_id", observed=True).condition.nunique().eq(1).all():
        raise ValueError("Each independent group must have one condition.")
    chosen = []
    for (donor, typ), rows in obs.groupby(["donor_id", "cell_type"], sort=True,
                                         observed=True).indices.items():
        stream = hashlib.sha256(f"{seed}\0{dataset}\0{donor}\0{typ}".encode()).digest()
        local_seed = int.from_bytes(stream[:8], "little")
        rng = np.random.default_rng(local_seed)
        chosen.extend(rng.choice(np.asarray(rows), min(cap, len(rows)), replace=False))
    indices = np.sort(np.asarray(chosen, dtype=np.int64))
    panel = obs.iloc[indices][["cell_id", "donor_id", "cell_type", "condition"]].copy()
    panel.insert(0, "cell_index", indices)
    panel.insert(0, "dataset", dataset)
    counts = obs.groupby(["donor_id", "cell_type"], observed=True).size()
    panel["available_group_type_cells"] = [int(counts.loc[d, t]) for d, t in
                                           zip(panel.donor_id, panel.cell_type)]
    panel["sampling_seed"] = seed
    panel["cell_cap"] = cap
    return panel.reset_index(drop=True)


def split_panel(panel, split):
    train = set(map(str, split["train"]))
    test = set(map(str, split["test"]))
    if train & test or train | test != set(panel.donor_id.astype(str)):
        raise ValueError("Fold must partition the exact independent groups.")
    reference = panel.loc[panel.donor_id.astype(str).isin(train)].copy()
    query = panel.loc[panel.donor_id.astype(str).isin(test)].copy()
    if reference.empty or query.empty:
        raise ValueError("Empty reference/query pool.")
    if set(reference.donor_id) & set(query.donor_id):
        raise ValueError("Same-donor neighbors are forbidden.")
    return reference.reset_index(drop=True), query.reset_index(drop=True)


def group_type_weights(frame, mean_one=True):
    """Give each donor × true type the same total weight."""
    sizes = frame.groupby(["donor_id", "cell_type"], observed=True).cell_id.transform("size")
    weights = 1.0 / sizes.to_numpy(dtype=np.float64)
    if mean_one:
        weights /= weights.mean()
    return weights


def knn_query_metrics(z, reference, query, ks=KS, debug=False):
    """Use the same cosine distance matrix; only filter candidate condition."""
    if set(reference.donor_id) & set(query.donor_id):
        raise ValueError("Reference/query donors overlap.")
    ref_indices = reference.cell_index.to_numpy(dtype=np.int64)
    query_indices = query.cell_index.to_numpy(dtype=np.int64)
    if np.intersect1d(ref_indices, query_indices).size:
        raise ValueError("Reference/query cell IDs overlap.")
    # float64 distances plus stable row order make distance ties deterministic.
    distances = cosine_distances(np.asarray(z[query_indices], np.float64),
                                 np.asarray(z[ref_indices], np.float64))
    rows, neighbors = [], {}
    for condition in sorted(set(query.condition.astype(str))):
        positions = np.flatnonzero(query.condition.astype(str).eq(condition).to_numpy())
        part = query.iloc[positions]
        for mode in MODES:
            eligible = np.arange(len(reference)) if mode == "all_conditions" else np.flatnonzero(
                reference.condition.astype(str).eq(condition).to_numpy())
            if not len(eligible):
                raise ValueError("Within-condition reference pool is empty.")
            order = np.argsort(distances[positions][:, eligible], axis=1, kind="stable")
            ranked = eligible[order[:, :min(max(ks), len(eligible))]]
            truth = part.cell_type.astype(str).to_numpy()
            labels = reference.cell_type.astype(str).to_numpy()
            chance = np.asarray([(labels[eligible] == t).mean() for t in truth], np.float64)
            for k in ks:
                k_effective = min(k, len(eligible))
                purity = (labels[ranked[:, :k_effective]] == truth[:, None]).mean(1)
                if len(eligible) < k:
                    purity[:] = np.nan
                frame = part[["cell_index", "cell_id", "donor_id", "cell_type", "condition"]].copy()
                frame["mode"] = mode
                frame["k"] = k
                frame["k_effective"] = k_effective
                frame["eligible_reference_cells"] = len(eligible)
                frame["eligible_reference_donors"] = reference.iloc[eligible].donor_id.nunique()
                frame["type_chance"] = chance
                frame["purity"] = purity
                frame["purity_minus_chance"] = purity - chance
                frame["status"] = "computed" if len(eligible) >= k else "insufficient_reference_pool"
                rows.append(frame)
            if debug:
                neighbors[condition, mode] = {
                    "query_indices": query_indices[positions], "eligible_indices": ref_indices[eligible],
                    "neighbor_indices": ref_indices[ranked],
                }
    result = pd.concat(rows, ignore_index=True)
    return (result, neighbors) if debug else result


def _fit_cell_type_classifier(values, reference):
    weights = group_type_weights(reference, mean_one=True)
    scaler = StandardScaler().fit(values, sample_weight=weights)
    estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                   random_state=SAMPLING_SEED)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(scaler.transform(values), reference.cell_type.astype(str), sample_weight=weights)
    return scaler, estimator, [str(w.message) for w in caught]


def cell_type_predictions(z, reference, query):
    """Train only downstream cell-type LR heads on the fixed reference panel."""
    reference_x = np.asarray(z[reference.cell_index.to_numpy(dtype=np.int64)], np.float64)
    rows, fitting = [], []
    conditions = sorted(set(query.condition.astype(str)))
    for mode in MODES:
        groups = [None] if mode == "all_conditions" else conditions
        for condition in groups:
            keep = np.ones(len(reference), bool) if condition is None else reference.condition.astype(str).eq(condition).to_numpy()
            training = reference.loc[keep].copy().reset_index(drop=True)
            if set(training.cell_type) != set(reference.cell_type):
                raise ValueError("A condition-specific cell-type training class is missing.")
            scaler, estimator, messages = _fit_cell_type_classifier(reference_x[keep], training)
            selected = np.ones(len(query), bool) if condition is None else query.condition.astype(str).eq(condition).to_numpy()
            part = query.loc[selected].copy()
            query_x = np.asarray(z[part.cell_index.to_numpy(dtype=np.int64)], np.float64)
            predicted = estimator.predict(scaler.transform(query_x))
            probability = estimator.predict_proba(scaler.transform(query_x))
            frame = part[["cell_index", "cell_id", "donor_id", "cell_type", "condition"]].copy()
            frame["mode"] = mode
            frame["predicted_cell_type"] = predicted
            frame["correct"] = predicted == part.cell_type.astype(str).to_numpy()
            frame["query_group_type_weight"] = group_type_weights(part, mean_one=False)
            for i, label in enumerate(estimator.classes_):
                frame[f"probability_{label}"] = probability[:, i]
            rows.append(frame)
            weights = group_type_weights(training)
            total = pd.DataFrame({"donor_id": training.donor_id, "cell_type": training.cell_type,
                                  "weight": weights}).groupby(["donor_id", "cell_type"], observed=True).weight.sum()
            fitting.append({"mode": mode, "training_condition": "all" if condition is None else condition,
                            "reference_cells": len(training), "reference_donors": training.donor_id.nunique(),
                            "train_group_type_weight_min": float(total.min()),
                            "train_group_type_weight_max": float(total.max()),
                            "sample_weight_mean": float(weights.mean()),
                            "scaler_fitted_on_train_cells_only": True, "weighted_scaler": True,
                            "features": reference_x.shape[1], "classes": "|".join(estimator.classes_),
                            "max_iterations_used": int(np.max(estimator.n_iter_)),
                            "convergence_warning": " | ".join(messages)})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fitting)


def _confusion_rows(part, labels, donor_id="all_test_groups"):
    weights = group_type_weights(part, mean_one=False)
    matrix = confusion_matrix(part.cell_type, part.predicted_cell_type, labels=labels,
                              sample_weight=weights)
    output, types = [], []
    for i, truth in enumerate(labels):
        tp = matrix[i, i]
        support, predicted = matrix[i].sum(), matrix[:, i].sum()
        recall = tp / support if support else np.nan
        precision = tp / predicted if predicted else 0.0
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        types.append({"cell_type": truth, "weighted_recall": recall, "weighted_precision": precision,
                      "weighted_f1": f1, "weighted_support": support})
        for j, prediction in enumerate(labels):
            output.append({"donor_id": donor_id, "true_cell_type": truth,
                           "predicted_cell_type": prediction, "weighted_count": matrix[i, j],
                           "row_fraction": matrix[i, j] / support if support else np.nan,
                           "raw_cells": int((part.cell_type.eq(truth) & part.predicted_cell_type.eq(prediction)).sum())})
    return pd.DataFrame(output), pd.DataFrame(types)


def summarize_classifier(predictions, labels):
    fold_rows, type_rows, donor_rows, confusion_rows = [], [], [], []
    for (condition, mode), part in predictions.groupby(["condition", "mode"], sort=True, observed=True):
        confusion, types = _confusion_rows(part, labels)
        confusion["condition"] = condition; confusion["mode"] = mode
        types["condition"] = condition; types["mode"] = mode
        type_rows.append(types); confusion_rows.append(confusion)
        fold_rows.append({"condition": condition, "mode": mode,
                          "weighted_balanced_accuracy": float(types.weighted_recall.mean()),
                          "macro_f1": float(types.weighted_f1.mean()),
                          "test_donors": part.donor_id.nunique(), "query_cells": len(part),
                          "cell_types": len(labels)})
        for donor, local in part.groupby("donor_id", sort=True, observed=True):
            _, local_types = _confusion_rows(local, labels, donor_id=str(donor))
            for row in local_types.to_dict("records"):
                donor_rows.append({"donor_id": str(donor), "condition": condition, "mode": mode, **row})
    return (pd.DataFrame(fold_rows), pd.concat(type_rows, ignore_index=True),
            pd.DataFrame(donor_rows), pd.concat(confusion_rows, ignore_index=True))


def summarize_knn(queries):
    keys = ["condition", "mode", "k", "donor_id", "cell_type"]
    donor = queries.groupby(keys, sort=True, observed=True).agg(
        purity=("purity", "mean"), type_chance=("type_chance", "mean"),
        purity_minus_chance=("purity_minus_chance", "mean"), query_cells=("cell_id", "size"),
        eligible_reference_cells=("eligible_reference_cells", "first"),
        k_effective=("k_effective", "first")).reset_index()
    # A donor/type contributes once, regardless of its sampled query count.
    typ = donor.groupby(["condition", "mode", "k", "cell_type"], observed=True, sort=True)[
        ["purity", "type_chance", "purity_minus_chance"]].mean().reset_index()
    fold = typ.groupby(["condition", "mode", "k"], observed=True, sort=True)[
        ["purity", "type_chance", "purity_minus_chance"]].mean().reset_index()
    return donor, typ, fold


def self_test():
    """Small tests target masks, independent-group weights and fixed sampling."""
    rows, features = [], []
    for donor in range(8):
        condition = "control" if donor % 2 == 0 else "disease"
        for typ in range(3):
            for cell in range(3 + donor % 3):
                rows.append({"cell_id": f"d{donor}_t{typ}_c{cell}", "donor_id": str(donor),
                             "condition": condition, "cell_type": str(typ)})
                features.append([float(typ == j) * 3 + (donor % 2) * 0.1 + cell * .001 for j in range(3)])
    obs = pd.DataFrame(rows); z = np.asarray(features, np.float64)
    before = z.copy(); panel = fixed_sample_panel(obs, "synthetic", cap=4)
    assert panel.equals(fixed_sample_panel(obs, "synthetic", cap=4))
    assert not panel.cell_index.duplicated().any()
    assert panel.groupby(["donor_id", "cell_type"]).size().max() == 4
    split = {"train": ["0", "1", "2", "3"], "test": ["4", "5", "6", "7"]}
    reference, query = split_panel(panel, split)
    _, debug = knn_query_metrics(z, reference, query, ks=(1, 3), debug=True)
    for (condition, mode), values in debug.items():
        assert set(obs.iloc[values["neighbor_indices"].ravel()].donor_id).issubset(set(split["train"]))
        if mode == "within_condition":
            assert set(obs.iloc[values["eligible_indices"]].condition) == {condition}
    train_weights = group_type_weights(reference)
    equal = pd.DataFrame({"donor_id": reference.donor_id, "cell_type": reference.cell_type,
                          "w": train_weights}).groupby(["donor_id", "cell_type"]).w.sum()
    assert np.allclose(equal, equal.iloc[0]) and np.isclose(train_weights.mean(), 1)
    scaler, estimator, messages = _fit_cell_type_classifier(z[reference.cell_index], reference)
    assert np.allclose(scaler.mean_, np.average(z[reference.cell_index], weights=train_weights, axis=0))
    assert not messages
    predictions, fitting = cell_type_predictions(z, reference, query)
    folds, _, _, _ = summarize_classifier(predictions, ["0", "1", "2"])
    assert np.allclose(folds.weighted_balanced_accuracy, 1.0) and np.allclose(folds.macro_f1, 1.0)
    assert fitting.scaler_fitted_on_train_cells_only.all()
    # 8 cells in one donor and 2 in another must contribute equally.
    unequal = pd.DataFrame({"cell_id": [str(i) for i in range(10)], "donor_id": ["a"] * 8 + ["b"] * 2,
                            "cell_type": ["0"] * 10, "predicted_cell_type": ["0"] * 8 + ["1"] * 2})
    _, types = _confusion_rows(unequal, ["0", "1"])
    assert np.isclose(types.loc[types.cell_type.eq("0"), "weighted_recall"].iloc[0], .5)
    # Exact distance ties use the fixed ascending reference row order.
    tied = np.ones_like(z)
    _, tie_debug = knn_query_metrics(tied, reference, query, ks=(1,), debug=True)
    for values in tie_debug.values():
        assert np.all(values["neighbor_indices"][:, 0] == values["eligible_indices"][0])
    assert np.array_equal(z, before)
    return {"status": "passed", "tests": ["deterministic_group_sample", "same_panel_across_modes",
            "train_test_donor_disjointness", "condition_candidate_mask", "balanced_training_weights",
            "train_only_weighted_scaler", "cell_type_lr_prediction", "donor_weighted_confusion",
            "stable_cosine_ties", "frozen_embedding_unchanged"]}


def _metadata(frame, metadata):
    frame = frame.copy()
    for key, value in reversed(list(metadata.items())):
        frame.insert(0, key, value)
    return frame


def _aggregate(knn_folds, classifier_folds):
    ids = ["pipeline", "dataset", "model", "seed", "split_id", "condition", "mode"]
    first = knn_folds.melt(id_vars=ids + ["k"],
                           value_vars=["purity", "type_chance", "purity_minus_chance"],
                           var_name="metric", value_name="value")
    second = classifier_folds.melt(id_vars=ids,
                                    value_vars=["weighted_balanced_accuracy", "macro_f1"],
                                    var_name="metric", value_name="value")
    second["k"] = 0
    fold_values = pd.concat([first, second], ignore_index=True)
    grouping = ["pipeline", "dataset", "model", "seed", "condition", "mode", "k", "metric"]
    seeds = fold_values.groupby(grouping, observed=True, sort=True).agg(
        value=("value", "mean"), folds=("split_id", "nunique")).reset_index()
    summary_keys = [k for k in grouping if k != "seed"]
    summary = seeds.groupby(summary_keys, observed=True, sort=True).agg(
        mean=("value", "mean"), sample_sd=("value", "std"), seeds=("seed", "nunique"),
        folds_min=("folds", "min"), folds_max=("folds", "max")).reset_index()
    summary["sd_status"] = np.where(summary.model.eq("pca50"), "not_applicable_fixed_reference",
                                    "sample_sd_across_three_training_seeds")
    if not summary.loc[summary.model.eq("pca50"), "sample_sd"].isna().all():
        raise ValueError("A fixed PCA reference must not acquire a fictitious seed SD.")
    if not summary.loc[~summary.model.eq("pca50"), "seeds"].eq(3).all():
        raise ValueError("Every neural condition requires the three pre-existing seeds.")
    pairing = ["pipeline", "dataset", "model", "seed", "condition", "k", "metric"]
    paired_seeds = seeds.pivot(index=pairing, columns="mode", values="value").reset_index()
    if paired_seeds[list(MODES)].isna().any().any():
        raise ValueError("An all/within-condition seed pair is incomplete.")
    paired_seeds["within_minus_all"] = paired_seeds.within_condition - paired_seeds.all_conditions
    paired_keys = [k for k in pairing if k != "seed"]
    paired = paired_seeds.groupby(paired_keys, observed=True, sort=True).agg(
        mean=("within_minus_all", "mean"), sample_sd=("within_minus_all", "std"),
        seeds=("seed", "nunique")).reset_index()
    paired_fold = fold_values.pivot(index=pairing[:4] + ["split_id"] + pairing[4:],
                                    columns="mode", values="value").reset_index()
    paired_fold["within_minus_all"] = paired_fold.within_condition - paired_fold.all_conditions
    return fold_values, seeds, summary, paired_fold, paired_seeds, paired


def _condition_order(values):
    return sorted(set(values), key=lambda x: (str(x).lower() != "control", str(x)))


def _figures(summary, paired, confusion, output, datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    paths = []
    colors = {"all_conditions": "#717b88", "within_condition": "#287ca5"}
    x = np.arange(len(MODEL_ORDER))
    for dataset in datasets:
        local = summary.loc[summary.dataset.eq(dataset)]
        conditions = _condition_order(local.condition)
        figure, axes = plt.subplots(1, len(conditions), figsize=(12, 4.3), squeeze=False)
        for column, condition in enumerate(conditions):
            ax = axes[0, column]
            for mode, offset in zip(MODES, [-.13, .13]):
                values = local.loc[local.condition.eq(condition) & local["mode"].eq(mode)
                                   & local.metric.eq("purity") & local.k.eq(PRIMARY_K)].set_index("model").reindex(MODEL_ORDER)
                ax.errorbar(x + offset, values["mean"], yerr=values.sample_sd.fillna(0),
                            fmt="o", ms=5, capsize=3, color=colors[mode], label=mode)
            ax.axhline(1 / 3, color="#999999", linestyle=":", linewidth=1, label="balanced type chance")
            ax.set_title(str(condition)); ax.set_ylim(-.02, 1.03)
            ax.set_xticks(x, [MODEL_LABELS[m] for m in MODEL_ORDER], rotation=35, ha="right")
            ax.set_ylabel("Cross-donor kNN purity (k=30)")
        axes[0, 0].legend(fontsize=8, frameon=False)
        figure.suptitle(f"{dataset} | fixed reference/query cells; condition changes candidates only")
        figure.tight_layout()
        path = output / f"{dataset}_knn_primary.png"
        figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure); paths.append(path)

        figure, axes = plt.subplots(1, 3, figsize=(14, 4.3), squeeze=False)
        for ax, metric, k, title in zip(axes[0], ["purity", "weighted_balanced_accuracy", "macro_f1"],
                                       [PRIMARY_K, 0, 0], ["kNN purity (k=30)", "Cell-type balanced accuracy", "Cell-type macro-F1"]):
            for i, condition in enumerate(conditions):
                values = paired.loc[paired.dataset.eq(dataset) & paired.condition.eq(condition)
                                    & paired.metric.eq(metric) & paired.k.eq(k)].set_index("model").reindex(MODEL_ORDER)
                ax.errorbar(x + (i - .5) * .19, values["mean"], yerr=values.sample_sd.fillna(0),
                            fmt="o", ms=4, capsize=3, label=str(condition))
            ax.axhline(0, color="#888888", linewidth=1)
            ax.set_title(title); ax.set_ylabel("Within-condition minus all-conditions")
            ax.set_xticks(x, [MODEL_LABELS[m] for m in MODEL_ORDER], rotation=40, ha="right")
        axes[0, 0].legend(fontsize=8, frameon=False)
        figure.suptitle(f"{dataset} | paired changes on identical heldout queries")
        figure.tight_layout()
        path = output / f"{dataset}_paired_changes.png"
        figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure); paths.append(path)

        figure, axes = plt.subplots(2, len(conditions), figsize=(12, 7.2), squeeze=False)
        for column, condition in enumerate(conditions):
            for row, metric in enumerate(["weighted_balanced_accuracy", "macro_f1"]):
                ax = axes[row, column]
                for mode, offset in zip(MODES, [-.13, .13]):
                    values = local.loc[local.condition.eq(condition) & local["mode"].eq(mode)
                                       & local.metric.eq(metric)].set_index("model").reindex(MODEL_ORDER)
                    ax.errorbar(x + offset, values["mean"], yerr=values.sample_sd.fillna(0),
                                fmt="o", ms=5, capsize=3, color=colors[mode], label=mode)
                ax.set_title(str(condition)); ax.set_ylim(-.02, 1.03)
                ax.set_xticks(x, [MODEL_LABELS[m] for m in MODEL_ORDER], rotation=35, ha="right")
                ax.set_ylabel("Weighted balanced accuracy" if row == 0 else "Weighted macro-F1")
        axes[0, 0].legend(fontsize=8, frameon=False)
        figure.suptitle(f"{dataset} | train-only, donor/type-weighted cell-type logistic regression")
        figure.tight_layout()
        path = output / f"{dataset}_cell_type_classification.png"
        figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure); paths.append(path)

        figure, axes = plt.subplots(len(conditions), 2, figsize=(11, 7), squeeze=False)
        for row, condition in enumerate(conditions):
            for column, mode in enumerate(MODES):
                ax = axes[row, column]
                for model in MODEL_ORDER:
                    values = local.loc[local.condition.eq(condition) & local["mode"].eq(mode)
                                       & local.model.eq(model) & local.metric.eq("purity")].sort_values("k")
                    ax.plot(values.k, values["mean"], marker="o", ms=3, label=MODEL_LABELS[model])
                ax.set_title(f"{condition} | {mode}"); ax.set_ylim(-.02, 1.03)
                ax.set_xticks(KS); ax.set_xlabel("k"); ax.set_ylabel("Cross-donor purity")
        axes[0, 0].legend(fontsize=7, ncol=2, frameon=False)
        figure.tight_layout()
        path = output / f"{dataset}_knn_k_sensitivity.png"
        figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure); paths.append(path)

        for mode in MODES:
            values = confusion.loc[confusion.dataset.eq(dataset) & confusion["mode"].eq(mode)]
            labels = sorted(set(values.true_cell_type))
            averaged = values.groupby(["condition", "model", "true_cell_type", "predicted_cell_type"],
                                      sort=True, observed=True).row_fraction.mean()
            figure, axes = plt.subplots(len(conditions), len(MODEL_ORDER),
                                         figsize=(19.5, 6.6), squeeze=False)
            image = None
            for row, condition in enumerate(conditions):
                for column, model in enumerate(MODEL_ORDER):
                    ax = axes[row, column]
                    matrix = np.asarray([[averaged.loc[condition, model, a, b] for b in labels] for a in labels])
                    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
                    for i in range(len(labels)):
                        for j in range(len(labels)):
                            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8,
                                    color="white" if matrix[i, j] > .55 else "#222222")
                    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
                    ax.set_yticks(range(len(labels)), labels if column == 0 else [""] * len(labels), fontsize=8)
                    if row == 0:
                        ax.set_title(MODEL_LABELS[model], fontsize=11)
                    if column == 0:
                        ax.set_ylabel(f"{condition}\nTrue type")
            figure.suptitle(f"{dataset} | {mode} | donor/type-weighted row fractions; equal fold/seed mean")
            figure.subplots_adjust(left=.04, right=.94, top=.88, bottom=.12, hspace=.48, wspace=.12)
            color_ax = figure.add_axes([.955, .22, .01, .56])
            figure.colorbar(image, cax=color_ax, label="Row fraction")
            path = output / f"{dataset}_confusion_{mode}.png"
            figure.savefig(path, dpi=170, bbox_inches="tight"); plt.close(figure); paths.append(path)
    return paths


def _format_estimate(row):
    if row.empty:
        return "NA"
    item = row.iloc[0]
    return f"{item['mean']:.3f}" if pd.isna(item.sample_sd) else f"{item['mean']:.3f} ± {item.sample_sd:.3f}"


def _report(output, pipeline, summary, paired, dataset_records, source_count, case_count):
    output = Path(output)
    lines = [f"# {pipeline} · 조건 내 cell type 보존 평가", "",
             "기존 분석 뒤에 추가한 post-hoc 진단적 평가다. 기존 임베딩에서 세포 유형 정보가 얼마나 남았는지 확인했다. 같은 세포 표본에서 모든 조건의 이웃을 허용한 결과와 같은 조건의 이웃만 허용한 결과를 비교했다.", "",
             "**같은 조건 분석은 정답 condition을 이미 안다고 가정하는 진단적 분석이다. ASD/Dup15q를 예측하는 성능이 아니며, 이 분석만으로 질환 shift를 잘 포착하는 모델을 선정할 수 없다.**", "",
             "## 분석 방법", "",
             f"- 동결된 기존 표현 {source_count}개를 사용해 {case_count}개 source×fold를 평가했다. Encoder·원래 질환 분류기·원 통계는 바꾸지 않았다. 새로 fit한 것은 cell type을 맞히는 평가용 logistic regression이다.",
             "- 원래 donor/line train–test 분할을 그대로 사용했다. 각 donor×cell type에서 최대30세포를 seed20261112로 고정 추출했다. 같은 panel을 모든 모델·학습 seed·P1/P2에서 공유하며, fold에 따라 reference/query 역할만 바뀐다.",
             "- kNN은 train donor의 reference만 검색하고 test donor를 query로 쓴다. Cosine 거리, k=10/30/50이며 주 결과는30이다. all_conditions와 within_condition은 동일 reference panel에서 조건 필터만 바꾼다. 실제 후보 풀의 유형 비율을 chance로 기록했다.",
             "- Query별 순도를 donor×type 안에서 평균낸 뒤 donor와 type에 같은 비중을 준다. Fold도 같은 비중으로 평균한다. 단순 세포 평균으로 세포가 많은 donor를 더 반영하지 않았다.",
             "- Cell-type logistic regression은 C=1, lbfgs, max_iter2000이다. All-condition 모델1개와 condition별 모델1개씩을 같은 sampled train panel로 학습했다. Scaler와 LR은 train 세포만 사용하며 donor×type 총 학습 weight를 같게 맞췄다(mean weight1). Scaler에도 같은 train weight를 적용했다.",
             "- Test confusion은 donor×true type 총weight1로 계산했다. 이를 바탕으로 유형별 recall/F1을 내고 유형별 동일 평균을 balanced accuracy/macro-F1으로 보고했다. Figure의 confusion은 row fraction의 fold/seed 동일 평균이다.",
             "- 결과는 각 condition을 분리해서 제시한다. Neural 모델은 세 training seed의 평균±표본SD이며, PCA50은 저장된 한 참조 표현이어서 SD=NA다. 기존 PCA transform만 검증·재사용했으며 다시 fit하지 않았다.", ""]
    for record in dataset_records:
        dataset = record["dataset"]
        lines += [f"## {dataset}", "", f"원 주분석 {record['cells']:,}세포 · {record['groups']} donor/line · 고정 panel {record['sampled_cells']:,}세포 · {record['folds']} fold. 이 결과는 전체 singlet의 모든 영역·DIV·cell type을 포함한 분석이 아니다.", ""]
        for condition in _condition_order(summary.loc[summary.dataset.eq(dataset)].condition):
            local = summary.loc[summary.dataset.eq(dataset) & summary.condition.eq(condition)]
            delta = paired.loc[paired.dataset.eq(dataset) & paired.condition.eq(condition)]
            lines += [f"### {condition}", "", "| 모델 | kNN all | kNN within | Δ kNN | Cell-type BA all | Cell-type BA within | Macro-F1 all | Macro-F1 within |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for model in MODEL_ORDER:
                part = local.loc[local.model.eq(model)]
                vals = []
                for metric, mode, k in [("purity", "all_conditions", PRIMARY_K), ("purity", "within_condition", PRIMARY_K)]:
                    vals.append(_format_estimate(part.loc[part.metric.eq(metric) & part["mode"].eq(mode) & part.k.eq(k)]))
                vals.append(_format_estimate(delta.loc[delta.model.eq(model) & delta.metric.eq("purity") & delta.k.eq(PRIMARY_K)]))
                for metric in ["weighted_balanced_accuracy", "macro_f1"]:
                    for mode in MODES:
                        vals.append(_format_estimate(part.loc[part.metric.eq(metric) & part["mode"].eq(mode)]))
                lines.append("| " + MODEL_LABELS[model] + " | " + " | ".join(vals) + " |")
            best = local.loc[local.metric.eq("purity") & local.k.eq(PRIMARY_K)
                             & local["mode"].eq("within_condition")].sort_values("mean", ascending=False).iloc[0]
            lines += ["", f"이 조건에서 within-condition kNN 순도의 최고 평균은 {MODEL_LABELS[best.model]}({best['mean']:.3f})였다. 이는 해당 표현에서 조건 내부의 cell type 이웃이 잘 보존되었다는 결과다.", ""]
        for stem, title in [("knn_primary", "주 kNN 비교"), ("paired_changes", "같은 query의 within−all 변화"),
                            ("cell_type_classification", "Cell-type 분류"), ("knn_k_sensitivity", "k 민감도"),
                            ("confusion_all_conditions", "All-condition confusion"),
                            ("confusion_within_condition", "Within-condition confusion")]:
            lines += [f"### {title}", "", f"![{dataset} {title}](figures/{dataset}_{stem}.png)", ""]
    lines += ["## 해석 범위", "",
              "- Within-condition kNN 결과가 좋아지면 다른 condition의 세포를 이웃 후보에서 제외했을 때 cell type 구조가 더 선명해진다는 뜻이다. 임베딩에서 condition 신호를 회귀 제거한 분석은 아니다. 조건 신호가 생물학적이었는지, 학습 목표에 의해 강조되었는지까지 구별하지는 않는다.",
              "- P1/P2 encoder와 feature/graph는 전체 주분석 cohort의 발현을 포함하는 transductive 조건이다. Downstream cell-type 분류의 donor holdout은 새 donor 발현까지 제외한 encoder 일반화 검증과 다르다.",
              "- 비교 대상은512유전자·256세포 context의 compact variants다. CGCompass는128유전자+CLS이며 원 논문 전체 크기의 정확한 재현 실험이 아니다.",
              "- Δ는 같은 fold·seed·query에서 within−all로 짝지어 계산했다. 양수라고 질환 예측이 향상되었다는 뜻은 아니다. 오류막대는 training seed3개의 표본SD이며 donor 불확실성 구간이 아니다.",
              "- 평가용 cell-type LR의 목표 label은 원래 cell type annotation이다. Condition은 within-condition pool/모델을 선택할 때만 사용했고, encoder 재학습과 질환 분류 평가는 하지 않았다.", "",
              "## 결과 파일", "",
              "- [요약값](tables/summary.tsv) · [Seed별값](tables/seed_metrics.tsv) · [Fold별값](tables/fold_metrics.tsv.gz)",
              "- [Paired 변화](tables/paired_effects.tsv) · [Fold별 paired 변화](tables/paired_fold_effects.tsv.gz)",
              "- [kNN donor/type별값](tables/knn_donor_type_metrics.tsv.gz) · [Cell-type donor/type별값](tables/cell_type_donor_metrics.tsv.gz)",
              "- [Confusion 원자료](tables/cell_type_confusion.tsv.gz) · [LR fit 점검](tables/cell_type_fitting.tsv.gz)",
              "- [기계 판독 지표](metrics.json) · [입력 hash·설정·검증 기록](manifest.json)", ""]
    (output / "report.md").write_text("\n".join(lines))


def run(pipeline, run_id="run_20261111", datasets=("velmeshev", "perez")):
    """Execute Exp1 for all existing neural seeds/folds and the fixed PCA ref."""
    from .extra_io import load_cohort, source_specs, load_embedding, source_record, output_dir

    if pipeline not in {"P1", "P2"}:
        raise ValueError("pipeline must be P1 or P2")
    output = output_dir(pipeline, "01_cell_type_preservation")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists() or any(output.iterdir()):
        raise FileExistsError(f"Preserve existing supplemental results; choose/archive an output explicitly: {output}")
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(); figures.mkdir()
    began = time.monotonic()
    checks = self_test()
    manifest = {"status": "running", "protocol": PROTOCOL, "pipeline": pipeline, "run_id": run_id,
                "datasets": list(datasets), "module_sha256": _sha(__file__), "synthetic_tests": checks,
                "sampling_seed": SAMPLING_SEED, "sample_cap_per_group_type": CELL_CAP,
                "neighbor_metric": "cosine", "ks": list(KS), "primary_k": PRIMARY_K,
                "training_seed_aggregation": "mean across equal-weight folds then mean/sampleSD across three frozen encoder training seeds",
                "fixed_pca_reference_sd": None, "encoder_retrained": False,
                "existing_disease_probe_retrained": False, "existing_evaluation_overwritten": False,
                "new_cell_type_probe": "weighted train-only scaler + multinomial logistic regression C1/lbfgs/max2000",
                "diagnosis_usage": "known-condition candidate/model selection only; diagnosis is not a prediction target",
                "fitting_scope": "downstream group holdout conditional on pre-existing full-cohort transductive encoders"}
    _write_json(output / "manifest.json", manifest)
    collections = {name: [] for name in ["knn_donor", "knn_type", "knn_fold", "classifier_fold",
                                         "classifier_type", "classifier_donor", "confusion", "fitting"]}
    source_records, dataset_records, case_count = [], [], 0
    try:
        for dataset in datasets:
            data = load_cohort(dataset); obs = data["obs"]
            panel = fixed_sample_panel(obs, dataset)
            panel.to_csv(tables / f"{dataset}_balanced_cell_indices.tsv.gz", sep="\t", index=False, compression="gzip")
            roles = []
            split_lookup = {}
            for split in data["splits"]:
                reference, query = split_panel(panel, split)
                split_lookup[split["id"]] = (reference, query)
                for role, frame in [("reference", reference), ("query", query)]:
                    row = frame.copy(); row.insert(0, "split_id", split["id"]); row.insert(1, "role", role); roles.append(row)
            pd.concat(roles, ignore_index=True).to_csv(tables / f"{dataset}_fold_sample_roles.tsv.gz", sep="\t", index=False, compression="gzip")
            dataset_records.append({"dataset": dataset, "cells": len(obs), "groups": obs.donor_id.nunique(),
                                    "folds": len(data["splits"]), "sampled_cells": len(panel),
                                    "ordered_cell_id_sha256": data["cell_id_sha256"],
                                    "input_sha256": data["input_sha256"],
                                    "sampled_indices_sha256": hashlib.sha256(panel.cell_index.to_numpy(dtype="<i8").tobytes()).hexdigest(),
                                    "sampled_cell_ids_sha256": hashlib.sha256(("\n".join(panel.cell_id) + "\n").encode()).hexdigest(),
                                    "group_type_sizes": panel.groupby(["donor_id", "cell_type"], observed=True).size().reset_index(name="sampled_cells").to_dict("records")})
            query_path = tables / f"{dataset}_knn_query_metrics.tsv.gz"
            prediction_path = tables / f"{dataset}_cell_type_predictions.tsv.gz"
            sources = source_specs(pipeline, dataset, run_id=run_id, data=data)
            with gzip.open(query_path, "wt", encoding="utf-8", newline="") as query_stream, gzip.open(
                    prediction_path, "wt", encoding="utf-8", newline="") as prediction_stream:
                first_query, first_prediction = True, True
                for source in sources:
                    z = load_embedding(source, data)
                    record = source_record(source)
                    for split in source["splits"]:
                        reference, query = split_lookup[split["id"]]
                        meta = {"pipeline": pipeline, "dataset": dataset, "model": source["model"],
                                "seed": "fixed_reference" if source["seed"] is None else str(source["seed"]),
                                "split_id": split["id"], "source_id": source["source_id"]}
                        with threadpool_limits(limits=2):
                            knn = knn_query_metrics(z, reference, query)
                            predictions, fitting = cell_type_predictions(z, reference, query)
                        donor, typ, fold = summarize_knn(knn)
                        cf, ct, cd, confusion = summarize_classifier(predictions, sorted(set(obs.cell_type)))
                        _metadata(knn, meta).to_csv(query_stream, sep="\t", index=False, header=first_query, float_format="%.10g")
                        _metadata(predictions, meta).to_csv(prediction_stream, sep="\t", index=False, header=first_prediction, float_format="%.10g")
                        first_query = first_prediction = False
                        for key, frame in [("knn_donor", donor), ("knn_type", typ), ("knn_fold", fold),
                                           ("classifier_fold", cf), ("classifier_type", ct), ("classifier_donor", cd),
                                           ("confusion", confusion), ("fitting", fitting)]:
                            collections[key].append(_metadata(frame, meta))
                        case_count += 1
                    for name, path, digest in [("embedding", source["embedding_path"], source["embedding_sha256"]),
                                               ("manifest", source["manifest_path"], source["manifest_sha256"]),
                                               ("evaluation", source["evaluation_dir"] / "metrics/evaluation.json", source["original_evaluation_sha256"])]:
                        if _sha(path) != digest:
                            raise ValueError(f"Frozen source {name} changed: {path}")
                    record["original_embedding_manifest_and_evaluation_unchanged"] = True
                    source_records.append(record)
                    print(f"Exp1 {pipeline}/{dataset}/{source['model']}/{meta['seed']}/{source['split_id']}: {case_count} fold-cases", flush=True)
        frames = {key: pd.concat(value, ignore_index=True) for key, value in collections.items()}
        fold_values, seeds, summary, paired_fold, paired_seeds, paired = _aggregate(frames["knn_fold"], frames["classifier_fold"])
        files = {"knn_donor_type_metrics.tsv.gz": frames["knn_donor"], "knn_fold_type_metrics.tsv.gz": frames["knn_type"],
                 "knn_fold_metrics.tsv.gz": frames["knn_fold"], "cell_type_fold_metrics.tsv.gz": frames["classifier_fold"],
                 "cell_type_fold_type_metrics.tsv.gz": frames["classifier_type"], "cell_type_donor_metrics.tsv.gz": frames["classifier_donor"],
                 "cell_type_confusion.tsv.gz": frames["confusion"], "cell_type_fitting.tsv.gz": frames["fitting"],
                 "fold_metrics.tsv.gz": fold_values, "seed_metrics.tsv": seeds, "summary.tsv": summary,
                 "paired_fold_effects.tsv.gz": paired_fold, "paired_seed_effects.tsv": paired_seeds,
                 "paired_effects.tsv": paired}
        for name, frame in files.items():
            frame.to_csv(tables / name, sep="\t", index=False,
                         compression="gzip" if name.endswith(".gz") else None)
        _figures(summary, paired, frames["confusion"], figures, datasets)
        _report(output, pipeline, summary, paired, dataset_records, len(source_records), case_count)
        metrics = {"status": "complete", "protocol": PROTOCOL, "pipeline": pipeline,
                   "source_embeddings": len(source_records), "source_fold_cases": case_count,
                   "primary_k": PRIMARY_K, "summary": summary.to_dict("records"),
                   "paired_within_minus_all": paired.to_dict("records"),
                   "condition_is_known": True, "target": "cell_type", "diagnosis_classification": False,
                   "convergence_warnings": int(frames["fitting"].convergence_warning.ne("").sum())}
        _write_json(output / "metrics.json", metrics)
        if metrics["convergence_warnings"]:
            raise ValueError("A cell-type LR did not converge; inspect the preserved fitting table.")
        manifest.update(status="complete", datasets=dataset_records, sources=source_records,
                        source_embeddings=len(source_records), source_fold_cases=case_count,
                        original_sources_unchanged=True, elapsed_seconds=time.monotonic() - began,
                        result_sha256={str(p.relative_to(output)): _sha(p) for p in output.rglob("*")
                                       if p.is_file() and p.name != "manifest.json"})
        _write_json(output / "manifest.json", manifest)
        return {"status": "complete", "output": str(output), "metrics": metrics}
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}",
                        completed_source_fold_cases=case_count, elapsed_seconds=time.monotonic() - began)
        _write_json(output / "manifest.json", manifest)
        raise
