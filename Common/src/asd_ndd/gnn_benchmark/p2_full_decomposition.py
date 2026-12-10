"""Train-only disease-axis decomposition of frozen full-cohort P2 embeddings.

Primary neighbor geometry is Euclidean for every representation. Cosine in a
one-dimensional projection has only two directions and is explicitly not a
biologically meaningful parallel-component neighbor score.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import sha256_file
from .evaluation import _predict
from .p2_full_extra_io import (DEFAULT_PROTOCOL, atomic_json, atomic_table, completion_valid,
                               exclusive_output, initialize_output, load_protocol, load_source, read_json,
                               seed_for)

VERSION = "p2_train_only_disease_axis_decomposition_v1"
REPRESENTATIONS = ("original", "parallel", "orthogonal")
MODES = ("all_conditions", "within_condition")


def context_mask(obs, context):
    return np.ones(len(obs), bool) if str(context) == "all" else obs.context.astype(str).eq(str(context)).to_numpy()


def fixed_supported_types(obs, splits, context="all", min_cells=20,
                          min_train_per_class=1, min_test_per_class=1):
    """Same type denominator in every split, before inspecting model Z."""
    part = obs.loc[context_mask(obs, context)]
    counts = part.groupby(["cell_type", "donor_id"], observed=True).size()
    labels = obs[["donor_id", "y"]].drop_duplicates().set_index("donor_id").y
    output, records = [], []
    for typ in sorted(obs.cell_type.astype(str).unique()):
        eligible = {str(d) for (t, d), n in counts.items() if str(t) == typ and int(n) >= min_cells}
        valid_all = True
        for split in splits:
            sizes = {(side, y): sum(str(d) in eligible and int(labels.loc[d]) == y for d in split[side])
                     for side in ["train", "test"] for y in [0, 1]}
            valid = all(sizes["train", y] >= min_train_per_class and sizes["test", y] >= min_test_per_class
                        for y in [0, 1])
            valid_all &= valid
            records.append({"context": str(context), "cell_type": typ, "split": split["id"],
                            "train_control_groups": sizes["train", 0], "train_disease_groups": sizes["train", 1],
                            "test_control_groups": sizes["test", 0], "test_disease_groups": sizes["test", 1],
                            "valid_this_split": valid, "minimum_group_type_cells": min_cells})
        if valid_all:
            output.append(typ)
    frame = pd.DataFrame(records)
    if not frame.empty:
        frame["fixed_supported_type"] = frame.cell_type.isin(output)
        frame["status"] = np.where(frame.fixed_supported_type, "eligible", "not_estimable_all_splits")
    return output, frame


def sample_panel(obs, types, context, dataset, cap=30, min_cells=20, seed=20261112):
    positions = np.flatnonzero(context_mask(obs, context) & obs.cell_type.astype(str).isin(types).to_numpy())
    local = obs.iloc[positions]
    selected = []
    for (donor, typ), rows in local.groupby(["donor_id", "cell_type"], observed=True, sort=True).indices.items():
        if len(rows) < min_cells:
            continue
        rng = np.random.default_rng(seed_for(seed, dataset, str(context), str(donor), str(typ), "decomposition_panel"))
        chosen = rng.choice(np.asarray(rows), min(cap, len(rows)), replace=False)
        selected.extend(positions[chosen])
    selected = np.sort(np.asarray(selected, np.int64))
    panel = obs.iloc[selected][["cell_id", "donor_id", "cell_type", "condition", "y", "context"]].copy()
    panel.insert(0, "cell_index", selected)
    panel["context_evaluation"] = str(context)
    panel["sampling_seed"] = seed
    return panel.reset_index(drop=True)


def group_weights(frame, mean_one=True):
    n = frame.groupby(["donor_id", "cell_type"], observed=True).cell_id.transform("size").to_numpy(float)
    weights = 1 / n
    return weights / weights.mean() if mean_one else weights


def fit_axis(z, obs, split, types, context, reference, min_cells=20):
    """Standardizer and donor/type-balanced diagnosis axis use train rows only."""
    train_rows = reference.cell_index.to_numpy(int)
    if obs.iloc[train_rows].donor_id.isin(split["test"]).any():
        raise ValueError("A heldout donor entered the decomposition standardizer.")
    scaler = StandardScaler().fit(np.asarray(z[train_rows], np.float64), sample_weight=group_weights(reference))
    differences, records = [], []
    use = context_mask(obs, context) & obs.donor_id.isin(split["train"]).to_numpy()
    for typ in types:
        cell_rows = np.flatnonzero(use & obs.cell_type.astype(str).eq(typ).to_numpy())
        centroids, labels, donors = [], [], []
        part = obs.iloc[cell_rows]
        for donor, rows in part.groupby("donor_id", observed=True, sort=True).indices.items():
            # The fixed support rule excludes small bags from both scaler/panel
            # and axis, not from the stored all-cell encoder representation.
            if len(rows) < min_cells:
                continue
            source_rows = cell_rows[np.asarray(rows)]
            centroids.append(np.asarray(z[source_rows], np.float64).mean(0))
            labels.append(int(obs.iloc[source_rows[0]].y)); donors.append(str(donor))
        values, labels = scaler.transform(np.asarray(centroids)), np.asarray(labels, int)
        if min(np.sum(labels == 0), np.sum(labels == 1)) < 1:
            raise ValueError("The frozen supported-type denominator lacks training donors.")
        delta = values[labels == 1].mean(0) - values[labels == 0].mean(0)
        differences.append(delta)
        records.append({"cell_type": typ, "training_control_groups": int(np.sum(labels == 0)),
                        "training_disease_groups": int(np.sum(labels == 1)),
                        "training_donors": "|".join(donors), "type_axis_norm": float(np.linalg.norm(delta))})
    difference = np.asarray(differences).mean(0)
    norm = float(np.linalg.norm(difference))
    if not np.isfinite(norm) or norm <= 1e-12:
        return scaler, None, norm, pd.DataFrame(records)
    unit = difference/norm
    for record, delta in zip(records, differences):
        denominator = float(np.linalg.norm(delta))
        record["cosine_with_global_training_disease_axis"] = float(delta @ unit/denominator) if denominator > 1e-12 else np.nan
    return scaler, unit, norm, pd.DataFrame(records)


def decompose(values, unit):
    values = np.asarray(values, np.float64)
    unit = np.asarray(unit, np.float64)
    scores = values @ unit
    parallel = scores[:, None] * unit[None, :]
    residual = values - parallel
    if not np.allclose(parallel + residual, values, atol=1e-10, rtol=1e-10):
        raise ValueError("Disease-axis reconstruction does not recover the original space.")
    if not np.allclose(residual @ unit, 0, atol=1e-8, rtol=1e-8):
        raise ValueError("Residual representation is not orthogonal to the fitted axis.")
    return {"original": values, "parallel": scores[:, None], "orthogonal": residual}


def neighbor_rows(values, reference, query, ks=(10, 30, 50), block_size=128, distance="euclidean"):
    """All three representations share Euclidean distance and exact tie order."""
    ref_ids = reference.panel_row.to_numpy(int)
    query_ids = query.panel_row.to_numpy(int)
    rows = []
    labels = reference.cell_type.astype(str).to_numpy()
    for start in range(0, len(query), block_size):
        stop = min(start + block_size, len(query))
        part = query.iloc[start:stop]
        metric = euclidean_distances if distance == "euclidean" else cosine_distances if distance == "cosine" else None
        if metric is None:
            raise ValueError("Unknown predeclared decomposition distance.")
        if distance == "cosine" and values.shape[1] == 1:
            raise ValueError("One-dimensional parallel cosine is explicitly not estimable.")
        distances = metric(np.asarray(values[query_ids[start:stop]], np.float64),
                           np.asarray(values[ref_ids], np.float64))
        for mode in MODES:
            for condition, local in part.groupby("condition", observed=True, sort=True):
                positions = part.index.get_indexer(local.index)
                allowed = np.arange(len(reference)) if mode == "all_conditions" else np.flatnonzero(reference.condition.eq(condition))
                order = np.argsort(distances[positions][:, allowed], axis=1, kind="stable")[:, :min(max(ks), len(allowed))]
                ranked = allowed[order]
                for k in ks:
                    result = local[["cell_index", "cell_id", "donor_id", "cell_type", "condition"]].copy()
                    result["mode"] = mode; result["k"] = k
                    result["distance"] = distance
                    result["eligible_reference_cells"] = len(allowed)
                    result["reference_groups"] = reference.iloc[allowed].donor_id.nunique()
                    result["type_chance"] = [(labels[allowed] == typ).mean() if len(allowed) else np.nan
                                             for typ in result.cell_type.astype(str)]
                    result["purity"] = ((labels[ranked[:, :k]] == result.cell_type.astype(str).to_numpy()[:, None]).mean(1)
                                          if len(allowed) >= k else np.nan)
                    result["status"] = "computed" if len(allowed) >= k else "insufficient_reference_pool"
                    rows.append(result)
    return pd.concat(rows, ignore_index=True)


def classify_rows(values, reference, query, types, seed=20261112):
    """Use a shared original-space standardizer and L2 LR in each subspace."""
    predictions, fitting = [], []
    for mode in MODES:
        conditions = [None] if mode == "all_conditions" else sorted(query.condition.unique())
        for condition in conditions:
            train = reference if condition is None else reference.loc[reference.condition.eq(condition)]
            test = query if condition is None else query.loc[query.condition.eq(condition)]
            if set(train.cell_type.astype(str)) != set(types):
                raise ValueError("A supported classification type is absent from the training pool.")
            estimator = LogisticRegression(C=1, solver="lbfgs", max_iter=2000, random_state=seed)
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(values[train.panel_row.to_numpy(int)], train.cell_type.astype(str), sample_weight=group_weights(train))
                predicted = estimator.predict(values[test.panel_row.to_numpy(int)])
            frame = test[["cell_index", "cell_id", "donor_id", "cell_type", "condition"]].copy()
            frame["mode"] = mode; frame["predicted_cell_type"] = predicted
            frame["correct"] = frame.cell_type.astype(str).eq(frame.predicted_cell_type)
            predictions.append(frame)
            fitting.append({"mode": mode, "training_condition": "all" if condition is None else condition,
                            "training_cells": len(train), "training_groups": train.donor_id.nunique(),
                            "features": values.shape[1], "classes": "|".join(types),
                            "iterations": int(estimator.n_iter_.max()),
                            "convergence_warning": "|".join(str(w.message) for w in caught),
                            "additional_subspace_scaling": False, "train_group_type_weights_equal": True})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(fitting)


def summarize(knn, predictions, types):
    donor_knn = knn.groupby(["donor_id", "cell_type", "condition", "mode", "k"], observed=True).agg(
        purity=("purity", "mean"), type_chance=("type_chance", "mean"), query_cells=("cell_id", "size")).reset_index()
    donor_knn["purity_minus_chance"] = donor_knn.purity - donor_knn.type_chance
    summary_knn = donor_knn.groupby(["condition", "mode", "k", "cell_type"], observed=True).purity.mean().groupby(
        ["condition", "mode", "k"], observed=True).mean().reset_index()
    class_rows, donor_class, confusions = [], [], []
    for (condition, mode), part in predictions.groupby(["condition", "mode"], observed=True, sort=True):
        matrix = confusion_matrix(part.cell_type, part.predicted_cell_type, labels=types, sample_weight=group_weights(part, False))
        support, guessed, true = matrix.sum(1), matrix.sum(0), matrix.diagonal()
        recalls = np.divide(true, support, out=np.full(len(types), np.nan), where=support > 0)
        f1 = np.divide(2*true, support+guessed, out=np.zeros(len(types)), where=support+guessed > 0)
        class_rows.append({"condition": condition, "mode": mode,
                           "weighted_balanced_accuracy": float(np.nanmean(recalls)), "macro_f1": float(np.mean(f1)),
                           "class_denominator": len(types), "query_groups": part.donor_id.nunique()})
        for donor, local in part.groupby("donor_id", observed=True, sort=True):
            by_type = local.groupby("cell_type", observed=True).correct.mean()
            donor_class.append({"condition": condition, "mode": mode, "donor_id": donor,
                                "mean_type_recall": float(by_type.mean()), "observed_types": len(by_type),
                                "fixed_class_denominator": len(types)})
        confusions.extend({"condition": condition, "mode": mode, "true_type": t, "predicted_type": p,
                           "weighted_count": float(matrix[i, j]),
                           "row_fraction": float(matrix[i, j]/support[i]) if support[i] else np.nan}
                          for i, t in enumerate(types) for j, p in enumerate(types))
    return donor_knn, summary_knn, pd.DataFrame(class_rows), pd.DataFrame(donor_class), pd.DataFrame(confusions)


def diagnosis_subspace_probes(z, obs, split, types, context, scaler, unit, min_cells=20, seed=20261112):
    """Probe disease information in each subspace using independent groups.

    Projection is defined in the common train-standardized original space. A
    separate train-only scaler inside each downstream LR only conditions that
    linear readout; it cannot add the removed parallel information back.
    """
    rows, vectors = [], []
    for typ in types:
        indices = np.flatnonzero(context_mask(obs, context) & obs.cell_type.eq(typ).to_numpy())
        for donor, local in obs.iloc[indices].groupby("donor_id", observed=True, sort=True).indices.items():
            if len(local) < min_cells:
                continue
            selected = indices[np.asarray(local)]
            rows.append({"donor_id": str(donor), "cell_type": str(typ),
                         "y": int(obs.iloc[selected[0]].y), "cells": len(selected)})
            vectors.append(np.asarray(z[selected], np.float64).mean(0))
    groups = pd.DataFrame(rows)
    spaces = decompose(scaler.transform(np.asarray(vectors)), unit)
    metrics, predictions = [], []
    for typ in types:
        keep = groups.cell_type.eq(typ).to_numpy()
        local = groups.loc[keep].reset_index(drop=True)
        train, test = local.donor_id.isin(split["train"]).to_numpy(), local.donor_id.isin(split["test"]).to_numpy()
        y = local.y.to_numpy(int)
        if min(np.sum(train & (y == 0)), np.sum(train & (y == 1))) < 1 or len(np.unique(y[test])) != 2:
            raise ValueError("A fixed supported diagnosis type lost train/test support.")
        for name, full in spaces.items():
            probability = _predict(full[keep], y, train, test, seed)
            metrics.append({"representation": name, "cell_type": typ, "split": split["id"], "context": str(context),
                            "auroc": float(roc_auc_score(y[test], probability)),
                            "balanced_accuracy": float(balanced_accuracy_score(y[test], probability >= .5)),
                            "train_groups": int(train.sum()), "test_groups": int(test.sum()),
                            "train_only_probe_standardizer": True})
            predictions.extend({"representation": name, "cell_type": typ, "split": split["id"], "context": str(context),
                                "donor_id": donor, "y": int(label), "probability": float(p)}
                               for donor, label, p in zip(local.loc[test].donor_id, y[test], probability))
    return pd.DataFrame(metrics), pd.DataFrame(predictions)


def _run_decomposition(run_dir, prepared=None, output_dir=None, protocol_path=DEFAULT_PROTOCOL):
    protocol, protocol_record = load_protocol(protocol_path, "decomposition")
    source = load_source(run_dir, prepared)
    config = protocol["decomposition"]
    if config.get("primary_distance", "euclidean") != "euclidean":
        raise ValueError("All three decomposition spaces require the predeclared Euclidean comparison.")
    from . import p2_full_extra_io
    identity = {**source["identity"], "analysis": VERSION, "protocol": protocol_record,
                "module_sha256": sha256_file(Path(__file__)), "settings": config}
    identity["io_module_sha256"] = sha256_file(Path(p2_full_extra_io.__file__))
    output = initialize_output(output_dir or source["run"] / "followup/decomposition", identity)
    if completion_valid(output, identity, Path(__file__)):
        return read_json(output / "completion.json")
    cap, min_cells = int(config.get("cell_cap", 30)), int(config.get("min_cells_per_group_type", 20))
    seed, ks = int(config.get("sampling_seed", 20261112)), tuple(map(int, config.get("k", [10, 30, 50])))
    contexts = config.get("contexts", {}).get(source["dataset"], ["all", *sorted(source["obs"].context.unique())])
    outputs, eligibility = [], []
    for context in contexts:
        types, support = fixed_supported_types(source["obs"], source["all_splits"], str(context), min_cells)
        eligibility.append(support)
        for split in source["splits"]:
            key = f"{split['id']}__{context}"
            directory = output / "strata" / key
            completion = directory / "completion.json"
            if completion.exists():
                done = read_json(completion)
                if done.get("identity") != identity:
                    raise ValueError("A decomposition stratum belongs to another source/protocol.")
                for name, digest in done.get("artifact_sha256", {}).items():
                    if sha256_file(directory/name) != digest:
                        raise ValueError("A decomposition stratum output changed.")
                outputs.append(done); continue
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(output / "progress.json", {"status": "running", "split": split["id"], "context": str(context),
                                                     "completed_strata": len(outputs), "updated_at_unix": time.time()})
            if len(types) < 2:
                done = {"status": "not_estimable", "reason": "fewer_than_two_fixed_supported_types",
                        "split": split["id"], "context": str(context), "identity": identity, "artifact_sha256": {}}
                atomic_json(completion, done); outputs.append(done); continue
            panel = sample_panel(source["obs"], types, str(context), source["dataset"], cap, min_cells, seed)
            panel["panel_row"] = np.arange(len(panel))
            reference = panel.loc[panel.donor_id.isin(split["train"])].copy().reset_index(drop=True)
            query = panel.loc[panel.donor_id.isin(split["test"])].copy().reset_index(drop=True)
            scaler, unit, norm, axis_types = fit_axis(source["z"], source["obs"], split, types, str(context), reference, min_cells)
            atomic_table(directory/"panel.tsv.gz", panel)
            atomic_table(directory/"axis_training_types.tsv", axis_types)
            if unit is None:
                done = {"status": "not_estimable", "reason": "training_diagnosis_axis_undefined",
                        "split": split["id"], "context": str(context), "identity": identity,
                        "artifact_sha256": {p.name: sha256_file(p) for p in directory.iterdir() if p.is_file()}}
                atomic_json(completion, done); outputs.append(done); continue
            scaled = scaler.transform(np.asarray(source["z"][panel.cell_index.to_numpy(int)], np.float64))
            spaces = decompose(scaled, unit)
            np.savez_compressed(directory/"axis.npz", mean=scaler.mean_, scale=scaler.scale_, unit=unit,
                                axis_norm=np.asarray(norm), training_cell_indices=reference.cell_index.to_numpy(int))
            diagnosis_metrics, diagnosis_predictions = diagnosis_subspace_probes(
                source["z"], source["obs"], split, types, str(context), scaler, unit, min_cells,
                int(source["manifest"].get("seed", seed)))
            atomic_table(directory/"diagnosis_metrics.tsv", diagnosis_metrics)
            atomic_table(directory/"diagnosis_predictions.tsv", diagnosis_predictions)
            summaries = []
            for name, values in spaces.items():
                knn = neighbor_rows(values, reference, query, ks)
                predictions, fitting = classify_rows(values, reference, query, types, seed)
                donor_knn, knn_summary, classification, donor_class, confusion = summarize(knn, predictions, types)
                for frame in [knn, predictions, fitting, donor_knn, knn_summary, classification, donor_class, confusion]:
                    frame["representation"] = name; frame["split"] = split["id"]; frame["context"] = str(context)
                for filename, frame in [("knn_queries", knn), ("predictions", predictions), ("donor_knn", donor_knn),
                                        ("knn_summary", knn_summary), ("classification", classification),
                                        ("donor_classification", donor_class), ("confusion", confusion), ("fitting", fitting)]:
                    atomic_table(directory/f"{name}_{filename}.tsv.gz", frame)
                if name != "parallel":
                    cosine_knn = neighbor_rows(values, reference, query, ks, distance="cosine")
                    cosine_donor, cosine_summary, _, _, _ = summarize(cosine_knn, predictions, types)
                    for frame in [cosine_knn, cosine_donor, cosine_summary]:
                        frame["representation"] = name; frame["split"] = split["id"]; frame["context"] = str(context)
                    atomic_table(directory/f"{name}_cosine_knn_queries.tsv.gz", cosine_knn)
                    atomic_table(directory/f"{name}_cosine_donor_knn.tsv.gz", cosine_donor)
                    atomic_table(directory/f"{name}_cosine_knn_summary.tsv.gz", cosine_summary)
                summaries.append({"representation": name, "features": values.shape[1],
                                  "mean_squared_coordinate_norm": float(np.square(values).sum(1).mean()),
                                  "euclidean_k30": knn_summary.loc[knn_summary.k.eq(30)].to_dict("records"),
                                  "classification": classification.to_dict("records")})
            panel_weights = group_weights(panel, False)
            parallel_ss = float((np.square(spaces["parallel"]).sum(1) * panel_weights).sum())
            total_ss = float((np.square(spaces["original"]).sum(1) * panel_weights).sum())
            done = {"status": "computed", "identity": identity, "split": split["id"], "context": str(context),
                    "types": types, "type_denominator": len(types), "training_axis_norm": norm,
                    "parallel_energy_fraction_on_balanced_panel": parallel_ss/total_ss if total_ss else None,
                    "energy_fraction_weights": "equal total weight per donor and cell type",
                    "axis_and_standardizer_fit_on_training_donors_only": True,
                    "neighbors_training_reference_only": True, "primary_distance": "euclidean",
                    "parallel_cosine_status": "not_applicable_1D_cosine_has_only_two_directions",
                    "separate_subspace_standardization": False, "representations": summaries,
                    "diagnosis_AUROC_by_representation": diagnosis_metrics.groupby("representation").auroc.mean().to_dict(),
                    "single_linear_axis_is_not_all_diagnosis_information": True,
                    "artifact_sha256": {p.name: sha256_file(p) for p in directory.iterdir() if p.is_file()}}
            atomic_json(completion, done); outputs.append(done)
    atomic_table(output/"eligibility.tsv.gz", pd.concat(eligibility, ignore_index=True))
    done = {"status": "complete", "analysis": VERSION, "identity": identity,
            "module_sha256": sha256_file(Path(__file__)), "strata": outputs,
            "computed_strata": sum(d["status"] == "computed" for d in outputs),
            "not_estimable_strata": sum(d["status"] != "computed" for d in outputs),
            "p_values": "not_computed_descriptive_information_decomposition",
            "encoder_retrained": False, "source_cells_retained": len(source["obs"]),
            "artifact_sha256": {str(p.relative_to(output)): sha256_file(p)
                                for p in output.rglob("*") if p.is_file()
                                and (p.relative_to(output).parts[0] == "strata" or p.name == "eligibility.tsv.gz")
                                and p.name not in {"progress.json", "identity.json", ".analysis.lock"}
                                and not p.name.endswith((".tmp", ".log"))},
            "finished_at_unix": time.time()}
    atomic_json(output/"completion.json", done)
    atomic_json(output/"progress.json", {"status": "complete", "completed_strata": len(outputs),
                                         "finished_at_unix": time.time()})
    return done


def run_decomposition(run_dir, prepared=None, output_dir=None, protocol_path=DEFAULT_PROTOCOL):
    output = Path(output_dir) if output_dir is not None else Path(run_dir)/"followup/decomposition"
    with exclusive_output(output):
        return _run_decomposition(run_dir, prepared, output, protocol_path)
