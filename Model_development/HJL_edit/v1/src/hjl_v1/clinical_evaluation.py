"""Supplemental ASD/Control donor evaluation of fixed cell embeddings.

This preserves HJL's cell-type-only clinical probe.  It does not define the
primary matched-control endpoint, fit a classifier, or select a checkpoint.
All fitted axes use pure ASD/Control training donors only.  Bootstrap intervals
condition on those fitted axes and models and do not cover retraining variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


CELL_TYPES = ("L2/3 IT", "L4-5 IT", "Pvalb")
SPLITS = (("validation", 1), ("test", 0))
SCORE_COLUMNS = ("model", "split", "cell_type", "donor_id", "diagnosis", "score", "n_cells", "train_axis_valid")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _donor_names(codes, data):
    vocabulary = data.names.get("donor")
    if vocabulary is not None and np.issubdtype(codes.dtype, np.integer):
        _require((codes >= 0).all() and (codes < len(vocabulary)).all(), "Donor codes lie outside names['donor']")
        names = np.asarray(vocabulary, dtype=str)[codes]
    else:
        names = codes.astype(str)
    lookup = pd.DataFrame({"code": codes, "name": names}).drop_duplicates()
    _require(not lookup.name.duplicated().any(), "Distinct donor codes must have distinct donor names")
    return names


def evaluate_clinical(embeddings, data, fold, *, model="v1", min_cells=10, min_donors_per_class=2):
    """Return JSON metrics, per-donor scores, and the original train-only axes.

    ``data`` supplies ``cell_type``, ``donor``, ``diagnosis`` and ``names`` as in
    the local RNA cache.  Fold codes are train=2, validation=1, test=0.  Control
    is diagnosis 0 and ASD is 1.  Donors with mixed diagnoses anywhere in the
    metadata and all other diagnoses are excluded from this clinical endpoint.

    Training centroids first average cells within donor, then donors within
    diagnosis, exactly as in the original HJL probe.  The returned axes follow
    ``data.names['cell_type']`` order.  Donor scores use all cells of that type
    and require ``min_cells``.  A macro is defined only when ALL THREE fixed
    cell types have a valid train axis and both evaluation classes are supported.
    AP is sklearn's noninterpolated average precision with ASD positive.
    """
    _require(isinstance(model, str) and bool(model), "A nonempty model name is required")
    _require(isinstance(min_cells, int) and not isinstance(min_cells, bool) and min_cells >= 1,
             "min_cells must be a positive integer")
    _require(isinstance(min_donors_per_class, int) and not isinstance(min_donors_per_class, bool)
             and min_donors_per_class >= 2, "At least two donors per class are required")
    z = np.asarray(embeddings)
    fold = np.asarray(fold)
    cell_type = np.asarray(data.cell_type)
    donor = np.asarray(data.donor)
    diagnosis = np.asarray(data.diagnosis)
    _require(z.ndim == 2 and z.shape[0] > 0 and z.shape[1] > 0 and np.issubdtype(z.dtype, np.floating),
             "embeddings must be a nonempty floating point [cells, dimensions] array")
    n = len(z)
    for name, value in (("fold", fold), ("cell_type", cell_type), ("donor", donor), ("diagnosis", diagnosis)):
        _require(value.shape == (n,), f"{name} must be a one-dimensional array aligned with embeddings")
    _require(np.isin(fold, [0, 1, 2]).all(), "Only train=2, validation=1, test=0 fold codes are supported")
    type_names = tuple(map(str, data.names["cell_type"]))
    _require(len(type_names) == 3 and set(type_names) == set(CELL_TYPES), "Exactly the three fixed HJL cell types are required")
    _require(np.issubdtype(cell_type.dtype, np.integer) and (cell_type >= 0).all()
             and (cell_type < 3).all(), "Cell-type codes do not match the three fixed names")
    _require(np.issubdtype(diagnosis.dtype, np.integer) and (diagnosis >= 0).all(), "Diagnosis codes must be nonnegative integers")
    labels = tuple(data.names.get("diagnosis", ("Control", "ASD")))
    _require(labels[:2] == ("Control", "ASD"), "Diagnosis codes must be Control=0 and ASD=1")
    donor_names = _donor_names(donor, data)
    metadata = pd.DataFrame({"donor_id": donor_names, "fold": fold, "diagnosis": diagnosis})
    _require(not metadata.groupby("donor_id").fold.nunique().gt(1).any(), "A donor cannot occur in multiple partitions")
    mixed_names = metadata.groupby("donor_id").diagnosis.nunique()
    mixed_names = sorted(mixed_names[mixed_names.gt(1)].index.astype(str))
    eligible = np.isin(diagnosis, [0, 1]) & ~np.isin(donor_names, mixed_names)
    _require(np.isfinite(z[eligible]).all(), "Eligible clinical embeddings must be finite")
    train = eligible & (fold == 2)
    _require(train.any(), "Eligible training donors are required to fit clinical axes")

    axes = np.zeros((3, z.shape[1]), dtype=np.float32)
    support = {}
    for c, name in enumerate(type_names):
        centers = {}
        counts = {}
        for label in (1, 0):
            selected = train & (cell_type == c) & (diagnosis == label)
            ids = np.unique(donor[selected])
            counts[label] = len(ids)
            if len(ids) >= min_donors_per_class:
                centers[label] = np.mean([z[selected & (donor == d)].mean(axis=0) for d in ids], axis=0)
        if len(centers) == 2:
            contrast = centers[1] - centers[0]
            axes[c] = contrast / (np.linalg.norm(contrast) + 1e-8)
        support[name] = {"n_ASD": int(counts[1]), "n_Control": int(counts[0]),
                         "axis_valid": bool(np.abs(axes[c]).sum() > 0)}

    records = []
    split_metrics = {}
    for split, code in SPLITS:
        selected = eligible & (fold == code)
        details = {}
        split_donors = set()
        for c, name in enumerate(type_names):
            rows = []
            for d in np.unique(donor[selected]):
                mask = selected & (donor == d) & (cell_type == c)
                count = int(mask.sum())
                if count < min_cells:
                    continue
                row = {"model": model, "split": split, "cell_type": name,
                       "donor_id": str(donor_names[np.flatnonzero(mask)[0]]),
                       "diagnosis": int(diagnosis[mask][0]), "score": float(z[mask].mean(axis=0) @ axes[c]),
                       "n_cells": count, "train_axis_valid": support[name]["axis_valid"]}
                rows.append(row)
                records.append(row)
                split_donors.add(row["donor_id"])
            truth = np.asarray([row["diagnosis"] for row in rows], dtype=np.int64)
            scores = np.asarray([row["score"] for row in rows], dtype=np.float64)
            n_asd, n_control = int((truth == 1).sum()), int((truth == 0).sum())
            valid = support[name]["axis_valid"] and min(n_asd, n_control) >= min_donors_per_class
            details[name] = {"AUROC": float(roc_auc_score(truth, scores)) if valid else None,
                             "AP": float(average_precision_score(truth, scores)) if valid else None,
                             "n_ASD": n_asd, "n_Control": n_control, "donors": len(rows),
                             "ASD_prevalence": float(n_asd / len(rows)) if rows else None,
                             "valid": bool(valid)}
        valid = all(value["valid"] for value in details.values())
        split_metrics[split] = {
            "macro_AUROC": float(np.mean([value["AUROC"] for value in details.values()])) if valid else None,
            "macro_AP": float(np.mean([value["AP"] for value in details.values()])) if valid else None,
            "all_cell_types_valid": bool(valid), "by_cell_type": details,
            "eligible_donors": int(len(np.unique(donor[selected]))), "scored_donors": len(split_donors),
            "eligible_cells": int(selected.sum()),
        }
    metrics = {
        "schema_version": 1, "model": model, "endpoint": "supplemental_clinical_cell_type_only",
        "checkpoint_selection_performed": False, "cell_types": list(type_names),
        "fold_codes": {"train": 2, "validation": 1, "test": 0},
        "min_cells_per_donor_type": min_cells, "min_donors_per_class": min_donors_per_class,
        "train_axis_support": support, "train_donors": int(len(np.unique(donor[train]))),
        "train_cells": int(train.sum()), "excluded_mixed_diagnosis_donors": mixed_names,
        "excluded_other_diagnoses": list(map(str, labels[2:])), "splits": split_metrics,
        "definition": "Pure ASD-vs-Control; donor-balanced train-only ASD-minus-Control axes per cell type; "
                      "donor/type mean dot axis; no axis sign flip; exact three-type macro; no covariate matching",
        "AP_definition": "sklearn.average_precision_score with ASD=1; noninterpolated average precision, not trapezoidal PR-AUC",
        "axis_order": list(type_names),
    }
    return {"metrics": metrics, "donor_scores": pd.DataFrame(records, columns=SCORE_COLUMNS),
            "axes": axes, "cell_types": type_names}


def _weighted_metrics(labels, scores, weights):
    """AUROC and AP for integer donor multiplicities, including exact score ties."""
    labels, scores, weights = np.asarray(labels), np.asarray(scores), np.asarray(weights, dtype=np.float64)
    positive, negative = labels == 1, labels == 0
    p, q = float(weights[positive].sum()), float(weights[negative].sum())
    if p <= 0 or q <= 0:
        return None
    difference = scores[positive, None] - scores[negative][None, :]
    auc = float((weights[positive, None] * weights[negative][None, :] *
                 ((difference > 0) + .5 * (difference == 0))).sum() / (p * q))
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    endpoints = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    total = np.cumsum(weights[order])[endpoints]
    positives = np.cumsum(weights[order] * positive[order])[endpoints]
    precision = np.divide(positives, total, out=np.zeros_like(positives), where=total > 0)
    ap = float(np.sum(np.diff(np.r_[0., positives]) * precision) / p)
    return {"AUROC": auc, "AP": ap}


def paired_donor_bootstrap(scores, *, arms=("v0", "v1"), repetitions=1999, seed=20261203):
    """Paired diagnosis-stratified donor bootstrap, second arm minus first.

    One donor draw is reused for both arms and all three cell types.  Axes and
    checkpoints remain fixed.  Every accepted macro contains all three types;
    draws losing either class in any type are excluded and counted explicitly.
    ``repetitions`` counts accepted draws.  Intervals are percentile 95% donor
    intervals with no multiple-comparison or training-seed correction.
    """
    _require(len(arms) == 2 and len(set(arms)) == 2 and all(isinstance(a, str) and a for a in arms),
             "Exactly two distinct named arms are required")
    reserved = {"split", "metric", "cell_type", "difference", "direction", "ci95_lower", "ci95_upper", "bootstrap_repetitions"}
    _require(not (set(arms) & reserved), "Arm names conflict with output metric fields")
    _require(isinstance(repetitions, int) and not isinstance(repetitions, bool) and repetitions > 0,
             "repetitions must be a positive integer")
    required = set(SCORE_COLUMNS) - {"train_axis_valid"}
    _require(isinstance(scores, pd.DataFrame) and required <= set(scores.columns) and not scores.empty,
             "Nonempty per-donor score table with all required columns is needed")
    _require(set(scores.model) == set(arms), "Score table must contain exactly the two requested arms")
    _require(set(scores.split) <= {name for name, _ in SPLITS}, "Only validation and test scores are supported")
    _require(set(scores.cell_type) == set(CELL_TYPES), "All three fixed HJL cell types must be present")
    _require(scores.donor_id.notna().all() and np.isfinite(scores.score).all(), "Donor IDs and scores must be finite/present")
    _require(scores.diagnosis.isin([0, 1]).all(), "Only pure Control=0 and ASD=1 donors are supported")
    _require(scores.n_cells.ge(1).all(), "Donor cell counts must be positive")
    if "train_axis_valid" in scores:
        _require(scores.train_axis_valid.eq(True).all(), "Every compared cell type needs a valid train axis")
    keys = ["split", "cell_type", "donor_id"]
    _require(not scores.duplicated(["model", *keys]).any(), "Duplicate donor/type scores are not allowed")
    first = scores.loc[scores.model.eq(arms[0])].sort_values(keys).reset_index(drop=True)
    second = scores.loc[scores.model.eq(arms[1])].sort_values(keys).reset_index(drop=True)
    for name in [*keys, "diagnosis", "n_cells"]:
        _require(first[name].equals(second[name]), f"Compared arms have different donor metadata: {name}")
    identities = scores[["split", "donor_id", "diagnosis"]].drop_duplicates()
    _require(not identities.duplicated(["donor_id"]).any(), "Each donor must have one partition and diagnosis")

    rng = np.random.default_rng(seed)
    output, diagnostics = [], {}
    for split, _ in SPLITS:
        selected = scores.loc[scores.split.eq(split)]
        if selected.empty:
            continue
        labels = selected[["donor_id", "diagnosis"]].drop_duplicates().sort_values("donor_id").reset_index(drop=True)
        index = {donor: i for i, donor in enumerate(labels.donor_id)}
        frames = {}
        for arm in arms:
            for kind in CELL_TYPES:
                frame = selected.loc[selected.model.eq(arm) & selected.cell_type.eq(kind)]
                counts = frame.diagnosis.value_counts()
                _require(all(counts.get(label, 0) >= 2 for label in (0, 1)), "Every arm/type needs at least two donors per class")
                frames[arm, kind] = (frame.diagnosis.to_numpy(), frame.score.to_numpy(),
                                    np.asarray([index[d] for d in frame.donor_id]))

        def calculate(weights):
            values = {arm: {"AUROC": {}, "AP": {}} for arm in arms}
            for arm in arms:
                for kind in CELL_TYPES:
                    y, score, ids = frames[arm, kind]
                    value = _weighted_metrics(y, score, weights[ids])
                    if value is None:
                        return None
                    for metric in ("AUROC", "AP"):
                        values[arm][metric][kind] = value[metric]
                for metric in ("AUROC", "AP"):
                    values[arm][metric]["macro"] = float(np.mean(list(values[arm][metric].values())))
            return values

        point = calculate(np.ones(len(labels), dtype=np.int64))
        samples = {(metric, kind): [] for metric in ("AUROC", "AP") for kind in (*CELL_TYPES, "macro")}
        attempts = 0
        while len(samples["AUROC", "macro"]) < repetitions:
            attempts += 1
            _require(attempts <= repetitions * 100, "Too few bootstrap draws retain both diagnoses in all three types")
            weights = np.zeros(len(labels), dtype=np.int64)
            for label in (0, 1):
                ids = np.flatnonzero(labels.diagnosis.to_numpy() == label)
                chosen = rng.choice(ids, size=len(ids), replace=True)
                weights += np.bincount(chosen, minlength=len(labels))
            values = calculate(weights)
            if values is None:
                continue
            for metric, kind in samples:
                samples[metric, kind].append(values[arms[1]][metric][kind] - values[arms[0]][metric][kind])
        for (metric, kind), values in samples.items():
            low, high = np.quantile(values, [.025, .975])
            left, right = (point[arm][metric][kind] for arm in arms)
            output.append({"split": split, "metric": metric, "cell_type": kind,
                           arms[0]: left, arms[1]: right, "difference": right - left,
                           "direction": f"{arms[1]}-minus-{arms[0]}",
                           "ci95_lower": float(low), "ci95_upper": float(high),
                           "bootstrap_repetitions": repetitions})
        diagnostics[split] = {
            "unique_donors": len(labels), "n_ASD": int(labels.diagnosis.eq(1).sum()),
            "n_Control": int(labels.diagnosis.eq(0).sum()), "attempts": attempts,
            "valid_repetitions": repetitions, "skipped_repetitions": attempts - repetitions,
            "seed": int(seed), "arms": list(arms), "direction": f"{arms[1]}-minus-{arms[0]}",
            "sampling_unit": "diagnosis-stratified donor; same draw for both models and all three types",
            "scope": "Fixed fitted models and train axes; percentile intervals; no training-seed or multiple-comparison correction",
            "missing_class_policy": "Reject entire draw if any fixed cell type loses a diagnosis; no changing-type macro",
        }
    return pd.DataFrame(output), diagnostics
