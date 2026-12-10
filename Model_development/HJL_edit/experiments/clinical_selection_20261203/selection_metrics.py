"""Train-only donor axes and validation AUROC for checkpoint selection.

This reproduces HJL v0's existing clinical metric without importing its training
modules.  Fold codes are train=2, validation=1, and test=0.  Test embeddings and
diagnoses are never used to construct axes, filter eligible donors, or score a
checkpoint.  No random numbers are drawn and the supplied arrays are not changed.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _donor_name(data, donor):
    names = data.names.get("donor")
    if names is not None and isinstance(donor, (int, np.integer)):
        return str(names[int(donor)])
    return str(donor)


def _selection_masks(donor, diagnosis, fold):
    candidate = np.isin(fold, [1, 2])
    mixed = [d for d in np.unique(donor[candidate])
             if len(np.unique(diagnosis[candidate & (donor == d)])) > 1]
    eligible = candidate & np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed)
    return mixed, eligible, eligible & (fold == 2), eligible & (fold == 1)


def _fit_train_axes(z, cell_type, donor, diagnosis, train, type_names):
    axes = np.zeros((len(type_names), z.shape[1]), dtype=np.float32)
    axis_support = {}
    for c, name in enumerate(type_names):
        centers = {}
        counts = {}
        for dx in (1, 0):
            mask = train & (cell_type == c) & (diagnosis == dx)
            donors = np.unique(donor[mask])
            counts[dx] = len(donors)
            if len(donors) >= 2:
                centers[dx] = np.mean([z[mask & (donor == d)].mean(axis=0) for d in donors], axis=0)
        if len(centers) == 2:
            vector = centers[1] - centers[0]
            axes[c] = vector / (np.linalg.norm(vector) + 1e-8)
        axis_support[str(name)] = {"n_asd": int(counts[1]), "n_ctrl": int(counts[0])}
    return axes, axis_support


def _score_fold(z, cell_type, donor, diagnosis, rows, axes, names, min_cells):
    details = {}
    donor_scores = {}
    for c, name in enumerate(names):
        scores = []
        labels = []
        records = []
        for d in np.unique(donor[rows]):
            selected = rows[(donor[rows] == d) & (cell_type[rows] == c)]
            if len(selected) < min_cells:
                continue
            label = int(diagnosis[selected[0]])
            score = float(z[selected].mean(axis=0) @ axes[c])
            scores.append(score)
            labels.append(label)
            records.append({"donor_code": int(d) if isinstance(d, (int, np.integer)) else str(d),
                            "diagnosis": label, "score": score, "cells": int(len(selected))})
        labels = np.asarray(labels, dtype=np.int64)
        n_asd = int(np.sum(labels == 1))
        n_ctrl = int(np.sum(labels == 0))
        valid = n_asd >= 2 and n_ctrl >= 2 and bool(np.abs(axes[c]).sum() > 0)
        auc = float(roc_auc_score(labels, scores)) if valid else None
        details[str(name)] = {"auroc": auc, "n_asd": n_asd, "n_ctrl": n_ctrl}
        donor_scores[str(name)] = records
    available = [row["auroc"] for row in details.values() if row["auroc"] is not None]
    macro = float(np.mean(available)) if available else None
    return macro, details, donor_scores


def compute_clinical_selection_metrics(embeddings, data, fold):
    """Return validation donor AUROC plus explicitly in-sample train diagnostics.

    ``data`` supplies ``cell_type``, ``donor``, ``diagnosis``, and ``names``.
    Diagnoses are Control=0, ASD=1; other diagnoses are excluded.  Donors with
    mixed diagnoses in train/validation are excluded before either stage.

    Every train donor contributes equally to its diagnosis centroid within a
    cell type, irrespective of cell count.  Axes require two train donors per
    diagnosis.  Scoring requires at least ten cells for a donor/cell-type pair
    and at least two scoring donors per diagnosis.  These are the existing HJL
    rules.  ``clinical_macro`` follows the original mean over valid types;
    ``all_cell_types_valid`` allows the caller to enforce a fixed-type selection
    policy rather than silently selecting from fewer types.
    """
    z = np.asarray(embeddings)
    fold = np.asarray(fold)
    cell_type = np.asarray(data.cell_type)
    donor = np.asarray(data.donor)
    diagnosis = np.asarray(data.diagnosis)
    n = len(fold)
    if z.ndim != 2 or z.shape[0] != n or z.shape[1] == 0:
        raise ValueError("embeddings must have shape (number of cells, nonzero dimension)")
    if any(array.shape != (n,) for array in (fold, cell_type, donor, diagnosis)):
        raise ValueError("fold, cell_type, donor, and diagnosis must be one-dimensional cell arrays")
    type_names = tuple(data.names["cell_type"])
    if not type_names or len(set(type_names)) != len(type_names):
        raise ValueError("cell-type names must be nonempty and unique")

    # Deliberately avoid inspecting test diagnoses, including for mixed-donor
    # filtering: changing any test label must not change checkpoint selection.
    mixed, eligible, train, validation = _selection_masks(donor, diagnosis, fold)
    if not train.any() or not validation.any():
        raise ValueError("Clinical selection requires eligible train and validation cells")
    if not np.isfinite(z[eligible]).all():
        raise ValueError("Eligible train/validation embeddings must be finite")
    if ((cell_type[eligible] < 0) | (cell_type[eligible] >= len(type_names))).any():
        raise ValueError("Eligible cell-type codes do not match cell-type names")

    axes, axis_support = _fit_train_axes(z, cell_type, donor, diagnosis, train, type_names)

    val_macro, val_details, val_scores = _score_fold(
        z, cell_type, donor, diagnosis, np.flatnonzero(validation), axes, type_names, 10)
    train_macro, train_details, _ = _score_fold(
        z, cell_type, donor, diagnosis, np.flatnonzero(train), axes, type_names, 10)
    return {
        "clinical_macro": val_macro,
        "clinical_by_celltype": {name: row["auroc"] for name, row in val_details.items()},
        "clinical_donor_counts_by_celltype": val_details,
        "clinical_donor_scores_by_celltype": val_scores,
        "all_cell_types_valid": all(row["auroc"] is not None for row in val_details.values()),
        "train_clinical_macro": train_macro,
        "train_clinical_by_celltype": {name: row["auroc"] for name, row in train_details.items()},
        "train_clinical_donor_counts_by_celltype": train_details,
        "train_metric_is_resubstitution": True,
        "train_axis_support_by_celltype": axis_support,
        "n_train_donors": int(len(np.unique(donor[train]))),
        "n_val_donors": int(len(np.unique(donor[validation]))),
        "n_train_cells": int(train.sum()),
        "n_val_cells": int(validation.sum()),
        "excluded_mixed_diagnosis_donors": [_donor_name(data, d) for d in mixed],
        "test_cells_embedded_or_scored": 0,
        "evaluation_set": "validation_donors_for_checkpoint_selection",
        "definition": (
            "ASD-vs-Control donor AUROC; unmasked train/validation cells; donor-balanced "
            "train-only ASD-minus-Control axes per cell type; >=2 train donors/class; "
            "scored donor/type means require >=10 cells and >=2 donors/class; "
            "mixed-diagnosis donors and other diagnoses excluded; no axis sign flip; "
            "test embeddings and diagnoses unused; train AUROC is in-sample diagnostic only"
        ),
    }


def compute_final_donor_metrics(embeddings, data, fold):
    """Evaluate fixed checkpoints on train, validation, and then test donors.

    This is intentionally separate from the checkpoint-selection function.
    Call it only after the chosen checkpoint identities have been fixed.  Test
    labels enter test eligibility/scoring here; axes remain train-only, with
    exactly the same orientation and donor balancing used during selection.
    """
    selection = compute_clinical_selection_metrics(embeddings, data, fold)
    z = np.asarray(embeddings)
    fold = np.asarray(fold)
    cell_type = np.asarray(data.cell_type)
    donor = np.asarray(data.donor)
    diagnosis = np.asarray(data.diagnosis)
    names = tuple(data.names["cell_type"])
    _, _, train, _ = _selection_masks(donor, diagnosis, fold)
    axes, support = _fit_train_axes(z, cell_type, donor, diagnosis, train, names)

    test_candidate = fold == 0
    mixed_test = [d for d in np.unique(donor[test_candidate])
                  if len(np.unique(diagnosis[test_candidate & (donor == d)])) > 1]
    test = test_candidate & np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed_test)
    if not np.isfinite(z[test]).all():
        raise ValueError("Eligible test embeddings must be finite for final evaluation")
    if ((cell_type[test] < 0) | (cell_type[test] >= len(names))).any():
        raise ValueError("Eligible test cell-type codes do not match cell-type names")
    test_macro, test_details, test_scores = _score_fold(
        z, cell_type, donor, diagnosis, np.flatnonzero(test), axes, names, 10)

    def from_selection(*, is_train=False):
        stem = "train_" if is_train else ""
        counts = selection[stem + "clinical_donor_counts_by_celltype"]
        out = {
            "clinical_macro": selection[stem + "clinical_macro"],
            "clinical_by_celltype": selection[stem + "clinical_by_celltype"],
            "clinical_donor_counts_by_celltype": counts,
            "all_cell_types_valid": all(v["auroc"] is not None for v in counts.values()),
            "n_donors": selection["n_train_donors" if is_train else "n_val_donors"],
            "n_cells": selection["n_train_cells" if is_train else "n_val_cells"],
            "is_resubstitution": is_train,
        }
        if not is_train:
            out["clinical_donor_scores_by_celltype"] = selection["clinical_donor_scores_by_celltype"]
        return out

    return {
        "train": from_selection(is_train=True),
        "validation": from_selection(),
        "test": {
            "clinical_macro": test_macro,
            "clinical_by_celltype": {name: row["auroc"] for name, row in test_details.items()},
            "clinical_donor_counts_by_celltype": test_details,
            "clinical_donor_scores_by_celltype": test_scores,
            "all_cell_types_valid": all(row["auroc"] is not None for row in test_details.values()),
            "n_donors": int(len(np.unique(donor[test]))),
            "n_cells": int(test.sum()),
            "is_resubstitution": False,
            "excluded_mixed_diagnosis_donors": [_donor_name(data, d) for d in mixed_test],
        },
        "train_axis_support_by_celltype": support,
        "excluded_train_validation_mixed_diagnosis_donors": selection["excluded_mixed_diagnosis_donors"],
        "test_used_for_checkpoint_selection": False,
        "definition": "Fixed-checkpoint evaluation; train-only donor-balanced axes; no test-based axis fitting or sign changes",
    }
