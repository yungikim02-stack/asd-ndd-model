"""Pure train/validation ASD-Control metrics for saved-checkpoint selection.

Among selection entry points, only ``build_selection_cohort`` accepts metadata
containing test rows. It slices to train/validation before reading diagnosis values. Axes are donor balanced,
ASD minus Control, and never flipped. A selection macro requires all three fixed
HJL cell types; AP is supplemental and never breaks AUROC ties.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


CELL_TYPES = ("L2/3 IT", "L4-5 IT", "Pvalb")
TIE_TOLERANCE = 1e-12
SCORE_COLUMNS = ("split", "cell_type", "donor_id", "donor_code", "diagnosis",
                 "score", "n_cells", "train_axis_valid")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _column(metadata, key, *, optional=False):
    if isinstance(metadata, (Mapping, pd.DataFrame)):
        if optional and key not in metadata:
            return None
        return np.asarray(metadata[key])
    if optional and not hasattr(metadata, key):
        return None
    return np.asarray(getattr(metadata, key))


def _type_names(names):
    values = tuple(map(str, names["cell_type"]))
    _require(len(values) == 3 and set(values) == set(CELL_TYPES),
             "Exactly the three fixed HJL cell types are required")
    _require(tuple(names.get("diagnosis", ("Control", "ASD")))[:2] == ("Control", "ASD"),
             "Diagnosis codes must be Control=0 and ASD=1")
    return values


def _integer_codes(values, name):
    # Object arrays allow arbitrary TEST labels without affecting candidate
    # diagnosis validation: this function receives only the candidate slice.
    valid = np.issubdtype(values.dtype, np.integer) or (
        values.dtype == object and all(isinstance(v, (int, np.integer))
                                      and not isinstance(v, (bool, np.bool_)) for v in values))
    _require(valid and not np.issubdtype(values.dtype, np.bool_), f"{name} must be integer codes")
    return values.astype(np.int64, copy=False)


def _donor_names(donors, names):
    vocabulary = names.get("donor")
    if vocabulary is not None and np.issubdtype(donors.dtype, np.integer):
        _require((donors >= 0).all() and (donors < len(vocabulary)).all(),
                 "Donor codes lie outside names['donor']")
        result = np.asarray(vocabulary, dtype=str)[donors]
    else:
        result = donors.astype(str)
    lookup = pd.DataFrame({"donor": donors, "name": result}).drop_duplicates()
    _require(not lookup.name.duplicated().any(), "Distinct donor codes must have distinct donor names")
    return result


def build_selection_cohort(metadata, names):
    """Return original row indices of pure eligible TRAIN and VAL cells.

    Fold codes are train=2, validation=1, test=0. Donor partition integrity uses
    donor/fold metadata, but neither test diagnosis values nor test embeddings
    enter eligibility. A donor with multiple diagnoses among TRAIN/VAL cells is
    excluded in full. Diagnoses other than Control=0 and ASD=1 are excluded.
    """
    _type_names(names)
    columns = {key: _column(metadata, key) for key in ("fold", "donor", "cell_type", "diagnosis")}
    n = len(columns["fold"])
    _require(n > 0 and all(value.shape == (n,) for value in columns.values()),
             "Metadata columns must be aligned nonempty one-dimensional cell arrays")
    fold = _integer_codes(columns["fold"], "fold")
    _require(np.isin(fold, [0, 1, 2]).all(), "Fold codes must be train=2, validation=1, test=0")
    partitions = pd.DataFrame({"donor": columns["donor"], "fold": fold})
    _require(not partitions.groupby("donor").fold.nunique().gt(1).any(),
             "A donor cannot occur in multiple partitions")

    candidate_rows = np.flatnonzero(np.isin(fold, [1, 2]))
    donor = columns["donor"][candidate_rows]
    diagnosis = _integer_codes(columns["diagnosis"][candidate_rows], "TRAIN/VAL diagnosis")
    _require((diagnosis >= 0).all(), "TRAIN/VAL diagnosis codes must be nonnegative")
    cell_type = _integer_codes(columns["cell_type"][candidate_rows], "TRAIN/VAL cell_type")
    _require(np.isin(cell_type, [0, 1, 2]).all(), "Cell-type codes must match the three fixed names")
    donor_names = _donor_names(donor, names)
    identities = pd.DataFrame({"donor": donor, "diagnosis": diagnosis})
    diagnosis_counts = identities.groupby("donor").diagnosis.nunique()
    mixed = diagnosis_counts[diagnosis_counts.gt(1)].index.to_numpy()
    keep = np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed)
    eligible_rows = candidate_rows[keep]
    train_rows = eligible_rows[fold[eligible_rows] == 2]
    validation_rows = eligible_rows[fold[eligible_rows] == 1]
    _require(len(train_rows) > 0 and len(validation_rows) > 0,
             "Eligible TRAIN and VAL cells are required")
    return {
        "train_rows": train_rows, "validation_rows": validation_rows, "eligible_rows": eligible_rows,
        "excluded_mixed_diagnosis_donors": sorted(set(donor_names[np.isin(donor, mixed)])),
        "n_train_cells": int(len(train_rows)), "n_val_cells": int(len(validation_rows)),
        "n_train_donors": int(len(np.unique(columns["donor"][train_rows]))),
        "n_val_donors": int(len(np.unique(columns["donor"][validation_rows]))),
        "test_cells_embedded_or_scored": 0, "test_used_for_checkpoint_selection": False,
    }


def _clinical_inputs(embeddings, metadata, names, fold_code):
    type_names = _type_names(names)
    original = np.asarray(embeddings)
    _require(original.ndim == 2 and original.shape[0] > 0 and original.shape[1] > 0
             and np.issubdtype(original.dtype, np.floating),
             "Embeddings must be a nonempty floating point [cells, dimensions] array")
    # HJL inference produces float32. Keep all donor/class mean arithmetic in
    # that dtype, including when a caller loaded a wider array.
    z = original.astype(np.float32, copy=False)
    _require(np.isfinite(z).all(), "Eligible clinical embeddings must be finite")
    columns = {key: _column(metadata, key) for key in ("donor", "cell_type", "diagnosis")}
    _require(all(value.shape == (len(z),) for value in columns.values()),
             "Clinical metadata must be one-dimensional and aligned with embeddings")
    fold = _column(metadata, "fold", optional=True)
    if fold is not None:
        _require(fold.shape == (len(z),) and (fold == fold_code).all(),
                 f"Aligned metadata must contain only fold={fold_code}")
    columns["cell_type"] = _integer_codes(columns["cell_type"], "cell_type")
    columns["diagnosis"] = _integer_codes(columns["diagnosis"], "diagnosis")
    _require(np.isin(columns["cell_type"], [0, 1, 2]).all(), "Invalid fixed cell-type code")
    _require(np.isin(columns["diagnosis"], [0, 1]).all(), "Only pure Control=0 and ASD=1 cells are eligible")
    identities = pd.DataFrame({"donor": columns["donor"], "diagnosis": columns["diagnosis"]})
    _require(not identities.groupby("donor").diagnosis.nunique().gt(1).any(),
             "Mixed-diagnosis donors must be excluded before fitting/scoring")
    donor_names = _donor_names(columns["donor"], names)
    return z, columns, donor_names, type_names


def _threshold(value, minimum, name):
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= minimum,
             f"{name} must be an integer >= {minimum}")


def fit_train_axes(ztrain, train_metadata, names, *, min_donors_per_class=2):
    """Fit original float32, donor-balanced TRAIN ASD-minus-Control axes.

    Inputs contain only eligible train rows aligned with ``ztrain``. Each donor
    contributes its cell mean equally to the class mean, with no training cell
    count threshold. A missing class, inadequate donor support, or zero contrast
    leaves that type's axis zero and explicitly invalid.
    """
    _threshold(min_donors_per_class, 2, "min_donors_per_class")
    z, metadata, _, type_names = _clinical_inputs(ztrain, train_metadata, names, 2)
    donor, cell_type, diagnosis = (metadata[key] for key in ("donor", "cell_type", "diagnosis"))
    axes = np.zeros((3, z.shape[1]), dtype=np.float32)
    support = {}
    for c, name in enumerate(type_names):
        centers, counts = {}, {}
        for label in (1, 0):
            selected = (cell_type == c) & (diagnosis == label)
            ids = np.unique(donor[selected])
            counts[label] = len(ids)
            if len(ids) >= min_donors_per_class:
                centers[label] = np.mean([z[selected & (donor == d)].mean(axis=0) for d in ids], axis=0)
        if len(centers) == 2:
            contrast = centers[1] - centers[0]
            axes[c] = contrast / (np.linalg.norm(contrast) + 1e-8)
        support[name] = {"n_ASD": int(counts[1]), "n_Control": int(counts[0]),
                         "axis_valid": bool(np.abs(axes[c]).sum() > 0)}
    return {"axes": axes, "cell_types": type_names, "train_axis_support": support,
            "train_cells": int(len(z)), "train_donors": int(len(np.unique(donor))),
            "min_donors_per_class": min_donors_per_class,
            "axis_definition": "float32 donor means; equal donor class means; ASD-minus-Control / (norm + 1e-8)",
            "test_used_for_checkpoint_selection": False}


def _score_partition(embeddings, aligned_metadata, fitted_axes, names, *, split, fold_code,
                     min_cells=10, min_donors_per_class=2):
    _threshold(min_cells, 1, "min_cells")
    _threshold(min_donors_per_class, 2, "min_donors_per_class")
    z, metadata, donor_names, type_names = _clinical_inputs(embeddings, aligned_metadata, names, fold_code)
    if isinstance(fitted_axes, Mapping):
        _require(tuple(fitted_axes.get("cell_types", type_names)) == type_names,
                 "Fitted axis order differs from cell-type names")
        axes = np.asarray(fitted_axes["axes"])
        train_support = fitted_axes.get("train_axis_support", {})
    else:
        axes, train_support = np.asarray(fitted_axes), {}
    _require(axes.shape == (3, z.shape[1]) and np.issubdtype(axes.dtype, np.floating)
             and np.isfinite(axes).all(), "Axes must be finite floating point [3, dimensions]")
    donor, cell_type, diagnosis = (metadata[key] for key in ("donor", "cell_type", "diagnosis"))
    records, details, scored_donors = [], {}, set()
    for c, name in enumerate(type_names):
        axis_valid = bool(np.abs(axes[c]).sum() > 0)
        if name in train_support:
            support = train_support[name]
            axis_valid = (axis_valid and bool(support["axis_valid"])
                          and min(support["n_ASD"], support["n_Control"]) >= min_donors_per_class)
        rows = []
        for d in np.unique(donor):
            mask = (donor == d) & (cell_type == c)
            count = int(mask.sum())
            if count < min_cells:
                continue
            code = int(d) if isinstance(d, (int, np.integer)) else str(d)
            row = {"split": split, "cell_type": name,
                   "donor_id": str(donor_names[np.flatnonzero(mask)[0]]), "donor_code": code,
                   "diagnosis": int(diagnosis[mask][0]), "score": float(z[mask].mean(axis=0) @ axes[c]),
                   "n_cells": count, "train_axis_valid": axis_valid}
            rows.append(row)
            records.append(row)
            scored_donors.add(row["donor_id"])
        truth = np.asarray([row["diagnosis"] for row in rows], dtype=np.int64)
        scores = np.asarray([row["score"] for row in rows], dtype=np.float64)
        n_asd, n_control = int((truth == 1).sum()), int((truth == 0).sum())
        valid = axis_valid and min(n_asd, n_control) >= min_donors_per_class
        details[name] = {
            "AUROC": float(roc_auc_score(truth, scores)) if valid else None,
            "AP": float(average_precision_score(truth, scores)) if valid else None,
            "n_ASD": n_asd, "n_Control": n_control, "donors": len(rows),
            "ASD_prevalence": float(n_asd / len(rows)) if rows else None, "valid": bool(valid),
        }
    valid = all(row["valid"] for row in details.values())
    metrics = {
        "split": split,
        "macro_AUROC": float(np.mean([row["AUROC"] for row in details.values()])) if valid else None,
        "macro_AP": float(np.mean([row["AP"] for row in details.values()])) if valid else None,
        "all_cell_types_valid": bool(valid), "by_cell_type": details,
        "eligible_cells": int(len(z)), "eligible_donors": int(len(np.unique(donor))),
        "scored_donors": len(scored_donors), "min_cells_per_donor_type": min_cells,
        "min_donors_per_class": min_donors_per_class,
        "AP_definition": "sklearn.average_precision_score with ASD=1; noninterpolated average precision, not trapezoidal PR-AUC",
        "test_used_for_checkpoint_selection": False, "axis_sign_flipped": False,
    }
    return {"metrics": metrics, "donor_scores": pd.DataFrame(records, columns=SCORE_COLUMNS),
            "axes": axes, "cell_types": type_names}


def score_validation(zval, validation_metadata, fitted_axes, names, *, min_cells=10, min_donors_per_class=2):
    """Score eligible VAL donor/type means against fixed TRAIN axes.

    ``fitted_axes`` is the result of ``fit_train_axes`` or an exact saved axis
    ndarray in ``names['cell_type']`` order. No axis sign is changed. AUROC and
    sklearn noninterpolated average precision use ASD=1. All three fixed types
    must independently satisfy support rules for either macro to be reported.
    """
    return _score_partition(zval, validation_metadata, fitted_axes, names, split="validation", fold_code=1,
                            min_cells=min_cells, min_donors_per_class=min_donors_per_class)


def score_test(ztest, test_metadata, fitted_axes, names, *, min_cells=10, min_donors_per_class=2):
    """Score pure TEST rows only after checkpoint identities are frozen.

    This separate final-evaluation entry point never fits or flips axes and is
    never called by the selection cohort, validation, or epoch-selection APIs.
    The caller excludes mixed/other TEST diagnoses before supplying these rows.
    """
    return _score_partition(ztest, test_metadata, fitted_axes, names, split="test", fold_code=0,
                            min_cells=min_cells, min_donors_per_class=min_donors_per_class)


def select_epoch(records, *, tolerance=TIE_TOLERANCE):
    """Select maximum validation macro AUROC; every tolerance tie is disclosed.

    Records have integer ``epoch`` and ``validation_macro_AUROC``. A nested
    ``validation`` metrics mapping is also accepted. Missing/invalid fixed-type
    macros cannot win. AP and every test field are deliberately ignored.
    """
    _require(isinstance(tolerance, (int, float)) and not isinstance(tolerance, bool)
             and np.isfinite(tolerance) and tolerance >= 0, "Tie tolerance must be finite and nonnegative")
    rows = records.to_dict("records") if isinstance(records, pd.DataFrame) else list(records)
    _require(bool(rows), "At least one checkpoint record is required")
    seen, candidates, invalid = set(), [], []
    for row in rows:
        epoch = row["epoch"]
        _require(isinstance(epoch, (int, np.integer)) and not isinstance(epoch, (bool, np.bool_))
                 and epoch >= 1, "Epochs must be positive integers")
        epoch = int(epoch)
        _require(epoch not in seen, "Duplicate checkpoint epoch")
        seen.add(epoch)
        _require(row.get("split", "validation") == "validation", "Only validation records can select checkpoints")
        nested = row.get("validation", {})
        _require(nested.get("split", "validation") == "validation", "Only validation metrics can select checkpoints")
        value = row.get("validation_macro_AUROC", nested.get("macro_AUROC"))
        valid = row.get("validation_all_cell_types_valid", nested.get("all_cell_types_valid", True))
        if value is None or not valid:
            invalid.append(epoch)
            continue
        _require(isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)),
                 "Validation macro AUROC must be numeric or None")
        if not np.isfinite(value):
            invalid.append(epoch)
            continue
        _require(0 <= value <= 1, "Validation macro AUROC must lie in [0, 1]")
        candidates.append((epoch, float(value)))
    _require(bool(candidates), "No checkpoint has a valid three-cell-type validation macro AUROC")
    best = max(value for _, value in candidates)
    tied = sorted(epoch for epoch, value in candidates if abs(value - best) <= tolerance)
    selected = tied[0]
    return {
        "selected_epoch": selected, "best_validation_macro_AUROC": best,
        "selected_validation_macro_AUROC": dict(candidates)[selected], "tied_epochs": tied,
        "tie_tolerance": float(tolerance), "tie_policy": "earliest epoch among all AUROC ties within tolerance",
        "criterion": "maximum validation donor macro AUROC over all three fixed HJL cell types",
        "valid_epochs": sorted(epoch for epoch, _ in candidates), "invalid_epochs": sorted(invalid),
        "test_used_for_checkpoint_selection": False, "AP_not_tiebreak": True,
    }
