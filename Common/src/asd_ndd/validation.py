"""Fail early on missing labels, inconsistent donor labels, and invalid counts."""
import numpy as np
import pandas as pd
from scipy import sparse


def validate_obs(
    obs: pd.DataFrame,
    donor_key: str = "donor_id",
    condition_key: str = "condition",
    cell_type_key: str = "cell_type",
) -> dict:
    required = [donor_key, condition_key, cell_type_key]
    if len(set(required)) != 3:
        raise ValueError("Donor, condition, and cell type must use distinct metadata columns.")
    missing = [key for key in required if key not in obs]
    if missing:
        raise ValueError(f"Missing obs columns: {missing}")
    if not obs.index.is_unique:
        raise ValueError("Cell IDs must be unique.")
    for key in required:
        if obs[key].isna().any() or obs[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing/empty values in {key}.")
    labels = set(obs[condition_key].astype(str))
    if len(labels) < 2:
        raise ValueError("At least two condition groups are required for donor-stratified comparison.")
    donor_labels = obs.groupby(donor_key, observed=True)[condition_key].nunique()
    if donor_labels.gt(1).any():
        raise ValueError("At least one donor has inconsistent diagnosis labels.")
    donors = obs[[donor_key, condition_key]].drop_duplicates()
    return {
        "cells": len(obs),
        "donors": len(donors),
        "donors_by_condition": donors[condition_key].astype(str).value_counts().to_dict(),
        "cells_by_condition": obs[condition_key].astype(str).value_counts().to_dict(),
        "cells_by_type": obs[cell_type_key].astype(str).value_counts().to_dict(),
    }


def validate_count_block(matrix) -> None:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Counts contain non-finite or negative values.")
    if not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
        raise ValueError("Counts must be integer-valued; normalized X is not raw counts.")


def make_donor_folds(
    obs: pd.DataFrame,
    n_splits: int = 3,
    seed: int = 20261105,
    donor_key: str = "donor_id",
    condition_key: str = "condition",
    cell_type_key: str = "cell_type",
) -> pd.DataFrame:
    """Stratify donors, then map their folds to cells without cell-level shuffling."""
    from sklearn.model_selection import StratifiedKFold

    validate_obs(obs, donor_key, condition_key, cell_type_key)
    if n_splits < 2:
        raise ValueError("At least two folds are required.")
    donors = obs[[donor_key, condition_key]].drop_duplicates().sort_values(
        donor_key, key=lambda values: values.astype(str)
    ).copy()
    labels = donors[condition_key].astype(str)
    if labels.value_counts().min() < n_splits:
        raise ValueError("Insufficient independent donors per condition for requested folds.")
    donors["fold"] = -1
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(splitter.split(donors, labels)):
        donors.iloc[test_idx, donors.columns.get_loc("fold")] = fold
    return donors.reset_index(drop=True)
