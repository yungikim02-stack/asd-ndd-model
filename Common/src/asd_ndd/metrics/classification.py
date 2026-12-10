"""Held-out group classification. A LODO test fold has no individual AUC."""
from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score


def heldout_classification(z, y, group_ids, folds, scheme, seed=20261105):
    y = np.asarray(y, int)
    if scheme == "lodo":
        tests = [np.array([i]) for i in range(len(y))]
    elif scheme == "lpo":
        tests = [np.array([i, j]) for i, j in product(np.flatnonzero(y == 0), np.flatnonzero(y == 1))]
    elif scheme == "shared_3fold":
        tests = [np.flatnonzero(folds == f) for f in sorted(set(folds))]
    else:
        raise ValueError(scheme)
    total, counts = np.zeros(len(y)), np.zeros(len(y))
    predictions, fold_scores = [], []
    for fold, test in enumerate(tests):
        train = np.setdiff1d(np.arange(len(y)), test)
        if len(np.unique(y[train])) != 2:
            raise ValueError("Training groups do not contain both conditions.")
        classifier = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed))
        probability = classifier.fit(z[train], y[train]).predict_proba(z[test])[:, 1]
        total[test] += probability
        counts[test] += 1
        for i, p in zip(test, probability):
            predictions.append({"split": fold, "donor_id": str(group_ids[i]), "label": int(y[i]),
                                "probability": float(p), "train_groups": len(train)})
        if len(np.unique(y[test])) == 2:
            fold_scores.append(float(roc_auc_score(y[test], probability)))
    if (counts == 0).any():
        raise ValueError("A group was never held out.")
    probabilities = total / counts
    pooled_auc = float(roc_auc_score(y, probabilities))
    score = float(np.mean(fold_scores)) if scheme != "lodo" else pooled_auc
    return {"auroc": score, "pooled_oof_auroc": pooled_auc,
            "balanced_accuracy": float(balanced_accuracy_score(y, probabilities >= .5)),
            "splits": len(tests), "groups": len(y),
            "score_aggregation": "pooled_oof" if scheme == "lodo" else "mean_within_split_auc"}, predictions
