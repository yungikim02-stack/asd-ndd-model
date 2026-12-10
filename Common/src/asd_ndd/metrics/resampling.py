"""Group-level randomization, without treating cells as independent samples."""
from itertools import combinations
from math import comb
import numpy as np


def label_assignments(y, repeats, rng):
    y = np.asarray(y, int)
    n, positive = len(y), int(y.sum())
    exact = comb(n, positive) <= repeats
    if exact:
        labels = np.zeros((comb(n, positive), n), dtype=int)
        for i, positions in enumerate(combinations(range(n), positive)):
            labels[i, list(positions)] = 1
    else:
        labels = np.asarray([rng.permutation(y) for _ in range(repeats)])
    return labels, exact


def group_contrasts(labels):
    labels = np.atleast_2d(labels).astype(float)
    return (labels / labels.sum(1, keepdims=True)
            - (1 - labels) / (1 - labels).sum(1, keepdims=True))


def bootstrap_contrasts(y, repeats, rng):
    y = np.asarray(y)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    contrasts = np.zeros((repeats, len(y)))
    for i in range(repeats):
        contrasts[i] += np.bincount(rng.choice(positive, len(positive)), minlength=len(y)) / len(positive)
        contrasts[i] -= np.bincount(rng.choice(negative, len(negative)), minlength=len(y)) / len(negative)
    return contrasts


def randomization_summary(observed, null, exact):
    # Numerical ties must include complementary labels in symmetric tests.
    threshold = observed - max(1e-12, abs(observed) * 1e-10)
    tail = int(np.count_nonzero(np.asarray(null) >= threshold))
    p = tail / len(null) if exact else (1 + tail) / (len(null) + 1)
    sd = float(np.std(null, ddof=1))
    return {"observed": float(observed), "null_mean": float(np.mean(null)),
            "null_sd": sd, "null_z": (observed - np.mean(null)) / sd if sd > 1e-15 else np.nan,
            "p": p, "permutations": len(null), "exact": exact}
