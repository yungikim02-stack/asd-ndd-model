"""Multivariate, equally group-weighted distribution comparisons.

Energy is 2 E||X-Y|| - E||X-X'|| - E||Y-Y'|| (the squared
energy-distance convention). MMD is the biased empirical squared MMD.
Both are empirical-mixture distances, calibrated by GROUP label permutations.
"""
import numpy as np
from scipy.spatial.distance import cdist
from .resampling import (label_assignments, group_contrasts,
                         bootstrap_contrasts, randomization_summary)


def mixture_geometry(z, group_codes):
    z = np.asarray(z, dtype=float)
    codes = np.asarray(group_codes, int)
    n_groups = int(codes.max()) + 1
    groups = [np.flatnonzero(codes == g) for g in range(n_groups)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Group codes must be consecutive and nonempty.")
    means = np.stack([z[g].mean(0) for g in groups])
    second = np.mean([np.square(z[g]).sum(1).mean() for g in groups])
    # One label-free scalar; preserve cell-level magnitudes and all dimensions.
    scale = np.sqrt(max(2 * (second - np.square(means.mean(0)).sum()), 0))
    if scale < 1e-14:
        raise ValueError("Constant representation in this cell type/context.")
    z = (z - means.mean(0)) / scale
    distances = cdist(z, z)
    positive = distances[distances > 1e-14]
    bandwidth = float(np.median(positive)) if len(positive) else 1.0
    kernel = sum(np.exp(-np.square(distances / (bandwidth * width)) / 2)
                 for width in (0.5, 1.0, 2.0)) / 3
    membership = np.zeros((len(z), n_groups))
    for g, positions in enumerate(groups):
        membership[positions, g] = 1 / len(positions)
    energy = membership.T @ distances @ membership
    mmd = membership.T @ kernel @ membership
    return z, groups, energy, mmd, float(scale), bandwidth


def sliced_wasserstein_contrasts(z, groups, contrasts, projections, rng):
    """Exact weighted 1D W1 along fixed random directions, then average.

    CDFs are cached per group, so permutations never rebuild the embeddings.
    No coordinate flattening, histogram approximation or UMAP is used.
    """
    directions = rng.normal(size=(z.shape[1], projections))
    directions /= np.linalg.norm(directions, axis=0)
    projected = z @ directions
    n = len(z)
    membership = np.zeros((n, len(groups)))
    for g, positions in enumerate(groups):
        membership[positions, g] = 1 / len(positions)
    scores = np.zeros(len(contrasts))
    for j in range(projections):
        order = np.argsort(projected[:, j], kind="stable")
        steps = np.diff(projected[order, j])
        cdf = np.cumsum(membership[order], axis=0)[:-1]
        for start in range(0, len(contrasts), 128):
            difference = cdf @ contrasts[start:start + 128].T
            scores[start:start + difference.shape[1]] += steps @ np.abs(difference)
    return scores / projections


def distribution_test(z, group_codes, y, permutations=1000, bootstrap=1000,
                      projections=64, seed=20261109):
    rng = np.random.default_rng(seed)
    z, groups, d, k, scale, bandwidth = mixture_geometry(z, group_codes)
    y = np.asarray(y, int)
    labels, exact = label_assignments(y, permutations, rng)
    contrasts = np.vstack([group_contrasts(y), group_contrasts(labels),
                           bootstrap_contrasts(y, bootstrap, rng)])
    values = {
        "energy": np.maximum(-np.einsum("bi,ij,bj->b", contrasts, d, contrasts), 0),
        "mmd": np.maximum(np.einsum("bi,ij,bj->b", contrasts, k, contrasts), 0),
        "sliced_wasserstein": sliced_wasserstein_contrasts(z, groups, contrasts, projections, rng),
    }
    rows, null_rows = [], []
    for metric, scores in values.items():
        null = scores[1:1 + len(labels)]
        row = {"metric": metric, **randomization_summary(scores[0], null, exact),
               "bootstrap_low": float(np.quantile(scores[1 + len(labels):], .025)),
               "bootstrap_high": float(np.quantile(scores[1 + len(labels):], .975)),
               "pooled_rms_scale": scale, "rbf_median_bandwidth": bandwidth,
               "projections": projections if metric == "sliced_wasserstein" else 0,
               "sampled_cells": len(z), "groups": len(y)}
        rows.append(row)
        null_rows.extend({"metric": metric, "repeat": j, "value": float(value)}
                         for j, value in enumerate(null))
    return rows, null_rows
