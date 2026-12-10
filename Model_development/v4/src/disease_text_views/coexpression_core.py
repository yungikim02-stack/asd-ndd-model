"""Numerical building blocks for an observed-RNA coexpression graph.

Only caller-supplied training units enter this module.  Diagnosis labels and
patient cell embeddings are deliberately not inputs.  Each donor has total
weight one in nuisance regression and contributes one final expression profile.
The graph is a sparse, positive, mutual-nearest-neighbour association graph;
its edges do not assert physical interaction, regulation or causality.

Candidate bootstraps resample donor profiles *after* the nuisance fit and after
candidate selection.  Their intervals/fractions are conditional stability
summaries, not selection-adjusted confidence intervals or hypothesis tests.
"""
from __future__ import annotations

from numbers import Integral
import warnings

import numpy as np
import pandas as pd


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _matrix(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expression profiles must be a finite nonempty matrix")
    return x


def _category(values):
    return values.map(lambda x: "Unknown" if pd.isna(x) or str(x).strip().lower()
        in ("", "nan", "none", "na", "n/a", "unknown") else str(x).strip())


def _weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    stop = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(values[order[min(int(stop), len(order) - 1)]])


def donor_balanced_residuals(values, units, *, donor_key="donor_id",
        dataset_key="dataset", region_key="coarse_region", age_key="age",
        sex_key="sex", nonlinear_age=True):
    """Regress study×region strata, age/log1p(age) and sex with donor-equal WLS.

    ``values`` is normalized expression [units, genes]. ``units`` must contain
    the matching donor/study/region rows; call separately for each cell type.
    Age is centered/scaled with donor-equal unit weights.  Missing ages, if any,
    are weighted-median imputed with a missingness indicator. Sex is categorical.
    A rank-revealing SVD handles redundant nuisance columns explicitly; no donor
    or diagnosis fixed effect is fitted. Residual units are then equally averaged
    within donor. Returned profiles and regression calculations use float64.
    """
    x = _matrix(values)
    frame = pd.DataFrame(units).reset_index(drop=True).copy()
    if len(frame) != len(x):
        raise ValueError("Unit metadata must match expression rows exactly")
    required = {donor_key, dataset_key, region_key}
    if not required <= set(frame):
        raise ValueError(f"Missing unit columns: {sorted(required - set(frame))}")
    donors = _category(frame[donor_key])
    if donors.eq("Unknown").any():
        raise ValueError("Every coexpression unit requires an actual donor ID")
    donor_ids = sorted(donors.unique().tolist())
    if len(donor_ids) < 3:
        raise ValueError("At least three independent donors are required")
    inverse = pd.Categorical(donors, categories=donor_ids).codes
    counts = np.bincount(inverse, minlength=len(donor_ids))
    weights = 1.0 / counts[inverse]
    study = _category(frame[dataset_key])
    region = _category(frame[region_key])
    # Tuple categories avoid collisions from separators embedded in source IDs.
    strata = list(zip(study.tolist(), region.tolist()))
    levels = sorted(set(strata))
    columns = [np.ones(len(x), dtype=np.float64)]
    names = ["intercept"]
    for level in levels[1:]:
        columns.append(np.array([float(s == level) for s in strata]))
        names.append(f"study_region:{level[0]}::{level[1]}")
    age = pd.to_numeric(frame[age_key], errors="coerce").to_numpy(dtype=np.float64) \
        if age_key in frame else np.full(len(frame), np.nan)
    available = np.isfinite(age)
    age_audit = {"observed_units": int(available.sum()),
                 "missing_units": int((~available).sum()), "included": False}
    if available.any():
        imputed = age.copy()
        median = _weighted_median(age[available], weights[available])
        imputed[~available] = median
        center = float(np.average(imputed, weights=weights))
        scale = float(np.sqrt(np.average((imputed - center) ** 2, weights=weights)))
        age_audit.update(imputation_value=median, center=center, scale=scale,
                         observed_min=float(age[available].min()),
                         observed_max=float(age[available].max()))
        if scale > np.finfo(np.float64).eps * max(1.0, abs(center)) * 64:
            columns.append((imputed - center) / scale)
            names.append("age_centered_scaled")
            age_audit["included"] = True
        if nonlinear_age:
            if (imputed <= -1).any():
                raise ValueError("log1p(age) nuisance term requires ages greater than -1")
            log_age = np.log1p(imputed)
            log_center = float(np.average(log_age, weights=weights))
            log_scale = float(np.sqrt(np.average((log_age - log_center) ** 2,
                                                weights=weights)))
            age_audit.update(log1p_center=log_center, log1p_scale=log_scale,
                             nonlinear_included=False)
            if log_scale > np.finfo(np.float64).eps * max(1.0, abs(log_center)) * 64:
                columns.append((log_age - log_center) / log_scale)
                names.append("log1p_age_centered_scaled")
                age_audit["nonlinear_included"] = True
        if available.any() and not available.all():
            columns.append((~available).astype(float))
            names.append("age_missing")
    sex = _category(frame[sex_key]) if sex_key in frame else pd.Series("Unknown", index=frame.index)
    sex_levels = sorted(sex.unique().tolist())
    for level in sex_levels[1:]:
        columns.append(sex.eq(level).to_numpy(dtype=float))
        names.append(f"sex:{level}")
    design = np.column_stack(columns)
    root_weights = np.sqrt(weights)
    weighted_design = design * root_weights[:, None]
    left, singular_values, right = np.linalg.svd(weighted_design, full_matrices=False)
    tolerance = np.finfo(float).eps * max(weighted_design.shape) * singular_values[0]
    rank = int((singular_values > tolerance).sum())
    if rank >= len(frame):
        raise ValueError("Nuisance design leaves no residual unit degrees of freedom")
    weighted_expression = x * root_weights[:, None]
    coefficients = (right[:rank].T / singular_values[:rank]) @ (
        left[:, :rank].T @ weighted_expression)
    residuals = x - design @ coefficients
    profiles = np.zeros((len(donor_ids), x.shape[1]), dtype=np.float64)
    np.add.at(profiles, inverse, residuals * weights[:, None])
    if not np.isfinite(profiles).all():
        raise ValueError("Nonfinite donor residual profiles")
    summary = {
        "units": len(frame), "donors": len(donor_ids), "genes": x.shape[1],
        "unit_weight_policy": "1 / number of units from the same donor",
        "profile_policy": "one equal-mean residual profile per donor",
        "nuisance_columns": names, "nuisance_rank": rank,
        "nuisance_columns_count": design.shape[1],
        "redundant_nuisance_columns": design.shape[1] - rank,
        "weighted_singular_values": singular_values.tolist(),
        "svd_rank_tolerance": float(tolerance),
        "residual_unit_degrees_of_freedom": len(frame) - rank,
        "residual_donor_profile_rank": int(np.linalg.matrix_rank(profiles)),
        "age": age_audit, "sex_levels": sex_levels,
        "study_region_strata": [{"dataset": a, "region": b,
            "units": int(sum(s == (a, b) for s in strata))} for a, b in levels],
        "diagnosis_covariate_used": False,
        "donor_fixed_effect_used": False,
    }
    return {"profiles": profiles, "donor_ids": donor_ids,
            "unit_weights": weights, "unit_residuals": residuals,
            "design": design, "design_summary": summary}


def _normalized_profiles(profiles):
    x = _matrix(profiles)
    if len(x) < 3:
        raise ValueError("Correlation requires at least three donor profiles")
    centered = x - x.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    raw_scale = np.maximum(np.linalg.norm(x, axis=0), 1.0)
    nonconstant = norms > np.finfo(np.float64).eps * raw_scale * 64
    normalized = np.zeros_like(centered)
    normalized[:, nonconstant] = centered[:, nonconstant] / norms[nonconstant]
    return normalized, nonconstant


def positive_mutual_knn(profiles, *, k=10, min_r=.4, block_size=512, progress=None):
    """Return canonical u<v positive Pearson edges, mutually in top-k lists.

    Neighbours must be nonconstant and have r>=min_r. No self edges enter the
    lists. Exact ties at the top-k boundary are resolved by lower gene index.
    Endpoint indices retain the caller's complete gene order, including isolated
    or constant genes. At most [block_size, genes] correlations are materialized.
    """
    k = _positive_integer(k, "k")
    block_size = _positive_integer(block_size, "block_size")
    if not np.isfinite(min_r) or not 0 < min_r <= 1:
        raise ValueError("min_r must be in (0,1]")
    normalized, nonconstant = _normalized_profiles(profiles)
    genes = normalized.shape[1]
    width = min(k, max(0, genes - 1))
    neighbors = np.full((genes, width), -1, dtype=np.int64)
    for start in range(0, genes, block_size):
        stop = min(start + block_size, genes)
        correlations = np.clip(normalized[:, start:stop].T @ normalized, -1, 1)
        correlations[:, ~nonconstant] = -np.inf
        for local, gene in enumerate(range(start, stop)):
            if not nonconstant[gene] or not width:
                continue
            scores = correlations[local]
            scores[gene] = -np.inf
            eligible = np.flatnonzero(scores >= min_r)
            if len(eligible) > width:
                # Partition only candidate values, then deterministically resolve
                # ties at the kth boundary, including tied candidates outside it.
                values = scores[eligible]
                cutoff = np.partition(values, len(values) - width)[len(values) - width]
                above = eligible[values > cutoff]
                tied = eligible[values == cutoff]
                eligible = np.concatenate((above, tied[:width - len(above)]))
            order = np.lexsort((eligible, -scores[eligible]))
            neighbors[gene, :len(eligible)] = eligible[order]
        if progress is not None:
            progress({"stage": "coexpression_candidate_blocks", "genes_processed": stop,
                      "genes_total": genes})
    if width:
        source = np.repeat(np.arange(genes), width)
        target = neighbors.ravel()
        present = target >= 0
        all_keys = np.sort(source[present] * genes + target[present])
        canonical = present & (source < target)
        source, target = source[canonical], target[canonical]
        reverse = target * genes + source
        positions = np.searchsorted(all_keys, reverse)
        mutual = positions < len(all_keys)
        if len(all_keys):
            mutual &= all_keys[np.minimum(positions, len(all_keys) - 1)] == reverse
        source, target = source[mutual], target[mutual]
        order = np.argsort(source * genes + target, kind="stable")
        source, target = source[order], target[order]
    else:
        source = target = np.empty(0, dtype=np.int64)
    edges = np.stack((source, target))
    correlation = np.einsum("ij,ij->j", normalized[:, source], normalized[:, target])
    correlation = np.clip(correlation, -1, 1)
    return {"edge_index": edges, "correlation": correlation,
            "nonconstant_genes": nonconstant, "topk_indices": neighbors}


def bootstrap_edge_stability(profiles, edge_index, *, replicates=100, seed=20261202,
        correlation_threshold=.3, min_fraction=.8, min_lower=0.,
        min_valid_fraction=.95, batch_edges=16384, donor_counts=None, progress=None):
    """Evaluate fixed candidate edges with equally sampled donor profiles.

    Counts represent ordinary bootstrap draws of D donors with replacement.
    Optional precomputed ``donor_counts[B,D]`` supports reproducible audits.
    The support denominator is *all* draws, including degenerate draws as failed
    support. q05/q50/q95 use only finite correlations; ``keep`` also requires the
    configured minimum finite-draw fraction. No p-values or FDR are computed.
    """
    replicates = _positive_integer(replicates, "replicates")
    batch_edges = _positive_integer(batch_edges, "batch_edges")
    for value, name in ((correlation_threshold, "correlation_threshold"),
                        (min_lower, "min_lower")):
        if not np.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f"{name} must be finite and in [-1,1]")
    if not (0 <= min_fraction <= 1 and 0 <= min_valid_fraction <= 1):
        raise ValueError("Bootstrap fraction cutoffs must be in [0,1]")
    x, nonconstant = _normalized_profiles(profiles)
    edges = np.asarray(edge_index)
    if (edges.ndim != 2 or edges.shape[0] != 2
            or not np.issubdtype(edges.dtype, np.integer)):
        raise ValueError("edge_index must be an integer [2,edges] matrix")
    if edges.size and ((edges < 0).any() or (edges >= x.shape[1]).any()
                       or (edges[0] == edges[1]).any()):
        raise ValueError("Candidate edges have invalid or self endpoints")
    if edges.size and not nonconstant[edges].all():
        raise ValueError("Candidate edges cannot use constant donor profiles")
    donors = len(x)
    if donor_counts is None:
        rng = np.random.default_rng(seed)
        sampled = rng.integers(donors, size=(replicates, donors))
        counts = np.zeros((replicates, donors), dtype=np.int64)
        np.add.at(counts, (np.repeat(np.arange(replicates), donors), sampled.ravel()), 1)
    else:
        counts = np.asarray(donor_counts)
        if (counts.shape != (replicates, donors)
                or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any() or not (counts.sum(1) == donors).all()):
            raise ValueError("donor_counts must contain integer bootstrap multiplicities summing to D")
        counts = counts.astype(np.int64, copy=True)
    weights = counts.astype(np.float64)
    total = weights.sum(1)[:, None]
    size = edges.shape[1]
    support = np.empty(size, dtype=np.float64)
    valid_fraction = np.empty(size, dtype=np.float64)
    quantiles = np.full((3, size), np.nan, dtype=np.float64)
    point = np.empty(size, dtype=np.float64)
    for start in range(0, size, batch_edges):
        stop = min(start + batch_edges, size)
        left = x[:, edges[0, start:stop]]
        right = x[:, edges[1, start:stop]]
        sum_left, sum_right = weights @ left, weights @ right
        square_left = weights @ (left * left) - sum_left ** 2 / total
        square_right = weights @ (right * right) - sum_right ** 2 / total
        numerator = weights @ (left * right) - sum_left * sum_right / total
        valid = (square_left > 1e-12) & (square_right > 1e-12)
        denominator = np.sqrt(np.maximum(square_left, 0) * np.maximum(square_right, 0))
        correlation = np.full(numerator.shape, np.nan)
        np.divide(numerator, denominator, out=correlation, where=valid)
        np.clip(correlation, -1, 1, out=correlation)
        valid &= np.isfinite(correlation)
        support[start:stop] = (valid & (correlation >= correlation_threshold)).mean(0)
        valid_fraction[start:stop] = valid.mean(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            quantiles[:, start:stop] = np.nanquantile(correlation, [.05, .5, .95], axis=0)
        point[start:stop] = np.einsum("ij,ij->j", left, right)
        if progress is not None:
            progress({"stage": "coexpression_candidate_bootstrap", "edges_processed": stop,
                      "edges_total": size, "replicates": replicates})
    keep = ((support >= min_fraction) & (quantiles[0] > min_lower)
            & (valid_fraction >= min_valid_fraction))
    return {"support_fraction": support, "valid_fraction": valid_fraction,
            "q05": quantiles[0], "q50": quantiles[1], "q95": quantiles[2],
            "correlation": np.clip(point, -1, 1), "keep": keep,
            "donor_counts": counts,
            "interpretation": "conditional donor stability after nuisance fit and candidate selection; not confidence intervals or p-values"}


__all__ = ["donor_balanced_residuals", "positive_mutual_knn", "bootstrap_edge_stability"]
