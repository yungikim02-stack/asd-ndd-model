"""Sparse, per-library QC with explicit failure and exclusion accounting.

This module does not normalize expression or annotate cell types. Supply one
biological loading library at a time and a boolean mask in its gene order.
"""
from dataclasses import asdict, dataclass
import math
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class QCConfig:
    minimum_genes: int = 500
    minimum_umi: int = 800
    maximum_mito_percent: float = 5.0
    minimum_mito_genes: int = 5
    umi_mad_multiplier: float = 4.0
    mad_consistency_scale: float = 1.4826
    doublet_threshold: float = 0.30
    expected_doublet_rate: float = 0.10
    seed: int = 0
    minimum_cells_per_library: int = 300

    def __post_init__(self):
        for name in ["minimum_genes", "minimum_umi", "minimum_mito_genes", "minimum_cells_per_library"]:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ["maximum_mito_percent", "umi_mad_multiplier", "mad_consistency_scale", "doublet_threshold", "expected_doublet_rate"]:
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.maximum_mito_percent <= 100:
            raise ValueError("maximum_mito_percent must be between zero and 100")
        if self.umi_mad_multiplier < 0 or self.mad_consistency_scale <= 0:
            raise ValueError("MAD multiplier must be nonnegative and consistency scale positive")
        if not 0 <= self.doublet_threshold <= 1 or not 0 < self.expected_doublet_rate < 1:
            raise ValueError("doublet threshold/rate is outside its probability range")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")


@dataclass(frozen=True)
class DoubletScores:
    scores: np.ndarray
    automatic_threshold: Optional[float] = None


@dataclass
class QCResult:
    keep: np.ndarray
    cells: pd.DataFrame
    summary: dict


def scrublet_scores(counts, *, expected_doublet_rate=0.10, seed=0):
    """Lazy dependency; the automatic doublet decision is deliberately ignored."""
    import scrublet as scr
    detector = scr.Scrublet(counts, expected_doublet_rate=expected_doublet_rate, random_state=seed)
    scores, _ = detector.scrub_doublets()
    threshold = getattr(detector, "threshold_", None)
    if threshold is not None:
        threshold = float(threshold)
        if not math.isfinite(threshold):
            threshold = None
    return DoubletScores(np.asarray(scores), threshold)


def run_common_qc(counts, mito_mask, *, library_id="library", config=None,
                  scorer: Optional[Callable] = None):
    """Return all-cell audit, keep mask and JSON-compatible library summary.

    ``scorer`` receives only CSR rows surviving the lower, mitochondrial and
    upper-UMI filters, plus ``expected_doublet_rate`` and ``seed`` keywords. It
    returns a numeric score vector or ``DoubletScores``. Exceptions and invalid
    scores exclude the library explicitly; they never mark unscored cells as
    singlets. Libraries already below the final minimum skip doublet scoring.
    """
    config = QCConfig() if config is None else config
    if not isinstance(config, QCConfig):
        raise TypeError("config must be a QCConfig")
    if not sparse.issparse(counts) or counts.ndim != 2:
        raise TypeError("counts must be a two-dimensional scipy sparse matrix")
    if counts.shape[1] < 1:
        raise ValueError("counts must have at least one gene")
    values = np.asarray(counts.data)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.rint(values)).all():
        raise ValueError("counts must contain finite nonnegative raw integer counts")
    mito_mask = np.asarray(mito_mask)
    if mito_mask.dtype != np.bool_ or mito_mask.shape != (counts.shape[1],):
        raise ValueError("mito_mask must be a boolean vector in the counts gene order")
    matrix = counts.tocsr(copy=False)
    if not matrix.has_canonical_format or (matrix.data == 0).any():
        matrix = matrix.copy()
        matrix.sum_duplicates()
        matrix.eliminate_zeros()
    size = matrix.shape[0]
    n_genes = np.diff(matrix.indptr).astype(np.int64)
    n_umi = np.asarray(matrix.sum(axis=1, dtype=np.float64)).ravel()
    n_mito = int(mito_mask.sum())
    mito_applied = n_mito >= config.minimum_mito_genes
    pct_mito = np.full(size, np.nan, dtype=np.float64)
    if mito_applied:
        mitochondrial_counts = np.asarray(matrix[:, mito_mask].sum(axis=1, dtype=np.float64)).ravel()
        np.divide(100.0 * mitochondrial_counts, n_umi, out=pct_mito, where=n_umi > 0)
    reasons = [[] for _ in range(size)]
    def mark(mask, reason):
        for index in np.flatnonzero(mask):
            reasons[index].append(reason)
    low_genes = n_genes < config.minimum_genes
    low_umi = n_umi < config.minimum_umi
    high_mito = pct_mito > config.maximum_mito_percent if mito_applied else np.zeros(size, dtype=bool)
    mark(low_genes, "low_genes")
    mark(low_umi, "low_umi")
    mark(high_mito, "high_mito")
    basic = ~(low_genes | low_umi | high_mito)
    median = mad = upper = None
    high_umi = np.zeros(size, dtype=bool)
    if basic.any():
        log_counts = np.log10(n_umi[basic])
        median = float(np.median(log_counts))
        mad = float(np.median(np.abs(log_counts - median)))
        upper = median + config.umi_mad_multiplier * config.mad_consistency_scale * mad
        high_umi[basic] = log_counts > upper
    mark(high_umi, "high_umi")
    eligible = basic & ~high_umi
    eligible_indices = np.flatnonzero(eligible)
    scores = np.full(size, np.nan, dtype=np.float64)
    scored = np.zeros(size, dtype=bool)
    doublets = np.zeros(size, dtype=bool)
    keep = np.zeros(size, dtype=bool)
    error = None
    automatic_threshold = None
    if len(eligible_indices) < config.minimum_cells_per_library:
        status = "excluded_insufficient_pre_doublet_cells"
        scrublet_status = "not_run_insufficient_cells"
        mark(np.ones(size, dtype=bool), "library_below_minimum_cells")
    else:
        try:
            result = (scrublet_scores if scorer is None else scorer)(
                matrix[eligible_indices], expected_doublet_rate=config.expected_doublet_rate,
                seed=config.seed)
            if isinstance(result, DoubletScores):
                raw_scores = np.asarray(result.scores, dtype=np.float64)
                automatic_threshold = result.automatic_threshold
                if automatic_threshold is not None:
                    automatic_threshold = float(automatic_threshold)
                    if not math.isfinite(automatic_threshold):
                        automatic_threshold = None
            else:
                raw_scores = np.asarray(result, dtype=np.float64)
            if raw_scores.shape != (len(eligible_indices),):
                raise ValueError("Scrublet returned a score vector with the wrong length")
            if not np.isfinite(raw_scores).all() or ((raw_scores < 0) | (raw_scores > 1)).any():
                raise ValueError("Scrublet returned nonfinite or out-of-range scores")
            scores[eligible_indices] = raw_scores
            scored[eligible_indices] = True
            doublets[eligible_indices] = raw_scores > config.doublet_threshold
            mark(doublets, "doublet")
            survivors = eligible & ~doublets
            scrublet_status = "scored"
            if int(survivors.sum()) < config.minimum_cells_per_library:
                status = "excluded_insufficient_post_doublet_cells"
                mark(np.ones(size, dtype=bool), "library_below_minimum_cells")
            else:
                status = "passed"
                keep = survivors
        except Exception as exc:
            status = "excluded_scrublet_failure"
            scrublet_status = "failed"
            error = f"{type(exc).__name__}: {exc}"
            mark(np.ones(size, dtype=bool), "scrublet_failed")
    audit = pd.DataFrame({"library_row": np.arange(size, dtype=np.int64),
        "n_genes": n_genes, "n_umi": n_umi, "pct_mito": pct_mito,
        "mito_qc_applied": np.full(size, mito_applied, dtype=bool),
        "pass_lower_and_mito": basic, "pass_pre_doublet": eligible,
        "scrublet_scored": scored, "doublet_score": scores, "doublet": doublets,
        "qc_pass": keep, "qc_fail": [";".join(value) for value in reasons]})
    failures = {reason: sum(reason in row for row in reasons) for reason in [
        "low_genes", "low_umi", "high_mito", "high_umi", "doublet",
        "library_below_minimum_cells", "scrublet_failed"]}
    summary = {"library_id": str(library_id), "status": status,
        "criteria": {name: value.item() if isinstance(value, np.generic) else value
                     for name, value in asdict(config).items()},
        "library_eligible": status == "passed", "input_cells": size,
        "input_genes": matrix.shape[1], "input_nnz": int(matrix.nnz),
        "pass_lower_and_mito_cells": int(basic.sum()), "pre_doublet_cells": int(eligible.sum()),
        "scored_cells": int(scored.sum()), "doublet_cells": int(doublets.sum()),
        "kept_cells": int(keep.sum()), "failed_cells": int(size - keep.sum()),
        "mito_genes_present": n_mito, "mito_qc_applied": mito_applied,
        "mito_not_applied_reason": None if mito_applied else "fewer_than_minimum_mito_genes",
        "log10_umi_median": median, "log10_umi_mad": mad, "log10_umi_upper": upper,
        "scrublet_status": scrublet_status, "scrublet_error": error,
        "scrublet_automatic_threshold_unused": automatic_threshold,
        "fixed_doublet_threshold": float(config.doublet_threshold),
        "doublet_rule": "score > threshold; equality is retained",
        "expected_doublet_rate": float(config.expected_doublet_rate), "seed": int(config.seed),
        "minimum_cells_per_library": int(config.minimum_cells_per_library),
        "failure_reason_counts_nonexclusive": failures}
    return QCResult(keep, audit, summary)
