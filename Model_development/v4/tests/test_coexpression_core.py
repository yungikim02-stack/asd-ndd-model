"""Scientific invariants for RNA coexpression; synthetic donors, CPU only."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "src"))

from disease_text_views.coexpression_core import (
    bootstrap_edge_stability, donor_balanced_residuals, positive_mutual_knn,
)


def metadata(donors=24):
    rows = []
    for donor in range(donors):
        for region in ("PFC", "ACC"):
            rows.append(dict(donor_id=f"D{donor:02d}",
                dataset="study_A" if donor % 2 else "study_B",
                coarse_region=region, age=2 + donor ** 1.1,
                sex="F" if donor % 3 else "M"))
    return pd.DataFrame(rows)


def full_reference(profiles, k, min_r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        correlation = np.corrcoef(profiles.T)
    correlation[~np.isfinite(correlation)] = -np.inf
    np.fill_diagonal(correlation, -np.inf)
    neighbors = []
    for row in correlation:
        candidates = np.flatnonzero(row >= min_r)
        neighbors.append(candidates[np.lexsort((candidates, -row[candidates]))][:k])
    edges = []
    scores = []
    for source, targets in enumerate(neighbors):
        for target in targets:
            if source < target and source in neighbors[target]:
                edges.append((source, target))
                scores.append(correlation[source, target])
    order = sorted(range(len(edges)), key=lambda i: edges[i])
    return np.asarray([edges[i] for i in order], dtype=np.int64).reshape(-1, 2).T, np.asarray(scores)[order]


class DonorResidualTests(unittest.TestCase):
    def test_study_region_age_logage_and_sex_nuisance_are_removed(self):
        frame = metadata()
        rng = np.random.default_rng(30)
        source = frame.dataset.eq("study_A").to_numpy(dtype=float)
        region = frame.coarse_region.eq("PFC").to_numpy(dtype=float)
        sex = frame.sex.eq("M").to_numpy(dtype=float)
        nuisance = 20 * source + 3 * region + 2 * source * region \
            + .7 * frame.age.to_numpy() + 8 * np.log1p(frame.age.to_numpy()) + 4 * sex
        expression = np.column_stack((nuisance, nuisance + rng.normal(size=len(frame))))
        result = donor_balanced_residuals(expression, frame)
        self.assertLess(np.max(np.abs(result["unit_residuals"][:, 0])), 1e-10)
        self.assertGreater(np.std(result["profiles"][:, 1]), .2)
        normal_equations = result["design"].T @ (
            result["unit_weights"][:, None] * result["unit_residuals"])
        np.testing.assert_allclose(normal_equations, 0, atol=1e-10)
        audit = result["design_summary"]
        self.assertIn("log1p_age_centered_scaled", audit["nuisance_columns"])
        self.assertEqual(len(audit["study_region_strata"]), 4)
        self.assertFalse(audit["donor_fixed_effect_used"])
        self.assertFalse(audit["diagnosis_covariate_used"])

    def test_duplicating_a_donors_complete_unit_set_does_not_add_weight(self):
        frame = metadata()
        values = np.random.default_rng(11).normal(size=(len(frame), 5))
        baseline = donor_balanced_residuals(values, frame)
        selected = np.flatnonzero(frame.donor_id.eq("D00"))
        repeated = np.concatenate((np.arange(len(frame)), np.tile(selected, 9)))
        doubled = donor_balanced_residuals(values[repeated], frame.iloc[repeated])
        self.assertEqual(doubled["donor_ids"], baseline["donor_ids"])
        np.testing.assert_allclose(doubled["profiles"], baseline["profiles"], atol=2e-14)
        weighted = pd.Series(doubled["unit_weights"]).groupby(
            frame.iloc[repeated].donor_id.reset_index(drop=True)).sum()
        np.testing.assert_allclose(weighted, 1)
        self.assertEqual(len(doubled["profiles"]), 24)
        self.assertEqual(doubled["design_summary"]["donors"], 24)

    def test_diagnosis_metadata_never_enters_nuisance_fit(self):
        frame = metadata()
        frame["diagnosis"] = "Control"
        values = np.random.default_rng(19).normal(size=(len(frame), 4))
        first = donor_balanced_residuals(values, frame)
        frame["diagnosis"] = np.where(np.arange(len(frame)) % 3, "ASD", "Dup15q")
        second = donor_balanced_residuals(values, frame)
        np.testing.assert_array_equal(first["profiles"], second["profiles"])
        self.assertEqual(first["design_summary"], second["design_summary"])

    def test_redundant_covariates_are_rank_audited_and_missing_age_is_explicit(self):
        frame = metadata()
        frame["sex"] = frame.dataset
        frame.loc[0, "age"] = np.nan
        result = donor_balanced_residuals(np.random.default_rng(9).normal(size=(len(frame), 3)), frame)
        audit = result["design_summary"]
        self.assertGreaterEqual(audit["redundant_nuisance_columns"], 1)
        self.assertEqual(audit["age"]["missing_units"], 1)
        self.assertIn("age_missing", audit["nuisance_columns"])
        self.assertTrue(np.isfinite(result["profiles"]).all())

    def test_invalid_units_and_underidentified_design_are_rejected(self):
        frame = metadata()
        values = np.ones((len(frame), 2))
        with self.assertRaises(ValueError):donor_balanced_residuals(values[:-1], frame)
        with self.assertRaises(ValueError):donor_balanced_residuals(values, frame.drop(columns="dataset"))
        bad = frame.copy();bad.loc[0, "donor_id"] = ""
        with self.assertRaises(ValueError):donor_balanced_residuals(values, bad)
        tiny = frame.iloc[:4]
        with self.assertRaises(ValueError):donor_balanced_residuals(values[:4], tiny)
        saturated = metadata(4).iloc[::2].reset_index(drop=True)
        saturated["dataset"] = saturated.donor_id
        with self.assertRaises(ValueError):donor_balanced_residuals(np.ones((4, 2)), saturated)


class PositiveMutualGraphTests(unittest.TestCase):
    def test_blockwise_graph_matches_independent_dense_pearson_reference(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(30, 11))
        x[:, 1] = x[:, 0] + .3 * rng.normal(size=len(x))
        x[:, 5] = x[:, 4] + .3 * rng.normal(size=len(x))
        x[:, 8] = -x[:, 0]
        x[:, 10] = 1
        expected_edges, expected_score = full_reference(x, 3, .25)
        for block in (1, 4, 100):
            result = positive_mutual_knn(x, k=3, min_r=.25, block_size=block)
            np.testing.assert_array_equal(result["edge_index"], expected_edges)
            np.testing.assert_allclose(result["correlation"], expected_score, atol=5e-15)
            self.assertFalse(result["nonconstant_genes"][10])
            self.assertTrue((result["edge_index"][0] < result["edge_index"][1]).all())
            self.assertFalse(np.isin(10, result["edge_index"]))
            degree = np.bincount(result["edge_index"].ravel(), minlength=11)
            self.assertTrue((degree <= 3).all())

    def test_exact_ties_choose_lower_gene_id_deterministically(self):
        values = np.tile(np.arange(10, dtype=float)[:, None], (1, 4))
        for block in (1, 2, 9):
            result = positive_mutual_knn(values, k=1, min_r=.4, block_size=block)
            np.testing.assert_array_equal(result["edge_index"], [[0], [1]])
            np.testing.assert_array_equal(result["topk_indices"], [[1], [0], [0], [0]])

    def test_negative_correlations_and_constant_nodes_are_not_positive_edges(self):
        values = np.column_stack((np.arange(20), -np.arange(20), np.ones(20)))
        result = positive_mutual_knn(values, k=2, min_r=.1, block_size=2)
        self.assertEqual(result["edge_index"].shape, (2, 0))
        np.testing.assert_array_equal(result["nonconstant_genes"], [True, True, False])
        all_constant = positive_mutual_knn(np.ones((5, 4)), k=10)
        self.assertEqual(all_constant["edge_index"].shape, (2, 0))

    def test_invalid_knn_and_profiles_are_rejected(self):
        x = np.random.default_rng(2).normal(size=(8, 4))
        for kwargs in ({"k": 0}, {"k": True}, {"min_r": 0}, {"block_size": 0}):
            with self.assertRaises(ValueError):positive_mutual_knn(x, **kwargs)
        with self.assertRaises(ValueError):positive_mutual_knn(x[:2])
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):positive_mutual_knn(x)


class DonorBootstrapTests(unittest.TestCase):
    def test_weighted_counts_exactly_match_explicit_resampled_pearson(self):
        rng = np.random.default_rng(39)
        x = rng.normal(size=(9, 5))
        x[:, 1] = .8 * x[:, 0] + .3 * rng.normal(size=len(x))
        edges = np.array([[0, 0, 2, 3], [1, 2, 4, 4]])
        result = bootstrap_edge_stability(x, edges, replicates=79, seed=17,
            correlation_threshold=.3, batch_edges=2)
        explicit = []
        for counts in result["donor_counts"]:
            rows = np.repeat(np.arange(len(x)), counts)
            correlation = np.corrcoef(x[rows].T)
            explicit.append(correlation[edges[0], edges[1]])
        explicit = np.asarray(explicit)
        np.testing.assert_allclose(result["q05"], np.quantile(explicit, .05, axis=0), atol=3e-15)
        np.testing.assert_allclose(result["q50"], np.quantile(explicit, .5, axis=0), atol=3e-15)
        np.testing.assert_allclose(result["q95"], np.quantile(explicit, .95, axis=0), atol=3e-15)
        np.testing.assert_allclose(result["support_fraction"], (explicit >= .3).mean(0))
        np.testing.assert_allclose(result["correlation"], np.corrcoef(x.T)[edges[0], edges[1]])
        self.assertTrue((result["valid_fraction"] == 1).all())

    def test_seed_and_edge_chunk_do_not_change_donor_draws_or_stability(self):
        x = np.random.default_rng(49).normal(size=(17, 7))
        edges = np.array([[0, 1, 2], [1, 3, 5]])
        a = bootstrap_edge_stability(x, edges, replicates=30, seed=2, batch_edges=1)
        b = bootstrap_edge_stability(x, edges, replicates=30, seed=2, batch_edges=30)
        for key in ("donor_counts", "support_fraction", "valid_fraction", "keep"):
            np.testing.assert_array_equal(a[key], b[key])
        for key in ("q05", "q50", "q95"):
            np.testing.assert_allclose(a[key], b[key], atol=2e-15)
        c = bootstrap_edge_stability(x, edges, replicates=30, seed=3)
        self.assertFalse(np.array_equal(a["donor_counts"], c["donor_counts"]))

    def test_degenerate_resamples_fail_support_and_valid_fraction_gate(self):
        x = np.tile([0., 0., 0., 1., 1., 1.], (2, 1)).T
        counts = np.array([[6, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])
        result = bootstrap_edge_stability(x, np.array([[0], [1]]), replicates=2,
            donor_counts=counts, min_fraction=.5, min_valid_fraction=.95)
        np.testing.assert_allclose(result["q05"], 1)
        np.testing.assert_allclose(result["support_fraction"], .5)
        np.testing.assert_allclose(result["valid_fraction"], .5)
        self.assertFalse(result["keep"][0])
        self.assertIn("not confidence intervals or p-values", result["interpretation"])

    def test_invalid_bootstrap_edges_counts_and_thresholds_are_rejected(self):
        x = np.random.default_rng(25).normal(size=(6, 4))
        for edge in (np.array([[0.], [1.]]), np.array([[0], [0]]), np.array([[0], [4]])):
            with self.assertRaises(ValueError):bootstrap_edge_stability(x, edge)
        edges = np.array([[0], [1]])
        for kwargs in ({"replicates": 0}, {"min_fraction": 1.1},
                       {"min_valid_fraction": -.1}, {"batch_edges": 0},
                       {"donor_counts": np.ones((100, 6))}):
            with self.assertRaises(ValueError):bootstrap_edge_stability(x, edges, **kwargs)


if __name__ == "__main__":
    unittest.main()
