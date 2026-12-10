"""Independent numerical checks for the matched-control KD50 comparison."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from kd_evaluation import (fraction_down, matched_pairs, select_cells,
                           common_panel, paired_bootstrap, fixed_batch_encode,
                           audit_baseline_cache, evaluation_gpu_settings,
                           query_evaluation_gpu, memory_metrics, _conditions)


class FractionDownTests(unittest.TestCase):
    def test_kd50_in_linear_expression_space_and_nonmutation(self):
        linear = torch.tensor([[0., 2., 8.], [3., 6., 0.]], dtype=torch.float32)
        original = linear.log1p()
        before = original.clone()
        perturbed = fraction_down(original, 1, fraction=.5)
        expected_linear = linear.clone()
        expected_linear[:, 1] *= .5
        torch.testing.assert_close(perturbed, expected_linear.log1p(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(original, before, rtol=0, atol=0)
        self.assertNotEqual(original.data_ptr(), perturbed.data_ptr())
        torch.testing.assert_close(perturbed[:, [0, 2]], original[:, [0, 2]], rtol=0, atol=0)

    def test_zero_fraction_is_noop_and_complete_knockout_is_zero(self):
        values = torch.tensor([[0., .4, 1.2], [1., 0., .7]], dtype=torch.float32)
        torch.testing.assert_close(fraction_down(values, 2, fraction=0.), values, rtol=1e-6, atol=1e-7)
        knocked_out = fraction_down(values, 2, fraction=1.)
        torch.testing.assert_close(knocked_out[:, 2], torch.zeros(2), rtol=0, atol=0)
        torch.testing.assert_close(knocked_out[:, :2], values[:, :2], rtol=0, atol=0)


class MatchingTests(unittest.TestCase):
    def fixture(self):
        genes = ["ENSG00000000002", "ENSG00000000001", "ENSG00000000004",
                 "ENSG00000000003", "ENSG00000000005", "ENSG00000000006",
                 "ENSG00000000007"]
        train = np.array([[4., 4., 3., 5., 4., 4., 4.],
                          [4., 4., 3., 5., 4., 4., 4.]], dtype=np.float32)
        other = np.array([[0., 1000., 1000., 0., 4., 4., 4.],
                          [1000., 0., 0., 1000., 4., 4., 4.]], dtype=np.float32)
        expression = np.concatenate([train, other])
        table = pd.DataFrame({"ensembl_id": genes,
            "risk227": [True, True, False, False, False, False, False],
            "hvg_fill": [True, True, True, True, True, True, False],
            "shi_target": [False, False, False, False, True, False, False],
            "igvf_target": [False, False, False, False, False, True, False]})
        return expression, genes, table.iloc[[5, 3, 0, 6, 1, 4, 2]].reset_index(drop=True)

    def test_train_only_means_and_deterministic_gene_id_tie_breaks(self):
        expression, genes, table = self.fixture()
        saved = expression.copy()
        saved_table = table.copy(deep=True)
        pairs = matched_pairs(expression, genes, table, np.array([0, 1]))
        # Risk means tie: ENSG...001 precedes ENSG...002. Control distances
        # tie too: ENSG...003 precedes ENSG...004, irrespective of row order.
        np.testing.assert_array_equal(pairs, np.array([[1, 3], [0, 2]], dtype=np.int64))
        self.assertEqual(np.asarray(pairs).dtype, np.dtype("int64"))
        self.assertEqual(len(set(np.asarray(pairs)[:, 1])), len(pairs))
        np.testing.assert_array_equal(expression, saved)
        pd.testing.assert_frame_equal(table, saved_table)

        altered = expression.copy()
        altered[2:] = np.array([[10000., 0., 10000., 0., 9., 9., 9.],
                                [10000., 0., 10000., 0., 9., 9., 9.]])
        np.testing.assert_array_equal(matched_pairs(altered, genes, table, [0, 1]), pairs)
        np.testing.assert_array_equal(matched_pairs(sparse.csr_matrix(altered), genes, table, [0, 1]), pairs)


class EvaluationPanelTests(unittest.TestCase):
    def test_test_only_pure_asd_control_cells_and_balanced_group_cap(self):
        rows = []
        for donor, diagnosis, fold in [(0, 0, 0), (1, 1, 0), (3, 2, 0), (4, 1, 2), (5, 0, 1)]:
            for cell_type in (0, 1):
                rows.extend({"donor": donor, "diagnosis": diagnosis,
                             "fold": fold, "cell_type": cell_type} for _ in range(5))
        rows.extend({"donor": 2, "diagnosis": diagnosis, "fold": 0, "cell_type": 0}
                    for diagnosis in [0, 0, 0, 1, 1, 1])
        metadata = pd.DataFrame(rows)
        original = metadata.copy(deep=True)
        selected = select_cells(metadata, fold=0, cap=2, seed=0)
        self.assertEqual(np.asarray(selected).dtype, np.dtype("int64"))
        np.testing.assert_array_equal(selected, np.sort(selected))
        self.assertEqual(len(selected), 8)
        self.assertEqual(len(set(selected)), len(selected))
        chosen = metadata.iloc[selected]
        self.assertEqual(set(chosen.donor), {0, 1})
        self.assertEqual(set(chosen.diagnosis), {0, 1})
        self.assertTrue(chosen.fold.eq(0).all())
        self.assertEqual(chosen.groupby(["donor", "cell_type"]).size().tolist(), [2, 2, 2, 2])
        np.testing.assert_array_equal(select_cells(metadata, fold=0, cap=2, seed=0), selected)
        np.testing.assert_array_equal(select_cells({key: metadata[key].to_numpy() for key in metadata},
                                                 fold=0, cap=2, seed=0), selected)
        pd.testing.assert_frame_equal(metadata, original)

    def test_common_coverage_requires_both_genes_in_every_cell_type(self):
        metadata = pd.DataFrame({"cell_type": np.repeat(np.arange(3), 6),
            "donor": np.zeros(18, dtype=np.int64), "diagnosis": np.zeros(18, dtype=np.int64),
            "fold": np.zeros(18, dtype=np.int64)})
        expression = np.zeros((18, 8), dtype=np.float32)
        selected = np.concatenate([np.arange(c * 6, c * 6 + 4) for c in range(3)])
        for c in range(3):
            start = c * 6
            expression[start:start + 3, :6] = 1.
            expression[start:start + 2, 6:] = 1.
        # Pair 1 misses coverage in type 2; pair 2 misses it in type 1.
        # Additional expressing cells outside selected_rows must not rescue it.
        expression[13:15, 2] = 0.
        expression[16:18, 2] = 1.
        expression[7:9, 5] = 0.
        expression[10:12, 5] = 1.
        pairs = np.arange(8, dtype=np.int64).reshape(4, 2)
        before = expression.copy()
        expected = np.array([True, False, False, True])
        np.testing.assert_array_equal(common_panel(expression, metadata, selected, pairs,
                                                   n_types=3, min_expressing=2), expected)
        np.testing.assert_array_equal(common_panel(sparse.csr_matrix(expression), metadata,
                                                   selected, pairs, n_types=3, min_expressing=2), expected)
        np.testing.assert_array_equal(expression, before)


class PairedBootstrapTests(unittest.TestCase):
    def fixture(self):
        return tuple(np.array(values, dtype=np.float64) for values in (
            [[1., .2, .9], [0., .8, .1]],
            [[.9, .6, .7], [.8, .3, .4]],
            [[.8, .7, .9], [.6, .9, .5]],
            [[.4, .2, .6], [.2, .3, .1]],
        ))

    def oracle(self, arrays, *, n_bootstrap, seed):
        def macro(risk, control, metric):
            labels = np.concatenate([np.ones(len(risk)), np.zeros(len(control))])
            return float(np.mean([metric(labels, np.concatenate([risk[:, c], control[:, c]]))
                                  for c in range(3)]))
        metrics = {"auroc": roc_auc_score, "ap": average_precision_score}
        rng = np.random.default_rng(seed)
        deltas = {name: [] for name in metrics}
        for _ in range(n_bootstrap):
            ids = rng.integers(0, len(arrays[0]), size=len(arrays[0]))
            for name, metric in metrics.items():
                deltas[name].append(macro(arrays[2][ids], arrays[3][ids], metric) -
                                    macro(arrays[0][ids], arrays[1][ids], metric))
        expected = {}
        for name, metric in metrics.items():
            baseline = macro(arrays[0], arrays[1], metric)
            modified = macro(arrays[2], arrays[3], metric)
            lower, upper = np.percentile(deltas[name], [2.5, 97.5])
            expected[name] = {"baseline_v0": baseline, "modified_v1": modified,
                              "delta": modified - baseline, "ci95_lower": float(lower),
                              "ci95_upper": float(upper)}
        return expected

    def test_macro_auroc_and_average_precision_match_paired_sklearn_oracle(self):
        arrays = self.fixture()
        saved = tuple(array.copy() for array in arrays)
        expected = self.oracle(arrays, n_bootstrap=79, seed=20261203)
        actual = paired_bootstrap(*arrays, n_bootstrap=79, seed=20261203)
        for name in ("auroc", "ap"):
            for field, value in expected[name].items():
                self.assertAlmostEqual(actual[name][field], value, places=12, msg=f"{name}.{field}")
        for before, after in zip(saved, arrays):
            np.testing.assert_array_equal(before, after)

    def test_bootstrap_is_reproducible_and_zero_for_identical_models(self):
        risk, control, _, _ = self.fixture()
        first = paired_bootstrap(risk, control, risk.copy(), control.copy(), n_bootstrap=29, seed=7)
        second = paired_bootstrap(risk, control, risk.copy(), control.copy(), n_bootstrap=29, seed=7)
        self.assertEqual(first, second)
        for name in ("auroc", "ap"):
            self.assertEqual(first[name]["delta"], 0.)
            self.assertEqual(first[name]["ci95_lower"], 0.)
            self.assertEqual(first[name]["ci95_upper"], 0.)


class CachedBaselineTests(unittest.TestCase):
    def test_cellwise_cache_matches_strict_pairs_and_rejects_batch_coupling(self):
        rng = np.random.default_rng(10)
        expression = rng.uniform(.1, 2., (19, 4)).astype(np.float32)
        weights = rng.normal(size=(4, 3)).astype(np.float32)
        seen_batch_sizes = []

        def cellwise(x):
            return np.tanh(x @ weights)

        def encode(rows):
            seen_batch_sizes.append(len(rows))
            return cellwise(expression[rows])

        selected = np.arange(19)
        baseline = fixed_batch_encode(encode, selected, 8)
        self.assertEqual(audit_baseline_cache(encode, selected, baseline, 8), 0.)
        self.assertEqual(set(seen_batch_sizes), {8})
        original = expression[[2, 9, 2, 17]]
        kd = original.copy()
        kd[:, 1] = np.log1p(.5 * np.expm1(kd[:, 1]))
        strict = cellwise(np.r_[original, kd])
        expected = strict[4:] - strict[:4]
        padded_kd = np.r_[kd, np.repeat(kd[-1:], 4, axis=0)]
        cached = cellwise(padded_kd)[:4] - baseline[[2, 9, 2, 17]]
        np.testing.assert_array_equal(cached, expected)

        def coupled(rows):
            x = expression[rows]
            return cellwise(x) + x.mean(0)[:3]

        coupled_base = fixed_batch_encode(coupled, selected, 8)
        with self.assertRaises(FloatingPointError):
            audit_baseline_cache(coupled, selected, coupled_base, 8)


class EvaluationDeviceTests(unittest.TestCase):
    def test_cpu_conditions_and_memory_reporting_do_not_access_cuda(self):
        class ForbiddenCUDA:
            def __getattr__(self, key):
                raise AssertionError(f"Unexpected CPU CUDA access: {key}")
        values = memory_metrics(SimpleNamespace(cuda=ForbiddenCUDA()), torch.device("cpu"))
        self.assertIsNone(values["peak_gpu_MiB"])
        self.assertGreater(values["peak_RSS_MiB"], 0.)
        metadata = {key: np.asarray([0, 1, 2], dtype=np.float32 if key == "age" else np.int64)
                    for key in ("age", "sex", "region", "species", "dataset")}
        condition = _conditions(torch, metadata, np.asarray([2, 0]), torch.device("cpu"))
        for key, value in condition.items():
            self.assertEqual(value.device.type, "cpu")
            np.testing.assert_array_equal(value.numpy(), metadata[key][[2, 0]])

    def test_evaluation_override_keeps_training_identity_and_queries_selected_uuid_only(self):
        training = "GPU-training0"
        healthy = "GPU-evaluation1"
        backend = {"evaluation_gpu_uuid": healthy, "gpu_memory_fraction": .15}
        self.assertEqual(evaluation_gpu_settings(training, backend), (healthy, .15))
        self.assertEqual(training, "GPU-training0")
        with self.assertRaisesRegex(ValueError, "amend execution"):
            evaluation_gpu_settings(training, backend, gpu_uuid=training)
        with self.assertRaisesRegex(ValueError, "amend execution"):
            evaluation_gpu_settings(training, backend, gpu_memory_fraction=.3)
        with patch("kd_evaluation.subprocess.check_output", return_value=f"{healthy}, 20000, 24576, NVIDIA GeForce RTX 3090\n") as query:
            result = query_evaluation_gpu(healthy)
        self.assertEqual(result["uuid"], healthy)
        self.assertIn(f"--id={healthy}", query.call_args.args[0])
        self.assertNotIn("--id=0", query.call_args.args[0])
        with patch("kd_evaluation.subprocess.check_output", return_value=f"{healthy}, 7999, 24576, NVIDIA GeForce RTX 3090\n"):
            with self.assertRaisesRegex(RuntimeError, "free memory"):
                query_evaluation_gpu(healthy)


if __name__ == "__main__":
    unittest.main()
