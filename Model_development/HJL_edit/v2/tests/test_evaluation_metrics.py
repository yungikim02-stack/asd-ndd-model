"""Scientific checks for validation-only saved-checkpoint selection (unittest)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from analysis.diagnostic_metrics import (
    CELL_TYPES, build_selection_cohort, fit_train_axes, score_test, score_validation, select_epoch,
)
from hjl_v2.clinical_evaluation import evaluate_clinical


def fixture():
    rows, embeddings, donor_names = [], [], []
    for fold, labels in ((2, [0, 0, 1, 1]), (1, [0, 0, 0, 1, 1]), (0, [0, 0, 1, 1])):
        for slot, label in enumerate(labels):
            donor = len(donor_names)
            donor_names.append(f"fold{fold}_donor{slot}")
            for kind in range(3):
                if fold == 2:
                    value = float(label)
                elif kind == 0:
                    value = 0.  # Exact score ties: AP must equal ASD prevalence.
                elif kind == 1:
                    value = float(slot)
                else:
                    value = float(-slot)  # Poor AUROC must remain poor, with no axis flip.
                for _ in range(10):
                    rows.append((donor, kind, label, fold))
                    embeddings.append((value, float(kind), 0.))
    array = np.asarray(rows, dtype=np.int64)
    metadata = {key: array[:, index] for index, key in enumerate(("donor", "cell_type", "diagnosis", "fold"))}
    names = {"donor": donor_names, "cell_type": list(CELL_TYPES), "diagnosis": ["Control", "ASD", "Other"]}
    return np.asarray(embeddings, dtype=np.float32), metadata, names


def subset(metadata, rows):
    return {key: value[rows] for key, value in metadata.items()}


def evaluate_selection(z, metadata, names):
    cohort = build_selection_cohort(metadata, names)
    train, val = cohort["train_rows"], cohort["validation_rows"]
    fitted = fit_train_axes(z[train], subset(metadata, train), names)
    result = score_validation(z[val], subset(metadata, val), fitted, names)
    return cohort, fitted, result


class UnreadableTestLabel:
    def __eq__(self, other):
        raise AssertionError("TEST diagnosis compared during selection")

    def __int__(self):
        raise AssertionError("TEST diagnosis converted during selection")


class DiagnosticMetricsTests(unittest.TestCase):
    def test_matches_existing_clinical_evaluator_and_original_selection_math(self):
        z, metadata, names = fixture()
        original_z = z.copy()
        original_metadata = {key: value.copy() for key, value in metadata.items()}
        cohort, fitted, result = evaluate_selection(z, metadata, names)
        data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
        old = evaluate_clinical(z, data, metadata["fold"])
        np.testing.assert_array_equal(fitted["axes"], old["axes"])
        self.assertEqual(fitted["axes"].dtype, np.float32)
        old_val = old["metrics"]["splits"]["validation"]
        for key in ("macro_AUROC", "macro_AP", "all_cell_types_valid", "by_cell_type",
                    "eligible_cells", "eligible_donors", "scored_donors"):
            self.assertEqual(result["metrics"][key], old_val[key])
        columns = ["split", "cell_type", "donor_id", "diagnosis", "score", "n_cells", "train_axis_valid"]
        expected = old["donor_scores"].loc[old["donor_scores"].split.eq("validation"), columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(result["donor_scores"][columns], expected)

        path = ROOT.parent / "experiments/clinical_selection_20261203/selection_metrics.py"
        spec = importlib.util.spec_from_file_location("old_hjl_selection_metrics", path)
        old_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_module)
        prior_selection = old_module.compute_clinical_selection_metrics(z, data, metadata["fold"])
        self.assertEqual(result["metrics"]["macro_AUROC"], prior_selection["clinical_macro"])
        self.assertEqual(cohort["n_train_cells"], prior_selection["n_train_cells"])
        self.assertEqual(cohort["n_val_cells"], prior_selection["n_val_cells"])
        np.testing.assert_array_equal(z, original_z)
        for key in metadata:
            np.testing.assert_array_equal(metadata[key], original_metadata[key])

    def test_training_axis_weights_donors_equally_with_unequal_cell_counts(self):
        rows, embeddings = [], []
        # Donor-balanced contrast is [2,0]. Cell weighting would yield a
        # different direction, because the large donors point down/right.
        for donor, label, count, center in ((0, 0, 1, (0., 0.)), (1, 0, 101, (0., 4.)),
                                             (2, 1, 101, (4., 2.)), (3, 1, 1, (0., 2.))):
            for kind in range(3):
                rows.extend((donor, kind, label, 2) for _ in range(count))
                embeddings.extend(center for _ in range(count))
        array = np.asarray(rows, dtype=np.int64)
        metadata = {key: array[:, i] for i, key in enumerate(("donor", "cell_type", "diagnosis", "fold"))}
        names = {"cell_type": list(CELL_TYPES), "diagnosis": ["Control", "ASD"]}
        fitted = fit_train_axes(np.asarray(embeddings, dtype=np.float32), metadata, names)
        np.testing.assert_array_equal(fitted["axes"], np.tile([1., 0.], (3, 1)).astype(np.float32))
        for support in fitted["train_axis_support"].values():
            self.assertEqual(support, {"n_ASD": 2, "n_Control": 2, "axis_valid": True})

    def test_float32_donor_and_class_means_match_original_exactly(self):
        z, metadata, names = fixture()
        rng = np.random.default_rng(20261204)
        z += rng.standard_normal(z.shape, dtype=np.float32) * np.float32(.3)
        keep = np.ones(len(z), dtype=bool)
        for donor, cells in enumerate((3, 10, 7, 9)):
            for kind in range(3):
                indices = np.flatnonzero((metadata["donor"] == donor) & (metadata["cell_type"] == kind))
                keep[indices[cells:]] = False
        z, metadata = z[keep], subset(metadata, keep)
        cohort, fitted, result = evaluate_selection(z, metadata, names)
        old_data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
        old = evaluate_clinical(z, old_data, metadata["fold"])
        np.testing.assert_array_equal(fitted["axes"], old["axes"])
        original_scores = old["donor_scores"].loc[old["donor_scores"].split.eq("validation"), "score"].to_numpy()
        np.testing.assert_array_equal(result["donor_scores"].score.to_numpy(), original_scores)
        # Loading the same float32 values into a wider container must not
        # silently change HJL's original accumulation dtype.
        train = cohort["train_rows"]
        wider = fit_train_axes(z[train].astype(np.float64), subset(metadata, train), names)
        np.testing.assert_array_equal(fitted["axes"], wider["axes"])

    def test_arbitrary_test_diagnoses_do_not_change_selection(self):
        z, metadata, names = fixture()
        before_cohort, before_fitted, before = evaluate_selection(z, metadata, names)
        changed = {key: value.copy() for key, value in metadata.items()}
        changed["diagnosis"] = changed["diagnosis"].astype(object)
        changed["diagnosis"][changed["fold"] == 0] = UnreadableTestLabel()
        changed_z = z.copy()
        changed_z[changed["fold"] == 0] = np.nan
        after_cohort, after_fitted, after = evaluate_selection(changed_z, changed, names)
        for key in ("train_rows", "validation_rows", "eligible_rows"):
            np.testing.assert_array_equal(before_cohort[key], after_cohort[key])
        np.testing.assert_array_equal(before_fitted["axes"], after_fitted["axes"])
        self.assertEqual(before["metrics"], after["metrics"])
        pd.testing.assert_frame_equal(before["donor_scores"], after["donor_scores"])
        self.assertFalse(after_cohort["test_used_for_checkpoint_selection"])
        self.assertEqual(after_cohort["test_cells_embedded_or_scored"], 0)

    def test_mixed_train_val_donors_and_other_diagnoses_are_excluded(self):
        _, metadata, names = fixture()
        metadata["diagnosis"] = metadata["diagnosis"].copy()
        metadata["diagnosis"][0] = 2  # Mixed donor, excluded in full.
        metadata["diagnosis"][metadata["donor"] == 5] = 2  # Pure other donor.
        cohort = build_selection_cohort(pd.DataFrame(metadata), names)
        self.assertEqual(cohort["excluded_mixed_diagnosis_donors"], [names["donor"][0]])
        self.assertFalse(np.isin(metadata["donor"][cohort["eligible_rows"]], [0, 5]).any())
        self.assertEqual(cohort["n_train_donors"], 3)
        self.assertEqual(cohort["n_val_donors"], 4)
        metadata["fold"] = metadata["fold"].copy()
        metadata["fold"][0] = 1
        with self.assertRaisesRegex(ValueError, "multiple partitions"):
            build_selection_cohort(metadata, names)

    def test_nine_vs_ten_cells_and_fixed_three_type_macro(self):
        z, metadata, names = fixture()
        # Leave exactly two validation controls. One has 9 Pvalb cells, so
        # Pvalb has just one scoring control while the other types retain 2.
        metadata["diagnosis"] = metadata["diagnosis"].copy()
        metadata["diagnosis"][metadata["donor"] == 5] = 1
        keep = np.ones(len(z), dtype=bool)
        one = np.flatnonzero((metadata["donor"] == 4) & (metadata["cell_type"] == 2))[0]
        keep[one] = False
        _, _, result = evaluate_selection(z[keep], subset(metadata, keep), names)
        metrics = result["metrics"]
        self.assertTrue(metrics["by_cell_type"]["L2/3 IT"]["valid"])
        self.assertFalse(metrics["by_cell_type"]["Pvalb"]["valid"])
        self.assertEqual(metrics["by_cell_type"]["Pvalb"]["n_Control"], 1)
        self.assertIsNone(metrics["macro_AUROC"])
        self.assertIsNone(metrics["macro_AP"])
        self.assertFalse(metrics["all_cell_types_valid"])
        self.assertTrue(result["donor_scores"].n_cells.ge(10).all())
        self.assertFalse(((result["donor_scores"].donor_code == 4)
                          & (result["donor_scores"].cell_type == "Pvalb")).any())

    def test_training_requires_two_donors_per_class_and_nonzero_contrast(self):
        z, metadata, names = fixture()
        keep = ~((metadata["fold"] == 2) & (metadata["donor"] == 3) & (metadata["cell_type"] == 2))
        _, fitted, result = evaluate_selection(z[keep], subset(metadata, keep), names)
        self.assertEqual(fitted["train_axis_support"]["Pvalb"]["n_ASD"], 1)
        self.assertFalse(fitted["train_axis_support"]["Pvalb"]["axis_valid"])
        np.testing.assert_array_equal(fitted["axes"][2], np.zeros(3, dtype=np.float32))
        self.assertIsNone(result["metrics"]["macro_AUROC"])
        z[(metadata["fold"] == 2) & (metadata["cell_type"] == 2), 0] = 0.
        _, fitted, result = evaluate_selection(z, metadata, names)
        self.assertEqual(fitted["train_axis_support"]["Pvalb"]["n_ASD"], 2)
        self.assertFalse(fitted["train_axis_support"]["Pvalb"]["axis_valid"])
        self.assertIsNone(result["metrics"]["macro_AUROC"])

    def test_ap_is_noninterpolated_sklearn_asd_positive_and_axes_never_flip(self):
        z, metadata, names = fixture()
        _, fitted, result = evaluate_selection(z, metadata, names)
        for kind, frame in result["donor_scores"].groupby("cell_type"):
            actual = result["metrics"]["by_cell_type"][kind]
            self.assertEqual(actual["AUROC"], roc_auc_score(frame.diagnosis, frame.score))
            self.assertEqual(actual["AP"], average_precision_score(frame.diagnosis, frame.score))
            self.assertEqual(actual["ASD_prevalence"], frame.diagnosis.mean())
        tied = result["metrics"]["by_cell_type"]["L2/3 IT"]
        self.assertEqual(tied["AUROC"], .5)
        self.assertEqual(tied["AP"], .4)
        frame = result["donor_scores"].loc[result["donor_scores"].cell_type.eq("L2/3 IT")]
        precision, recall, _ = precision_recall_curve(frame.diagnosis, frame.score)
        self.assertNotEqual(tied["AP"], auc(recall, precision))
        self.assertLess(result["metrics"]["by_cell_type"]["Pvalb"]["AUROC"], .5)
        val = metadata["fold"] == 1
        exact_saved_axes = score_validation(z[val], subset(metadata, val), fitted["axes"], names)
        self.assertEqual(result["metrics"], exact_saved_axes["metrics"])
        np.testing.assert_array_equal(result["axes"], fitted["axes"])
        self.assertFalse(result["metrics"]["axis_sign_flipped"])

    def test_earliest_epoch_wins_all_tolerance_ties_without_ap_or_test_tiebreak(self):
        rows = [
            {"epoch": 8, "validation_macro_AUROC": .8 + 5e-13, "validation_macro_AP": 1.,
             "test_macro_AUROC": 1., "test": UnreadableTestLabel()},
            {"epoch": 2, "validation_macro_AUROC": .8, "validation_macro_AP": .1,
             "test_macro_AUROC": 0., "test": UnreadableTestLabel()},
            {"epoch": 5, "validation_macro_AUROC": .8 - 2e-12, "validation_macro_AP": 1.},
            {"epoch": 1, "validation_macro_AUROC": .99, "validation_all_cell_types_valid": False},
        ]
        result = select_epoch(rows)
        self.assertEqual(result["selected_epoch"], 2)
        self.assertEqual(result["tied_epochs"], [2, 8])
        self.assertEqual(result["invalid_epochs"], [1])
        self.assertEqual(result["tie_tolerance"], 1e-12)
        self.assertFalse(result["test_used_for_checkpoint_selection"])
        self.assertTrue(result["AP_not_tiebreak"])
        self.assertEqual(select_epoch(list(reversed(rows))), result)
        self.assertEqual(select_epoch(rows, tolerance=0.)["selected_epoch"], 8)

    def test_missing_unsupported_or_nonfinite_macros_cannot_win(self):
        result = select_epoch([
            {"epoch": 1, "validation": {"macro_AUROC": None, "all_cell_types_valid": False}},
            {"epoch": 2, "validation": {"macro_AUROC": .6, "all_cell_types_valid": True}},
            {"epoch": 3, "validation_macro_AUROC": np.nan},
        ])
        self.assertEqual(result["selected_epoch"], 2)
        self.assertEqual(result["invalid_epochs"], [1, 3])
        with self.assertRaisesRegex(ValueError, "No checkpoint"):
            select_epoch([{"epoch": 1, "validation_macro_AUROC": None}])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select_epoch([{"epoch": 1, "validation_macro_AUROC": .5}] * 2)

    def test_fitting_and_scoring_reject_partition_or_axis_order_mistakes(self):
        z, metadata, names = fixture()
        cohort, fitted, _ = evaluate_selection(z, metadata, names)
        val = cohort["validation_rows"]
        with self.assertRaisesRegex(ValueError, "fold=2"):
            fit_train_axes(z[val], subset(metadata, val), names)
        malformed = {**fitted, "cell_types": tuple(reversed(CELL_TYPES))}
        with self.assertRaisesRegex(ValueError, "axis order"):
            score_validation(z[val], subset(metadata, val), malformed, names)
        with self.assertRaisesRegex(ValueError, "three fixed"):
            build_selection_cohort(metadata, {**names, "cell_type": list(CELL_TYPES[:2])})

    def test_final_test_scoring_is_explicit_and_cannot_enter_selection(self):
        z, metadata, names = fixture()
        _, fitted, _ = evaluate_selection(z, metadata, names)
        test = metadata["fold"] == 0
        result = score_test(z[test], subset(metadata, test), fitted, names)
        self.assertEqual(result["metrics"]["split"], "test")
        self.assertTrue(result["donor_scores"].split.eq("test").all())
        old_data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
        old = evaluate_clinical(z, old_data, metadata["fold"])["metrics"]["splits"]["test"]
        self.assertEqual(result["metrics"]["macro_AUROC"], old["macro_AUROC"])
        self.assertEqual(result["metrics"]["macro_AP"], old["macro_AP"])
        with self.assertRaisesRegex(ValueError, "fold=1"):
            score_validation(z[test], subset(metadata, test), fitted, names)
        with self.assertRaisesRegex(ValueError, "Only validation"):
            select_epoch([{"epoch": 1, "validation": result["metrics"]}])
        with self.assertRaisesRegex(ValueError, "Only validation"):
            select_epoch([{"epoch": 1, "split": "test", "validation_macro_AUROC": .9}])


if __name__ == "__main__":
    unittest.main()
