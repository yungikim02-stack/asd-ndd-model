"""Statistical and report-contract checks using small synthetic predictions."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / "src/disease_text_views/reporting.py"
SPEC = importlib.util.spec_from_file_location("v4_reporting", PATH)
reporting = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporting)


class ReportingTests(unittest.TestCase):
    def test_weighted_auc_and_classification_equal_explicit_duplicate_donor_draws(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        probabilities = np.array([
            [.6, .2, .2], [.6, .2, .2], [.2, .5, .3], [.2, .3, .5], [.1, .3, .6], [.5, .2, .3]])
        probabilities = np.stack([probabilities, probabilities[:, [1, 0, 2]]])
        counts = np.array([[1, 1, 2, 0, 0, 2], [2, 0, 0, 2, 1, 1], [1, 1, 1, 1, 1, 1]])
        observed = reporting.bootstrap_metrics(probabilities, y, counts)
        for i, count in enumerate(counts):
            indices = np.repeat(np.arange(len(y)), count)
            expected = [reporting.classification_metrics(y[indices], p[indices]) for p in probabilities]
            for metric in reporting.METRICS:
                self.assertAlmostEqual(observed[metric][i], np.mean([e[metric] for e in expected]), places=12)

    def test_same_predictions_have_zero_paired_difference_and_interval(self):
        y = np.repeat(np.arange(3), 3)
        p = np.full((3, len(y), 3), .1)
        for i, label in enumerate(y):
            p[:, i, label] = .8
        counts = reporting.stratified_bootstrap_counts(y, 199, 10)
        for row in reporting.paired_interval(p, p, y, counts):
            self.assertEqual(row["difference"], 0)
            self.assertEqual(row["ci_lower_95"], 0)
            self.assertEqual(row["ci_upper_95"], 0)

    def test_alignment_rejects_different_diagnosis_and_subset_is_explicit(self):
        frame = pd.DataFrame({"donor_id": ["A", "B", "C"], "class_index": [0, 1, 2],
                              "probability_0": [.8, .1, .1], "probability_1": [.1, .8, .1],
                              "probability_2": [.1, .1, .8]})
        changed = frame.copy()
        changed.loc[0, "class_index"] = 1
        with self.assertRaisesRegex(ValueError, "diagnoses"):
            reporting.align_predictions([frame, changed])
        with self.assertRaisesRegex(ValueError, "IDs"):
            reporting.align_predictions([frame], reference_ids=["A", "B"], reference_labels=np.array([0, 1]))
        values, ids, labels = reporting.align_predictions([frame], reference_ids=["A", "B"],
            reference_labels=np.array([0, 1]), allow_subset=True)
        self.assertEqual(values.shape, (1, 2, 3))
        self.assertEqual(ids, ["A", "B"])

    def test_bh_step_up_and_exact_correctness_test(self):
        np.testing.assert_allclose(reporting.bh_adjust([.01, .04, .03, .002]), [.02, .04, .04, .008])
        labels = np.array([0, 1, 2])
        correct = np.eye(3) * .8 + .2 / 3
        wrong = correct[:, [1, 2, 0]]
        result = reporting.exact_mcnemar(labels, correct, wrong)
        self.assertEqual(result["candidate_only_correct"], 3)
        self.assertEqual(result["baseline_only_correct"], 0)
        self.assertEqual(result["p_exact_mcnemar"], .25)
        self.assertIn("not AUROC", result["hypothesis"])

    def test_knn_excludes_every_same_donor_cell(self):
        metadata = pd.DataFrame({"cell_id": [f"C{i}" for i in range(8)],
            "donor_id": np.repeat(["A", "B", "C", "D"], 2),
            "broad_cell_type": ["type1", "type2"] * 4})
        x = np.array([[1, .01 * i] if i % 2 == 0 else [.01 * i, 1] for i in range(8)])
        table = reporting.cross_donor_purity(x, metadata, k=2, threads=1)
        np.testing.assert_array_equal(table.purity, 1)

    def test_balanced_panel_is_shared_deterministic_and_has_no_duplicate_cells(self):
        metadata = pd.DataFrame({"donor_id": np.repeat(["A", "B", "C"], 50),
            "broad_cell_type": ["t1", "t2", "t3"] * 50,
            "model_split": np.repeat(["train", "val", "test"], 50)})
        first = reporting.balanced_panel(metadata, maximum=30)
        np.testing.assert_array_equal(first, reporting.balanced_panel(metadata, maximum=30))
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual(len(first), 30)
        self.assertEqual(set(metadata.iloc[first].donor_id), {"A", "B", "C"})

    def test_mutable_execution_status_does_not_change_report_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary)
            (report / "figures").mkdir()
            (report / "tables").mkdir()
            (report / "report.md").write_text("scientific report")
            (report / "figures/panel.svg").write_text("<svg/>")
            (report / "tables/metrics.tsv").write_text("metric\tvalue\nauc\t0.5\n")
            operational = ("status.json", "launch.json", "failure.json", "worker.lock", "workflow.log")
            for name in operational:
                (report / name).write_text("initial operational state")
            before = reporting.report_artifact_hashes(report)
            self.assertEqual(set(before), {"report.md", "figures/panel.svg", "tables/metrics.tsv"})
            for name in operational:
                (report / name).write_text("updated after the evaluator completed")
            self.assertEqual(before, reporting.report_artifact_hashes(report))

    def test_end_to_end_report_does_not_train_or_need_raw_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "v4"
            output = root / "results/fixture"
            output.mkdir(parents=True)
            rows = []
            for split in ("train", "val", "test"):
                for label in range(3):
                    rows.append({"cell_id": f"{split}_{label}", "donor_id": f"D_{split}_{label}",
                        "model_split": split, "class_index": label, "broad_cell_type": "type",
                        "diagnosis": reporting.CLASSES[label], "dataset": "fixture", "coarse_region": "brain"})
            metadata = pd.DataFrame(rows)
            metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
            runs = []
            for arm in reporting.ARMS:
                for seed in (1, 2, 3):
                    folder = output / arm / f"seed_{seed}"
                    folder.mkdir(parents=True)
                    (folder / "evaluation.json").write_text(json.dumps({"complete": True, "test_used_for_selection": False}))
                    for split in ("val", "test"):
                        frame = metadata.loc[metadata.model_split.eq(split), ["donor_id", "class_index"]].copy()
                        for c in range(3):
                            frame[f"probability_{c}"] = np.where(frame.class_index.eq(c), .7, .15)
                        frame.to_csv(folder / f"{split}_donor_predictions.tsv", sep="\t", index=False)
                    runs.append({"arm": arm, "seed": seed, "path": str(folder)})
            (output / "training_runs.json").write_text(json.dumps({"runs": runs, "complete": True}))
            encoded = root / "assets/encoded_text_20261202"
            encoded.mkdir(parents=True)
            (encoded / "encoded_manifest.json").write_text(json.dumps({
                "complete": True, "genes": 3, "diseases": 2, "views": 32,
                "gg_edges": 5, "dg_edges": 3, "dg_edges_by_disease": {"ASD": 2, "Dup15q": 1}}))
            settings = {"output": "results/fixture", "report": "reports/fixture", "arms": list(reporting.ARMS),
                "seeds": [1, 2, 3], "primary_seed": 1, "make_geometry": False, "bootstrap_replicates": 199,
                "diagnosis_policy": "synthetic_only", "excluded_donors": []}
            observed = reporting.evaluate(root, settings)
            self.assertTrue(observed["complete"])
            self.assertEqual(observed["runs_completed"], 24)
            self.assertEqual(observed["report_links_broken"], [])
            text = (root / "reports/fixture/report.md").read_text()
            self.assertIn("v3", text)
            self.assertIn("ASD 2건, Dup15q 1건", text)
            self.assertIn("not AUROC", (root / "reports/fixture/tables/formal_tests.tsv").read_text())
            self.assertFalse(observed["training_launched"])
            self.assertFalse(observed["evaluator_launched_training"])
            self.assertEqual(observed["completed_training_runs_verified"], 24)


if __name__ == "__main__":
    unittest.main()
