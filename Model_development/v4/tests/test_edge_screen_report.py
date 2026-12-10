"""Edge-screen contracts: selection independence, population and scope guards."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from disease_text_views import edge_screen_report as screen


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(directory):
    root = Path(directory) / "v4"
    output = root / "results/fixture"
    output.mkdir(parents=True)
    metadata = pd.DataFrame([{"cell_id": f"{split}_{c}", "donor_id": f"donor_{split}_{c}",
        "model_split": split, "class_index": c, "broad_cell_type": "fixture_type",
        "coarse_region": "brain", "diagnosis": screen.base.CLASSES[c], "dataset": "fixture"}
        for split in ("train", "val", "test") for c in range(3)])
    metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
    good = np.eye(3) * .7 + .1
    bad = good[:, [1, 2, 0]]
    runs = []
    for arm in screen.ARMS:
        for seed in (1, 2, 3):
            folder = output / arm / f"seed_{seed}"
            folder.mkdir(parents=True)
            baseline = {}
            for split in ("val", "test"):
                frame = metadata.loc[metadata.model_split.eq(split), ["donor_id", "class_index"]].copy()
                p = good if (split == "val" and arm == "R1") or (split == "test" and arm == "R4") else bad
                for c in range(3):
                    frame[f"probability_{c}"] = p[:, c]
                frame.to_csv(folder / f"{split}_donor_predictions.tsv", sep="\t", index=False)
                baseline[split] = screen.base.classification_metrics(np.arange(3), good)
                # Actual inherited training reports provide this via confusion_matrix.
                baseline[split].pop("control_recall")
            write_json(folder / "evaluation.json", {"complete": True, "test_used_for_selection": False,
                "updates_completed": 2580, "source_only_baseline": {"available": True, "splits": baseline}})
            write_json(folder / "prior/prior_manifest.json", {"complete": True, "updates": 1000})
            pd.DataFrame({"update": [25, 258, 2580], "loss": [1.5, .8, .4]}).to_csv(
                folder / "training.tsv", sep="\t", index=False)
            write_json(folder / "validation_history.json", [
                {"update": 258, "macro_donor_class_ce": .8}, {"update": 2580, "macro_donor_class_ce": .9}])
            runs.append({"arm": arm, "seed": seed, "path": str(folder)})
    write_json(output / "training_runs.json", {"complete": True, "runs": runs})
    arms = {arm: {"gg_edges": 0 if arm in ("R0", "R1") else 4,
                  "dg_edges": 0 if arm == "R0" else 2,
                  "connected_genes": 0 if arm in ("R0", "R1") else 5,
                  "isolated_genes": 9 if arm in ("R0", "R1") else 4,
                  "unit_edge_weights": True} for arm in screen.ARMS}
    write_json(root / "assets/edge_screen_20261202/manifest.json", {"complete": True, "arms": arms,
        "stats": {"num_nodes": 9}, "outputs_sha256": {}})
    settings = {"output": "results/fixture", "report": "reports/fixture", "metadata_path": "results/fixture/metadata.tsv",
        "arms": list(screen.ARMS), "seeds": [1, 2, 3], "primary_seed": 1, "make_geometry": False,
        "bootstrap_replicates": 199, "source_data": "/does/not/exist/raw_RNA.h5ad"}
    return root, output, settings


class EdgeScreenReportTests(unittest.TestCase):
    def test_validation_ranking_ignores_test_winner(self):
        rows = []
        for split in ("val", "test"):
            for arm in screen.ARMS:
                for seed in (1, 2, 3):
                    rows.append({"split": split, "arm": arm, "seed": seed, "donors": 6,
                        **{metric: .9 if (split == "val" and arm == "R1") or
                           (split == "test" and arm == "R4") else .5 for metric in screen.METRICS}})
        summary, ranking = screen.metric_summary(pd.DataFrame(rows))
        self.assertEqual(ranking.arm.iloc[0], "R1")
        self.assertEqual(summary.loc[summary.split.eq("test")].sort_values(
            "auroc_ovr_macro_mean", ascending=False).arm.iloc[0], "R4")

    def test_incomplete_or_extra_runs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output, settings = fixture(directory)
            manifest = screen.base.read_json(output / "training_runs.json")
            manifest["complete"] = False
            write_json(output / "training_runs.json", manifest)
            with self.assertRaisesRegex(ValueError, "finish before"):
                screen.evaluate(root, settings)
            manifest["complete"] = True
            manifest["runs"].append({"arm": "R5", "seed": 1, "path": str(output / "R5/seed_1")})
            write_json(output / "training_runs.json", manifest)
            with self.assertRaisesRegex(ValueError, "fifteen R0"):
                screen.evaluate(root, settings)

    def test_graph_budget_and_weights_cannot_silently_differ(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output, settings = fixture(directory)
            path = root / "assets/edge_screen_20261202/manifest.json"
            graph = screen.base.read_json(path)
            graph["arms"]["R3"]["gg_edges"] = 5
            write_json(path, graph)
            with self.assertRaisesRegex(ValueError, "budgets must match"):
                screen.graph_inventory(root, settings)
            graph["arms"]["R3"]["gg_edges"] = 4
            graph["arms"]["R3"]["unit_edge_weights"] = False
            write_json(path, graph)
            with self.assertRaisesRegex(ValueError, "unit edge weights"):
                screen.graph_inventory(root, settings)

    def test_changed_donor_diagnosis_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output, settings = fixture(directory)
            path = output / "R0/seed_1/val_donor_predictions.tsv"
            frame = pd.read_csv(path, sep="\t")
            frame.loc[[0, 1], "class_index"] = [1, 0]
            frame.to_csv(path, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "population or diagnoses"):
                screen.evaluate(root, settings)

    def test_training_budget_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output, settings = fixture(directory)
            path = output / "R0/seed_1/evaluation.json"
            value = screen.base.read_json(path)
            value["updates_completed"] = 2579
            write_json(path, value)
            with self.assertRaisesRegex(ValueError, "E2 update budgets"):
                screen.evaluate(root, settings)

    def test_all_fifteen_reports_without_raw_data_or_new_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output, settings = fixture(directory)
            events = []
            result = screen.evaluate(root, settings, progress=lambda stage, **detail: events.append(stage))
            report = root / settings["report"]
            self.assertTrue(result["complete"])
            self.assertEqual(result["runs_completed"], 15)
            self.assertEqual(result["validation_point_top_arm"], "R1")
            self.assertFalse(result["evaluator_launched_training"])
            self.assertFalse(result["extra_experiments_performed"])
            self.assertEqual(result["report_links_broken"], [])
            ranking = pd.read_csv(report / "tables/validation_ranking.tsv", sep="\t")
            self.assertEqual(ranking.arm.iloc[0], "R1")
            self.assertIn("edge_screen_report_complete", events)
            text = (report / "report.md").read_text()
            self.assertIn("ASD vs Control", text)
            self.assertIn("기존의 외부 지식만 사용하는 E1", text)
            self.assertIn("15회만", text)
            self.assertIn("재사용 cohort", text)
            formal = pd.read_csv(report / "tables/formal_tests.tsv", sep="\t")
            self.assertEqual(len(formal), 10)
            self.assertTrue(formal.hypothesis.str.contains("not AUROC").all())
            manifest = screen.base.read_json(report / "report_manifest.json")
            for name, sha in manifest["output_sha256"].items():
                self.assertEqual(screen.base.sha(report / name), sha)
            for name in ("status.json", "launch.json", "failure.json", "worker.lock"):
                (report / name).write_text("operational state changed")
            for name, sha in manifest["output_sha256"].items():
                self.assertEqual(screen.base.sha(report / name), sha)


if __name__ == "__main__":
    unittest.main()
