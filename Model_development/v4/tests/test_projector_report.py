"""Donor-scoring, completed-fit integrity and selection guards for projectors."""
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
from disease_text_views import projector_report as study


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(directory):
    root = Path(directory) / "v4"
    output = root / "results/fixture"
    output.mkdir(parents=True)
    metadata = pd.DataFrame([dict(cell_id=f"{split}_{c}", donor_id=f"donor_{split}_{c}",
        model_split=split, class_index=c, broad_cell_type="L2/3 IT", coarse_region="PFC",
        diagnosis=study.base.CLASSES[c], dataset="fixture") for split in ("train", "val", "test")
        for c in range(3)])
    metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
    runs = []
    good = np.eye(3) * .7 + .1
    bad = good[:, [1, 2, 0]]
    for arm in study.ARMS:
        for seed in (1, 2, 3):
            folder = output / arm / f"seed_{seed}"
            prior = folder / "prior"
            prior.mkdir(parents=True)
            source = {}
            for split in ("val", "test"):
                p = good if (split == "val" and arm == "simple") or (split == "test" and arm == "gated_residual") else bad
                frame = metadata.loc[metadata.model_split.eq(split), ["donor_id", "class_index"]].copy()
                for c in range(3):
                    frame[f"probability_{c}"] = p[:, c]
                frame.to_csv(folder / f"{split}_donor_predictions.tsv", sep="\t", index=False)
                source[split] = study.base.classification_metrics(np.arange(3), good)
            pd.DataFrame(dict(update=[25, 258, 2580], loss=[1.5, .8, .4])).to_csv(folder / "training.tsv", sep="\t", index=False)
            pd.DataFrame(dict(update=[25, 1000], loss=[1.3, .7])).to_csv(prior / "training.tsv", sep="\t", index=False)
            write_json(folder / "validation_history.json", [dict(update=258, macro_donor_class_ce=.8),
                dict(update=2580, macro_donor_class_ce=.9)])
            (folder / "best_model.pt").write_bytes(b"fixture-checkpoint")
            (prior / "first_encoder.pt").write_bytes(b"fixture-prior")
            write_json(prior / "prior_manifest.json", dict(complete=True, updates=1000,
                projector_parameters=study.COUNTS[arm], trainable_parameters=1234567,
                outputs_sha256={name: study.base.sha(prior / name) for name in ("training.tsv", "first_encoder.pt")}))
            record = dict(complete=True, test_used_for_selection=False, updates_completed=2580,
                projector_parameters=study.COUNTS[arm], E2_trainable_parameters=9999,
                best_update=258, run_elapsed_seconds=12.5,
                source_only_baseline=dict(available=True, splits=source),
                output_files={name: dict(sha256=study.base.sha(folder / name)) for name in
                    ("best_model.pt", "training.tsv", "validation_history.json", "val_donor_predictions.tsv", "test_donor_predictions.tsv")})
            write_json(folder / "evaluation.json", record)
            write_json(folder / "run_manifest.json", record)
            runs.append(dict(arm=arm, seed=seed, path=str(folder)))
    write_json(output / "training_runs.json", dict(complete=True, runs=runs))
    write_json(root / "assets/graphs/manifest.json", dict(complete=True, arms=dict(R2=dict(
        gg_edges=50000, dg_edges=918, connected_genes=12940, isolated_genes=17091,
        unit_edge_weights=True)), outputs_sha256={}))
    settings = dict(output="results/fixture", report="reports/fixture", metadata_path="results/fixture/metadata.tsv",
        graph_assets="assets/graphs", arms=list(study.ARMS), seeds=[1, 2, 3], primary_seed=1,
        bootstrap_replicates=199, retained_cells=9, retained_donors=9, make_geometry=False,
        source_data="/raw/patient/data/must/not/be/opened.h5ad")
    return root, output, settings


class ProjectorReportTests(unittest.TestCase):
    def test_validation_selection_ignores_test_winner(self):
        rows = []
        for split in ("val", "test"):
            for arm in study.ARMS:
                for seed in (1, 2, 3):
                    score = .9 if (split == "val" and arm == "simple") or (split == "test" and arm == "gated_residual") else .5
                    rows.append(dict(split=split, arm=arm, seed=seed, donors=19,
                        **{metric: score for metric in study.METRICS}))
        summary, ranking = study.metric_summary(pd.DataFrame(rows))
        self.assertEqual(ranking.arm.iloc[0], "simple")
        self.assertEqual(summary.loc[summary.split.eq("test")].sort_values(
            "auroc_ovr_macro_mean", ascending=False).arm.iloc[0], "gated_residual")

    def test_missing_extra_or_partial_runs_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output, settings = fixture(temp)
            path = output / "training_runs.json"
            record = study.base.read_json(path)
            record["complete"] = False
            write_json(path, record)
            with self.assertRaisesRegex(ValueError, "nine training runs"):
                study.load_runs(root, settings)
            record["complete"] = True
            record["runs"].append(dict(arm="unplanned", seed=1, path=str(output / "unplanned/seed_1")))
            write_json(path, record)
            with self.assertRaisesRegex(ValueError, "nine predeclared"):
                study.load_runs(root, settings)

    def test_changed_completed_prediction_rejected_by_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output, settings = fixture(temp)
            path = output / "simple/seed_1/val_donor_predictions.tsv"
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "output changed"):
                study.load_runs(root, settings)

    def test_wrong_E1_E2_budgets_and_parameter_counts_rejected(self):
        for name, field, value, message in (
            ("evaluation.json", "updates_completed", 2579, "E2 update budgets"),
            ("prior/prior_manifest.json", "updates", 999, "E1 update budgets"),
            ("prior/prior_manifest.json", "projector_parameters", 98689, "parameter count")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                root, output, settings = fixture(temp)
                path = output / "simple/seed_1" / name
                record = study.base.read_json(path); record[field] = value; write_json(path, record)
                with self.assertRaisesRegex(ValueError, message):
                    study.load_runs(root, settings)

    def test_all_nine_runs_reported_without_new_training_or_raw_RNA(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output, settings = fixture(temp)
            report = root / settings["report"]
            audit_table = report / "tables/baseline_reproduction.tsv"
            audit_table.parent.mkdir(parents=True)
            pd.DataFrame([dict(seed=seed, split=split, donors=3,
                max_abs_probability_difference=1e-6, same_predicted_class_fraction=1.)
                for seed in settings["seeds"] for split in ("val", "test")]).to_csv(audit_table, sep="\t", index=False)
            write_json(audit_table.with_suffix(".json"), dict(complete=True,
                input_sha256={str(output / "metadata.tsv"): study.base.sha(output / "metadata.tsv")}))
            stages = []
            result = study.evaluate(root, settings, progress=lambda stage, **detail: stages.append(stage))
            self.assertTrue(result["complete"])
            self.assertEqual(result["runs_completed"], 9)
            self.assertEqual(result["validation_point_top_arm"], "simple")
            self.assertFalse(result["evaluator_launched_training"])
            self.assertFalse(result["test_used_for_projector_selection"])
            self.assertEqual(result["report_links_broken"], [])
            self.assertIn("projector_report_complete", stages)
            intervals = pd.read_csv(report / "tables/paired_intervals.tsv", sep="\t")
            self.assertEqual(set(intervals.family), {"primary_structure", "secondary_practical"})
            formal = pd.read_csv(report / "tables/formal_tests.tsv", sep="\t")
            self.assertTrue(formal.hypothesis.str.contains("not AUROC").all())
            text = (report / "report.md").read_text()
            self.assertIn("17개", text)
            self.assertIn("원래 96명", text)
            self.assertIn("93 donor", text)
            self.assertIn("gate 하나의 독립 효과", text)
            self.assertIn("A 기준조건의 재현 확인", text)
            self.assertIn("baseline_reproduction.tsv", text)
            manifest = study.base.read_json(report / "report_manifest.json")
            self.assertEqual(manifest["completed_training_runs_verified"], 9)
            self.assertEqual(manifest["evaluator_code_sha256"], study.base.sha(study.__file__))
            self.assertIn("tables/baseline_reproduction.tsv", manifest["output_sha256"])
            self.assertIn("tables/baseline_reproduction.json", manifest["output_sha256"])
            for name, expected in manifest["output_sha256"].items():
                self.assertEqual(study.base.sha(report / name), expected)
            (report / "status.json").write_text("operational state updated")
            for name, expected in manifest["output_sha256"].items():
                self.assertEqual(study.base.sha(report / name), expected)

    def test_baseline_reproduction_rejects_changed_audit_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp)
            table = report / "tables/baseline_reproduction.tsv"
            table.parent.mkdir()
            source = report / "saved_predictions.tsv"
            source.write_text("original")
            pd.DataFrame([dict(seed=seed, split=split, max_abs_probability_difference=0.,
                same_predicted_class_fraction=1.) for seed in (1, 2, 3) for split in ("val", "test")]).to_csv(table, sep="\t", index=False)
            write_json(table.with_suffix(".json"), dict(complete=True, input_sha256={str(source): study.base.sha(source)}))
            self.assertIsNotNone(study.read_baseline_reproduction(report, {}))
            source.write_text("changed")
            with self.assertRaisesRegex(ValueError, "audit input changed"):
                study.read_baseline_reproduction(report, {})


if __name__ == "__main__":
    unittest.main()
