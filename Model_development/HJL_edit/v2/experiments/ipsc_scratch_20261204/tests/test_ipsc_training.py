"""Independent checks for fresh native classification and donor-balanced fitting."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipsc_model import build_model
from ipsc_evaluation import diagnosis_weights, donor_predictions, classification_metrics, write, sha
from ipsc_training import select_validation, journal, freeze_selection


def fixture_metadata():
    # Unequal classes, donors, times, types and cell counts must not dominate.
    rows = []
    for donor, diagnosis in [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1)]:
        for condition in range(1 + donor % 2):
            for cell_type in range(1 + donor % 3):
                for _ in range(3 + donor + cell_type):
                    rows.append((donor, diagnosis, condition, cell_type, 2))
    rows += [(5, 0, 0, 0, 1)] * 3 + [(6, -1, 0, 0, 0)] * 3
    values = np.asarray(rows)
    metadata = {key: values[:, i] for i, key in enumerate(("donor", "diagnosis", "condition", "cell_type", "fold"))}
    metadata["diagnosis_eligible"] = np.ones(len(values), dtype=bool)
    metadata["split_group"] = metadata["donor"].copy()
    for key in ("sex", "region", "species", "dataset"):
        metadata[key] = np.ones(len(values), dtype=np.int64)
    metadata["age"] = np.zeros(len(values), dtype=np.float32)
    return metadata


def toy_knowledge():
    random = np.random.default_rng(55)
    edges = np.asarray([(0, 1, 0), (1, 0, 0), (4, 0, 7), (0, 4, 8),
                        (4, 2, 7), (2, 4, 8)])
    return {"genes": np.asarray(["a", "b", "c", "d"]),
        "gene_text": random.normal(size=(4, 6)).astype(np.float32),
        "gene_has_text": np.asarray([True, False, True, True]),
        "disease_text": random.normal(size=(1, 6)).astype(np.float32),
        "disease_labels": np.asarray(["SCZ"]), "src": edges[:, 0], "dst": edges[:, 1],
        "etype": edges[:, 2], "weight": np.ones(len(edges), dtype=np.float32),
        "rel_text": random.normal(size=(9, 6)).astype(np.float32),
        "rel_names": np.asarray([str(i) for i in range(9)])}


class NativeModelTests(unittest.TestCase):
    def settings(self):
        return {"d": 8, "d_z": 4, "transformer_layers": 1, "transformer_heads": 2,
                "transformer_ff": 16, "dropout": 0., "graph_sample_size": 4, "dg_norm_floor": .1}

    def test_every_trainable_parameter_is_fresh_seeded_and_no_brain_checkpoint_allowed(self):
        torch.manual_seed(7)
        first = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        torch.manual_seed(7)
        second = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters())))
        torch.manual_seed(8)
        third = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        self.assertFalse(torch.equal(first.diagnosis_head.weight, third.diagnosis_head.weight))
        with self.assertRaisesRegex(ValueError, "forbids"):
            build_model({**self.settings(), "initial_checkpoint": "old_model.pt"}, toy_knowledge(), fixture_metadata())

    def test_native_head_and_all_shared_paths_receive_finite_gradients(self):
        model = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        x = torch.rand(3, 4)
        cond = {key: torch.ones(3, dtype=torch.long) for key in ("sex", "region", "species", "dataset")}
        cond["age"] = torch.zeros(3)
        output = model(x, cond)
        self.assertEqual(output["diagnosis_logits"].shape, (3, 2))
        torch.nn.functional.cross_entropy(output["diagnosis_logits"], torch.tensor([0, 1, 0])).backward()
        for parameter in (model.diagnosis_head.weight, model.value.mlp[0].weight,
                          model.backbone.to_z.weight, model.prior.text_mlp[0].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)

    def test_unknown_category_zero_is_frozen_padding_not_a_known_brain_category(self):
        model = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        for embedding in (model.cond.sex, model.cond.region, model.cond.species, model.cond.dataset):
            self.assertEqual(embedding.padding_idx, 0)
            self.assertTrue(torch.equal(embedding.weight[0], torch.zeros(8)))
            embedding(torch.tensor([0, 1])).sum().backward()
            self.assertTrue(torch.equal(embedding.weight.grad[0], torch.zeros(8)))

    def test_real_scz_node_required_instead_of_renamed_old_disease(self):
        knowledge = toy_knowledge(); knowledge["disease_labels"] = np.asarray(["ASD"])
        with self.assertRaisesRegex(ValueError, "SCZ-only"):
            build_model(self.settings(), knowledge, fixture_metadata())

    def test_fresh_nonzero_missing_text_vector_avoids_zero_cosine_gg_gradient(self):
        torch.manual_seed(7)
        model = build_model(self.settings(), toy_knowledge(), fixture_metadata())
        self.assertGreater(float(model.prior.no_text.detach().norm()), 0.)
        graph_loss = model.graph_objective(model.prior.forward_joint())["loss"]
        graph_loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        norm = float(torch.stack([g.norm() for g in gradients]).norm())
        self.assertLess(norm, 1e4)


class BalancedWeightsTests(unittest.TestCase):
    def test_classes_donors_times_types_each_have_equal_intended_mass(self):
        metadata = fixture_metadata(); weights, details = diagnosis_weights(metadata)
        training = metadata["fold"] == 2
        probability = weights.astype(np.float64) / training.sum()
        self.assertAlmostEqual(float(weights[training].mean()), 1., places=6)
        self.assertTrue((weights[~training] == 0).all())
        for label, donors in [(0, [0, 1, 2]), (1, [3, 4])]:
            self.assertAlmostEqual(float(probability[metadata["diagnosis"] == label].sum()), .5, places=7)
            for donor in donors:
                d = metadata["donor"] == donor
                self.assertAlmostEqual(float(probability[d].sum()), .5 / len(donors), places=7)
                times = np.unique(metadata["condition"][d])
                for condition in times:
                    dt = d & (metadata["condition"] == condition)
                    self.assertAlmostEqual(float(probability[dt].sum()), .5 / len(donors) / len(times), places=7)
                    types = np.unique(metadata["cell_type"][dt])
                    for cell_type in types:
                        group = dt & (metadata["cell_type"] == cell_type)
                        self.assertAlmostEqual(float(probability[group].sum()), .5 / len(donors) / len(times) / len(types), places=7)

    def test_test_diagnosis_changes_cannot_change_training_weights(self):
        metadata = fixture_metadata(); first, _ = diagnosis_weights(metadata)
        metadata["diagnosis"][metadata["fold"] == 0] = 1
        second, _ = diagnosis_weights(metadata)
        np.testing.assert_array_equal(first, second)

    def test_ambiguous_cell_types_and_ineligible_tiny_bags_have_zero_diagnosis_weight(self):
        metadata = fixture_metadata(); metadata["cell_type"][0] = -1
        metadata["diagnosis_eligible"][3] = False
        weights, _ = diagnosis_weights(metadata)
        self.assertEqual(weights[0], 0.)
        self.assertEqual(weights[3], 0.)


class NativeAggregationTests(unittest.TestCase):
    def test_native_head_after_group_mean_then_equal_types_and_times(self):
        head = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))
        rows, embeddings = [], []
        for donor, diagnosis in [(0, 0), (1, 1)]:
            for condition, cell_type, count, score in [(0, 0, 3, -2.), (0, 1, 30, 2.), (1, 0, 6, 1.)]:
                for _ in range(count):
                    rows.append([donor, diagnosis, condition, cell_type, donor]); embeddings.append([score + donor, 0.])
        rows = np.asarray(rows)
        metadata = {key: rows[:, i] for i, key in enumerate(("donor", "diagnosis", "condition", "cell_type", "split_group"))}
        metadata["fold"] = np.ones(len(rows), dtype=np.int64)
        names = {"donor": ["control", "case"], "condition": ["0h", "1h", "6h"], "cell_type": ["a", "b", "c"]}
        result = donor_predictions(np.asarray(embeddings, dtype=np.float32), np.arange(len(rows)), metadata, names, head, split=1)
        sigmoid = lambda x: 1. / (1. + np.exp(-x))
        for donor in (0, 1):
            expected = ((sigmoid(-2. + donor) + sigmoid(2. + donor)) / 2 + sigmoid(1. + donor)) / 2
            self.assertAlmostEqual(float(result["donors"].iloc[donor].SCZ_probability), expected, places=7)
        self.assertEqual(result["metrics"]["donors"], 2)
        self.assertEqual(result["metrics"]["AUROC"], 1.)

    def test_test_is_explicitly_locked_and_different_split_rejected(self):
        metadata = fixture_metadata(); rows = np.flatnonzero(metadata["fold"] == 0)
        with self.assertRaisesRegex(ValueError, "frozen"):
            donor_predictions(np.ones((len(rows), 2)), rows, metadata, {}, nn.Linear(2, 2), split=0)
        with self.assertRaisesRegex(ValueError, "different split"):
            donor_predictions(np.ones((len(rows), 2)), rows, metadata, {}, nn.Linear(2, 2), split=1)

    def test_ap_is_average_precision_and_tie_threshold_is_control(self):
        result = classification_metrics([0, 1, 1], [.5, .5, .9])
        self.assertAlmostEqual(result["AP"], 5 / 6)
        self.assertEqual(result["confusion_matrix"], [[1, 0], [1, 1]])


class SelectionResumeTests(unittest.TestCase):
    def rows(self):
        return [{"epoch": i, "validation": {"AUROC": .7 if i in (2, 8) else .6, "AP": .9 if i == 8 else .5}} for i in range(1, 9)]

    def test_all8_required_and_earliest_tie_does_not_use_higher_ap(self):
        rows = self.rows(); chosen, ties = select_validation(rows)
        self.assertEqual(chosen["epoch"], 2); self.assertEqual(ties, [2, 8])
        with self.assertRaisesRegex(ValueError, "Every scheduled"):
            select_validation(rows[:7])
        rows[0]["validation"]["AUROC"] = None
        with self.assertRaisesRegex(ValueError, "Undefined"):
            select_validation(rows)

    def test_interrupted_epoch_journal_replay_is_atomic_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epochs.jsonl"
            journal(path, {"epoch": 1, "score": .6}); journal(path, {"epoch": 2, "score": .7})
            journal(path, {"epoch": 1, "score": .65})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows, [{"epoch": 1, "score": .65}, {"epoch": 2, "score": .7}])
            self.assertFalse(path.with_name(path.name + ".partial").exists())

    def test_selected_native_checkpoint_copy_and_all_validation_artifacts_are_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"; report = Path(directory) / "report"
            output.mkdir(); report.mkdir()
            protocol = {"identity_sha256": "P", "scientific_plan_identity_sha256": "S"}
            for row in self.rows():
                epoch = row["epoch"]; candidate = output / f"epoch_{epoch:02d}.pt"
                torch.save({"model": {"diagnosis_head.weight": torch.tensor([epoch])}}, candidate)
                val = output / "validation" / f"epoch_{epoch:02d}"; val.mkdir(parents=True)
                write(val / "native_metrics.json", row["validation"])
                write(val / "completed.json", {"checkpoint_sha256": sha(candidate),
                    "validation": row["validation"], "artifact_sha256": {"native_metrics.json": sha(val / "native_metrics.json")}})
                journal(output / "epochs.jsonl", {**row, "step": epoch * 100,
                    "checkpoint_path": str(candidate), "checkpoint_sha256": sha(candidate),
                    "validation_directory": str(val)})
            selected = freeze_selection(output, report, protocol)
            self.assertEqual(selected["selected_epoch"], 2)
            self.assertFalse(selected["test_used_for_selection"])
            self.assertEqual(sha(output / "best_diagnosis.pt"), sha(output / "epoch_02.pt"))
            self.assertEqual(freeze_selection(output, report, protocol), selected)
            (output / "best_diagnosis.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "selected native classifier"):
                freeze_selection(output, report, protocol)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
