"""CPU regression checks for the authorized fifteen-run edge experiment."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "src", ROOT.parent / "v3/src", ROOT.parent / "v1/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from disease_text_views import edge_screen
from disease_text_views.model import MultiViewNoGNNPrior


def settings():
    return json.loads((ROOT / "configs/edge_screen_20261202.json").read_text())


def prior(arm, seed=123):
    rng = np.random.default_rng(10)
    genes = rng.normal(size=(17, 8)).astype(np.float32)
    names = rng.normal(size=(2, 8)).astype(np.float32)
    relations = rng.normal(size=(2, 8)).astype(np.float32)
    empty = np.empty((2, 0), dtype=np.int64)
    gg = np.asarray([[i, (i + 4) % 17] for i in range(12)], dtype=np.int64).T
    dg = np.asarray([[0, 0, 0, 1, 1, 1], [0, 1, 2, 9, 10, 11]], dtype=np.int64)
    if arm in ("R0", "R1"):
        gg = empty
    if arm == "R0":
        dg = empty
    torch.manual_seed(seed)
    return MultiViewNoGNNPrior(genes, names, gg, np.ones(gg.shape[1], dtype=np.float32),
        dg, np.ones(dg.shape[1], dtype=np.float32), relations,
        hidden_dim=16, layers=2, dropout=.1, disease_attribute_features=names,
        attribute_disease_indices=np.arange(2), attribute_view_indices=np.zeros(2, dtype=np.int64))


class ScopeTests(unittest.TestCase):
    def test_declared_configuration_is_exactly_fifteen_runs(self):
        config = settings()
        edge_screen.validate_settings(config)
        self.assertEqual(tuple(config["arms"]), ("R0", "R1", "R2", "R3", "R4"))
        self.assertEqual(tuple(config["seeds"]), (20261126, 20261127, 20261128))
        self.assertEqual(len(config["arms"]) * len(config["seeds"]), 15)
        self.assertIs(config["automatic_followup_experiments"], False)

    def test_expansion_reordering_or_changed_budget_is_rejected(self):
        changes = [
            ("arms", ["R0", "R1", "R2", "R3", "R4", "R5"]),
            ("arms", ["R0", "R1", "R2", "R3"]),
            ("arms", ["R1", "R0", "R2", "R3", "R4"]),
            ("seeds", [20261126, 20261127]),
            ("seeds", [20261126, 20261127, 20261129]),
            ("first_encoder_updates", 1001), ("E2_updates", 2581),
            ("gg_budget", 49999), ("expected_runs", 16),
            ("automatic_followup_experiments", True),
            ("node_text_condition", "all"), ("physical_gpu", 1),
            ("GG_relation_sample_size", 127), ("DG_relation_sample_size", 129),
            ("first_encoder_learning_rate", .002), ("disease_attribute_weight", 0.),
            ("primary_seed", 20261127),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                config = deepcopy(settings()); config[key] = value
                with self.assertRaises(ValueError):
                    edge_screen.validate_settings(config)


class PriorAndTraceTests(unittest.TestCase):
    def test_absent_losses_zero_parameters_and_initial_values_equal(self):
        reference = None
        counts = []
        end_states = []
        for arm in ("R0", "R1", "R2", "R3", "R4"):
            with self.subTest(arm=arm):
                model = prior(arm)
                parameters = {k: p.detach().clone() for k, p in model.named_parameters()}
                counts.append(sum(p.numel() for p in model.parameters()))
                if reference is None:
                    reference = parameters
                else:
                    self.assertEqual(set(reference), set(parameters))
                    for key in reference:
                        self.assertTrue(torch.equal(reference[key], parameters[key]), key)
                generator = torch.Generator(device="cpu").manual_seed(88)
                result = model.pretraining_loss(generator=generator, attribute_sample_size=8,
                    relation_sample_size=5, disease_attribute_samples_per_disease=8)
                self.assertTrue(torch.isfinite(result["loss"]))
                result["loss"].backward()
                self.assertTrue(any(p.grad is not None for p in model.encoder.project.parameters()))
                self.assertTrue(all(not p.is_cuda for p in model.parameters()))
                if arm in ("R0", "R1"):
                    self.assertEqual(float(result["gg_relation_loss"]), 0.)
                if arm == "R0":
                    self.assertEqual(float(result["dg_relation_loss"]), 0.)
                end_states.append(generator.get_state())
        self.assertEqual(len(set(counts)), 1)
        self.assertTrue(all(torch.equal(end_states[0], state) for state in end_states))

    def test_trace_matches_actual_parent_draws_without_advancing_generator(self):
        model = prior("R2")
        generator = torch.Generator(device="cpu").manual_seed(991)
        original_draw = model._draw
        for _ in range(3):
            initial = generator.get_state().clone()
            gg, dg = edge_screen.traced_relation_draws(model, generator, count=5)
            self.assertTrue(torch.equal(initial, generator.get_state()))
            actual = []
            def observed(total, count, draw_generator, device):
                indices = original_draw(total, count, draw_generator, device)
                actual.append((total, indices.detach().cpu().numpy().copy()))
                return indices
            with mock.patch.object(model, "_draw", side_effect=observed):
                model.pretraining_loss(generator=generator, attribute_sample_size=8,
                    relation_sample_size=5, disease_attribute_samples_per_disease=8)
            self.assertEqual([x[0] for x in actual],
                [model.num_genes, model.gg_edge_index.shape[1], model.dg_edge_index.shape[1]])
            np.testing.assert_array_equal(gg, actual[1][1])
            np.testing.assert_array_equal(dg, actual[2][1])
            expected = torch.Generator(device="cpu"); expected.set_state(initial)
            torch.randint(0, 2**63 - 1, (3,), generator=expected, device="cpu")
            self.assertTrue(torch.equal(generator.get_state(), expected.get_state()))

    def test_empty_trace_preserves_generator_and_has_no_exposure(self):
        model = prior("R0")
        generator = torch.Generator(device="cpu").manual_seed(991)
        state = generator.get_state().clone()
        gg, dg = edge_screen.traced_relation_draws(model, generator)
        self.assertEqual((len(gg), len(dg)), (0, 0))
        self.assertTrue(torch.equal(generator.get_state(), state))


class ProgressTests(unittest.TestCase):
    def test_fifteen_run_count_and_training_elapsed_collision(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            with mock.patch.object(edge_screen.time, "monotonic", side_effect=[1000., 1009.]):
                progress = edge_screen.Progress(directory, settings())
                progress("E2_training", arm="R0", elapsed_seconds=123.)
            record = json.loads((Path(directory) / "status.json").read_text())
            self.assertEqual(record["total_runs"], 15)
            self.assertEqual(record["completed_runs"], 0)
            self.assertEqual(record["elapsed_seconds"], 9.)
            self.assertEqual(record["training_elapsed_seconds"], 123.)
            self.assertIs(record["automatic_followup_experiments"], False)

    def test_eta_uses_remaining_fifteen_runs_and_is_withheld_when_waiting(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            progress = edge_screen.Progress(directory, settings())
            progress.completed_runs = 4; progress.run_times = [60.]
            progress("E2_training")
            record = json.loads((Path(directory) / "status.json").read_text())
            self.assertEqual(record["estimated_remaining_seconds"], 660)
            self.assertTrue(record["ETA_KST"].endswith("+09:00"))
            progress("waiting_physical_gpu0_idle", available=False)
            record = json.loads((Path(directory) / "status.json").read_text())
            self.assertNotIn("ETA_KST", record)
            self.assertIn("GPU0 availability unknown", record["ETA_basis"])


class WorkerIdentityTests(unittest.TestCase):
    def test_exact_script_and_configuration_with_nonzombie_state_required(self):
        real_path = Path
        with tempfile.TemporaryDirectory() as directory:
            folder = real_path(directory)
            process = folder / "proc/123"; process.mkdir(parents=True)
            launch = folder / "launch.json"; launch.write_text('{"pid":123}')
            script = real_path("/v4/scripts/02_02_run_edge_screen.py")
            config = real_path("/v4/configs/edge_screen_20261202.json")
            def redirected(value):
                return folder / "proc" if value == "/proc" else real_path(value)
            for state, actual_script, actual_config, expected in (
                    ("S", script, config, True), ("R", script, config, True),
                    ("Z", script, config, False), ("X", script, config, False),
                    ("S", real_path(str(script) + ".other"), config, False),
                    ("S", script, real_path(str(config) + ".other"), False)):
                with self.subTest(state=state, script=str(actual_script), config=str(actual_config)):
                    args = ["/python", str(actual_script), "--worker", "--config", str(actual_config)]
                    (process / "cmdline").write_bytes(b"\0".join(s.encode() for s in args) + b"\0")
                    (process / "stat").write_text(f"123 (python (worker)) {state} 1 2 3\n")
                    with mock.patch.object(edge_screen, "Path", side_effect=redirected):
                        self.assertIs(edge_screen.worker_active(launch, script, config), expected)

    def test_missing_or_invalid_launch_and_process_are_not_active(self):
        with tempfile.TemporaryDirectory() as directory:
            launch = Path(directory) / "launch.json"
            self.assertFalse(edge_screen.worker_active(launch, Path("/script"), Path("/config")))
            launch.write_text("not json")
            self.assertFalse(edge_screen.worker_active(launch, Path("/script"), Path("/config")))
            launch.write_text('{"pid":9999999999}')
            self.assertFalse(edge_screen.worker_active(launch, Path("/script"), Path("/config")))


if __name__ == "__main__":
    unittest.main()
