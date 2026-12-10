"""Check interrupted embedding-export recovery with tiny CPU-only fixtures."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch
from torch import nn

PATH = Path(__file__).resolve().parents[1] / "src/disease_text_views/workflow.py"
SPEC = importlib.util.spec_from_file_location("v4_workflow_recovery", PATH)
workflow = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(workflow)


class TinyClassifier(nn.Module):
    """Dropout makes accidentally verifying in training mode observable."""

    disease_dim = 3

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(2, 3), nn.Dropout(.75))
        with torch.no_grad():
            self.encoder[0].weight.copy_(torch.tensor([[1., 2.], [-1., .5], [.25, -2.]]))
            self.encoder[0].bias.copy_(torch.tensor([.1, -.2, .3]))
        self.calls = []

    def forward_readout_cells(self, values):
        self.calls.append((len(values), self.training, torch.is_grad_enabled()))
        return {"cell_embedding": self.encoder(values)}


def selected_embeddings(model, cache):
    previous = model.training
    model.eval()
    try:
        with torch.no_grad():
            return model.forward_readout_cells(torch.from_numpy(cache.copy()))[
                "cell_embedding"].numpy().copy()
    finally:
        model.train(previous)


class WorkflowRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "cell_embeddings.npy"
        self.cache = np.array([[1., 2.], [-1., 3.], [2., -2.], [.5, 1.]], dtype=np.float32)
        self.model = TinyClassifier()
        self.export = Mock(return_value={"new_export": True})
        self.deps = {"np": np, "torch": torch,
                     "training": SimpleNamespace(export_cell_embeddings=self.export)}
        self.progress = Mock()

    def recover(self, model=None):
        return workflow.export_or_verify_embeddings(
            self.model if model is None else model, self.cache, self.path,
            self.deps, "cpu", self.progress)

    def save_selected(self):
        np.save(self.path, selected_embeddings(self.model, self.cache))
        self.model.calls.clear()

    def test_first_export_delegates_without_reimplementing_or_changing_mode(self):
        result = self.recover()
        self.assertEqual(result, {"new_export": True})
        self.export.assert_called_once_with(self.model, self.cache, self.path,
                                           device="cpu", progress=self.progress)
        self.assertTrue(self.model.training)
        self.assertEqual(self.model.calls, [])
        self.progress.assert_not_called()

    def test_uncommitted_completed_export_reused_for_same_selected_checkpoint(self):
        self.save_selected()
        checkpoint = copy.deepcopy(self.model.state_dict())
        reloaded = TinyClassifier()
        reloaded.load_state_dict(checkpoint, strict=True)
        original_bytes = self.path.read_bytes()
        original_mtime = self.path.stat().st_mtime_ns
        self.assertFalse((self.path.parent / "run_manifest.json").exists())

        self.recover(reloaded)

        self.export.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original_bytes)
        self.assertEqual(self.path.stat().st_mtime_ns, original_mtime)
        self.assertTrue(reloaded.training)
        self.assertEqual(reloaded.calls, [(len(self.cache), False, False)])
        self.progress.assert_called_once_with(dict(
            stage="cell_embedding_export_verified", processed_cells=len(self.cache),
            total_cells=len(self.cache), reused_complete_export=True))

    def test_export_from_different_selected_checkpoint_is_rejected(self):
        self.save_selected()
        different = TinyClassifier()
        different.load_state_dict(copy.deepcopy(self.model.state_dict()), strict=True)
        with torch.no_grad():
            different.encoder[0].bias[0].add_(.1)
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            self.recover(different)
        self.assertTrue(different.training)
        self.assertEqual(self.path.read_bytes(), original)
        self.export.assert_not_called()
        self.progress.assert_not_called()

    def test_wrong_shape_or_dtype_is_rejected_without_overwriting(self):
        for values in (np.zeros((len(self.cache), 2), dtype=np.float32),
                       np.zeros((len(self.cache) - 1, 3), dtype=np.float32),
                       np.zeros((len(self.cache), 3), dtype=np.float64),
                       np.zeros((len(self.cache), 3), dtype=np.int32)):
            with self.subTest(shape=values.shape, dtype=values.dtype):
                np.save(self.path, values)
                original = self.path.read_bytes()
                with self.assertRaisesRegex(ValueError, "shape/dtype"):
                    self.recover()
                self.assertEqual(self.path.read_bytes(), original)
                self.assertTrue(self.model.training)
                self.assertEqual(self.model.calls, [])
        self.export.assert_not_called()
        self.progress.assert_not_called()

    def test_even_one_float32_step_difference_or_nonfinite_value_is_rejected(self):
        selected = selected_embeddings(self.model, self.cache)
        for changed in (np.nextafter(selected[-1, -1], np.float32(np.inf)),
                        np.float32(np.nan), np.float32(np.inf)):
            with self.subTest(changed=changed):
                values = selected.copy()
                values[-1, -1] = changed
                np.save(self.path, values)
                with self.assertRaisesRegex(ValueError, "selected checkpoint"):
                    self.recover()
                self.assertTrue(self.model.training)
        self.export.assert_not_called()

    def test_training_and_eval_modes_restored_when_forward_fails(self):
        self.save_selected()
        for training in (True, False):
            with self.subTest(training=training):
                self.model.train(training)
                with unittest.mock.patch.object(self.model, "forward_readout_cells",
                        side_effect=RuntimeError("intentional inference failure")):
                    with self.assertRaisesRegex(RuntimeError, "intentional inference failure"):
                        self.recover()
                self.assertEqual(self.model.training, training)
        self.export.assert_not_called()

    def test_mode_restored_when_progress_callback_fails(self):
        self.save_selected()
        self.progress.side_effect = RuntimeError("intentional progress failure")
        with self.assertRaisesRegex(RuntimeError, "intentional progress failure"):
            self.recover()
        self.assertTrue(self.model.training)
        self.export.assert_not_called()

    def test_every_row_checked_including_rows_after_first_chunk(self):
        # A short verification probe would miss this mismatch in the last chunk.
        self.cache = np.tile(self.cache[:1], (16385, 1))
        first = selected_embeddings(self.model, self.cache[:16384])
        last = selected_embeddings(self.model, self.cache[16384:])
        values = np.concatenate((first, last))
        values[-1, -1] += np.float32(1.)
        np.save(self.path, values)
        self.model.calls.clear()
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            self.recover()
        self.assertEqual(self.model.calls, [(16384, False, False), (1, False, False)])
        self.assertTrue(self.model.training)
        self.export.assert_not_called()
        self.progress.assert_not_called()


if __name__ == "__main__":
    unittest.main()
