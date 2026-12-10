"""Durable raw-embedding cursor and RNA-mask resume checks."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
from scipy import sparse
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ipsc_evaluation import encode


class Prior(nn.Module):
    def forward(self):
        return torch.zeros(3, 2)


class Encoder(nn.Module):
    def __init__(self, fail_after=None):
        super().__init__()
        self.diagnosis_head = nn.Linear(2, 2)
        self.prior = Prior(); self.calls = 0; self.fail_after = fail_after

    def forward(self, x, condition, mask=None, p=None):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated interrupted inference")
        return {"z": x[:, :2], "recon": x + 2.}


class EncodingTests(unittest.TestCase):
    def setUp(self):
        self.X = sparse.csr_matrix(np.arange(405 * 3, dtype=np.float32).reshape(405, 3))
        self.metadata = {key: np.zeros(405, dtype=np.float32 if key == "age" else np.int64)
                         for key in ("age", "sex", "region", "species", "dataset")}
        self.rows = np.arange(405, dtype=np.int64)

    def test_interrupted_uncommitted_tail_is_overwritten_and_padding_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                encode(Encoder(201), self.X, self.metadata, self.rows, directory, {"checkpoint": "A"}, batch_size=2)
            cursor = json.loads((Path(directory) / "cursor.json").read_text())
            self.assertEqual(cursor["cells_completed"], 400)
            array = np.load(Path(directory) / "embeddings_FP32.npy", mmap_mode="r+"); array[400] = -999.; array.flush()
            result, cursor = encode(Encoder(), self.X, self.metadata, self.rows, directory, {"checkpoint": "A"}, batch_size=2)
            self.assertTrue(cursor["complete"]); self.assertEqual(result.shape, (405, 2))
            np.testing.assert_array_equal(result, self.X.toarray()[:, :2])

    def test_committed_corruption_and_changed_checkpoint_cannot_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                encode(Encoder(200), self.X, self.metadata, self.rows, directory, {"checkpoint": "A"}, batch_size=2)
            with self.assertRaisesRegex(ValueError, "identity"):
                encode(Encoder(), self.X, self.metadata, self.rows, directory, {"checkpoint": "B"}, batch_size=2)
            array = np.load(Path(directory) / "embeddings_FP32.npy", mmap_mode="r+"); array[0] = 0.; array.flush()
            with self.assertRaisesRegex(ValueError, "prefix"):
                encode(Encoder(), self.X, self.metadata, self.rows, directory, {"checkpoint": "A"}, batch_size=2)

    def test_completed_content_and_row_order_are_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            encode(Encoder(), self.X, self.metadata, self.rows, directory, {"checkpoint": "A"}, batch_size=16)
            with self.assertRaisesRegex(ValueError, "identity"):
                encode(Encoder(), self.X, self.metadata, self.rows[::-1], directory, {"checkpoint": "A"}, batch_size=16)

    def test_masked_rna_error_counts_only_unpadded_cells(self):
        with tempfile.TemporaryDirectory() as directory:
            result, cursor = encode(Encoder(), self.X, self.metadata, self.rows[:7], directory,
                {"checkpoint": "A"}, batch_size=4, masked_reconstruction=True, mask_ratio=1.)
            self.assertEqual(cursor["reconstruction_masked_values"], 7 * 3)
            self.assertEqual(cursor["reconstruction_sum_squared_error"], 4. * 7 * 3)


if __name__ == "__main__":
    unittest.main()
