"""Durable embedding resumes must preserve both rows and frozen identities."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.diagnostic_reevaluation import encode_resumable


class DiagnosticResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.rows = np.arange(19, dtype=np.int64)
        self.calls = []

    def tearDown(self):
        self.temporary.cleanup()

    def encode(self, rows):
        self.calls.append(rows.copy())
        return np.column_stack((rows, -rows)).astype(np.float32)

    def run_encoding(self, **kwargs):
        options = dict(arm="v1", epoch=1, width=2, snapshot_batches=1)
        options.update(kwargs)
        return encode_resumable(self.encode, self.rows, self.directory, "train",
                                {"checkpoint": "A", "backend": "CPU-FP32-B8"},
                                lambda *args, **facts: None, **options)

    def test_interrupted_prefix_resumes_and_final_batch_is_padded(self):
        _, cursor = self.run_encoding(max_batches=1)
        self.assertEqual(cursor["cells_completed"], 8)
        self.assertFalse(cursor["complete"])
        output, cursor = self.run_encoding()
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(cursor["complete"])
        np.testing.assert_array_equal(output, np.column_stack((self.rows, -self.rows)).astype(np.float32))
        np.testing.assert_array_equal(self.calls[-1], [16, 17, 18, 18, 18, 18, 18, 18])
        # A completed artifact is verified and returned without new inference.
        self.run_encoding()
        self.assertEqual(len(self.calls), 3)

    def test_uncommitted_tail_is_overwritten_after_encoder_interruption(self):
        self.run_encoding(max_batches=1)
        output = np.lib.format.open_memmap(self.directory / "train_embeddings_FP32.npy", mode="r+")
        output[8:] = 9999
        output.flush()
        output, _ = self.run_encoding()
        np.testing.assert_array_equal(output, np.column_stack((self.rows, -self.rows)).astype(np.float32))

    def test_changed_checkpoint_or_row_order_cannot_resume(self):
        self.run_encoding(max_batches=1)
        with self.assertRaisesRegex(ValueError, "identity"):
            encode_resumable(self.encode, self.rows, self.directory, "train", {"checkpoint": "B"},
                             lambda *args, **facts: None, arm="v1", epoch=1, width=2)
        self.rows = self.rows[::-1]
        with self.assertRaisesRegex(ValueError, "identity"):
            self.run_encoding()

    def test_committed_prefix_corruption_is_rejected(self):
        self.run_encoding(max_batches=1)
        output = np.lib.format.open_memmap(self.directory / "train_embeddings_FP32.npy", mode="r+")
        output[0, 0] += 1
        output.flush()
        with self.assertRaisesRegex(ValueError, "prefix changed"):
            self.run_encoding()

    def test_completed_artifact_corruption_is_rejected(self):
        self.run_encoding()
        output = np.lib.format.open_memmap(self.directory / "train_embeddings_FP32.npy", mode="r+")
        output[-1, 1] += 1
        output.flush()
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.run_encoding()


if __name__ == "__main__":
    unittest.main()
