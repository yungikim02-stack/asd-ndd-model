"""Train-only preprocessing and held-out diagnosis lock for iPSC RNA."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ipsc_data as data


def metadata_fixture():
    donors = ["A", "A", "A", "B", "V", "V", "V", "T", "T", "T"]
    split = ["train"] * 4 + ["val"] * 3 + ["test"] * 3
    age = [20.] * 3 + [40.] + [200.] * 3 + [400.] * 3
    frame = pd.DataFrame({"cell_id": [f"cell{i}" for i in range(10)], "master_row": range(10),
        "donor_id": donors, "diagnosis": ["Control"] * 3 + ["SCZ"] + ["Control"] * 3 + ["SCZ"] * 3,
        "heldout_split": split, "split_group_id": ["group" + donor for donor in donors],
        "age": age, "sex": ["F"] * 3 + ["M"] * 7,
        "condition": ["0h", "1h", "6h", "0h", "0h", "1h", "6h", "0h", "1h", "6h"],
        "batch": [18] * 4 + [99] * 3 + [18] * 3,
        "cell_type_original": ["GABA"] * 9 + ["unidentified"],
        "supervised_eligible": [True] * 9 + [False], "diagnosis_eligible": [True] * 9 + [False]})
    table = frame[["donor_id", "diagnosis", "heldout_split", "split_group_id"]].drop_duplicates()
    return frame, table


class TrainOnlyMetadataTests(unittest.TestCase):
    def test_age_uses_equal_train_donors_and_batch_vocabulary_is_train_only(self):
        frame, donor_table = metadata_fixture()
        result = (frame, None, donor_table, None, {"cell_order_sha256": "fixed"}, {})
        with TemporaryDirectory() as temporary, patch.object(data, "verified_references", return_value=result):
            root = Path(temporary)
            manifest = data.prepare_metadata(root, root)
            with np.load(root / "metadata.npz") as arrays:
                self.assertEqual(arrays["diagnosis"].shape, (10,))
                np.testing.assert_array_equal(arrays["age"][:4], [-1., -1., -1., 1.])
                np.testing.assert_array_equal(arrays["dataset"][4:7], [0, 0, 0])
                self.assertEqual(int(arrays["cell_type"][-1]), -1)
                self.assertFalse(bool(arrays["diagnosis_eligible"][-1]))
                self.assertEqual(len(arrays["source_row"]), 10)
            self.assertEqual(manifest["age"]["mean"], 30.)
            self.assertEqual(manifest["age"]["std"], 10.)
            self.assertEqual(data.read(root / "names.json")["dataset"], ["UNK", "018"])

    def test_missing_age_is_zero_without_heldout_refitting(self):
        frame, donor_table = metadata_fixture()
        frame.loc[4, "age"] = np.nan
        result = (frame, None, donor_table, None, {"cell_order_sha256": "fixed"}, {})
        with TemporaryDirectory() as temporary, patch.object(data, "verified_references", return_value=result):
            root = Path(temporary)
            manifest = data.prepare_metadata(root, root)
            with np.load(root / "metadata.npz") as arrays:
                self.assertEqual(float(arrays["age"][4]), 0.)
            self.assertEqual(manifest["age"]["mean"], 30.)
            self.assertEqual(manifest["age"]["missing_cells"], 1)


class DataLoadTests(unittest.TestCase):
    def cache(self, directory):
        sparse.save_npz(directory / "expression.npz", sparse.csr_matrix(np.eye(2, dtype=np.float32)))
        np.savez(directory / "metadata.npz", diagnosis=np.array([0, 1]), fold=np.array([2, 0]))
        data.write(directory / "names.json", {"diagnosis": ["Control", "SCZ"]})
        data.write(directory / "manifest.json", {"complete": True, "files": {
            name: {"sha256": data.sha(directory / name)} for name in ["expression.npz", "metadata.npz", "names.json"]}})

    def test_test_labels_are_masked_by_default_without_changing_source(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); self.cache(root)
            digest = data.sha(root / "metadata.npz")
            _, metadata, _, _ = data.load_data(root)
            np.testing.assert_array_equal(metadata["diagnosis"], [0, -1])
            _, unmasked, _, _ = data.load_data(root, mask_test_diagnosis=False)
            np.testing.assert_array_equal(unmasked["diagnosis"], [0, 1])
            self.assertEqual(data.sha(root / "metadata.npz"), digest)

    def test_changed_expression_cache_is_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); self.cache(root)
            with (root / "expression.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                data.load_data(root)


if __name__ == "__main__":
    unittest.main()
