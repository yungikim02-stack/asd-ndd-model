"""Focused regression checks for portable metadata inspection of large H5ADs."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/02_data/inspect_100line_h5ad.py"
SPEC = importlib.util.spec_from_file_location("inspect_100line_h5ad", SCRIPT)
INSPECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSPECT)


def strings(group, key, values):
    node = group.create_dataset(key, data=np.asarray(values, dtype=object), dtype=h5py.string_dtype("utf-8"))
    node.attrs["encoding-type"] = "string-array"
    return node


def categorical(group, key, categories, codes):
    node = group.create_group(key)
    node.attrs["encoding-type"] = "categorical"
    strings(node, "categories", categories)
    node.create_dataset("codes", data=np.asarray(codes, dtype=np.int16))
    return node


class InspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.h5ad"
        self.output = self.root / "audit"
        self.qc = self.root / "LiangDuan_100line_cell_counts_qc.tsv"
        self.rows = [
            {"donor": donor, "cell_subtype": subtype, "activation_time": time, "diagnosis_label": dx, "batch": batch, "n_cells": 1}
            for donor, dx, batch in [("001", "control", "018"), ("002", "SCZ", "019")]
            for subtype, time in [("GABA", "0hr"), ("GLU", "1hr"), ("GABA", "6hr")]
        ]
        with h5py.File(self.input, "w") as source:
            obs, var = source.create_group("obs"), source.create_group("var")
            obs.attrs["_index"], var.attrs["_index"] = "cell_id", "gene_id"
            strings(obs, "cell_id", [f"cell_{i}" for i in range(6)])
            strings(var, "gene_id", ["ENSG001", "ENSG002", "ENSG003"])
            categorical(obs, "donor", ["001", "002"], [0, 0, 0, 1, 1, 1])
            categorical(obs, "diagnosis_label", ["control", "SCZ"], [0, 0, 0, 1, 1, 1])
            categorical(obs, "activation_time", ["0hr", "1hr", "6hr"], [0, 1, 2, 0, 1, 2])
            strings(obs, "cell_subtype", [row["cell_subtype"] for row in self.rows])
            strings(obs, "fine.cell.type", ["Inhibitory", "Excitatory", "Inhibitory"] * 2)
            strings(obs, "batch", [row["batch"] for row in self.rows])
            strings(obs, "contains_RORB_MEF2C_TCF4_KO", ["not_available"] * 6)
            obs.create_dataset("aff", data=[0, 0, 0, 1, 1, 1])
            source.create_dataset("X", data=np.full((6, 3), -0.25))
            layers = source.create_group("layers")
            counts = layers.create_group("counts")
            counts.attrs["encoding-type"] = "csc_matrix"
            counts.attrs["shape"] = [6, 3]
            counts.create_dataset("data", data=np.arange(1, 7, dtype=float), compression="gzip", chunks=(2,))
            counts.create_dataset("indices", data=np.arange(6))
            counts.create_dataset("indptr", data=[0, 2, 4, 6])
            layers.create_dataset("lognorm", data=np.full((6, 3), 0.5))
            uns = source.create_group("uns")
            uns.create_dataset("matrix_notes", data="X is normalized; raw counts are in layers/counts", dtype=h5py.string_dtype())
        self.write_qc()

    def write_qc(self):
        with self.qc.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(self.rows)

    def run_audit(self, **kwargs):
        return INSPECT.audit(self.input, self.output, **kwargs)

    def test_metadata_only_does_not_read_expression_and_preserves_source(self):
        original_sha = hashlib.sha256(self.input.read_bytes()).hexdigest()
        getitem = h5py.Dataset.__getitem__

        def guard(node, key, *args, **kwargs):
            if node.name == "/X" or node.name.startswith("/layers/"):
                raise AssertionError(f"Expression payload read in metadata-only mode: {node.name}")
            return getitem(node, key, *args, **kwargs)

        with mock.patch.object(h5py.Dataset, "__getitem__", guard):
            report = self.run_audit()
        self.assertEqual(report["errors"], [])
        self.assertEqual((report["n_cells"], report["n_genes"]), (6, 3))
        self.assertEqual(report["donors"]["by_original_diagnosis"], {"control": 1, "SCZ": 1})
        self.assertEqual(report["matrix_value_validation"], "not_checked")
        self.assertEqual(report["qc_table"]["mismatching_groups"], 0)
        self.assertEqual(report["doublet_evidence"]["singlet_status"], "unknown_no_doublet_columns")
        self.assertIn("018", report["batch_diagnosis_coverage"]["batch"]["single_diagnosis_batches"])
        self.assertIn("fine.cell.type", report["metadata_candidates"]["type"])
        self.assertTrue(any("confounding" in warning for warning in report["warnings"]))
        self.assertEqual(hashlib.sha256(self.input.read_bytes()).hexdigest(), original_sha)
        self.assertEqual(json.loads((self.output / "inspection.json").read_text())["errors"], [])
        self.assertIn("\t018\t", (self.output / "donor_time_type_batch_diagnosis_counts.tsv").read_text())

    def test_categorical_missing_and_invalid_codes_never_index_last_category(self):
        with h5py.File(self.input, "a") as source:
            node = categorical(source, "problem", ["control", "SCZ"], [0, -1, 1, -2, 7])
            values, errors = INSPECT.read_vector(node)
        self.assertEqual(values.tolist(), ["control", None, "SCZ", None, None])
        self.assertEqual(len(errors), 1)
        self.assertIn("2 categorical codes out of range", errors[0])

    def test_nullable_mask_and_conversion_missing_literal(self):
        with h5py.File(self.input, "a") as source:
            node = source.create_group("nullable")
            node.attrs["encoding-type"] = "nullable-string-array"
            strings(node, "values", ["018", "019", "not_available", "0"])
            node.create_dataset("mask", data=[False, True, False, False])
            values, errors = INSPECT.read_vector(node)
        self.assertEqual(values.tolist(), ["018", None, None, "0"])
        self.assertEqual(errors, [])

    def test_diagnosis_conflict_across_time_is_not_hidden_by_join(self):
        with h5py.File(self.input, "a") as source:
            source["obs/diagnosis_label/codes"][1] = 1
        report = self.run_audit()
        self.assertEqual(report["donors"]["diagnosis_conflicts"], ["001"])
        self.assertEqual(report["donors"]["donor_time_diagnosis_conflicts"], [])
        self.assertEqual(report["analysis_ready"], False)
        self.assertTrue(any("across cells/times" in message for message in report["errors"]))

    def test_donor_time_conflict_and_partial_missing_are_both_reported(self):
        with h5py.File(self.input, "a") as source:
            source["obs/activation_time/codes"][1] = 0
            source["obs/diagnosis_label/codes"][1] = 1
            source["obs/diagnosis_label/codes"][2] = -1
        report = self.run_audit()
        self.assertEqual(report["donors"]["donor_time_diagnosis_conflicts"], [["001", "0hr"]])
        self.assertEqual(report["donors"]["cells_by_original_diagnosis"]["<MISSING>"], 1)
        self.assertEqual(report["n_cells"], 6)
        self.assertTrue(any("Missing values in selected diagnosis" in message for message in report["errors"]))

    def test_qc_group_mismatch_is_detected_even_when_total_is_correct(self):
        self.rows[0]["n_cells"], self.rows[1]["n_cells"] = 0, 2
        self.write_qc()
        report = self.run_audit()
        self.assertTrue(report["qc_table"]["total_matches_h5ad"])
        self.assertEqual(report["qc_table"]["mismatching_groups"], 2)
        self.assertEqual(report["status"], "needs_correction")

    def test_duplicate_ids_and_sparse_shape_mismatch_are_rejected(self):
        with h5py.File(self.input, "a") as source:
            source["obs/cell_id"][1] = "cell_0"
            source["var/gene_id"][1] = "ENSG001"
            source["layers/counts"].attrs["shape"] = [6, 4]
        report = self.run_audit()
        self.assertEqual(report["cell_ids"]["duplicate_ids"], 1)
        self.assertEqual(report["gene_ids"]["duplicate_ids"], 1)
        self.assertTrue(any("Matrix shape mismatch" in message for message in report["errors"]))
        self.assertTrue(any("indptr length mismatch" in message for message in report["errors"]))

    def test_counts_sampling_is_explicit_bounded_and_does_not_validate_whole_matrix(self):
        report = self.run_audit(sample_count_values=4)
        sample = report["counts_value_sample"]
        self.assertEqual(sample["sampled_values"], 4)
        self.assertEqual(sample["full_matrix_validity"], "not_checked")
        self.assertTrue(sample["integer_valued"])
        spans = sample["storage_value_windows_start_stop"]
        self.assertLessEqual(len(spans), 16)
        self.assertEqual(sum(stop - start for start, stop in spans), 4)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        self.assertEqual(report["errors"], [])
        with h5py.File(self.input, "a") as source:
            source["layers/counts/data"][0] = -1.5
        bad = INSPECT.audit(self.input, self.root / "bad_sample", sample_count_values=20)
        self.assertFalse(bad["counts_value_sample"]["nonnegative"])
        self.assertFalse(bad["counts_value_sample"]["integer_valued"])
        self.assertTrue(any("invalid count values" in message for message in bad["errors"]))

    def test_missing_counts_layer_does_not_fall_back_to_X_or_raw(self):
        with h5py.File(self.input, "a") as source:
            del source["layers/counts"]
        getitem = h5py.Dataset.__getitem__

        def guard(node, key, *args, **kwargs):
            if node.name == "/X" or node.name.startswith("/layers/"):
                raise AssertionError("X or lognorm incorrectly treated as raw counts")
            return getitem(node, key, *args, **kwargs)

        with mock.patch.object(h5py.Dataset, "__getitem__", guard):
            report = self.run_audit(sample_count_values=100)
        self.assertNotIn("counts_value_sample", report)
        self.assertEqual(report["matrix_value_validation"], "not_checked")
        self.assertTrue(any("X/raw were not assumed" in message for message in report["warnings"]))

    def test_missing_input_produces_error_report_without_fabricating_counts(self):
        report = INSPECT.audit(self.root / "missing.h5ad", self.output)
        self.assertEqual(report["status"], "needs_correction")
        self.assertNotIn("n_cells", report)
        self.assertTrue((self.output / "inspection.json").is_file())


if __name__ == "__main__":
    unittest.main()
