"""Scientific boundary checks for CSC readouts and group-safe source preparation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


MODULE = Path(__file__).resolve().parents[1] / "src/duan_v3/preparation.py"
SPEC = importlib.util.spec_from_file_location("duan_preparation", MODULE)
PREP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREP)


def write_csc(handle, matrix):
    matrix = sparse.csc_matrix(matrix)
    node = handle.create_group("counts")
    node.attrs["encoding-type"] = "csc_matrix"
    node.attrs["shape"] = matrix.shape
    node.create_dataset("data", data=matrix.data.astype(np.float64))
    node.create_dataset("indices", data=matrix.indices)
    node.create_dataset("indptr", data=matrix.indptr)
    return node


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_ambiguous_symbol_not_guessed_and_collisions_rejected(self):
        aligned, table = PREP.build_mapping(["A", "B", "C"], ["ENSG1", "ENSG2"],
                np.asarray([[1, 2], [3, 4]], dtype=np.float32),
                {"A": ["ENSG1"], "B": ["ENSG1", "ENSG2"]})
        np.testing.assert_array_equal(aligned, [[1, 2], [0, 0], [0, 0]])
        self.assertEqual(table.mapping_status.tolist(), ["exact_unambiguous_reference_symbol", "ambiguous_reference_symbol", "unmatched_symbol"])
        with self.assertRaisesRegex(ValueError, "Multiple source features"):
            PREP.build_mapping(["A", "alias"], ["ENSG1"], np.ones((1, 2)), {"A": ["ENSG1"], "alias": ["ENSG1"]})

    def test_stream_matches_dense_formula_full_denominator_including_zero_prior_gene(self):
        counts = np.asarray([[4, 0, 10, 1], [1, 2, 0, 5], [0, 2, 3, 1]], dtype=np.float64)
        vectors = np.asarray([[1, 2], [3, -2], [0, 0], [2, 1]], dtype=np.float32)
        totals = counts.sum(1)
        expected_weights = np.log1p(counts.astype(np.float32) * np.asarray(10000. / totals, dtype=np.float32)[:, None])
        expected = expected_weights @ vectors / expected_weights.sum(1)[:, None]
        with h5py.File(self.root / "source.h5", "w") as handle:
            node = write_csc(handle, counts)
            result = PREP.stream_readout(node, vectors, totals, self.root / "readouts.npy", max_genes=1, max_nnz=4)
        actual = np.load(self.root / "readouts.npy")
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
        dropped = expected_weights[:, [0, 1, 3]] @ vectors[[0, 1, 3]] / expected_weights[:, [0, 1, 3]].sum(1)[:, None]
        self.assertFalse(np.allclose(actual, dropped))
        self.assertTrue(result["all_source_count_values_validated"])
        self.assertTrue(result["nCount_RNA_matches_full_counts_exactly"])
        self.assertEqual(result["stored_values"], int(np.count_nonzero(counts)))
        self.assertEqual(result["matched_gene_count"], 3)

    def test_wrong_metadata_library_total_fails_before_output_commit(self):
        with h5py.File(self.root / "source.h5", "w") as handle:
            node = write_csc(handle, [[1, 2], [3, 4]])
            with self.assertRaisesRegex(ValueError, "differs from full raw counts"):
                PREP.stream_readout(node, np.ones((2, 3)), [3, 8], self.root / "readouts.npy")
        self.assertFalse((self.root / "readouts.npy").exists())

    def test_full_count_invalid_value_and_csc_corruption_detected(self):
        with h5py.File(self.root / "source.h5", "w") as handle:
            node = write_csc(handle, [[1, 2], [3, 4]])
            node["data"][2] = 2.5
            with self.assertRaisesRegex(ValueError, "Invalid raw count"):
                list(PREP.csc_blocks(node))
            node["data"][2] = 2
            node["indices"][1] = 8
            with self.assertRaisesRegex(ValueError, "row index"):
                list(PREP.csc_blocks(node))

    def test_zero_columns_and_small_chunk_limits_terminate_and_match(self):
        counts = np.asarray([[1, 0, 2, 0], [0, 0, 3, 0]], dtype=float)
        vectors = np.asarray([[1, 0], [0, 1], [2, 3], [2, 2]], dtype=np.float32)
        with h5py.File(self.root / "source.h5", "w") as handle:
            node = write_csc(handle, counts)
            chunks = list(PREP.csc_blocks(node, max_nnz=1, max_genes=1))
            self.assertEqual([(start, stop) for start, stop, *_ in chunks], [(0, 1), (1, 2), (2, 3), (3, 4)])
            PREP.stream_readout(node, vectors, counts.sum(1), self.root / "readouts.npy", max_genes=1)
        self.assertTrue(np.isfinite(np.load(self.root / "readouts.npy")).all())

    def make_metadata(self):
        rows = []
        for group in range(20):
            for case, diagnosis in enumerate(["control", "SCZ"]):
                donor = f"D{group:02}_{case}"
                for time in ["0hr", "1hr", "6hr"]:
                    for kind in ["GABA", "NEFM+ glut", "NEFM- glut", "glut?", "unidentified"]:
                        for replicate in range(3):
                            rows.append({"cell_id": f"{donor}_{time}_{kind}_{replicate}", "donor": donor,
                                "diagnosis_label": diagnosis, "activation_time": time, "cell_subtype": kind,
                                "batch": "018", "coculture_batch": f"P{group:02}", "library_group": f"P{group:02}_{time}"})
        return pd.DataFrame(rows)

    def test_co_culture_donor_times_disjoint_and_ambiguous_types_remain_readout_only(self):
        original = self.make_metadata()
        metadata, donors, policy = PREP.normalize_metadata(original, split_seed=7)
        self.assertEqual(len(metadata), len(original))
        self.assertTrue(metadata.groupby("donor_id").heldout_split.nunique().eq(1).all())
        self.assertTrue(metadata.groupby("pool_id").heldout_split.nunique().eq(1).all())
        self.assertEqual(set(metadata.heldout_split), {"train", "val", "test"})
        self.assertEqual(set(metadata.loc[metadata.model_split.ne("readout_only"), "cell_type"]), PREP.CERTAIN_TYPES)
        self.assertTrue(metadata.loc[metadata.cell_type.isin(["glut?", "unidentified"]), "model_split"].eq("readout_only").all())
        self.assertTrue(metadata.batch.eq("018").all())
        self.assertTrue(metadata.groupby("donor_id").condition.nunique().eq(3).all())
        self.assertEqual(policy["culture_components"], 20)
        count = pd.crosstab(donors.heldout_split, donors.diagnosis)
        self.assertTrue(count.ge(2).all().all())
        again, *_ = PREP.normalize_metadata(original, split_seed=7)
        pd.testing.assert_series_equal(metadata.heldout_split, again.heldout_split)

    def test_clinical_conflict_across_time_is_rejected(self):
        frame = self.make_metadata()
        frame.loc[frame.donor.eq("D00_0") & frame.activation_time.eq("6hr"), "diagnosis_label"] = "SCZ"
        with self.assertRaisesRegex(ValueError, "clinical labels conflict"):
            PREP.normalize_metadata(frame)

    def test_categorical_missing_never_becomes_last_label(self):
        with h5py.File(self.root / "cats.h5", "w") as handle:
            node = handle.create_group("labels")
            node.create_dataset("categories", data=np.asarray(["control", "SCZ"], dtype=object), dtype=h5py.string_dtype())
            node.create_dataset("codes", data=[0, -1, 1])
            self.assertEqual(PREP.read_vector(node).tolist(), ["control", None, "SCZ"])
            node["codes"][1] = -2
            with self.assertRaisesRegex(ValueError, "Invalid categorical"):
                PREP.read_vector(node)

    def test_end_to_end_preparation_preserves_every_cell_and_validates_cached_artifacts(self):
        frame = self.make_metadata()
        source = self.root / "input.h5ad"
        symbols = np.asarray(["A", "B", "unresolved"])
        with h5py.File(source, "w") as handle:
            obs, var = handle.create_group("obs"), handle.create_group("var")
            obs.attrs["_index"] = "_index"
            for key in frame:
                obs.create_dataset("_index" if key == "cell_id" else key,
                    data=frame[key].to_numpy(dtype=object), dtype=h5py.string_dtype())
            obs.create_dataset("nCount_RNA", data=np.full(len(frame), 3.0))
            var.create_dataset("_index", data=symbols.astype(object), dtype=h5py.string_dtype())
            write_csc(handle, np.ones((len(frame), 3)))
            handle.create_group("layers")
            handle.move("counts", "layers/counts")
        aligned, mapping = PREP.build_mapping(symbols, ["ENSG1", "ENSG2"],
                    np.asarray([[1, 2], [3, 4]], dtype=np.float32), {"A": ["ENSG1"], "B": ["ENSG2"]})
        bundle = self.root / "prior.npz"
        np.savez(bundle, gene_ids=symbols, embeddings=aligned,
            mapped_prior_gene_ids=mapping.mapped_prior_gene_id.to_numpy(dtype=str),
            mapping_status=mapping.mapping_status.to_numpy(dtype=str), prior_rows=mapping.prior_row.to_numpy())
        before = PREP.sha(source)
        result = PREP.prepare(source, bundle, self.root / "prepared", max_genes=1)
        self.assertEqual(result["cells"], len(frame))
        self.assertEqual(result["num_classes"], 2)
        self.assertTrue(result["counts_validation"]["nCount_RNA_matches_full_counts_exactly"])
        self.assertEqual(np.load(result["readouts_path"]).shape, (len(frame), 2))
        self.assertEqual(PREP.sha(source), before)
        self.assertEqual(PREP.prepare(source, bundle, self.root / "prepared")["complete"], True)
        with (self.root / "prepared/genes.tsv").open("a") as handle:
            handle.write("corruption\n")
        with self.assertRaisesRegex(ValueError, "Prepared artifact changed"):
            PREP.prepare(source, bundle, self.root / "prepared")


if __name__ == "__main__":
    unittest.main()
