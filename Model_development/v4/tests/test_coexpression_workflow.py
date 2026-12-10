"""RNA payload isolation and gene/donor alignment on a tiny synthetic H5AD."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "src"))

from disease_text_views.coexpression import (
    build_training_pseudobulk, candidate_correlations, donor_means,
    selected_count_chunks,
)


def write_fixture(root):
    genes = ["ENSG_Z", "ENSG_C", "ENSG_A", "ENSG_X", "ENSG_B"]
    counts = np.array([[1, 0, 3, 0, 2], [0, 1, 0, 0, 0],
                       [0, 4, 0, 2, 0], [2, 0, 1, 3, 0],
                       [0, 0, 1, 0, 0], [1, 0, 0, 0, 0],
                       [3, 2, 0, 0, 1], [0, 1, 0, 0, 0]], dtype=np.float64)
    selected = np.array([0, 2, 3, 6])
    heldout = np.setdiff1d(np.arange(8), selected)
    # NaN in every held-out payload value catches accidental global validation
    # or aggregation, while the HDF5 read spy below also rejects discarded reads.
    counts[heldout] = np.nan
    x = sparse.csr_matrix(counts)
    donors = ["D_A", "D_EXAMPLE005", "D_B", "D_A", "D_BAD", "D_EXAMPLE006", "D_B", "D_EXAMPLE007"]
    obs = pd.DataFrame({"age": [34, np.nan, 55, 34, np.nan, np.nan, 55, np.nan],
                        "sex": ["F", "", "M", "F", "", "", "M", ""]},
                       index=[f"cell_{i}" for i in range(8)])
    var = pd.DataFrame({"symbol": ["Z", "C", "A", "X", "B"],
                        "biotype": "protein_coding", "chr": ["2", "1", "9", "3", "X"]},
                       index=pd.Index(genes, name="feature_id"))
    filename = root / "synthetic.h5ad"
    ad.AnnData(X=x, obs=obs, var=var).write_h5ad(filename)
    metadata = pd.DataFrame({"cell_id": obs.index, "source_row": np.arange(8),
        "donor_id": donors, "dataset": ["study_B" if d == "D_B" else "study_A" for d in donors],
        "broad_cell_type": ["Pvalb" if d == "D_B" else "IT" for d in donors],
        "coarse_region": ["ACC" if d == "D_B" else "PFC" for d in donors],
        "model_split": ["train" if i in selected else "test" for i in range(8)]})
    metadata = metadata.iloc[[6, 1, 3, 5, 0, 7, 2, 4]]
    metadata.to_csv(root / "metadata.tsv", sep="\t", index=False)
    pd.DataFrame({"gene_id": genes}).to_csv(root / "genes.tsv", sep="\t", index=False)
    return filename, counts, x, selected, metadata, genes


def payload_spy(csr, selected):
    allowed = np.zeros(len(csr.data), dtype=bool)
    for row in selected:
        allowed[csr.indptr[row]:csr.indptr[row + 1]] = True
    original = h5py.Dataset.__getitem__
    reads = []

    def tracked(dataset, selection):
        if dataset.name in ("/X/data", "/X/indices"):
            if not isinstance(selection, slice):
                raise AssertionError(f"Unexpected complete/fancy RNA payload read: {selection!r}")
            positions = np.arange(len(csr.data))[selection]
            if not allowed[positions].all():
                raise AssertionError("Held-out RNA payload was accessed")
            reads.append((dataset.name, selection.start, selection.stop))
        return original(dataset, selection)

    return tracked, reads


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class SelectedPayloadTests(unittest.TestCase):
    def test_noncontiguous_training_chunks_read_only_selected_payload_and_keep_gene_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename, counts, csr, selected, _, genes = write_fixture(Path(tmp))
            tracked, reads = payload_spy(csr, selected)
            with mock.patch.object(h5py.Dataset, "__getitem__", new=tracked):
                chunks = list(selected_count_chunks(filename, selected, chunk_size=3))
            self.assertEqual([item[0] for item in chunks], [0, 3])
            np.testing.assert_array_equal(np.concatenate([item[1] for item in chunks]), selected)
            observed = np.vstack([item[2].toarray() for item in chunks])
            np.testing.assert_array_equal(observed, counts[selected])
            self.assertTrue(np.isfinite(observed).all())
            self.assertEqual(sum(name == "/X/data" for name, _, _ in reads), 3)
            self.assertEqual(sum(name == "/X/indices" for name, _, _ in reads), 3)
            stored = ad.read_h5ad(filename, backed="r")
            self.assertEqual(stored.var_names.tolist(), genes)
            stored.file.close()

    def test_unsorted_duplicate_empty_and_out_of_range_indices_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            filename, *_ = write_fixture(Path(tmp))
            for rows in ([2, 0], [0, 0], [], [-1, 2], [0, 8]):
                with self.subTest(rows=rows):
                    with self.assertRaises(ValueError):list(selected_count_chunks(filename, rows))
            with self.assertRaises(ValueError):list(selected_count_chunks(filename, [0, 2], 0))

    def test_actual_pseudobulk_builder_ignores_poisoned_test_and_aggregates_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            filename, counts, csr, selected, _, genes = write_fixture(root)
            before = file_sha(filename)
            folders = {key: root / key for key in ("assets", "output", "report", "logs")}
            for folder in folders.values():folder.mkdir()
            settings = {"source_metadata": str(root / "metadata.tsv"),
                "source_genes": str(root / "genes.tsv"), "source_data": str(filename),
                "expected_source_shape": [8, 5], "expected_train_cells": 4,
                "expected_train_donors": 2, "excluded_donors": ["D_BAD"],
                "raw_count_chunk_cells": 3}
            events = []
            tracked, reads = payload_spy(csr, selected)
            with mock.patch.object(h5py.Dataset, "__getitem__", new=tracked):
                output, units, nodes = build_training_pseudobulk(root, settings, folders,
                    "synthetic-binding", lambda stage, **detail: events.append((stage, detail)))
            self.assertEqual(units.donor_id.tolist(), ["D_A", "D_B"])
            self.assertEqual(units.cells.tolist(), [2, 2])
            expected = np.stack((counts[[0, 3]].sum(0), counts[[2, 6]].sum(0)))
            np.testing.assert_array_equal(output, expected)
            np.testing.assert_array_equal(np.load(folders["output"] / "pseudobulk_counts.npy"), expected)
            self.assertEqual(nodes.gene_id.tolist(), genes)
            saved = pd.read_csv(folders["output"] / "training_cells.tsv", sep="\t")
            np.testing.assert_array_equal(saved.source_row, selected)
            self.assertEqual(set(saved.model_split), {"train"})
            self.assertTrue(reads)
            self.assertEqual(file_sha(filename), before)
            self.assertEqual(events[-1][1]["processed_cells"], 4)


class AlignmentHelpersTests(unittest.TestCase):
    def test_donor_means_keep_sorted_donor_ids_not_unit_index_order(self):
        values = np.array([[1., 5., 2.], [4., 1., 3.], [9., 2., 7.], [6., 9., 8.]])
        frame = pd.DataFrame({"donor_id": ["B", "A", "B", "C"]}, index=[9, 3, 20, 4])
        result, donors = donor_means(values, frame)
        self.assertEqual(donors, ["A", "B", "C"])
        expected = np.stack((values[1], (values[0] + values[2]) / 2, values[3]))
        np.testing.assert_array_equal(result, expected)

    def test_candidate_correlations_keep_endpoint_gene_order_and_match_scalar_reference(self):
        values = np.random.default_rng(182).normal(size=(11, 6))
        values[:, 2] = 1
        edges = np.array([[5, 1, 2, 0], [0, 4, 3, 5]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = np.array([np.corrcoef(values[:, u], values[:, v])[0, 1]
                                 for u, v in edges.T])
        for chunk in (1, 3, 100):
            result = candidate_correlations(values, edges, block_size=chunk)
            np.testing.assert_allclose(result, expected, atol=2e-15, equal_nan=True)
            self.assertEqual(result[0], result[3])


if __name__ == "__main__":
    unittest.main()
