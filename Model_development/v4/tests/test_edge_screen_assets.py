"""Equal GG budgets, complete provenance and immutable graph input alignment."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "src"))

from disease_text_views.edge_screen_assets import (
    ARMS, canonical_pair_keys, prepare_assets, select_graphs,
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(path, fields, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(rows)


def fixture(root):
    encoded, coexpr = root / "assets/original", root / "assets/coexpression"
    encoded.mkdir(parents=True)
    coexpr.mkdir(parents=True)
    genes = ["GENE_Z", "GENE_A", "GENE_N", "GENE_B", "GENE_K", "GENE_C", "GENE_H", "GENE_D"]
    all_edges = np.array(list(itertools.combinations(range(len(genes)), 2)), dtype=np.int64).T
    map_index, coexpr_index = all_edges[:, :20], all_edges[:, -20:]
    dg = np.array([[0, 0, 1], [0, 3, 6]], dtype=np.int64)
    np.save(encoded / "gg_index.npy", map_index)
    np.save(encoded / "dg_index.npy", dg)
    np.save(coexpr / "gg_index.npy", coexpr_index)
    genes_path = root / "genes.tsv"
    table(genes_path, ["gene_id"], [[g] for g in genes])
    table(coexpr / "nodes.tsv", ["gene_id", "symbol"], [[g, f"symbol_{i}"] for i, g in enumerate(genes)])
    table(coexpr / "edges.tsv", ["source_index", "target_index", "source_gene", "target_gene", "weight"],
          [[u, v, genes[u], genes[v], .9] for u, v in coexpr_index.T])
    encoded_manifest = {"complete": True, "outputs_sha256": {
        name: sha(encoded / name) for name in ("gg_index.npy", "dg_index.npy")}}
    coexpr_manifest = {"complete": True, "diagnosis_used_for_graph": False,
        "heldout_expression_used": False, "sysvi_used_for_graph": False,
        "source_identity": {"source_genes": {"sha256": sha(genes_path)}},
        "outputs_sha256": {name: sha(coexpr / name) for name in ("gg_index.npy", "edges.tsv", "nodes.tsv")}}
    (encoded / "encoded_manifest.json").write_text(json.dumps(encoded_manifest))
    (coexpr / "graph_manifest.json").write_text(json.dumps(coexpr_manifest))
    settings = {"source_encoded_assets": str(encoded), "source_coexpression_assets": str(coexpr),
        "source_genes": str(genes_path), "edge_assets": "assets/screen", "gg_budget": 6,
        "graph_seed": 9, "expected_nodes": 8, "expected_map_edges": 20,
        "expected_coexpression_edges": 20, "expected_dg_edges": 3,
        "source_data": "THIS_RNA_PATH_MUST_NEVER_BE_OPENED.h5ad"}
    return settings, encoded, coexpr, genes, map_index, coexpr_index


def update_source_digest(folder, manifest_name, filename):
    path = folder / manifest_name
    value = json.loads(path.read_text())
    value["outputs_sha256"][filename] = sha(folder / filename)
    path.write_text(json.dumps(value))


class EqualBudgetTests(unittest.TestCase):
    def setUp(self):
        edges = np.array(list(itertools.combinations(range(9), 2)), dtype=np.int64).T
        self.map_index, self.coexpr_index = edges[:, :25], edges[:, -25:]

    def test_budget_source_membership_and_reproducibility(self):
        graphs, info = select_graphs(self.map_index, self.coexpr_index, 9, seed=7, budget=12)
        self.assertEqual(tuple(graphs), ARMS)
        self.assertEqual([g.shape[1] for g in graphs.values()], [0, 0, 12, 12, 12])
        map_keys = canonical_pair_keys(self.map_index, 9)
        co_keys = canonical_pair_keys(self.coexpr_index, 9)
        self.assertTrue(np.isin(canonical_pair_keys(graphs["R2"], 9), map_keys).all())
        self.assertTrue(np.isin(canonical_pair_keys(graphs["R3"], 9), co_keys).all())
        self.assertTrue(np.isin(canonical_pair_keys(graphs["R4"], 9), np.union1d(map_keys, co_keys)).all())
        self.assertEqual(info["arms"]["R4"]["allocated_mapkg_pairs"], 6)
        self.assertEqual(info["arms"]["R4"]["allocated_coexpression_pairs"], 6)
        again, info_again = select_graphs(self.map_index, self.coexpr_index, 9, seed=7, budget=12)
        self.assertEqual(info, info_again)
        for arm in ARMS:
            np.testing.assert_array_equal(graphs[arm], again[arm])
            keys = canonical_pair_keys(graphs[arm], 9)
            self.assertEqual(len(keys), graphs[arm].shape[1])
            self.assertTrue((graphs[arm][0] < graphs[arm][1]).all())

    def test_identical_source_pools_never_double_count_shared_pairs(self):
        both = np.array(list(itertools.combinations(range(4), 2)), dtype=np.int64).T
        graphs, info = select_graphs(both, both, 4, seed=0, budget=6)
        self.assertEqual(graphs["R4"].shape, (2, 6))
        self.assertEqual(info["arms"]["R4"]["pairs_supported_by_both_sources"], 6)
        self.assertGreater(info["R4_coexpression_candidates_skipped"], 0)
        np.testing.assert_array_equal(graphs["R4"], both)

    def test_input_order_duplicates_and_reverse_edges_do_not_change_selection(self):
        expected, _ = select_graphs(self.map_index, self.coexpr_index, 9, seed=17, budget=12)
        map_reordered = np.c_[self.map_index[:, ::-1], self.map_index[::-1, :5]]
        co_reordered = np.c_[self.coexpr_index[::-1, ::-1], self.coexpr_index[:, :3]]
        actual, _ = select_graphs(map_reordered, co_reordered, 9, seed=17, budget=12)
        for arm in ARMS:
            np.testing.assert_array_equal(actual[arm], expected[arm])

    def test_large_int32_node_indices_do_not_overflow_pair_keys(self):
        pairs = np.array([[99998, 99997, 0], [99999, 99998, 1]], dtype=np.int32)
        keys = canonical_pair_keys(pairs, 100000)
        self.assertEqual(keys.dtype, np.dtype(np.int64))
        self.assertEqual(keys.tolist(), [1, 9_999_799_998, 9_999_899_999])

    def test_invalid_indices_and_budgets_are_rejected(self):
        for index in (np.array([[0.], [1.]]), np.array([[False], [True]]),
                      np.array([[1], [1]]), np.array([[-1], [2]]),
                      np.array([[0], [9]]), np.array([0, 1])):
            with self.subTest(index=index), self.assertRaises(ValueError):
                canonical_pair_keys(index, 9)
        for budget in (0, 3, True, 100):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                select_graphs(self.map_index, self.coexpr_index, 9, budget=budget)
        with self.assertRaises(ValueError):
            canonical_pair_keys(np.empty((2, 0), dtype=np.int64), 3_037_000_500)


class AssetPreparationTests(unittest.TestCase):
    def test_complete_assets_preserve_node_universe_and_originals_with_unit_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings, encoded, coexpr, genes, _, _ = fixture(root)
            originals = {str(path): sha(path) for folder in (encoded, coexpr) for path in folder.iterdir()}
            result = prepare_assets(root, settings)
            self.assertTrue(result["complete"])
            self.assertFalse(result["patient_RNA_read"])
            self.assertFalse(result["validation_or_test_expression_used"])
            self.assertEqual(tuple(result["arms"]), ARMS)
            for arm, item in result["arms"].items():
                self.assertEqual(item["gg_edges"], 0 if arm in ("R0", "R1") else 6)
                self.assertEqual(item["dg_edges"], 0 if arm == "R0" else 3)
                for prefix in ("gg", "dg"):
                    index, weights = np.load(item[f"{prefix}_index"]), np.load(item[f"{prefix}_weight"])
                    self.assertEqual(len(weights), index.shape[1])
                    self.assertEqual(weights.dtype, np.dtype(np.float32))
                    np.testing.assert_array_equal(weights, np.ones(len(weights)))
                self.assertEqual(item["connected_genes"] + item["isolated_genes"], 8)
            with (Path(result["assets"]) / "nodes.tsv").open() as stream:
                self.assertEqual([r["gene_id"] for r in csv.DictReader(stream, delimiter="\t")], genes)
            with Path(result["arms"]["R4"]["edge_provenance"]).open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(sum(r["allocated_source"] == "mapkg" for r in rows), 3)
            self.assertEqual(sum(r["allocated_source"] == "coexpression" for r in rows), 3)
            for path, digest in originals.items():
                self.assertEqual(sha(path), digest)

    def test_unrelated_parent_shared_features_do_not_invalidate_graph_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings, *_ = fixture(root)
            result = prepare_assets(root, settings)
            shared = Path(result["assets"]) / "shared"
            shared.mkdir()
            np.save(shared / "relation_features.npy", np.ones((2, 768)))
            self.assertFalse(any(name.startswith("shared/") for name in result["outputs_sha256"]))
            self.assertEqual(result, prepare_assets(root, settings))

    def test_completed_graph_tampering_and_protocol_change_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings, *_ = fixture(root)
            result = prepare_assets(root, settings)
            with self.assertRaisesRegex(ValueError, "another source/protocol"):
                prepare_assets(root, {**settings, "graph_seed": 10})
            path = Path(result["arms"]["R3"]["gg_weight"])
            np.save(path, np.zeros(6, dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "output changed"):
                prepare_assets(root, settings)

    def test_edge_gene_identity_mismatch_is_rejected_even_with_current_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings, _, coexpr, *_ = fixture(root)
            path = coexpr / "edges.tsv"
            text = path.read_text()
            lines = text.splitlines()
            row = lines[1].split("\t");row[2] = "WRONG_GENE";lines[1] = "\t".join(row)
            path.write_text("\n".join(lines) + "\n")
            update_source_digest(coexpr, "graph_manifest.json", "edges.tsv")
            with self.assertRaisesRegex(ValueError, "index/gene identity mismatch"):
                prepare_assets(root, settings)

    def test_node_reordering_and_heldout_graph_source_are_rejected(self):
        for change in ("order", "heldout"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                settings, _, coexpr, *_ = fixture(root)
                if change == "order":
                    path = coexpr / "nodes.tsv"
                    lines = path.read_text().splitlines()
                    lines[1], lines[2] = lines[2], lines[1]
                    path.write_text("\n".join(lines) + "\n")
                    update_source_digest(coexpr, "graph_manifest.json", "nodes.tsv")
                    message = "node order differs"
                else:
                    path = coexpr / "graph_manifest.json"
                    value = json.loads(path.read_text());value["heldout_expression_used"] = True
                    path.write_text(json.dumps(value));message = "training-RNA only"
                with self.assertRaisesRegex(ValueError, message):
                    prepare_assets(root, settings)

    def test_invalid_disease_endpoint_and_writing_into_original_assets_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings, encoded, *_ = fixture(root)
            with self.assertRaisesRegex(ValueError, "separate directory"):
                prepare_assets(root, {**settings, "edge_assets": str(encoded / "new_screen")})
            np.save(encoded / "dg_index.npy", np.array([[0, 0, 2], [0, 3, 6]]))
            update_source_digest(encoded, "encoded_manifest.json", "dg_index.npy")
            with self.assertRaisesRegex(ValueError, "unchanged disease/gene universe"):
                prepare_assets(root, settings)


if __name__ == "__main__":
    unittest.main()
