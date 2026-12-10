"""Verify the original v2 baseline, rather than another DG variant."""
from pathlib import Path
import importlib.util
import json
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch

COMPARISON = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hjl_baseline_runner", COMPARISON / "baseline_runner.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
ORIGINAL = COMPARISON.parents[1] / "v0"


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.settings = json.loads((ORIGINAL / "configs/v0_transformer_raw.json").read_text())
        base = Path("/inputs/collaborator-model")
        cls.settings.update(original_root=str(ORIGINAL),
            anchor_emb=str(base / "model/v2/inputs/anchor_asd.npz"),
            genes_table=str(base / "model/v0/inputs/genes_table.tsv"),
            anchor_weight=1., anchor_temperature=.1)
        with np.load(ORIGINAL / "assets/knowledge.npz", allow_pickle=False) as source:
            cls.knowledge = {name: source[name] for name in source.files}
        cls.shape = SimpleNamespace(cell_type=np.arange(3), region=np.arange(5), species=np.arange(1), dataset=np.arange(3))

    def test_original_node_edge_anchor_and_parameter_contract(self):
        torch.manual_seed(0)
        model, details = runner.build_baseline_model(self.settings, self.knowledge, self.shape)
        self.assertIsInstance(json.dumps(details, allow_nan=False), str)
        self.assertEqual(type(model.prior).__name__, "GenePriorEncoder")
        self.assertFalse(hasattr(model, "dg_objective"))
        self.assertEqual(model.prior.n_genes, 3000)
        self.assertEqual(details["GG_edges"], 28772)
        self.assertEqual(details["DG_edges"], 0)
        self.assertEqual(model.prior.g_etype.max().item(), 6)
        self.assertEqual(tuple(model.prior.text_emb.shape), (3000, 256))
        self.assertEqual(tuple(model.prior.rel_text.shape), (7, 256))
        self.assertEqual(details["anchor_positive_count"], 113)
        self.assertEqual(details["anchor_negative_count"], 267)
        self.assertEqual(model.anchor.n_pos, 113)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 1001988)
        self.assertEqual(tuple(model.prior().shape), (3000, 128))

    def test_baseline_constructor_matches_verbatim_v2_initialization(self):
        runner.activate(self.settings)
        from prior import GenePriorEncoder
        from cell_encoder import CellModel
        from anchor import AnchorLoss, gene_split
        import pandas as pd
        k = self.knowledge
        graph_mask = k["etype"] < 7
        graph = {name: torch.from_numpy(k[name][graph_mask].copy()) for name in ("src", "dst", "etype", "weight")}
        graph["n_rel"] = 7
        torch.manual_seed(0)
        prior = GenePriorEncoder(3000, 128, "both", torch.from_numpy(k["gene_text"]),
            torch.from_numpy(k["gene_has_text"]), graph, torch.from_numpy(k["rel_text"][:7]), n_layers=2, seed=0)
        expected = CellModel(prior, "transformer", 64, n_cell_types=3, n_region=5, n_species=1, n_dataset=3)
        pos, _, neg, _ = gene_split(k["genes"].tolist(), pd.read_csv(self.settings["genes_table"], sep="\t"), "risk")
        with np.load(self.settings["anchor_emb"], allow_pickle=False) as source:
            fixed = source["emb"].copy()
        expected.anchor = AnchorLoss(fixed, 128, pos, neg, .1)
        torch.manual_seed(0)
        actual, _ = runner.build_baseline_model(self.settings, k, self.shape)
        self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
        for name, value in expected.state_dict().items():
            torch.testing.assert_close(actual.state_dict()[name], value, rtol=0, atol=0)

    def test_anchor_gradient_and_metadata_contract(self):
        model, _ = runner.build_baseline_model(self.settings, self.knowledge, self.shape)
        p = model.prior()
        p.retain_grad()
        loss = model.anchor(p)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertGreater(float(p.grad.abs().sum()), 0.)
        self.assertGreater(float(model.anchor.proj[0].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.prior.text_mlp[0].weight.grad.abs().sum()), 0.)
        self.assertFalse(model.prior.text_emb.requires_grad)
        self.assertFalse(model.anchor.a_emb.requires_grad)
        self.assertEqual(model.cond.n_tokens, 5)

    def test_mismatched_inputs_or_training_policy_are_rejected(self):
        runner.assert_common_settings(self.settings, self.settings)
        changed = {**self.settings, "batch_size": 8}
        with self.assertRaises(ValueError):
            runner.assert_common_settings(changed, self.settings)
        changed = {**self.settings, "source_h5ad": "/different/input.h5ad"}
        with self.assertRaises(ValueError):
            runner.assert_common_settings(changed, self.settings)


if __name__ == "__main__":
    unittest.main()
