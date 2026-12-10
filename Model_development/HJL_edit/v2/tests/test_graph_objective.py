"""GG MAP parity and adjacency-based, disease-balanced multi-positive DG."""
from __future__ import annotations

import math
import sys
import unittest
from unittest.mock import patch
import importlib.util

import numpy as np
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hjl_v2.graph_objective import MAPGraphContrastiveLoss


def graph_fixture():
    # True reciprocal forward TF records remain separate; inverse types mirror
    # each biological record, rather than replacing its biological direction.
    rows = [(0, 1, 0), (1, 0, 0), (0, 1, 1), (1, 0, 1),
            (1, 0, 2), (0, 1, 2), (1, 2, 3), (2, 1, 4),
            (4, 0, 7), (4, 2, 7), (5, 3, 7),
            (0, 4, 8), (2, 4, 8), (3, 5, 8)]
    records = torch.tensor(rows)
    return dict(src=records[:, 0], dst=records[:, 1], etype=records[:, 2],
                weight=torch.linspace(.1, 1., len(rows)), n_rel=9)


def original_fusion_oracle(module, first, second):
    # Expanded reference topology, independent of GatedFusion.forward.
    gate = F.linear(torch.cat((first, second), -1), module.gate_net[0].weight, module.gate_net[0].bias)
    gate = F.layer_norm(gate, (gate.shape[-1],), module.gate_net[1].weight, module.gate_net[1].bias, module.gate_net[1].eps)
    gate = torch.sigmoid(F.linear(F.gelu(gate), module.gate_net[3].weight, module.gate_net[3].bias))
    fused = F.linear(torch.cat((first, gate * second), -1), module.fusion_net[0].weight, module.fusion_net[0].bias)
    fused = F.layer_norm(fused, (fused.shape[-1],), module.fusion_net[1].weight, module.fusion_net[1].bias, module.fusion_net[1].eps)
    return F.linear(F.gelu(fused), module.fusion_net[3].weight, module.fusion_net[3].bias)


def original_batch_oracle(module, h, records, mode1):
    # Original MAP's per-example loop, corresponding-ID mask, column L2 labels,
    # and SoftCrossEntropy. Deliberately no adjacency lookup or edge weights.
    first, second, identities = [], [], []
    for record, source_mode in zip(records, mode1):
        source, target, relation = (int(x) for x in record)
        r = F.linear(module.relation_text[relation], module.relation_projector.weight, module.relation_projector.bias)
        if bool(source_mode):
            first.append(original_fusion_oracle(module.fusion_module, h[source], r))
            second.append(h[target])
            identities.append(target)
        else:
            first.append(h[source])
            second.append(original_fusion_oracle(module.fusion_module, r, h[target]))
            identities.append(source)
    a, b = F.normalize(torch.stack(first), dim=-1), F.normalize(torch.stack(second), dim=-1)
    logits = module.logit_scale * (a @ b.T)
    reverse = module.logit_scale * (b @ a.T)
    labels = torch.tensor([[float(i == j) for j in identities] for i in identities])
    labels = labels / labels.square().sum(dim=0, keepdim=True).sqrt()
    loss = .5 * (-(labels * F.log_softmax(logits, 1)).sum() / len(records)
                 -(labels * F.log_softmax(reverse, 1)).sum() / len(records))
    return loss, logits, reverse, labels


class MAPGraphObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(35)
        self.relation_text = torch.randn(9, 6)
        self.module = MAPGraphContrastiveLoss(graph_fixture(), self.relation_text, 4, 2, d=8, sample_size=128)
        self.h = torch.randn(6, 8, requires_grad=True)

    def test_loss_and_fusion_match_original_oracle(self):
        records = torch.tensor([(0, 1, 0), (1, 2, 1), (4, 0, 7), (4, 2, 7), (5, 3, 7)])
        modes = torch.tensor([True, False, True, False, False])
        actual = self.module.batch_objective(self.h, records, modes)
        expected = original_batch_oracle(self.module, self.h, records, modes)
        for key, value in zip(("loss", "logits", "reverse_logits", "labels"), expected):
            torch.testing.assert_close(actual[key], value)
        self.assertEqual(actual["logits"].shape, (5, 5))
        self.assertAlmostEqual(float(self.module.logit_scale.detach()), math.log(1. / .07), places=6)

    def test_identity_labels_are_column_l2_not_probability_sum(self):
        records = torch.tensor([(4, 0, 7), (4, 2, 7), (5, 0, 7), (0, 1, 1)])
        modes = torch.tensor([False, False, True, False])
        result = self.module.batch_objective(self.h, records, modes)
        # IDs are [disease0/global4, disease0/global4, gene0, gene0].
        self.assertEqual(result["corresponding_ids"].tolist(), [4, 4, 0, 0])
        expected = torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0],
                                 [0, 0, 1, 1], [0, 0, 1, 1]]) / math.sqrt(2.)
        torch.testing.assert_close(result["labels"], expected)
        torch.testing.assert_close(result["labels"].sum(1), torch.full((4,), math.sqrt(2.)))
        # Gene0 appears across different relation types: relation is not part
        # of the original corresponding-identity positive criterion.
        self.assertGreater(float(result["labels"][2, 3]), 0.)

    def test_canonical_graph_preserves_forward_tf_and_removes_inverse(self):
        self.assertEqual(self.module.gg_edge_records.tolist(),
                         [[0, 1, 0], [0, 1, 1], [1, 0, 1], [1, 2, 3]])
        self.assertEqual(self.module.dg_edge_records.tolist(), [[4, 0, 7], [4, 2, 7], [5, 3, 7]])
        self.assertFalse(self.module.graph_weights_used)

    def test_sampling_rng_reproducible_and_tf_direction_preserved(self):
        def draw(seed):
            return self.module._sample_group("gg", torch.Generator().manual_seed(seed))
        first = draw(12)
        second = draw(12)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))
        orientations = set()
        for seed in range(12):
            records, _ = draw(seed)
            for source, target, relation in records.tolist():
                if relation == 0:
                    orientations.add((source, target))
                else:
                    self.assertIn([source, target, relation], [[0, 1, 1], [1, 0, 1], [1, 2, 3]])
        self.assertEqual(orientations, {(0, 1), (1, 0)})

    def test_weights_do_not_change_loss_or_sampling(self):
        graph = graph_fixture()
        graph["weight"] = graph["weight"].flip(0) * 100.
        other = MAPGraphContrastiveLoss(graph, self.relation_text, 4, 2, d=8)
        other.load_state_dict(self.module.state_dict())
        a = self.module(self.h, generator=torch.Generator().manual_seed(5))
        b = other(self.h, generator=torch.Generator().manual_seed(5))
        for key in ("loss", "gg_loss", "dg_loss"):
            torch.testing.assert_close(a[key], b[key])
        torch.testing.assert_close(a["loss"], a["gg_loss"] + a["dg_loss"])

    def test_gradient_reaches_nodes_fusion_relation_projection_and_scale(self):
        result = self.module(self.h, generator=torch.Generator().manual_seed(77))
        result["loss"].backward()
        tensors = [self.h, self.module.relation_projector.weight,
                   self.module.fusion_module.gate_net[0].weight,
                   self.module.fusion_module.fusion_net[0].weight, self.module.logit_scale]
        for tensor in tensors:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(float(tensor.grad.abs().sum()), 0.)

    def test_source_branch_link_scores_match_its_logits(self):
        scores = self.module.disease_gene_scores(self.h)
        query = self.module.relation_query(self.h[4:], 7)
        expected = self.module.logit_scale * (F.normalize(query, dim=1, eps=self.module.dg_norm_floor) @
            F.normalize(self.h[:4], dim=1, eps=self.module.dg_norm_floor).T)
        torch.testing.assert_close(scores, expected)
        self.assertEqual(scores.shape, (2, 4))

    def test_rejects_broken_reverse_tables_and_wrong_disease_namespace(self):
        graph = graph_fixture()
        graph["dst"] = graph["dst"].clone()
        graph["dst"][4] = 3  # synthetic inverse no longer mirrors forward TF
        with self.assertRaisesRegex(ValueError, "does not mirror"):
            MAPGraphContrastiveLoss(graph, self.relation_text, 4, 2, d=8)
        graph = graph_fixture()
        graph["src"] = graph["src"].clone()
        graph["src"][8] = 0  # local disease ID accidentally aliases a gene
        with self.assertRaisesRegex(ValueError, "disease-global"):
            MAPGraphContrastiveLoss(graph, self.relation_text, 4, 2, d=8)


class MultiPositiveDGTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(35)
        self.text = torch.randn(9, 6)
        self.module = MAPGraphContrastiveLoss(graph_fixture(), self.text, 4, 2, d=8)
        self.h = torch.randn(6, 8, requires_grad=True)

    def objective_for_logits(self, logits):
        with patch.object(self.module, "disease_gene_scores", return_value=logits):
            return self.module.dg_objective(self.h)

    def test_actual_graph_has_all_neighbours_and_all_unique_gene_candidates(self):
        root = Path(__file__).resolve().parents[1]
        knowledge_path = root / "assets/knowledge.npz"
        if not knowledge_path.is_file():
            self.skipTest("requires the prepared HJL knowledge graph")
        with np.load(knowledge_path, allow_pickle=False) as archive:
            graph = {key: archive[key] for key in ("src", "dst", "etype", "weight", "n_rel")}
            module = MAPGraphContrastiveLoss(graph, archive["rel_text"], 3000, 2, d=128)
            expected = torch.zeros((2, 3000), dtype=torch.bool)
            expected[torch.from_numpy(archive["dg_disease"]), torch.from_numpy(archive["dg_gene"])] = True
        self.assertTrue(torch.equal(module.dg_positive_mask, expected))
        self.assertEqual(module.dg_positive_counts.tolist(), [442, 3])
        self.assertEqual(len(module.dg_edge_records), 445)
        torch.testing.assert_close(module.dg_targets.sum(1), torch.ones(2))
        torch.testing.assert_close(module.dg_target_entropy, torch.tensor([math.log(442), math.log(3)]))

    def test_uniform_logits_ce_entropy_and_kl(self):
        result = self.objective_for_logits(torch.zeros(2, 4, requires_grad=True))
        expected_ce = torch.full((2,), math.log(4))
        expected_entropy = torch.tensor([math.log(2), 0.])
        torch.testing.assert_close(result["ce_per_disease"], expected_ce)
        torch.testing.assert_close(result["entropy_per_disease"], expected_entropy)
        torch.testing.assert_close(result["kl_per_disease"], expected_ce - expected_entropy)
        torch.testing.assert_close(result["loss"], expected_ce.mean())
        torch.testing.assert_close(result["targets"], torch.tensor([[.5, 0., .5, 0.], [0., 0., 0., 1.]]))

    def test_direct_probability_oracle_and_equal_disease_weight(self):
        logits = torch.tensor([[1., -2., .1, -.2], [-1., .4, -.5, 2.]], requires_grad=True)
        result = self.objective_for_logits(logits)
        # Compute each known gene's probability independently, then average
        # within disease before the macro average over diseases.
        probability = logits.exp() / logits.exp().sum(1, keepdim=True)
        d0 = -(probability[0, 0].log() + probability[0, 2].log()) / 2
        d1 = -probability[1, 3].log()
        torch.testing.assert_close(result["loss"], (d0 + d1) / 2)
        edge_weighted = (2 * d0 + d1) / 3
        self.assertGreater(float((result["loss"] - edge_weighted).abs()), 1e-3)

    def test_all_underrepresented_positives_receive_pull_up_gradient(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        result = self.objective_for_logits(logits)
        gradient = torch.autograd.grad(result["loss"], logits)[0]
        # Positive genes0 and2 both have target.5 rather than being one-hot
        # rivals. At uniform probability.25, both gradients increase logits.
        self.assertLess(float(gradient[0, 0]), 0.)
        self.assertLess(float(gradient[0, 2]), 0.)
        self.assertGreater(float(gradient[0, 1]), 0.)
        self.assertGreater(float(gradient[0, 3]), 0.)
        self.assertLess(float(gradient[1, 3]), 0.)

    def test_standard_multi_positive_ce_retains_other_positive_in_denominator(self):
        logits = torch.tensor([[3., 0., -2., 0.], [0., 0., 0., 1.]], requires_grad=True)
        result = self.objective_for_logits(logits)
        gradient = torch.autograd.grad(result["loss"], logits)[0]
        expected = (logits.softmax(1) - result["targets"]) / 2
        torch.testing.assert_close(gradient, expected)
        self.assertGreater(float(gradient[0, 0]), 0.)  # Overrepresented positive balances down.
        self.assertLess(float(gradient[0, 2]), 0.)  # Underrepresented positive balances up.

    def test_entropy_subtraction_changes_reference_not_gradient(self):
        logits = torch.randn(2, 4, requires_grad=True)
        result = self.objective_for_logits(logits)
        ce_gradient = torch.autograd.grad(result["loss"], logits, retain_graph=True)[0]
        kl_gradient = torch.autograd.grad(result["kl"], logits)[0]
        torch.testing.assert_close(ce_gradient, kl_gradient, rtol=0, atol=0)
        perfect_logits = torch.tensor([[0., -100., 0., -100.], [-100., -100., -100., 0.]])
        perfect = self.objective_for_logits(perfect_logits)
        torch.testing.assert_close(perfect["loss"], perfect["entropy"])
        self.assertLess(float(perfect["kl"].abs()), 1e-6)

    def test_shared_gene_is_positive_for_both_diseases_and_duplicates_are_deduped(self):
        graph = graph_fixture()
        # Disease1 additionally connects to gene0, which is also positive
        # for disease0. A duplicate of disease0/gene0 must have no effect.
        extra = torch.tensor([[5, 0, 7], [0, 5, 8], [4, 0, 7], [0, 4, 8]])
        for column, key in enumerate(("src", "dst", "etype")):
            graph[key] = torch.cat((graph[key], extra[:, column]))
        graph["weight"] = torch.cat((graph["weight"], torch.ones(len(extra))))
        module = MAPGraphContrastiveLoss(graph, self.text, 4, 2, d=8)
        self.assertEqual(module.dg_positive_counts.tolist(), [2, 2])
        self.assertEqual(len(module.dg_edge_records), 4)
        self.assertEqual(module.dg_targets[:, 0].tolist(), [.5, .5])

    def test_missing_positives_all_positive_and_invalid_relation_rejected(self):
        graph = graph_fixture()
        keep = ~((graph["src"] == 5) | (graph["dst"] == 5))
        for key in ("src", "dst", "etype", "weight"):
            graph[key] = graph[key][keep]
        with self.assertRaisesRegex(ValueError, "at least one known DG positive"):
            MAPGraphContrastiveLoss(graph, self.text, 4, 2, d=8)
        graph = graph_fixture()
        extra = torch.tensor([[4, 1, 7], [1, 4, 8], [4, 3, 7], [3, 4, 8]])
        for column, key in enumerate(("src", "dst", "etype")):
            graph[key] = torch.cat((graph[key], extra[:, column]))
        graph["weight"] = torch.cat((graph["weight"], torch.ones(len(extra))))
        with self.assertRaisesRegex(ValueError, "unlinked comparison candidate"):
            MAPGraphContrastiveLoss(graph, self.text, 4, 2, d=8)
        graph = graph_fixture()
        graph["etype"][0] = 99
        with self.assertRaisesRegex(ValueError, "nine relation types"):
            MAPGraphContrastiveLoss(graph, self.text, 4, 2, d=8)

    def test_empty_gg_is_finite_and_dg_still_optimizes(self):
        graph = graph_fixture()
        keep = graph["etype"] >= 7
        for key in ("src", "dst", "etype", "weight"):
            graph[key] = graph[key][keep]
        module = MAPGraphContrastiveLoss(graph, self.text, 4, 2, d=8)
        result = module(self.h, generator=torch.Generator().manual_seed(5))
        self.assertEqual(result["gg_edges"], 0)
        self.assertEqual(float(result["gg_loss"]), 0.)
        self.assertTrue(torch.isfinite(result["loss"]))
        result["loss"].backward()
        self.assertGreater(float(self.h.grad.abs().sum()), 0.)

    def test_dg_norm_floor_rejects_invalid_values(self):
        for floor in (0., -1., float("nan"), float("inf"), True):
            with self.subTest(floor=floor), self.assertRaisesRegex(ValueError, "finite and positive"):
                MAPGraphContrastiveLoss(graph_fixture(), self.text, 4, 2, d=8, dg_norm_floor=floor)

    def test_actual_missing_text_zero_rows_have_bounded_dg_gradients(self):
        from types import SimpleNamespace
        import json
        from hjl_v2 import workflow
        root = Path(__file__).resolve().parents[1]
        knowledge_path = root / "assets/knowledge.npz"
        cache = root.parent / "v0/monitor/cache_eval/metadata.npz"
        if not knowledge_path.is_file() or not cache.is_file():
            self.skipTest("requires the prepared HJL knowledge graph and cohort metadata")
        workflow.activate_vendor()
        with np.load(knowledge_path, allow_pickle=False) as archive:
            knowledge = {key: archive[key] for key in archive.files}
        with np.load(cache, allow_pickle=False) as archive:
            metadata = {key: archive[key] for key in archive.files}
        settings = json.loads((root / "configs/v2_transformer_raw.json").read_text())
        torch.manual_seed(0)
        model = workflow.build_model(settings, knowledge, SimpleNamespace(**metadata), "cpu")
        h = model.prior.forward_joint()
        norms = h.detach().norm(dim=1)
        self.assertEqual(int((norms[:3000] == 0).sum()), 106)
        self.assertGreater(float(norms[norms > 0].min()), 10.)
        stable = model.graph_objective.dg_objective(h)["loss"]
        # The floor changes the zero-vector Jacobian, not the initial logits:
        # zero rows still score0, and ordinary rows exceed both norm floors.
        original = model.graph_objective.dg_norm_floor
        model.graph_objective.dg_norm_floor = 1e-12
        reference = model.graph_objective.dg_objective(h)["loss"]
        model.graph_objective.dg_norm_floor = original
        torch.testing.assert_close(stable, reference, rtol=0, atol=0)
        stable.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt()
        self.assertTrue(torch.isfinite(norm))
        self.assertLess(float(norm), 500.)
        self.assertGreater(float(model.prior.no_text.grad.norm()), 0.)

    def test_gg_and_parameter_initialization_are_exact_v1_parity(self):
        path = Path(__file__).resolve().parents[2] / "v1/src/hjl_v1/graph_objective.py"
        spec = importlib.util.spec_from_file_location("hjl_v1_objective_parity", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        torch.manual_seed(321)
        v1 = original.MAPGraphContrastiveLoss(graph_fixture(), self.text, 4, 2, d=8)
        rng_after_v1 = torch.get_rng_state().clone()
        torch.manual_seed(321)
        v2 = MAPGraphContrastiveLoss(graph_fixture(), self.text, 4, 2, d=8)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_after_v1))
        first, second = dict(v1.named_parameters()), dict(v2.named_parameters())
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        for seed in (0, 12, 77):
            old = v1(self.h, generator=torch.Generator().manual_seed(seed))
            new = v2(self.h, generator=torch.Generator().manual_seed(seed))
            torch.testing.assert_close(old["gg_loss"], new["gg_loss"], rtol=0, atol=0)
            self.assertEqual(old["gg_edges"], new["gg_edges"])
            self.assertEqual(old["gg_positive_pairs"], new["gg_positive_pairs"])
        result = v2(self.h)
        self.assertEqual(result["dg_edges"], 3)
        self.assertEqual(result["dg_queries"], 2)
        self.assertEqual(result["dg_candidate_genes"], 4)
        torch.testing.assert_close(result["loss"], result["gg_loss"] + result["dg_loss"])


if __name__ == "__main__":
    unittest.main()
