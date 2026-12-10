"""Parity with original MAP loss, and HJL-specific graph integrity checks."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hjl_v1.graph_objective import MAPGraphContrastiveLoss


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
        expected = self.module.logit_scale * (F.normalize(query, dim=1) @ F.normalize(self.h[:4], dim=1).T)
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


if __name__ == "__main__":
    unittest.main()
