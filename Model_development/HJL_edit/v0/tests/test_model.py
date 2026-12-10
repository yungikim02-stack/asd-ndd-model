"""Check the new scientific objective and the retained CellModel interface."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/collaborator_v2/scripts/model"))

from cell_encoder import CellModel
from hjl_edit.model import DiseaseGeneContrastiveLoss, JointDiseaseGenePrior


class SourceOnly(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, values):
        return values[:, :self.d]


class DiseaseGeneObjectiveTests(unittest.TestCase):
    def test_all_known_positives_have_weighted_log_probability_targets(self):
        objective = DiseaseGeneContrastiveLoss(
            [0, 0, 0], [0, 1, 1], [1., 2., 3.], 3, 1, torch.ones(256), d=2,
        )
        objective.query_mlp = SourceOnly(2)
        nodes = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 0.]])
        result = objective(nodes)
        # Two positives, one unobserved gene. Duplicate gene1 keeps weight 3.
        # logsumexp(10,0,-10) - weighted_positive_logit(2.5).
        expected = torch.logsumexp(torch.tensor([10., 0., -10.]), dim=0) - 2.5
        torch.testing.assert_close(result["loss"], expected)
        self.assertEqual(objective.positive_mask.tolist(), [[True, True, False]])
        self.assertEqual(objective.positive_weights.tolist(), [[1., 3., 0.]])
        self.assertEqual(result["valid_diseases"], 1)
        torch.testing.assert_close(result["positive_mean_cosine"], torch.tensor(.25))
        torch.testing.assert_close(result["negative_mean_cosine"], torch.tensor(-1.))

    def test_diseases_are_equal_weighted_and_noninformative_rows_are_excluded(self):
        objective = DiseaseGeneContrastiveLoss(
            [0, 0, 1, 2, 2, 2], [0, 1, 2, 0, 1, 2], [1., 1., 9., 1., 1., 1.],
            3, 3, torch.ones(256), d=2,
        )
        objective.query_mlp = SourceOnly(2)
        nodes = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 0.], [-1., 0.], [0., 1.]])
        result = objective(nodes)
        normalizer = torch.logsumexp(torch.tensor([10., 0., -10.]), dim=0)
        expected = ((normalizer - 5.) + (normalizer - 10.)) / 2
        torch.testing.assert_close(result["loss"], expected)
        self.assertEqual(result["valid_diseases"], 2)
        self.assertEqual(objective.valid_mask.tolist(), [True, True, False])

    def test_gradients_reach_gene_and_disease_paths_but_not_fixed_relation_text(self):
        torch.manual_seed(13)
        fixed_text = torch.randn(256, requires_grad=True)
        objective = DiseaseGeneContrastiveLoss([0, 0, 1], [0, 1, 2], [1., .7, .9], 4, 2, fixed_text, d=6)
        nodes = torch.randn(6, 6, requires_grad=True)
        objective(nodes)["loss"].backward()
        self.assertGreater(float(nodes.grad[:4].abs().sum()), 0.)
        self.assertGreater(float(nodes.grad[4:].abs().sum()), 0.)
        self.assertGreater(float(objective.relation_projector.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(objective.query_mlp[0].weight.grad.abs().sum()), 0.)
        self.assertIsNone(fixed_text.grad)

    def test_invalid_weights_and_unusable_associations_are_rejected(self):
        with self.assertRaises(ValueError):
            DiseaseGeneContrastiveLoss([0], [0], [0.], 3, 1, torch.ones(256), d=2)
        with self.assertRaises(ValueError):
            DiseaseGeneContrastiveLoss([0, 0], [0, 1], [1., 1.], 2, 1, torch.ones(256), d=2)

    def test_amp_keeps_the_all_gene_softmax_in_float32(self):
        objective = DiseaseGeneContrastiveLoss([0, 0], [0, 1], [1., .5], 4, 1, torch.ones(256), d=8)
        nodes = torch.randn(5, 8, requires_grad=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            result = objective(nodes)
        self.assertEqual(result["loss"].dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(result["loss"])))
        result["loss"].backward()
        self.assertTrue(bool(torch.isfinite(nodes.grad).all()))


class JointPriorTests(unittest.TestCase):
    def test_joint_rows_and_original_cell_model_contract(self):
        torch.manual_seed(7)
        genes, diseases, d = 5, 2, 8
        graph = {
            "src": torch.tensor([0, 1, 5, 6, 1, 2]),
            "dst": torch.tensor([1, 0, 1, 2, 5, 6]),
            "etype": torch.tensor([0, 0, 1, 1, 2, 2]),
            "weight": torch.ones(6), "n_rel": 3,
        }
        prior = JointDiseaseGenePrior(torch.randn(genes, 256), torch.ones(genes, dtype=torch.bool),
                                     torch.randn(diseases, 256), graph, torch.randn(3, 256),
                                     d=d, n_layers=2, dropout=0.)
        prior.eval()
        joint = prior.forward_joint()
        self.assertEqual(tuple(joint.shape), (genes + diseases, d))
        self.assertEqual(tuple(prior().shape), (genes, d))
        torch.testing.assert_close(prior(), joint[:genes])
        self.assertEqual((prior.n_genes, prior.n_diseases, prior.n_nodes), (5, 2, 7))
        for backbone in ("mlp", "transformer"):
            with self.subTest(backbone=backbone):
                model = CellModel(prior, backbone=backbone, d_z=4, n_cell_types=3, n_region=2,
                                  n_species=1, n_dataset=2, dropout=0.)
                conditions = {"age": torch.tensor([-.2, .4]), "sex": torch.tensor([1, 2]),
                              "region": torch.tensor([0, 1]), "species": torch.zeros(2, dtype=torch.long),
                              "dataset": torch.tensor([0, 1])}
                result = model(torch.rand(2, genes), conditions, p=joint[:genes])
                self.assertEqual(tuple(result["z"].shape), (2, 4))
                self.assertEqual(tuple(result["recon"].shape), (2, genes))
                self.assertEqual(tuple(result["logits"].shape), (2, 3))
                self.assertEqual(model.cond.n_tokens, 5)


if __name__ == "__main__":
    unittest.main()
