"""Check the original text-only math and the absence of graph computations."""
from pathlib import Path
import ast
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hjl_v1.model import ProjectionOnlyDiseaseGenePrior


def original_text_only_reference(text, has_text, d):
    """Execute only the unmodified original GenePriorEncoder class as oracle.

    The original graph-layer class is deliberately neither imported nor
    executed.  The selected class never references it in ``mode='text'``.
    """
    path = ROOT / "vendor/collaborator_v2/scripts/model/prior.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = next(node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "GenePriorEncoder")
    isolated = ast.Module(body=[selected], type_ignores=[])
    namespace = {"torch": torch, "nn": nn, "F": F,
                 "MODES": ("none", "text", "graph", "both")}
    exec(compile(isolated, str(path), "exec"), namespace)
    return namespace["GenePriorEncoder"](len(text), d, "text", text, has_text)


class ProjectionOnlyPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_prior(self):
        torch.manual_seed(23)
        genes = torch.randn(4, 256)
        genes[1].zero_()
        diseases = torch.randn(2, 256)
        available = torch.tensor([True, False, True, True])
        return ProjectionOnlyDiseaseGenePrior(genes, available, diseases, d=12), genes, available, diseases

    def test_exact_original_text_only_projection_and_normalization(self):
        model, genes, available, diseases = self.make_prior()
        joint_text = torch.cat((genes, diseases))
        joint_available = torch.cat((available, torch.ones(2, dtype=torch.bool)))
        reference = original_text_only_reference(joint_text, joint_available, 12)
        reference.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(model.text_emb, F.normalize(joint_text, dim=-1), rtol=0, atol=0)
        torch.testing.assert_close(model.forward_joint(), reference(), rtol=0, atol=0)
        model.train()
        training = model.forward_joint()
        model.eval()
        torch.testing.assert_close(training, model.forward_joint(), rtol=0, atol=0)

    def test_gene_disease_shapes_and_cell_prior_interface(self):
        model, _, _, _ = self.make_prior()
        self.assertEqual((model.n_genes, model.n_diseases, model.n_nodes, model.d), (4, 2, 6, 12))
        self.assertEqual(tuple(model.forward_joint().shape), (6, 12))
        self.assertEqual(tuple(model().shape), (4, 12))
        torch.testing.assert_close(model(), model.forward_joint()[:4], rtol=0, atol=0)
        self.assertEqual(model.has_text.tolist(), [True, False, True, True, True, True])

    def test_no_graph_parameters_buffers_or_modules_are_created(self):
        model, _, _, _ = self.make_prior()
        self.assertEqual(model.message_passing_layers, 0)
        self.assertEqual(model.mode, "text")
        self.assertEqual(set(dict(model.named_buffers())), {"text_emb", "has_text"})
        self.assertEqual(set(dict(model.named_parameters())), {
            "no_text", "text_mlp.0.weight", "text_mlp.0.bias", "text_mlp.2.weight",
            "text_mlp.2.bias", "out_norm.weight", "out_norm.bias"})
        self.assertEqual([type(module) for module in model.modules()], [
            ProjectionOnlyDiseaseGenePrior, nn.Sequential, nn.Linear, nn.GELU,
            nn.Linear, nn.LayerNorm])
        for name in ("layers", "g_src", "g_dst", "g_etype", "g_weight", "rel_text", "w_rel"):
            self.assertFalse(hasattr(model, name), name)

    def test_changing_one_node_does_not_change_other_forward_rows(self):
        model, _, _, _ = self.make_prior()
        before = model.forward_joint().detach().clone()
        with torch.no_grad():
            model.text_emb[4].copy_(F.normalize(torch.randn(256), dim=0))
        after = model.forward_joint().detach()
        self.assertGreater(float((before[4] - after[4]).abs().sum()), 0)
        unchanged = torch.tensor([0, 1, 2, 3, 5])
        torch.testing.assert_close(before[unchanged], after[unchanged], rtol=0, atol=0)

    def test_node_gradient_is_local_before_the_shared_projection(self):
        model, _, _, _ = self.make_prior()
        retained = []

        def retain_rows(_module, _inputs, output):
            output.retain_grad()
            retained.append(output)

        hook = model.text_mlp.register_forward_hook(retain_rows)
        output = model.forward_joint()
        (output[0] * torch.linspace(-1, 1, model.d)).sum().backward()
        hook.remove()
        gradient = retained[0].grad
        self.assertGreater(float(gradient[0].abs().sum()), 0)
        torch.testing.assert_close(gradient[1:], torch.zeros_like(gradient[1:]), rtol=0, atol=0)
        self.assertGreater(float(model.text_mlp[0].weight.grad.abs().sum()), 0)

    def test_fixed_text_inputs_and_missing_description_path(self):
        torch.manual_seed(41)
        genes = torch.randn(3, 256, requires_grad=True)
        diseases = torch.randn(2, 256, requires_grad=True)
        model = ProjectionOnlyDiseaseGenePrior(genes, [True, False, True], diseases, d=8)
        self.assertFalse(model.text_emb.requires_grad)
        initial = model.forward_joint()
        torch.testing.assert_close(initial[1], model.out_norm(model.no_text), rtol=0, atol=0)
        coefficients = torch.linspace(-1, 1, 8)
        ((initial[0] + initial[1] + initial[3]) * coefficients).sum().backward()
        self.assertIsNone(genes.grad)
        self.assertIsNone(diseases.grad)
        self.assertGreater(float(model.no_text.grad.abs().sum()), 0)
        self.assertTrue(bool(torch.isfinite(model.no_text.grad).all()))
        self.assertGreater(float(model.text_mlp[0].weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.out_norm.weight.grad.abs().sum()), 0)

    def test_invalid_text_shapes_and_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            ProjectionOnlyDiseaseGenePrior(torch.randn(3, 256), [True] * 3, torch.randn(2, 768))
        with self.assertRaises(ValueError):
            ProjectionOnlyDiseaseGenePrior(torch.randn(3, 256), [True] * 2, torch.randn(2, 256))
        with self.assertRaises(ValueError):
            ProjectionOnlyDiseaseGenePrior(torch.randn(3, 256), [True] * 3, torch.randn(2, 256), d=0)
        with self.assertRaises(ValueError):
            ProjectionOnlyDiseaseGenePrior(torch.randn(3, 256), [True] * 3,
                                           torch.full((2, 256), float("nan")))


if __name__ == "__main__":
    unittest.main()
