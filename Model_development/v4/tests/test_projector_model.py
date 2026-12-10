"""Scientific controls for the main-projector-only R2 comparison."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from disease_text_views.model import MultiViewNoGNNPrior
from disease_text_views.projector_model import (
    GatedResidualProjector, ParameterMatchedMLP, ProjectorNoGNNPrior,
    PROJECTOR_VARIANTS,
)


def inputs(text_dim=768):
    rng = np.random.default_rng(77)
    genes = rng.normal(size=(17, text_dim)).astype(np.float32)
    names = rng.normal(size=(2, text_dim)).astype(np.float32)
    relations = rng.normal(size=(2, text_dim)).astype(np.float32)
    gg = np.asarray([[0, 1, 2, 3, 4, 5, 6, 7],
                     [4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.int64)
    dg = np.asarray([[0, 0, 0, 1, 1, 1], [0, 1, 2, 9, 10, 11]], dtype=np.int64)
    args = (genes, names, gg, np.ones(8, dtype=np.float32),
            dg, np.ones(6, dtype=np.float32), relations)
    kwargs = dict(hidden_dim=128, layers=2, dropout=.1,
        disease_attribute_features=names,
        attribute_disease_indices=np.arange(2),
        attribute_view_indices=np.zeros(2, dtype=np.int64))
    return args, kwargs


def prior(variant, seed=123):
    args, kwargs = inputs()
    torch.manual_seed(seed)
    return ProjectorNoGNNPrior(*args, projector_variant=variant, **kwargs)


class ArchitectureTests(unittest.TestCase):
    def test_real_dimensions_and_parameter_matching(self):
        expected = dict(simple=98_688, mlp=887_441, gated_residual=887_424)
        for variant in PROJECTOR_VARIANTS:
            with self.subTest(variant=variant):
                model = prior(variant).eval()
                self.assertEqual(tuple(model().shape), (19, 128))
                count = sum(p.numel() for p in model.encoder.project.parameters())
                self.assertEqual(count, expected[variant])
                self.assertEqual(model.architecture["projector_parameters"], count)
                self.assertEqual(model.architecture["projector_output_dim"], 128)
                self.assertEqual(model.architecture["message_passing_layers"], 0)
        self.assertLess(abs(expected["mlp"]-expected["gated_residual"])/expected["gated_residual"], .00002)

    def test_only_main_projector_tensors_and_modules_change(self):
        args, kwargs = inputs()
        torch.manual_seed(123)
        reference = MultiViewNoGNNPrior(*args, **kwargs)
        reference_state = reference.state_dict()
        reference_parameters = dict(reference.named_parameters())
        for variant in PROJECTOR_VARIANTS:
            with self.subTest(variant=variant):
                model = prior(variant)
                actual = model.state_dict()
                retained = {k for k in reference_state if not k.startswith("encoder.project.")}
                self.assertEqual(retained, {k for k in actual if not k.startswith("encoder.project.")})
                for key in retained:
                    left, right = reference_state[key], actual[key]
                    if left.is_sparse:
                        left, right = left.to_dense(), right.to_dense()
                    self.assertTrue(torch.equal(left, right), key)
                self.assertEqual({k for k in reference_parameters if not k.startswith("encoder.project.")},
                    {k for k, _ in model.named_parameters() if not k.startswith("encoder.project.")})

    def test_simple_matches_original_forward_loss_and_global_rng_exactly(self):
        args, kwargs = inputs()
        torch.manual_seed(123)
        original = MultiViewNoGNNPrior(*args, **kwargs).eval()
        original_state = torch.random.get_rng_state().clone()
        changed = prior("simple").eval()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), original_state))
        self.assertTrue(torch.equal(original(), changed()))
        options = dict(attribute_sample_size=8, relation_sample_size=5,
                       disease_attribute_samples_per_disease=8)
        first = original.pretraining_loss(generator=torch.Generator().manual_seed(88), **options)
        second = changed.pretraining_loss(generator=torch.Generator().manual_seed(88), **options)
        self.assertEqual(set(first), set(second))
        for key in first:
            if torch.is_tensor(first[key]):
                self.assertTrue(torch.equal(first[key], second[key]), key)
            else:
                self.assertEqual(first[key], second[key], key)

    def test_all_constructors_preserve_parent_cpu_random_stream(self):
        args, kwargs = inputs()
        torch.manual_seed(123)
        MultiViewNoGNNPrior(*args, **kwargs)
        expected_state = torch.random.get_rng_state().clone()
        expected_following = torch.rand(16)
        for variant in PROJECTOR_VARIANTS:
            with self.subTest(variant=variant):
                prior(variant)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))
                self.assertTrue(torch.equal(torch.rand(16), expected_following))

    def test_unknown_variant_rejected(self):
        args, kwargs = inputs()
        with self.assertRaises(ValueError):
            ProjectorNoGNNPrior(*args, projector_variant="transformer", **kwargs)


class LearningTests(unittest.TestCase):
    def test_gated_formula_and_gradient_reach_every_branch(self):
        torch.manual_seed(14)
        module = GatedResidualProjector(8, 4, hidden_dim=11, dropout=.1).eval()
        values = torch.randn(7, 8)
        gate = module.gate(values)
        expected = gate*module.mlp(values)+(1-gate)*module.residual_proj(values)
        torch.testing.assert_close(module(values), expected, rtol=0., atol=0.)
        self.assertTrue(((gate>0)&(gate<1)).all())
        module(values).square().mean().backward()
        for name, parameter in module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0., name)

    def test_full_prior_objectives_update_projector_and_keep_fixed_features(self):
        expected_keys = {"feature_loss", "attribute_loss", "gg_relation_loss",
                         "dg_relation_loss", "disease_attribute_loss"}
        generator_states = []
        for variant in PROJECTOR_VARIANTS:
            with self.subTest(variant=variant):
                model = prior(variant).train()
                features = model.text_features.clone()
                relation_features = model.relation_features.clone()
                old = {k: p.detach().clone() for k, p in model.encoder.project.named_parameters()}
                generator = torch.Generator().manual_seed(122)
                result = model.pretraining_loss(generator=generator,
                    attribute_sample_size=8, relation_sample_size=5,
                    disease_attribute_samples_per_disease=8)
                self.assertTrue(expected_keys.issubset(result))
                self.assertTrue(torch.isfinite(result["loss"]))
                result["loss"].backward()
                self.assertTrue(all(p.grad is not None for p in model.encoder.project.parameters()))
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
                optimizer.step()
                self.assertTrue(any(not torch.equal(old[k], p) for k, p in model.encoder.project.named_parameters()))
                self.assertTrue(torch.equal(features, model.text_features))
                self.assertTrue(torch.equal(relation_features, model.relation_features))
                self.assertIsNone(model.text_features.grad)
                self.assertIsNone(model.relation_features.grad)
                generator_states.append(generator.get_state())
        self.assertTrue(all(torch.equal(generator_states[0], value) for value in generator_states))

    def test_checkpoint_state_reload_and_frozen_exports(self):
        for variant in PROJECTOR_VARIANTS:
            with self.subTest(variant=variant):
                model = prior(variant).eval()
                with torch.no_grad():
                    expected = model().clone()
                state = deepcopy(model.state_dict())
                restored = prior(variant, seed=777).eval()
                restored.load_state_dict(state, strict=True)
                self.assertTrue(torch.equal(restored(), expected))
                exported = restored.export_frozen_prior()
                self.assertFalse(exported.gene_embeddings.requires_grad)
                self.assertFalse(exported.disease_embeddings.requires_grad)
                self.assertEqual(tuple(exported.gene_embeddings.shape), (17, 128))
                self.assertEqual(tuple(exported.disease_embeddings.shape), (2, 128))
                self.assertTrue(torch.equal(exported.gene_embeddings, expected[:17]))
                self.assertTrue(torch.equal(exported.disease_embeddings, expected[17:]))


if __name__ == "__main__":
    unittest.main()
