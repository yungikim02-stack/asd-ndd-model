"""Small scientific invariants for v4; no patient data or GPU jobs are opened."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4 / "src"))

from disease_text_views.model import MultiViewNoGNNPrior
from no_gnn_prior.model import NoGNNPriorPretrainer


def inputs():
    rng = torch.Generator().manual_seed(19)
    return dict(
        gene_features=F.normalize(torch.randn(6, 5, generator=rng), dim=1),
        disease_features=F.normalize(torch.randn(2, 5, generator=rng), dim=1),
        gg_edge_index=torch.tensor([[0, 1, 3, 4], [1, 2, 4, 5]]),
        gg_edge_weight=torch.tensor([.8, .7, .9, .6]),
        dg_edge_index=torch.tensor([[0, 0, 1, 1], [0, 1, 3, 4]]),
        dg_edge_weight=torch.tensor([.8, .7, .9, .6]),
        relation_features=F.normalize(torch.randn(2, 5, generator=rng), dim=1),
        hidden_dim=4, layers=2, dropout=.1,
    )


def attributes(views=4):
    rng = torch.Generator().manual_seed(20)
    return dict(
        disease_attribute_features=F.normalize(
            torch.randn(2 * views * 2, 5, generator=rng), dim=1),
        attribute_disease_indices=torch.arange(2).repeat_interleave(views * 2),
        attribute_view_indices=torch.arange(views).repeat_interleave(2).repeat(2),
    )


def make_model(*, extra=True):
    torch.manual_seed(11)
    return MultiViewNoGNNPrior(**inputs(), **(attributes() if extra else {}))


class MultiViewPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_no_message_passing_no_extra_parameters_and_frozen_features(self):
        model = make_model()
        torch.manual_seed(11)
        base = NoGNNPriorPretrainer(**inputs())
        self.assertEqual(model.message_passing_layers, 0)
        self.assertFalse(hasattr(model.encoder, "gg_messages"))
        self.assertEqual({n: p.shape for n, p in model.named_parameters()},
                         {n: p.shape for n, p in base.named_parameters()})
        for name, parameter in base.named_parameters():
            torch.testing.assert_close(parameter, dict(model.named_parameters())[name],
                                       rtol=0, atol=0)
        self.assertFalse(model.text_features.requires_grad)
        self.assertFalse(model.disease_attribute_features.requires_grad)
        before = model().detach().clone()
        model.gg_adjacency = torch.zeros_like(model.gg_adjacency)
        model.dg_adjacency = torch.zeros_like(model.dg_adjacency)
        torch.testing.assert_close(model(), before, rtol=0, atol=0)

    def test_sample_balances_diseases_views_and_multiple_positives(self):
        model = make_model()
        sampled = model.sample_disease_attributes(
            generator=torch.Generator().manual_seed(1),
            disease_attribute_samples_per_disease=8)
        self.assertEqual(sampled["positive_mask"].shape, (2, 16))
        self.assertEqual(sampled["positive_mask"].sum(1).tolist(), [8, 8])
        self.assertEqual(sampled["positive_mask"].sum(0).tolist(), [1] * 16)
        for disease in range(2):
            selected = sampled["disease_indices"] == disease
            self.assertEqual(torch.bincount(sampled["view_indices"][selected],
                                            minlength=4).tolist(), [2, 2, 2, 2])
        self.assertTrue(torch.equal(sampled["positive_mask"],
            torch.arange(2)[:, None] == sampled["disease_indices"][None, :]))

    def test_remainders_have_at_most_one_view_slot_difference(self):
        model = make_model()
        sampled = model.sample_disease_attributes(
            generator=torch.Generator().manual_seed(1),
            disease_attribute_samples_per_disease=7)
        for disease in range(2):
            counts = torch.bincount(sampled["view_indices"][
                sampled["disease_indices"] == disease], minlength=4)
            self.assertEqual(counts.sum().item(), 7)
            self.assertLessEqual((counts.max() - counts.min()).item(), 1)

    def test_sampling_is_reproducible_and_with_replacement(self):
        model = make_model()
        first = model.sample_disease_attributes(generator=torch.Generator().manual_seed(52),
            disease_attribute_samples_per_disease=40)
        second = model.sample_disease_attributes(generator=torch.Generator().manual_seed(52),
            disease_attribute_samples_per_disease=40)
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]))
        self.assertEqual(len(first["indices"]), 80)
        self.assertLess(len(first["indices"].unique()), len(first["indices"]))

    def test_wrong_attribute_correspondence_increases_controlled_loss(self):
        # Two orthogonal disease anchors and matching external descriptions.
        data = dict(gene_features=torch.tensor([[1., .1], [.1, 1.]]),
            disease_features=torch.eye(2),
            gg_edge_index=torch.tensor([[0], [1]]),
            relation_features=torch.eye(2), hidden_dim=2)
        extra = dict(disease_attribute_features=torch.eye(2),
            attribute_disease_indices=torch.tensor([0, 1]),
            attribute_view_indices=torch.tensor([0, 0]))
        normal = MultiViewNoGNNPrior(**data, **extra)
        wrong = MultiViewNoGNNPrior(**data, **{**extra,
            "attribute_disease_indices": torch.tensor([1, 0])})
        for model in (normal, wrong):
            model.encoder.project = nn.Identity()
        correct = normal.disease_attribute_contrastive_loss(
            generator=torch.Generator().manual_seed(1),
            disease_attribute_samples_per_disease=2)["loss"]
        swapped = wrong.disease_attribute_contrastive_loss(
            generator=torch.Generator().manual_seed(1),
            disease_attribute_samples_per_disease=2)["loss"]
        self.assertGreater(swapped.item() - correct.item(), 5.)

    def test_shuffle_uses_assigned_id_and_preserves_feature_bytes(self):
        values = attributes()
        original_ids = values["attribute_disease_indices"].clone()
        original_features = values["disease_attribute_features"].clone()
        values["attribute_disease_indices"] = 1 - original_ids
        model = MultiViewNoGNNPrior(**inputs(), **values)
        sampled = model.sample_disease_attributes(generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(model.disease_attribute_features, original_features,
                                   rtol=0, atol=0)
        self.assertTrue(torch.equal(original_ids[sampled["indices"]],
                                    1 - sampled["disease_indices"]))
        self.assertTrue(torch.equal(sampled["positive_mask"],
            torch.arange(2)[:, None] == sampled["disease_indices"][None, :]))

    def test_added_objective_updates_shared_text_projector_only(self):
        model = make_model()
        result = model.disease_attribute_contrastive_loss(
            generator=torch.Generator().manual_seed(13))
        self.assertEqual(result["valid_anchors"], 2)
        self.assertEqual(result["reverse_valid_anchors"], 16)
        result["loss"].backward()
        self.assertGreater(model.encoder.project[0].weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.attribute_projector.weight.grad)
        self.assertTrue(all(p.grad is None for p in model.relation_conditioner.parameters()))
        self.assertIsNone(model.text_features.grad)
        self.assertIsNone(model.disease_attribute_features.grad)

    def test_full_objective_reaches_relation_and_reconstruction_modules(self):
        model = make_model()
        result = model.pretraining_loss(generator=torch.Generator().manual_seed(31),
            attribute_sample_size=8, relation_sample_size=8)
        result["loss"].backward()
        self.assertGreater(model.relation_conditioner[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.description_decoder[0].weight.grad.abs().sum().item(), 0)

    def test_parent_draws_and_all_existing_objective_values_stay_unchanged(self):
        model = make_model()
        torch.manual_seed(11)
        base = NoGNNPriorPretrainer(**inputs())
        rng_base = torch.Generator().manual_seed(43)
        rng_new = torch.Generator().manual_seed(43)
        for _ in range(3):
            old = base.pretraining_loss(generator=rng_base,
                attribute_sample_size=6, relation_sample_size=5)
            new = model.pretraining_loss(generator=rng_new,
                attribute_sample_size=6, relation_sample_size=5,
                disease_attribute_weight=.7)
            for key, value in old.items():
                if key == "loss":
                    torch.testing.assert_close(new[key], value + .7 * new["disease_attribute_loss"])
                elif torch.is_tensor(value):
                    torch.testing.assert_close(new[key], value, rtol=0, atol=0)
                else:
                    self.assertEqual(new[key], value)
            self.assertTrue(torch.equal(rng_base.get_state(), rng_new.get_state()))

    def test_global_rng_state_also_stays_in_parent_budget(self):
        model = make_model()
        torch.manual_seed(11)
        base = NoGNNPriorPretrainer(**inputs())
        torch.manual_seed(66)
        base.pretraining_loss(attribute_sample_size=6, relation_sample_size=5)
        expected = torch.random.get_rng_state()
        torch.manual_seed(66)
        model.pretraining_loss(attribute_sample_size=6, relation_sample_size=5)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), expected))

    def test_legacy_without_new_attributes_is_numerically_v3(self):
        model = make_model(extra=False)
        torch.manual_seed(11)
        base = NoGNNPriorPretrainer(**inputs())
        old = base.pretraining_loss(generator=torch.Generator().manual_seed(77))
        new = model.pretraining_loss(generator=torch.Generator().manual_seed(77))
        for key, value in old.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(new[key], value, rtol=0, atol=0)
            else:
                self.assertEqual(new[key], value)
        self.assertEqual(new["disease_attribute_valid_anchors"], 0)
        self.assertEqual(new["disease_attribute_sampled_attributes"], 0)
        self.assertEqual(new["disease_attribute_loss"].item(), 0.)

    def test_export_is_frozen_and_preserves_source_training_mode(self):
        model = make_model()
        for training in (True, False):
            model.train(training)
            expected = model().detach()
            result = model.export_frozen_prior()
            self.assertEqual(model.training, training)
            self.assertFalse(result.training)
            self.assertFalse(result.gene_embeddings.requires_grad)
            torch.testing.assert_close(result.gene_embeddings, expected[:6])
            torch.testing.assert_close(result.disease_embeddings, expected[6:])
            result.train(True)
            self.assertFalse(result.training)

    def test_state_roundtrip_preserves_attribute_assignments_and_exports(self):
        model = make_model()
        other = make_model()
        other.load_state_dict(copy.deepcopy(model.state_dict()))
        a = model.disease_attribute_contrastive_loss(generator=torch.Generator().manual_seed(3))
        b = other.disease_attribute_contrastive_loss(generator=torch.Generator().manual_seed(3))
        torch.testing.assert_close(a["loss"], b["loss"], rtol=0, atol=0)
        self.assertTrue(torch.equal(a["positive_mask"], b["positive_mask"]))

    def test_invalid_features_indices_and_view_coverage_are_rejected(self):
        cases = []
        bad = attributes(); bad["disease_attribute_features"][0, 0] = float("nan")
        cases.append((bad, "finite"))
        bad = attributes(); bad["disease_attribute_features"][0] = 0
        cases.append((bad, "nonzero"))
        bad = attributes(); bad["attribute_disease_indices"] = bad["attribute_disease_indices"].float()
        cases.append((bad, "integer"))
        bad = attributes(); bad["attribute_disease_indices"][0] = 2
        cases.append((bad, "outside"))
        bad = attributes(); bad["attribute_view_indices"][0] = -1
        cases.append((bad, "nonnegative"))
        bad = attributes(); bad["attribute_view_indices"][0:2] = 9
        cases.append((bad, "same available"))
        bad = attributes(); del bad["attribute_view_indices"]
        cases.append((bad, "supplied together"))
        for extra, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                MultiViewNoGNNPrior(**inputs(), **extra)

    def test_invalid_sample_budget_weights_and_temperature_are_rejected(self):
        model = make_model()
        for slots in (0, -1, 1.5, True):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError, "positive integer"):
                model.pretraining_loss(disease_attribute_samples_per_disease=slots)
        for weight in (-1., float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, "nonnegative"):
                model.pretraining_loss(disease_attribute_weight=weight)
        with self.assertRaisesRegex(ValueError, "temperature"):
            model.disease_attribute_contrastive_loss(temperature=0)


if __name__ == "__main__":
    unittest.main()
