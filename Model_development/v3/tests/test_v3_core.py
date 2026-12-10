"""Check that the sole v1 intervention removes E1 neighbor aggregation."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from no_gnn_prior.model import (NoGNNPriorPretrainer, ProjectionOnlyGeneDiseaseEncoder,
                               DiseasePriorClassifier, FrozenDiseaseGenePrior)
from disease_prior.model import DiseaseGenePriorPretrainer
from disease_prior import model as original


def inputs():
    generator = torch.Generator().manual_seed(11)
    gene = F.normalize(torch.randn(9, 12, generator=generator), dim=-1)
    disease = F.normalize(torch.randn(3, 12, generator=generator), dim=-1)
    relation = F.normalize(torch.randn(2, 12, generator=generator), dim=-1)
    gg = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    dg = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 3, 4, 5]])
    return gene, disease, gg, torch.ones(5), dg, torch.ones(6), relation


def prior(cls=NoGNNPriorPretrainer):
    torch.manual_seed(19)
    return cls(*inputs(), hidden_dim=8, layers=2, dropout=.1)


def loss(model):
    return model.pretraining_loss(generator=torch.Generator().manual_seed(3),
                                  attribute_sample_size=8, relation_sample_size=6)


def test_surviving_v1_tensors_and_constructor_RNG_match_bit_for_bit():
    baseline = prior(DiseaseGenePriorPretrainer)
    original_rng = torch.random.get_rng_state().clone()
    ablated = prior()
    assert torch.equal(torch.random.get_rng_state(), original_rng)
    baseline_state = baseline.state_dict()
    for key, value in ablated.state_dict().items():
        expected = baseline_state[key]
        if value.is_sparse:
            assert torch.equal(value.coalesce().indices(), expected.coalesce().indices()), key
            assert torch.equal(value.coalesce().values(), expected.coalesce().values()), key
        else:
            assert torch.equal(value, expected), key
    removed = set(baseline_state) - set(ablated.state_dict())
    assert removed
    assert all(key.startswith(('encoder.gg_messages.', 'encoder.dg_messages.', 'encoder.norms.'))
               for key in removed)
    assert sum(p.numel() for p in baseline.parameters()) > sum(p.numel() for p in ablated.parameters())


def test_losses_exports_and_E2_are_the_unmodified_v1_implementations():
    for name in ('forward', 'pretraining_loss', '_relation_loss', 'export_frozen_prior'):
        assert getattr(NoGNNPriorPretrainer, name) is getattr(DiseaseGenePriorPretrainer, name)
    assert DiseasePriorClassifier is original.DiseasePriorClassifier
    assert FrozenDiseaseGenePrior is original.FrozenDiseaseGenePrior


def test_no_message_passing_modules_and_adjacency_never_used(monkeypatch):
    model = prior()
    assert isinstance(model.encoder, ProjectionOnlyGeneDiseaseEncoder)
    assert model.message_passing_layers == 0
    assert model.removed_message_passing_layers == 2
    assert model.architecture['message_passing_layers'] == 0
    assert model.architecture['reference_first_encoder_layers'] == 2
    assert 'layers' not in model.architecture
    assert not any(hasattr(model.encoder, name) for name in ('gg_messages', 'dg_messages', 'norms', 'dropout'))
    def forbid_spmm(*args, **kwargs):
        raise AssertionError('projection-only E1 must not aggregate neighbors')
    monkeypatch.setattr(torch.sparse, 'mm', forbid_spmm)
    expected = model.encoder.project(model.text_features)
    torch.testing.assert_close(model(), expected, rtol=0, atol=0)
    # Adjacencies are retained as provenance buffers, but even unusable values
    # cannot influence the encoder or its unchanged graph-supervised losses.
    model.gg_adjacency = torch.tensor(float('nan'))
    model.dg_adjacency = torch.tensor(float('nan'))
    torch.testing.assert_close(model(), expected, rtol=0, atol=0)
    assert torch.isfinite(loss(model)['loss'])


def test_a_nodes_feature_change_does_not_propagate_to_neighbors():
    model = prior().eval()
    before = model().detach()
    with torch.no_grad():
        model.text_features[1, 0] += 2.
    after = model().detach()
    assert not torch.equal(before[1], after[1])
    other = torch.arange(len(before)) != 1
    assert torch.equal(before[other], after[other])


def test_exact_v1_objective_values_after_only_projection_forward_intervention(monkeypatch):
    baseline = prior(DiseaseGenePriorPretrainer)
    ablated = prior()
    monkeypatch.setattr(baseline.encoder, 'forward',
                        lambda text, gg, dg: baseline.encoder.project(text.detach()))
    expected, actual = loss(baseline), loss(ablated)
    assert expected.keys() == actual.keys()
    for key in expected:
        if torch.is_tensor(actual[key]):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        else:
            assert actual[key] == expected[key], key
    assert actual['gg_valid_anchors'] > 0
    assert actual['dg_valid_anchors'] > 0
    assert actual['attribute_valid_anchors'] == 8
    torch.testing.assert_close(actual['loss'], actual['feature_loss'] + .1 * actual['attribute_loss']
                               + actual['gg_relation_loss'] + actual['dg_relation_loss'])


def test_attribute_and_relation_sampling_draws_match_v1_across_updates(monkeypatch):
    baseline, ablated = prior(DiseaseGenePriorPretrainer), prior()
    collected = [[], []]
    def recorder(history):
        def draw(total, count, generator, device):
            selected = DiseaseGenePriorPretrainer._draw(total, count, generator, device)
            history.append((total, count, selected.detach().clone()))
            return selected
        return draw
    monkeypatch.setattr(baseline, '_draw', recorder(collected[0]))
    monkeypatch.setattr(ablated, '_draw', recorder(collected[1]))
    generators = [torch.Generator().manual_seed(13), torch.Generator().manual_seed(13)]
    for _ in range(3):
        for model, generator in zip((baseline, ablated), generators):
            model.pretraining_loss(generator=generator, attribute_sample_size=8, relation_sample_size=6)
        assert torch.equal(generators[0].get_state(), generators[1].get_state())
    assert len(collected[0]) == len(collected[1]) == 9
    for reference, actual in zip(*collected):
        assert reference[:2] == actual[:2]
        assert torch.equal(reference[2], actual[2])


@pytest.mark.parametrize('term', ['feature_loss', 'attribute_loss', 'gg_relation_loss', 'dg_relation_loss'])
def test_every_retained_loss_has_projection_gradients(term):
    model = prior()
    values = loss(model)
    assert torch.isfinite(values[term])
    values[term].backward()
    assert model.encoder.project[0].weight.grad.norm() > 0
    assert model.text_features.grad is None
    assert model.relation_features.grad is None
    if term.endswith('relation_loss'):
        assert model.relation_projector.weight.grad.norm() > 0
        assert model.relation_conditioner[0].weight.grad.norm() > 0


def test_all_nodes_export_frozen_including_isolated_gene_and_mode_restores():
    model = prior().train()
    frozen = model.export_frozen_prior()
    assert model.training
    assert frozen.gene_embeddings.shape == (9, 8)
    assert frozen.disease_embeddings.shape == (3, 8)
    assert not list(frozen.parameters())
    assert torch.isfinite(frozen.gene_embeddings).all()
    expected = model.encoder.project(model.text_features).detach()
    assert torch.equal(frozen.gene_embeddings, expected[:9])
    assert torch.equal(frozen.disease_embeddings, expected[9:])
    assert torch.equal(frozen.gene_embeddings[8], expected[8])


def test_E1_state_roundtrip_is_strict_and_preserves_graph_contrastive_losses():
    model = prior()
    loss(model)['loss'].backward()
    with torch.no_grad():
        model.encoder.project[0].weight.add_(.01)
    restored = prior()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(model(), restored())
    first, second = loss(model), loss(restored)
    for key in first:
        if torch.is_tensor(first[key]):
            assert torch.equal(first[key], second[key]), key
        else:
            assert first[key] == second[key], key


def test_original_E2_forward_and_checkpoint_roundtrip_remain_exact():
    frozen = prior().export_frozen_prior()
    torch.manual_seed(23)
    model = DiseasePriorClassifier(frozen.gene_embeddings, frozen.disease_embeddings,
        torch.zeros(8), torch.ones(8), num_classes=4, disease_dim=8, projection_dim=6,
        dropout=0.).eval()
    readouts = torch.randn(4, 3, 8)
    first = model.forward_readout_bags(readouts)
    assert first['logits'].shape == (4, 4)
    assert first['contrastive_embedding'].shape == (4, 6)
    assert 'labels' not in inspect.signature(model.forward).parameters
    checkpoint = {'state_dict': model.state_dict(), 'architecture': model.architecture}
    restored = DiseasePriorClassifier.from_checkpoint(checkpoint).eval()
    second = restored.forward_readout_bags(readouts)
    for key in ('cell_embeddings', 'donor_embedding', 'contrastive_embedding', 'logits'):
        assert torch.equal(first[key], second[key]), key
    F.cross_entropy(first['logits'], torch.arange(4)).backward()
    assert model.diagnosis_decoder.prototype_projection.weight.grad.norm() > 0
    assert model.diagnosis_decoder.control_prototype.grad.norm() > 0
    assert model.disease_encoder[0].weight.grad.norm() > 0
    assert not list(model.prior.parameters())
