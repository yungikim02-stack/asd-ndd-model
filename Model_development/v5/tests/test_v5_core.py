"""Check genuine attribute eligibility and the preserved full-node interface."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from attribute_repair.model import AttributeRepairPriorPretrainer, DiseasePriorClassifier
from no_gnn_prior.model import NoGNNPriorPretrainer
from disease_prior.model import DiseasePriorClassifier as OriginalClassifier
from disease_prior.objectives import symmetric_attribute_loss


def make_inputs():
    generator = torch.Generator().manual_seed(11)
    genes = F.normalize(torch.randn(9, 12, generator=generator), dim=-1)
    diseases = F.normalize(torch.randn(3, 12, generator=generator), dim=-1)
    relations = F.normalize(torch.randn(2, 12, generator=generator), dim=-1)
    gene_mask = torch.tensor([True, False, True, False, True, False, True, False, False])
    disease_mask = torch.tensor([True, False, True])
    gene_attributes = F.normalize(torch.randn(9, 12, generator=generator), dim=-1)
    disease_attributes = F.normalize(torch.randn(3, 12, generator=generator), dim=-1)
    gene_attributes[~gene_mask] = 0
    disease_attributes[~disease_mask] = 0
    gg = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    dg = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 3, 4, 5]])
    return (genes, diseases, gg, torch.ones(5), dg, torch.ones(6), relations), {
        'gene_attribute_features': gene_attributes,
        'disease_attribute_features': disease_attributes,
        'gene_attribute_mask': gene_mask,
        'disease_attribute_mask': disease_mask}


def model(**overrides):
    positional, keywords = make_inputs()
    keywords.update(overrides)
    torch.manual_seed(19)
    return AttributeRepairPriorPretrainer(*positional, **keywords,
                                          hidden_dim=8, layers=2, dropout=.1)


def loss(prior):
    return prior.pretraining_loss(generator=torch.Generator().manual_seed(3),
                                   attribute_sample_size=6, relation_sample_size=6)


def test_only_real_attribute_nodes_can_be_positive_pairs():
    prior = model()
    for seed in range(30):
        selected = prior.sample_attribute_nodes(5, torch.Generator().manual_seed(seed))
        assert prior.attribute_mask[selected].all()
        assert len(selected) == 5
        assert set(selected[selected >= 9].tolist()) == {9, 11}
        assert not set(selected.tolist()) & {1, 3, 5, 7, 8, 10}
    values = loss(prior)
    assert values['attribute_unavailable_nodes'] == 0
    assert values['attribute_valid_anchors'] == 6
    assert values['attribute_gene_nodes'] == 4
    assert values['attribute_disease_nodes'] == 2


def test_loss_uses_actual_different_attribute_inputs_and_shared_projection():
    prior = model()
    generators = torch.Generator().manual_seed(3)
    seeds = torch.randint(0, 2**63 - 1, (3,), generator=generators)
    selected = prior.sample_attribute_nodes(6, torch.Generator().manual_seed(int(seeds[0])))
    names = prior()[selected]
    attributes = prior.encoder.project(prior.attribute_features[selected])
    expected = symmetric_attribute_loss(names, attributes, temperature=.1)['loss']
    actual = loss(prior)
    torch.testing.assert_close(actual['attribute_loss'], expected)
    assert not torch.equal(prior.text_features[selected], prior.attribute_features[selected])
    # No second attribute-specific projection or restoration decoder survives.
    assert not hasattr(prior, 'attribute_projector')
    assert not hasattr(prior, 'description_decoder')
    assert all(not name.startswith(('attribute_projector', 'description_decoder'))
               for name, _ in prior.named_parameters())
    torch.testing.assert_close(actual['loss'], .1 * actual['attribute_loss']
                               + actual['gg_relation_loss'] + actual['dg_relation_loss'])
    assert actual['feature_loss'].item() == 0


def test_no_valid_attribute_still_allows_relation_only_learning():
    positional, kwargs = make_inputs()
    kwargs['gene_attribute_features'].zero_()
    kwargs['disease_attribute_features'].zero_()
    kwargs['gene_attribute_mask'].zero_()
    kwargs['disease_attribute_mask'].zero_()
    prior = AttributeRepairPriorPretrainer(*positional, **kwargs, hidden_dim=8)
    values = loss(prior)
    assert values['attribute_valid_anchors'] == 0
    assert values['attribute_loss'].item() == 0
    assert values['gg_valid_anchors'] > 0
    assert values['dg_valid_anchors'] > 0
    assert torch.isfinite(values['loss'])


@pytest.mark.parametrize('term', ['attribute_loss', 'gg_relation_loss', 'dg_relation_loss'])
def test_every_active_loss_updates_shared_projection_and_no_frozen_input(term):
    prior = model()
    value = loss(prior)[term]
    value.backward()
    assert prior.encoder.project[0].weight.grad.norm() > 0
    assert prior.text_features.grad is None
    assert prior.attribute_features.grad is None
    if term.endswith('relation_loss'):
        assert prior.relation_conditioner[0].weight.grad.norm() > 0


def test_export_is_the_name_path_for_every_original_gene_and_disease():
    prior = model().eval()
    expected = prior.encoder.project(prior.text_features)
    exported = prior.export_frozen_prior()
    assert exported.gene_embeddings.shape == (9, 8)
    assert exported.disease_embeddings.shape == (3, 8)
    torch.testing.assert_close(exported.gene_embeddings, expected[:9])
    torch.testing.assert_close(exported.disease_embeddings, expected[9:])
    assert not exported.gene_embeddings.requires_grad
    assert prior.message_passing_layers == 0
    assert DiseasePriorClassifier is OriginalClassifier


def test_primary_projection_and_relation_initialization_match_v3():
    positional, _ = make_inputs()
    torch.manual_seed(19)
    reference = NoGNNPriorPretrainer(*positional, hidden_dim=8, layers=2, dropout=.1)
    repaired = model()
    for name, parameter in repaired.named_parameters():
        torch.testing.assert_close(parameter, dict(reference.named_parameters())[name], rtol=0, atol=0)


def test_invalid_attribute_storage_and_reconstruction_are_rejected():
    _, kwargs = make_inputs()
    kwargs['gene_attribute_features'][1, 0] = 1
    with pytest.raises(ValueError, match='explicit zeros'):
        model(**kwargs)
    with pytest.raises(ValueError, match='feature_weight must be zero'):
        model().pretraining_loss(feature_weight=1)


def test_placeholder_and_repeated_name_are_not_extra_attributes():
    path = ROOT / 'scripts/01_01_prepare_attributes.py'
    spec = importlib.util.spec_from_file_location('v5_attribute_prep_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for text in ['', 'TP53', 'Gene Symbol TP53', 'Gene ID ENSG00000141510',
                 'Gene ID ENSG00000141510 Gene Symbol TP53',
                 'Gene ID ENSG00000141510 [functional description unavailable]']:
        assert not module.real_attribute(text, 'TP53')
    assert module.real_attribute('This gene encodes a tumor suppressor protein.', 'TP53')
