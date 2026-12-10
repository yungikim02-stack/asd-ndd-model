from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from disease_prior.model import DiseaseGenePriorPretrainer, DiseasePriorClassifier, expression_weighted_readout
from disease_prior.objectives import multi_positive_contrastive_loss


def fixture_values():
    generator = torch.Generator().manual_seed(17)
    genes = F.normalize(torch.randn(9, 12, generator=generator), dim=1)
    diseases = F.normalize(torch.randn(3, 12, generator=generator), dim=1)
    relation = F.normalize(torch.randn(2, 12, generator=generator), dim=1)
    gg = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    dg = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 3, 4, 5]])
    return genes, diseases, gg, dg, relation


def make_prior(dg=None):
    genes, diseases, gg, default_dg, relation = fixture_values()
    torch.manual_seed(22)
    return DiseaseGenePriorPretrainer(genes, diseases, gg, torch.ones(gg.shape[1]),
        default_dg if dg is None else dg, relation_features=relation, hidden_dim=8, layers=2, dropout=0.)


def make_classifier():
    prior = make_prior().export_frozen_prior()
    torch.manual_seed(31)
    return DiseasePriorClassifier(prior.gene_embeddings, prior.disease_embeddings,
        torch.zeros(8), torch.ones(8), num_classes=4, disease_dim=8, projection_dim=5, dropout=0.)


def test_external_e1_has_no_patient_inputs_and_preserves_isolated_genes():
    prior = make_prior()
    assert list(inspect.signature(prior.forward).parameters) == []
    frozen = prior.export_frozen_prior()
    assert frozen.gene_embeddings.shape == (9, 8)
    assert frozen.disease_embeddings.shape == (3, 8)
    assert torch.isfinite(frozen.gene_embeddings[8]).all()  # isolated gene
    assert not list(frozen.parameters())
    assert not frozen.training
    frozen.train()
    assert not frozen.training


def test_disease_gene_edges_change_both_gene_and_disease_representations():
    real = make_prior()
    text_only = make_prior(torch.empty((2, 0), dtype=torch.long))
    # All architecture parameters are matched; the sole input difference is DG.
    for (left_name, left), (right_name, right) in zip(real.named_parameters(), text_only.named_parameters()):
        assert left_name == right_name
        assert torch.equal(left, right)
    left = real.export_frozen_prior()
    right = text_only.export_frozen_prior()
    assert not torch.allclose(left.gene_embeddings[:6], right.gene_embeddings[:6])
    assert not torch.allclose(left.disease_embeddings, right.disease_embeddings)


def test_e1_losses_are_finite_and_backpropagate_but_not_into_fixed_features():
    prior = make_prior()
    original = prior.text_features.clone()
    losses = prior.pretraining_loss(generator=torch.Generator().manual_seed(1),
        attribute_sample_size=8, relation_sample_size=6)
    for name in ['loss', 'feature_loss', 'attribute_loss', 'gg_relation_loss', 'dg_relation_loss']:
        assert torch.isfinite(losses[name])
    assert losses['dg_valid_anchors'] > 0
    assert losses['gg_valid_anchors'] > 0
    losses['loss'].backward()
    assert prior.encoder.gg_messages[0].weight.grad.norm() > 0
    assert prior.encoder.dg_messages[0].weight.grad.norm() > 0
    assert prior.text_features.grad is None
    assert torch.equal(prior.text_features, original)


def test_text_only_arm_uses_same_loss_api_and_has_zero_dg_loss():
    prior = make_prior(torch.empty((2, 0), dtype=torch.long))
    losses = prior.pretraining_loss(generator=torch.Generator().manual_seed(1),
        attribute_sample_size=8, relation_sample_size=6)
    assert torch.isfinite(losses['loss'])
    assert losses['dg_relation_loss'].item() == 0
    assert losses['dg_valid_anchors'] == 0
    losses['loss'].backward()
    assert prior.encoder.gg_messages[0].weight.grad.norm() > 0


def test_attribute_and_gg_rng_draws_stay_matched_across_dg_and_no_dg_arms():
    models = [make_prior(), make_prior(torch.empty((2, 0), dtype=torch.long))]
    generators = [torch.Generator().manual_seed(71) for _ in models]
    histories = [[], []]
    for index, model in enumerate(models):
        original = model._draw
        def capture(total, count, generator, device, *, i=index, draw=original):
            result = draw(total, count, generator, device)
            histories[i].append((total, result.clone()))
            return result
        model._draw = capture
    for _ in range(3):
        for model, generator in zip(models, generators):
            model.pretraining_loss(generator=generator, attribute_sample_size=8, relation_sample_size=6)
        assert torch.equal(generators[0].get_state(), generators[1].get_state())
    # Each real-DG step draws attribute/GG/DG; text-only draws attribute/GG.
    for step in range(3):
        for channel in range(2):
            left_total, left_sample = histories[0][3 * step + channel]
            right_total, right_sample = histories[1][2 * step + channel]
            assert left_total == right_total
            assert torch.equal(left_sample, right_sample)


def test_all_known_shared_targets_are_positive_and_candidate_alignment_is_exact(monkeypatch):
    prior = make_prior()
    observed = []
    import disease_prior.model as module
    original = module.multi_positive_contrastive_loss
    def recording(queries, keys, positives, **kwargs):
        observed.append((positives.detach().clone(), len(queries), len(keys)))
        return original(queries, keys, positives, **kwargs)
    monkeypatch.setattr(module, 'multi_positive_contrastive_loss', recording)
    prior._relation_loss(prior(), 1, 6, torch.Generator().manual_seed(5), .1)
    mask, _, target_count = observed[0]
    assert target_count == 5  # unique gene IDs 0,1,3,4,5
    assert mask.shape == (6, 5)
    assert mask.sum(1).tolist() == [2] * 6
    # Gene1 is a positive for BOTH disease0 and disease1, never a false negative.
    assert int(mask[:, 1].sum()) == 4


def test_contrastive_candidate_exclusion_and_all_positive_rows():
    queries = torch.eye(3, requires_grad=True)
    positives = torch.eye(3, dtype=torch.bool)
    candidates = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 0, 1]], dtype=torch.bool)
    out = multi_positive_contrastive_loss(queries, torch.eye(3), positives, candidates=candidates)
    assert out['valid_anchors'] == 2
    assert torch.isfinite(out['loss'])
    out['loss'].backward()
    assert queries.grad is not None
    skipped = multi_positive_contrastive_loss(queries, torch.eye(3), torch.ones((3, 3), dtype=torch.bool))
    assert skipped['valid_anchors'] == 0 and skipped['loss'].item() == 0


def test_e2_scores_every_class_and_does_not_accept_a_diagnosis():
    model = make_classifier().eval()
    counts = torch.tensor([[[5., 0., 1., 0., 2., 0., 0., 0., 0.], [0., 4., 0., 1., 0., 0., 0., 0., 0.]]])
    result = model(counts)
    assert result['logits'].shape == (1, 4)
    assert result['contrastive_embedding'].shape == (1, 5)
    with pytest.raises(TypeError):
        model(counts, diagnosis=torch.tensor([2]))
    assert 'labels' not in inspect.signature(model.forward).parameters


def test_diagnosis_gradients_update_control_and_e2_but_frozen_prior_stays_unchanged():
    model = make_classifier()
    old_gene = model.prior.gene_embeddings.clone()
    old_disease = model.prior.disease_embeddings.clone()
    readouts = torch.randn(4, 2, 8, requires_grad=True)
    output = model.forward_readout_bags(readouts)
    loss = F.cross_entropy(output['logits'], torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert readouts.grad is None
    assert not list(model.prior.parameters())
    assert model.diagnosis_decoder.control_prototype.grad.norm() > 0
    assert model.diagnosis_decoder.prototype_projection.weight.grad.norm() > 0
    assert model.disease_encoder[0].weight.grad.norm() > 0
    torch.optim.AdamW(model.parameters(), lr=.01).step()
    assert torch.equal(model.prior.gene_embeddings, old_gene)
    assert torch.equal(model.prior.disease_embeddings, old_disease)
    free_class_parameters = [name for name, _ in model.diagnosis_decoder.named_parameters() if 'prototype' in name]
    assert free_class_parameters == ['control_prototype', 'prototype_projection.weight']


def test_masked_bags_ignore_padded_cells_and_deterministic_checkpoint_roundtrip():
    model = make_classifier().eval()
    readouts = torch.randn(2, 3, 8)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool)
    output = model.forward_readout_bags(readouts, mask)
    altered = readouts.clone(); altered[~mask] = 9999.
    assert torch.equal(output['logits'], model.forward_readout_bags(altered, mask)['logits'])
    restored = DiseasePriorClassifier.from_checkpoint({'state_dict': model.state_dict(),
        'architecture': model.architecture, 'gene_ids': [f'gene{i}' for i in range(9)]}).eval()
    assert torch.equal(output['logits'], restored.forward_readout_bags(readouts, mask)['logits'])


def test_raw_expression_and_cached_readout_paths_agree():
    model = make_classifier().eval()
    counts = torch.randint(0, 6, (2, 3, 9)).float()
    cached = expression_weighted_readout(counts.reshape(6, 9), model.prior()).reshape(2, 3, 8)
    assert torch.allclose(model(counts)['logits'], model.forward_readout_bags(cached)['logits'])


@pytest.mark.parametrize('bad', [torch.tensor([[0, 4], [1, 2]]), torch.tensor([[0, 1], [9, 2]])])
def test_typed_dg_indices_cannot_silently_use_gene_or_class_offsets(bad):
    with pytest.raises(ValueError, match='endpoint'):
        make_prior(bad)
