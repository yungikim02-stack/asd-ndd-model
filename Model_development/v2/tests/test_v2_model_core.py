"""Disease-anchored objectives, matched controls and label-free token fusion."""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from disease_transformer.model import DiseaseOnlyPriorPretrainer, DiseaseTransformerClassifier
from disease_transformer.objectives import joint_disease_objective, disease_prototype_nce_from_logits


def fixed_inputs():
    rng = torch.Generator().manual_seed(11)
    gene = F.normalize(torch.randn(9, 12, generator=rng), dim=-1)
    disease = F.normalize(torch.randn(3, 12, generator=rng), dim=-1)
    relation = F.normalize(torch.randn(2, 12, generator=rng), dim=-1)
    gg = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    dg = torch.tensor([[0, 0, 1, 1, 2, 2], [0, 1, 1, 3, 4, 5]])
    return gene, disease, relation, gg, dg


def prior(empty=False):
    g, d, r, gg, dg = fixed_inputs()
    torch.manual_seed(19)
    return DiseaseOnlyPriorPretrainer(g, d, gg, torch.ones(gg.shape[1]),
        torch.empty((2, 0), dtype=torch.long) if empty else dg,
        relation_features=r, hidden_dim=8, layers=2, dropout=0.)


def classifier(variant='transformer_real', *, real_size=False):
    if real_size:
        rng = torch.Generator().manual_seed(29)
        genes = torch.randn(9, 128, generator=rng)
        diseases = torch.randn(13, 128, generator=rng)
        dim, classes, width, heads = 128, 14, 1792, 4
    else:
        frozen = prior().export_frozen_prior()
        genes, diseases = frozen.gene_embeddings, frozen.disease_embeddings
        dim, classes, width, heads = 8, 4, 32, 2
    torch.manual_seed(31)
    return DiseaseTransformerClassifier(genes, diseases, torch.zeros(width), torch.ones(width),
        variant=variant, num_classes=classes, disease_dim=dim, projection_dim=dim,
        transformer_heads=heads, transformer_layers=2, dropout=0.)


def test_every_E1_contrastive_relation_call_uses_a_disease_anchor(monkeypatch):
    model = prior()
    calls = []
    original = model._relation_loss
    def record(h, relation_index, *args, **kwargs):
        calls.append(relation_index)
        return original(h, relation_index, *args, **kwargs)
    monkeypatch.setattr(model, '_relation_loss', record)
    loss = model.pretraining_loss(generator=torch.Generator().manual_seed(3), relation_sample_size=6)
    assert calls == [1]  # never relation_index0 / GG contrastive
    assert loss['disease_attribute_valid_anchors'] == 3
    assert loss['dg_valid_anchors'] > 0
    assert loss['gene_only_contrastive_anchors'] == loss['gg_valid_anchors'] == 0
    assert torch.isfinite(loss['loss'])
    loss['loss'].backward()
    assert model.encoder.gg_messages[0].weight.grad.norm() > 0
    assert model.encoder.dg_messages[0].weight.grad.norm() > 0
    assert model.text_features.grad is None


def test_E1_refuses_to_train_without_disease_relations():
    with pytest.raises(ValueError, match='actual external disease-gene'):
        prior(empty=True).pretraining_loss()
    with pytest.raises(ValueError, match='positive'):
        prior().pretraining_loss(attribute_weight=0)


def test_E1_exports_all_genes_and_diseases_including_isolated_gene():
    model = prior()
    frozen = model.export_frozen_prior()
    assert frozen.gene_embeddings.shape == (9, 8)
    assert frozen.disease_embeddings.shape == (3, 8)
    assert torch.isfinite(frozen.gene_embeddings[8]).all()
    assert not list(frozen.parameters())
    assert list(inspect.signature(model.forward).parameters) == []


def test_real_and_random_memory_have_identical_trainable_initialization_and_scale():
    real, random = classifier(), classifier('transformer_random_memory')
    for (name, a), (other_name, b) in zip(real.named_parameters(), random.named_parameters()):
        assert name == other_name
        assert torch.equal(a, b), name
    captured = []
    def capture(module, args): captured.append(args[0].detach().clone())
    for model in [real, random]:
        hook = model.knowledge_projector.register_forward_pre_hook(capture)
        model.input_knowledge_memory(); hook.remove()
    torch.testing.assert_close(captured[0].norm(dim=-1), torch.ones(4))
    torch.testing.assert_close(captured[1].norm(dim=-1), torch.ones(4))
    assert not torch.equal(captured[0][1:], captured[1][1:])


def test_MLP_fusion_parameter_budget_and_shared_heads_match_transformer():
    real, mlp = classifier(real_size=True), classifier('mlp_fusion', real_size=True)
    a = sum(p.numel() for p in real.fusion.parameters())
    b = sum(p.numel() for p in mlp.fusion.parameters())
    assert abs(a - b) / a < .05
    assert real.token_count == mlp.token_count == 29
    for name in ['expression_projector', 'knowledge_projector', 'projection_head', 'diagnosis_decoder']:
        for x, y in zip(getattr(real, name).parameters(), getattr(mlp, name).parameters()):
            assert torch.equal(x, y), name


@pytest.mark.parametrize('variant', DiseaseTransformerClassifier.VARIANTS)
def test_every_arm_scores_all_candidates_and_uses_REAL_disease_NCE_targets(variant):
    model = classifier(variant).eval()
    readouts = torch.randn(4, 2, model.readout_dim)
    output = model.forward_readout_bags(readouts)
    assert output['logits'].shape == output['disease_nce_logits'].shape == (4, 4)
    assert output['cell_embeddings'].shape == (4, 2, 8)
    assert torch.equal(model.real_disease_anchors()[1:], F.normalize(model.prior.disease_embeddings, dim=-1))
    assert 'labels' not in inspect.signature(model.forward).parameters
    with pytest.raises(TypeError): model.forward_readout_bags(readouts, labels=torch.arange(4))
    scores_before = output['logits'].clone()
    loss = model.disease_nce_loss(output, torch.arange(4))
    assert loss['valid_anchors'] == loss['disease_anchors_used'] == 4
    assert loss['disease_candidates'] == 4
    assert torch.equal(scores_before, model.forward_readout_bags(readouts)['logits'])


def test_random_input_memory_does_not_replace_REAL_NCE_anchors():
    real, random = classifier(), classifier('transformer_random_memory')
    donor = torch.randn(7, 8)
    qr, lr = real.disease_contrastive_logits(donor)
    qq, lq = random.disease_contrastive_logits(donor)
    assert torch.equal(qr, qq)
    assert torch.equal(lr, lq)
    random.random_disease_memory.mul_(3.)
    assert torch.equal(lq, random.disease_contrastive_logits(donor)[1])


def test_joint_loss_updates_fusion_control_and_both_heads_without_changing_prior():
    model = classifier()
    before_gene = model.prior.gene_embeddings.clone()
    before_disease = model.prior.disease_embeddings.clone()
    x = torch.randn(4, 3, model.readout_dim)
    output = model.forward_readout_bags(x)
    loss = joint_disease_objective(output, torch.arange(4))
    loss['loss'].backward()
    assert model.control_memory.grad.norm() > 0
    assert model.projection_head[0].weight.grad.norm() > 0
    assert model.diagnosis_decoder[0].weight.grad.norm() > 0
    assert model.knowledge_projector.weight.grad.norm() > 0
    assert model.fusion.layers[0].self_attn.in_proj_weight.grad.norm() > 0
    assert not list(model.prior.parameters())
    assert torch.equal(before_gene, model.prior.gene_embeddings)
    assert torch.equal(before_disease, model.prior.disease_embeddings)
    assert loss['valid_contrastive_anchors'] == 4
    assert not torch.equal(output['logits'], output['disease_nce_logits'])


def test_clinical_CE_and_disease_NCE_are_different_branches():
    model = classifier()
    output = model.forward_readout_bags(torch.randn(4, 2, model.readout_dim))
    F.cross_entropy(output['logits'], torch.arange(4)).backward()
    assert model.projection_head[0].weight.grad is None
    assert model.diagnosis_decoder[0].weight.grad is not None
    model.zero_grad(set_to_none=True)
    output = model.forward_readout_bags(torch.randn(4, 2, model.readout_dim))
    model.disease_nce_loss(output, torch.arange(4))['loss'].backward()
    assert model.diagnosis_decoder[0].weight.grad is None
    assert model.projection_head[0].weight.grad.norm() > 0


def test_flattened_token_bags_padding_and_checkpoint_roundtrip_are_equivalent():
    model = classifier().eval()
    x = torch.randn(3, 4, model.readout_dim)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    first = model.forward_readout_bags(x, mask)
    x[~mask] = float('nan')
    second = model.forward_readout_bags(x.reshape(3, 4, 4, 8), mask)
    for key in ('donor_embedding', 'logits', 'disease_nce_logits'):
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
    restored = DiseaseTransformerClassifier.from_checkpoint({'state_dict': model.state_dict(),
        'architecture': model.architecture}).eval()
    third = restored.forward_readout_bags(x, mask)
    for key in ('donor_embedding', 'logits', 'disease_nce_logits'):
        torch.testing.assert_close(first[key], third[key], rtol=0, atol=0)


def test_class_targets_and_mandatory_contrastive_weight_cannot_be_invalid():
    model = classifier()
    output = model.forward_readout_bags(torch.randn(4, 2, model.readout_dim))
    with pytest.raises(ValueError, match='positive'):
        joint_disease_objective(output, torch.arange(4), contrastive_weight=0)
    with pytest.raises(ValueError, match='diagnosis target'):
        disease_prototype_nce_from_logits(output['disease_nce_logits'], torch.tensor([0, 1, 2, 4]))
