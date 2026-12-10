from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from sysvi_prior.model import SysVIPriorClassifier
from disease_prior.model import DiseasePriorClassifier


def make_classifier(sysvi_dim=30, *, train_mean=None, train_std=None, **overrides):
    generator = torch.Generator().manual_seed(1701)
    genes = F.normalize(torch.randn(9, 128, generator=generator), dim=1)
    diseases = F.normalize(torch.randn(2, 128, generator=generator), dim=1)
    arguments = dict(num_classes=3, sysvi_dim=sysvi_dim, disease_dim=16,
                     projection_dim=8, dropout=0., initial_temperature=.1)
    arguments.update(overrides)
    torch.manual_seed(31)
    mean = torch.zeros(128 + sysvi_dim) if train_mean is None else train_mean
    std = torch.ones(128 + sysvi_dim) if train_std is None else train_std
    return SysVIPriorClassifier(genes, diseases, mean, std, **arguments)


def readout_values(shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(71))


def test_cached_158_features_are_fused_to_128_and_score_all_three_classes():
    model = make_classifier().eval()
    cells = model.forward_readout_cells(readout_values((5, 158)))
    assert cells['prior_cell_embedding'].shape == (5, 158)
    assert cells['cell_embedding'].shape == (5, 16)
    bags = model.forward_readout_bags(readout_values((4, 3, 158)))
    assert bags['cell_embeddings'].shape == (4, 3, 16)
    assert bags['donor_embedding'].shape == (4, 16)
    assert bags['contrastive_embedding'].shape == (4, 8)
    assert bags['logits'].shape == (4, 3)
    assert torch.isfinite(bags['logits']).all()
    assert model.architecture['sysvi_dim'] == 30
    assert model.architecture['num_classes'] == 3
    with pytest.raises(TypeError):
        model.forward_readout_bags(readout_values((2, 3, 158)), diagnosis=torch.tensor([0, 1]))


def test_changing_only_sysvi_latents_changes_the_cell_representation():
    model = make_classifier().eval()
    values = readout_values((5, 158))
    changed = values.clone()
    changed[:, 128:] = torch.flip(changed[:, 128:], dims=(1,)) * 3.
    assert torch.equal(values[:, :128], changed[:, :128])
    original = model.forward_readout_cells(values)['cell_embedding']
    altered = model.forward_readout_cells(changed)['cell_embedding']
    assert not torch.allclose(original, altered)


def test_sysvi_projector_preserves_the_original_128_feature_e2_input():
    model = make_classifier()
    assert isinstance(model.z_projector, torch.nn.Sequential)
    assert isinstance(model.z_projector[0], torch.nn.Linear)
    assert model.z_projector[0].in_features == 30
    assert model.z_projector[0].out_features == 128
    assert model.z_projector[0].bias is None
    assert isinstance(model.z_projector[1], torch.nn.LayerNorm)
    assert model.z_projector[1].normalized_shape == (128,)
    assert all(parameter.requires_grad for parameter in model.z_projector.parameters())
    assert model.disease_encoder[0].in_features == 128


def test_separately_standardized_gene_and_projected_latent_blocks_are_sum_fused():
    model = make_classifier(train_mean=torch.linspace(-1., 1., 158),
                            train_std=torch.linspace(.5, 2., 158)).eval()
    values = readout_values((5, 158))
    captured = []
    hook = model.disease_encoder[0].register_forward_pre_hook(
        lambda _module, arguments: captured.append(arguments[0].detach().clone()))
    try:
        model.forward_readout_cells(values)
    finally:
        hook.remove()
    standardized = (values - model.train_mean) / model.train_std
    expected = (standardized[:, :128] + model.z_projector(standardized[:, 128:])) / math.sqrt(2.)
    assert len(captured) == 1
    assert captured[0].shape == (5, 128)
    assert torch.allclose(captured[0], expected, rtol=1e-6, atol=1e-7)


def test_expression_only_control_matches_original_v1_e2_exactly():
    model = make_classifier(sysvi_dim=0, train_mean=torch.linspace(-1., 1., 128),
                            train_std=torch.linspace(.5, 2., 128)).eval()
    assert model.architecture['sysvi_dim'] == 0
    assert model.z_projector is None
    assert model.disease_encoder[0].in_features == 128
    original = DiseasePriorClassifier(
        model.prior.gene_embeddings, model.prior.disease_embeddings,
        model.train_mean, model.train_std,
        **{key: model.architecture[key] for key in
           ('num_classes', 'disease_dim', 'projection_dim', 'dropout', 'initial_temperature')}).eval()
    original.load_state_dict(model.state_dict(), strict=True)
    values = readout_values((2, 3, 128))
    mask = torch.tensor([[True, True, False], [True, False, True]])
    expected = original.forward_readout_bags(values, mask)
    actual = model.forward_readout_bags(values, mask)
    assert actual['logits'].shape == (2, 3)
    for key in expected:
        assert torch.equal(actual[key], expected[key])
    with pytest.raises(ValueError):
        model.forward_readout_cells(readout_values((2, 158)))


def test_diagnosis_gradient_cannot_update_frozen_e1_or_the_cached_input():
    model = make_classifier()
    genes = model.prior.gene_embeddings.clone()
    diseases = model.prior.disease_embeddings.clone()
    values = readout_values((3, 2, 158)).requires_grad_()
    output = model.forward_readout_bags(values)
    F.cross_entropy(output['logits'], torch.tensor([0, 1, 2])).backward()
    assert values.grad is None
    assert not list(model.prior.parameters())
    assert not model.prior.training
    assert model.prior.gene_embeddings.grad is None
    assert model.prior.disease_embeddings.grad is None
    assert torch.equal(model.prior.gene_embeddings, genes)
    assert torch.equal(model.prior.disease_embeddings, diseases)
    assert model.disease_encoder[0].weight.grad.norm() > 0
    assert model.z_projector[0].weight.grad is not None
    assert model.z_projector[0].weight.grad.norm() > 0
    assert model.diagnosis_decoder.control_prototype.grad.norm() > 0
    assert model.diagnosis_decoder.prototype_projection.weight.grad.norm() > 0


def test_masked_nonfinite_padding_does_not_enter_group_predictions():
    model = make_classifier().eval()
    values = readout_values((2, 3, 158))
    mask = torch.tensor([[True, True, False], [True, False, False]])
    expected = model.forward_readout_bags(values, mask)
    padded = values.clone()
    padded[0, 2] = float('nan')
    padded[1, 1] = float('inf')
    padded[1, 2] = -float('inf')
    actual = model.forward_readout_bags(padded, mask)
    for key in ('cell_embeddings', 'donor_embedding', 'contrastive_embedding', 'logits'):
        assert torch.equal(expected[key], actual[key])
    assert torch.count_nonzero(actual['cell_embeddings'][~mask]) == 0
    for bag in range(2):
        valid = model.forward_readout_cells(values[bag, mask[bag]])['cell_embedding']
        assert torch.allclose(actual['donor_embedding'][bag], valid.mean(0))
    with pytest.raises(ValueError):
        model.forward_readout_bags(values, torch.zeros((2, 3), dtype=torch.bool))
    with pytest.raises(ValueError):
        model.forward_readout_bags(values, torch.ones((2, 2), dtype=torch.bool))
    padded = values.clone()
    padded[0, 0, -1] = float('nan')  # a real, unmasked latent must be rejected
    with pytest.raises(ValueError):
        model.forward_readout_bags(padded, mask)


def test_literal_checkpoint_roundtrip_is_exact_and_preserves_gene_id_order(tmp_path):
    model = make_classifier().eval()
    genes = ['gene8', 'gene0', 'gene7', 'gene1', 'gene6', 'gene2', 'gene5', 'gene3', 'gene4']
    checkpoint = {'state_dict': model.state_dict(), 'architecture': model.architecture,
                  'gene_ids': genes}
    assert 'z_projector.0.weight' in checkpoint['state_dict']
    path = tmp_path / 'model.pt'
    torch.save(checkpoint, path)
    restored = SysVIPriorClassifier.from_checkpoint(
        torch.load(path, map_location='cpu', weights_only=False)).eval()
    assert restored.gene_ids == tuple(genes)
    assert restored.architecture == model.architecture
    assert restored.disease_encoder[0].in_features == 128
    assert torch.equal(restored.z_projector[0].weight, model.z_projector[0].weight)
    values = readout_values((2, 3, 158))
    mask = torch.tensor([[True, True, False], [True, False, False]])
    expected = model.forward_readout_bags(values, mask)
    actual = restored.forward_readout_bags(values, mask)
    for key in expected:
        assert torch.equal(expected[key], actual[key])


def test_checkpoint_load_is_strict_about_tensors_and_gene_binding():
    model = make_classifier()
    checkpoint = {'state_dict': copy.deepcopy(model.state_dict()),
                  'architecture': dict(model.architecture),
                  'gene_ids': [f'gene{i}' for i in range(9)]}
    missing = copy.deepcopy(checkpoint)
    missing['state_dict'].pop('train_mean')
    with pytest.raises((KeyError, RuntimeError)):
        SysVIPriorClassifier.from_checkpoint(missing)
    extra = copy.deepcopy(checkpoint)
    extra['state_dict']['unrecognized_weight'] = torch.ones(1)
    with pytest.raises(RuntimeError):
        SysVIPriorClassifier.from_checkpoint(extra)
    missing_projector = copy.deepcopy(checkpoint)
    missing_projector['state_dict'].pop('z_projector.0.weight')
    with pytest.raises(RuntimeError):
        SysVIPriorClassifier.from_checkpoint(missing_projector)
    for ids in (['same'] * 9, ['gene0', 'gene1']):
        invalid = {**checkpoint, 'gene_ids': ids}
        with pytest.raises(ValueError):
            SysVIPriorClassifier.from_checkpoint(invalid)


@pytest.mark.parametrize('shape', [(2, 128), (2, 30), (2, 159), (2, 3, 158)])
def test_cell_readout_rejects_missing_misaligned_or_bag_features(shape):
    with pytest.raises(ValueError):
        make_classifier().forward_readout_cells(readout_values(shape))


def test_class_count_must_match_control_and_frozen_disease_prototypes():
    with pytest.raises(ValueError):
        make_classifier(num_classes=4)


def test_raw_count_entrypoints_cannot_silently_drop_the_sysvi_input():
    model = make_classifier().eval()
    with pytest.raises(ValueError):
        model.forward_cells(torch.ones(2, 9))
    with pytest.raises(ValueError):
        model.forward_bags(torch.ones(2, 3, 9))
    with pytest.raises(ValueError):
        model(torch.ones(2, 3, 9))
