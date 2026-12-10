"""Functional and gradient contracts for the merged-model architecture."""
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merged_v0.model import ARMS, MergedModel


torch.set_num_threads(1)


def example(arm="fusion_aux", dropout=0.):
    torch.manual_seed(17)
    model = MergedModel(torch.randn(7, 128), torch.randn(2, 128), 3,
                        arm=arm, dropout=dropout)
    x = torch.rand(6, 7) + .1
    readout = torch.randn(6, 128)
    return model, x, readout


@pytest.mark.parametrize("arm", ARMS)
def test_shapes_and_mean_bag_aggregation(arm):
    model, x, readout = example(arm)
    out = model(x, readout)
    assert out["z_struct"].shape == (6, 64)
    assert out["cell_embedding"].shape == (6, 128)
    assert out["recon"].shape == x.shape
    assert out["celltype_logits"].shape == (6, 3)
    idx = torch.tensor([0, 1, 0, 2, 1, 2])
    bags = model.classify_bags(out["cell_embedding"], idx, 3)
    expected = torch.stack([out["cell_embedding"][idx == i].mean(0) for i in range(3)])
    torch.testing.assert_close(bags["donor_embedding"], expected)
    assert bags["logits"].shape == (3, 3)
    assert bags["contrastive_embedding"].shape == (3, 64)
    torch.testing.assert_close(bags["contrastive_embedding"].norm(dim=1), torch.ones(3))


def test_diagnosis_gradient_reaches_unfrozen_structure_but_not_priors():
    model, x, readout = example()
    out = model(x, readout)
    bags = model.classify_bags(out["cell_embedding"], torch.arange(6) // 2, 3)
    F.cross_entropy(bags["logits"], torch.tensor([0, 1, 2])).backward()
    assert model.structure.value[0].weight.grad is not None
    assert model.structure.value[0].weight.grad.abs().sum() > 0
    assert model.structure.gene_adapter[0].weight.grad.abs().sum() > 0
    assert not model.gene_prior.requires_grad and model.gene_prior.grad is None
    assert not model.disease_prior.requires_grad and model.disease_prior.grad is None
    assert model.prototype_head.projection.weight.grad.abs().sum() > 0


def test_freeze_survives_train_and_prevents_structure_dropout():
    model, x, readout = example(dropout=.6)
    model.set_structure_trainable(False).train()
    assert model.training
    assert not model.structure.training
    assert all(not p.requires_grad for p in model.structure_parameters())
    first = model(x, readout)
    second = model(x, readout)
    torch.testing.assert_close(first["z_struct"], second["z_struct"])
    torch.testing.assert_close(first["recon"], second["recon"])
    bags = model.classify_bags(first["cell_embedding"], torch.arange(6) // 2, 3)
    bags["logits"].sum().backward()
    assert all(p.grad is None for p in model.structure_parameters())
    model.set_structure_trainable(True)
    assert model.structure.training
    assert all(p.requires_grad for p in model.structure_parameters())


def test_masked_values_and_global_readout_cannot_leak_to_reconstruction():
    model, x, readout = example()
    model.eval()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 2] = True
    first = model(x, readout, mask)
    changed = x.clone()
    changed[:, 2] += 100.
    second = model(changed, readout + 50., mask)
    for key in ("recon", "z_struct", "celltype_logits"):
        torch.testing.assert_close(first[key], second[key])
    assert not torch.allclose(first["cell_embedding"], second["cell_embedding"])


def test_every_selected_gene_can_change_the_structural_embedding():
    model, x, readout = example()
    model.eval()
    before = model(x, readout)["z_struct"]
    for g in range(x.shape[1]):
        perturbed = x.clone()
        perturbed[:, g] += 1.
        after = model(perturbed, readout)["z_struct"]
        assert (after - before).abs().sum() > 1e-7


def test_mask_vector_receives_reconstruction_gradient():
    model, x, readout = example()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 0] = True
    out = model(x, readout, mask)
    F.mse_loss(out["recon"][mask], x[mask]).backward()
    assert model.structure.mask_vec.grad is not None
    assert model.structure.mask_vec.grad.abs().sum() > 0


def test_cached_features_equal_full_forward_and_preserve_gradients():
    model, x, readout = example()
    model.eval()
    output = model(x, readout)
    torch.testing.assert_close(model.structure.encode(x), output["z_struct"])
    from_cache = model.forward_features(readout, output["z_struct"])
    torch.testing.assert_close(from_cache["cell_embedding"], output["cell_embedding"])
    fresh_z = output["z_struct"].detach().requires_grad_()
    model.forward_features(readout, fresh_z)["cell_embedding"].square().sum().backward()
    assert fresh_z.grad is not None and fresh_z.grad.abs().sum() > 0


@pytest.mark.parametrize("arm", ["knowledge", "structure"])
def test_single_branch_arm_ignores_the_other_branch(arm):
    model, x, readout = example(arm)
    model.eval()
    original = model(x, readout)["cell_embedding"]
    alternative = model(x + 2., readout) if arm == "knowledge" else model(x, readout + 2.)
    torch.testing.assert_close(original, alternative["cell_embedding"])


def test_invalid_shapes_and_empty_bags_are_rejected():
    model, x, readout = example()
    with pytest.raises(ValueError, match="arm"):
        MergedModel(torch.randn(7, 128), torch.randn(2, 128), 3, arm="unknown")
    with pytest.raises(ValueError, match="same feature"):
        MergedModel(torch.randn(7, 128), torch.randn(2, 64), 3)
    with pytest.raises(ValueError, match="boolean"):
        model(x, readout, torch.ones_like(x))
    with pytest.raises(ValueError, match="readout"):
        model(x, readout[:, :-1])
    with pytest.raises(ValueError, match="at least one"):
        model.classify_bags(torch.randn(2, 128), torch.tensor([0, 0]), 2)
