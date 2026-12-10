"""Loss values and sparse-positive numerical stability."""
import math
import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merged_v0.losses import (balanced_cross_entropy, donor_supervised_contrastive,
                              masked_reconstruction_loss)


def test_reconstruction_uses_only_masked_positions():
    pred = torch.tensor([[2., 900., 5.], [400., 6., 800.]], requires_grad=True)
    target = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    mask = torch.tensor([[True, False, True], [False, True, False]])
    loss = masked_reconstruction_loss(pred, target, mask)
    torch.testing.assert_close(loss, torch.tensor(2.))
    loss.backward()
    assert (pred.grad[~mask] == 0).all()


def test_empty_reconstruction_mask_has_finite_zero_gradient():
    pred = torch.randn(2, 3, requires_grad=True)
    loss = masked_reconstruction_loss(pred, torch.randn(2, 3), torch.zeros(2, 3, dtype=torch.bool))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(pred.grad).all() and (pred.grad == 0).all()


def test_ce_is_bag_mean_without_second_class_weighting():
    logits = torch.tensor([[2., 1., 0.], [0., 2., 1.]], requires_grad=True)
    labels = torch.tensor([0, 2])
    torch.testing.assert_close(balanced_cross_entropy(logits, labels), F.cross_entropy(logits, labels))


def test_supcon_matches_known_four_bag_value():
    z = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]], requires_grad=True)
    dx = torch.tensor([0, 0, 1, 1])
    loss = donor_supervised_contrastive(z, dx, torch.arange(4), torch.zeros(4), torch.zeros(4), temp=1.)
    expected = math.log(math.e + 2.) - 1.
    torch.testing.assert_close(loss, torch.tensor(expected))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_supcon_excludes_same_donor_from_negative_denominator():
    z = torch.tensor([[1., 0.], [1., 0.], [0., 1.]], requires_grad=True)
    dx = torch.tensor([0, 0, 1])
    donor = torch.tensor([0, 1, 0])
    loss = donor_supervised_contrastive(z, dx, donor, torch.zeros(3), torch.zeros(3), temp=1.)
    torch.testing.assert_close(loss, torch.tensor((math.log(math.e + 1.) - 1.) / 2.))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_supcon_only_compares_same_type_and_region():
    z = torch.randn(4, 5, requires_grad=True)
    dx = torch.tensor([0, 0, 1, 1])
    loss = donor_supervised_contrastive(z, dx, torch.arange(4),
                                       torch.tensor([0, 0, 1, 1]), torch.tensor([2, 2, 3, 3]))
    torch.testing.assert_close(loss, torch.tensor(0.))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_supcon_without_positive_pairs_returns_differentiable_zero():
    z = torch.randn(3, 5, requires_grad=True)
    loss = donor_supervised_contrastive(z, torch.arange(3), torch.arange(3), torch.zeros(3), torch.zeros(3))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(z.grad).all() and (z.grad == 0).all()


def test_supcon_ignores_unusable_rows_without_nan_backward():
    z = torch.randn(5, 8, requires_grad=True)
    loss = donor_supervised_contrastive(z, torch.tensor([0, 0, 1, 2, 3]), torch.arange(5),
                                       torch.tensor([0, 0, 0, 1, 2]), torch.zeros(5))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z.grad).all()


@pytest.mark.parametrize("temp", [0., -1., float("nan")])
def test_supcon_rejects_invalid_temperature(temp):
    with pytest.raises(ValueError, match="temp"):
        donor_supervised_contrastive(torch.randn(2, 4), torch.zeros(2), torch.arange(2),
                                     torch.zeros(2), torch.zeros(2), temp=temp)
