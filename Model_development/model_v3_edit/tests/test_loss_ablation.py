"""Numerical/gradient controls for loss-only v3 ablations; CPU toy inputs."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from v3_edit.model import LossAblationPrior, NoGNNPriorPretrainer  # noqa: E402


@pytest.fixture
def external_inputs():
    rng = torch.Generator().manual_seed(37491)
    # Genes 8 and 9 have no GG or DG edges, exercising the all-node feature loss.
    return {
        "gene_features": torch.randn(10, 8, generator=rng, requires_grad=True),
        "disease_features": torch.randn(3, 8, generator=rng, requires_grad=True),
        "gg_edge_index": torch.tensor([[0, 0, 1, 2, 3, 4, 5],
                                       [1, 2, 3, 4, 5, 6, 7]]),
        "gg_edge_weight": torch.tensor([.2, .5, .8, 1., 1.5, 2., 3.]),
        "dg_edge_index": torch.tensor([[0, 0, 1, 1, 2, 2, 2],
                                       [0, 2, 3, 4, 0, 6, 7]]),
        "dg_edge_weight": torch.tensor([.3, .8, .5, 1., 2., 1.5, .7]),
        "relation_features": torch.randn(2, 8, generator=rng,
                                          requires_grad=True),
    }


def make_model(inputs, cls=LossAblationPrior, seed=907):
    torch.manual_seed(seed)
    return cls(**inputs, hidden_dim=6, layers=2, dropout=.1)


def assert_exact(left, right):
    assert left.layout == right.layout
    if left.is_sparse:
        left, right = left.coalesce(), right.coalesce()
        assert torch.equal(left.indices(), right.indices())
        assert torch.equal(left.values(), right.values())
    else:
        assert torch.equal(left, right)


def record_relation_rng(model):
    """Observe actual per-relation RNG entry/exit without consuming draws."""
    original = model._relation_loss
    observed = []

    def traced(h, relation_index, sample_size, generator, temperature):
        before = generator.get_state().clone()
        result = original(h, relation_index, sample_size, generator, temperature)
        observed.append((relation_index, before, generator.get_state().clone()))
        return result

    model._relation_loss = traced
    return observed


def test_initialization_and_all_modules_match_original_v3(external_inputs):
    reference = make_model(external_inputs, NoGNNPriorPretrainer)
    reference_rng = torch.get_rng_state().clone()
    ablation = make_model(external_inputs)
    assert torch.equal(torch.get_rng_state(), reference_rng)
    assert reference.state_dict().keys() == ablation.state_dict().keys()
    for name, value in reference.state_dict().items():
        assert_exact(value, ablation.state_dict()[name])
    assert dict(reference.named_parameters()).keys() == dict(ablation.named_parameters()).keys()
    assert "attribute_projector.weight" in dict(ablation.named_parameters())
    assert "description_decoder.0.weight" in dict(ablation.named_parameters())


def test_baseline_loss_gradients_and_rng_are_exact_original_v3(external_inputs):
    reference = make_model(external_inputs, NoGNNPriorPretrainer)
    ablation = make_model(external_inputs)
    left_rng = torch.Generator().manual_seed(2501)
    right_rng = torch.Generator().manual_seed(2501)
    left = reference.pretraining_loss(generator=left_rng,
                                     attribute_sample_size=7,
                                     relation_sample_size=5)
    right = ablation.pretraining_loss(generator=right_rng,
                                     attribute_sample_size=7,
                                     relation_sample_size=5)
    assert left.keys() == right.keys()
    for name, value in left.items():
        if isinstance(value, torch.Tensor):
            assert_exact(value, right[name])
        else:
            assert value == right[name]
    assert left["gg_valid_anchors"] > 0 and left["dg_valid_anchors"] > 0
    assert torch.equal(left_rng.get_state(), right_rng.get_state())
    left["loss"].backward()
    right["loss"].backward()
    for name, parameter in reference.named_parameters():
        actual = dict(ablation.named_parameters())[name]
        assert (parameter.grad is None) == (actual.grad is None), name
        if parameter.grad is not None:
            assert_exact(parameter.grad, actual.grad)


@pytest.mark.parametrize("feature_weight,attribute_weight", [
    (1., .1), (1., 0.), (0., .1), (0., 0.),
], ids=["baseline", "no_attribute", "no_feature", "relation_only"])
@pytest.mark.parametrize("explicit_generator", [True, False],
                         ids=["private_master_rng", "global_master_rng"])
def test_arms_keep_relation_samples_and_skip_disabled_heads(
        external_inputs, monkeypatch, feature_weight, attribute_weight,
        explicit_generator):
    reference = make_model(external_inputs)
    reference_trace = record_relation_rng(reference)
    torch.manual_seed(738)
    rng = torch.Generator().manual_seed(601) if explicit_generator else None
    expected = reference.pretraining_loss(generator=rng,
        attribute_sample_size=7, relation_sample_size=5)
    master_state = (rng.get_state() if rng is not None else torch.get_rng_state()).clone()

    actual_model = make_model(external_inputs)
    actual_trace = record_relation_rng(actual_model)

    def should_not_run(*args, **kwargs):
        raise AssertionError("disabled loss head was evaluated")

    if attribute_weight == 0:
        monkeypatch.setattr(actual_model.attribute_projector, "forward", should_not_run)
    if feature_weight == 0:
        monkeypatch.setattr(actual_model.description_decoder, "forward", should_not_run)
    torch.manual_seed(738)
    rng = torch.Generator().manual_seed(601) if explicit_generator else None
    actual = actual_model.pretraining_loss(generator=rng,
        attribute_sample_size=7, relation_sample_size=5,
        feature_weight=feature_weight, attribute_weight=attribute_weight)
    actual_master = rng.get_state() if rng is not None else torch.get_rng_state()
    assert torch.equal(master_state, actual_master)
    assert [row[0] for row in actual_trace] == [0, 1]
    for expected_row, actual_row in zip(reference_trace, actual_trace):
        assert expected_row[0] == actual_row[0]
        assert torch.equal(expected_row[1], actual_row[1])
        assert torch.equal(expected_row[2], actual_row[2])
    for name in ("gg_relation_loss", "dg_relation_loss", "relation_loss"):
        assert_exact(actual[name], expected[name])
    for name in ("gg_valid_anchors", "dg_valid_anchors"):
        assert actual[name] == expected[name] > 0
    assert torch.isfinite(actual["loss"]) and actual["loss"].ndim == 0
    if attribute_weight == 0:
        assert actual["attribute_loss"].item() == 0
        assert actual["attribute_valid_anchors"] == 0
    else:
        assert_exact(actual["attribute_loss"], expected["attribute_loss"])
    if feature_weight == 0:
        assert actual["feature_loss"].item() == 0
        assert actual["description_loss"].item() == 0
    else:
        assert_exact(actual["feature_loss"], expected["feature_loss"])
    actual["loss"].backward()
    for name, parameter in actual_model.named_parameters():
        if name.startswith("attribute_projector."):
            assert (parameter.grad is None) == (attribute_weight == 0), name
        if name.startswith("description_decoder."):
            assert (parameter.grad is None) == (feature_weight == 0), name
    assert actual_model.relation_projector.weight.grad is not None
    assert actual_model.relation_conditioner[0].weight.grad is not None
    assert actual_model.encoder.project[0].weight.grad is not None


def test_external_text_is_fixed_and_encoder_has_no_message_passing(external_inputs):
    model = make_model(external_inputs)
    assert model.message_passing_layers == 0
    assert model.removed_message_passing_layers == 2
    assert not hasattr(model.encoder, "gg_messages")
    assert not hasattr(model.encoder, "dg_messages")
    assert not any("gg_messages" in name or "dg_messages" in name
                   for name, _ in model.named_parameters())
    assert_exact(model(), model.encoder.project(model.text_features.detach()))
    assert_exact(model(), model.encoder(model.text_features, None, None))
    original_text = model.text_features.clone()
    model.pretraining_loss(generator=torch.Generator().manual_seed(19))["loss"].backward()
    for name in ("gene_features", "disease_features", "relation_features"):
        assert external_inputs[name].grad is None
    assert not model.text_features.requires_grad
    assert not model.relation_features.requires_grad
    assert_exact(model.text_features, original_text)
    assert model.encoder.project[0].weight.grad is not None


@pytest.mark.parametrize("feature_weight,has_direct_gradient", [(1., True), (0., False)])
def test_feature_loss_supplies_direct_gradient_to_isolated_nodes(
        external_inputs, feature_weight, has_direct_gradient):
    model = make_model(external_inputs)
    captured = []

    def keep_node_gradient(module, inputs, output):
        output.retain_grad()
        captured.append(output)

    handle = model.encoder.register_forward_hook(keep_node_gradient)
    try:
        result = model.pretraining_loss(generator=torch.Generator().manual_seed(19),
            feature_weight=feature_weight, attribute_weight=0.)
        result["loss"].backward()
    finally:
        handle.remove()
    assert len(captured) == 1
    isolated_gradient = captured[0].grad[8:10]
    if has_direct_gradient:
        assert (isolated_gradient.abs().sum(1) > 0).all()
    else:
        assert torch.count_nonzero(isolated_gradient) == 0
    # Shared projection still trains from linked nodes in either arm.
    assert model.encoder.project[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("weights", [
    {"feature_weight": -1.}, {"attribute_weight": -1.},
    {"feature_weight": float("nan")}, {"attribute_weight": float("inf")},
    {"relation_weight": 0.}, {"relation_weight": -1.},
])
def test_invalid_or_disabled_relation_weights_are_rejected(external_inputs, weights):
    model = make_model(external_inputs)
    with pytest.raises(ValueError):
        model.pretraining_loss(**weights)
