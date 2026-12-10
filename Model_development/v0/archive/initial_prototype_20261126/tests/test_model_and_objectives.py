"""Scientific contracts for hidden graph relations and donor-level supervision.

These are small CPU forward/backward checks, not a training experiment. The
contrastive oracle explicitly enumerates eligible donors independently of the
implementation's vectorized masks.
"""

import math

import pytest
import torch
from torch.nn import functional as F

from biobert_graph_contrastive.graph import (
    canonicalize_graph,
    mask_relation_edges,
    normalized_adjacency,
    sample_unobserved_pairs,
)
from biobert_graph_contrastive.model import (
    GenePriorPretrainer,
    TextGraphDiseaseModel,
    expression_weighted_readout,
)
from biobert_graph_contrastive.objectives import (
    balanced_classification_loss,
    balanced_diagnosis_loss,
    donor_contrastive_masks,
    donor_supcon_loss,
    joint_disease_loss,
    separate_batch_disease_loss,
)


def _pairs(edges):
    return {tuple(sorted(pair)) for pair in edges.T.tolist()}


def _prior():
    torch.manual_seed(41)
    source_features = torch.randn(6, 8, requires_grad=True)
    edges = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 5, 5]])
    model = GenePriorPretrainer(
        source_features, edges, hidden_dim=8, layers=2, dropout=.4,
    )
    return model, source_features


def _has_gradient(module):
    return any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        and parameter.grad.abs().sum() > 0
        for parameter in module.parameters()
    )


def _metadata():
    return {
        "labels": [0, 0, 0, 1, 0, 1, 1],
        "donor_ids": ["A", "A", "B", "C", "D", "E", "F"],
        "cell_types": ["T", "T", "T", "T", "T", "U", "T"],
        "contexts": ["X", "X", "X", "X", "Y", "X", "X"],
    }


def _supcon_oracle(embeddings, metadata, temperature):
    z = F.normalize(embeddings, dim=1)
    values = []
    for i in range(len(z)):
        eligible = [
            j for j in range(len(z))
            if metadata["donor_ids"][j] != metadata["donor_ids"][i]
            and metadata["cell_types"][j] == metadata["cell_types"][i]
            and metadata["contexts"][j] == metadata["contexts"][i]
        ]
        positive = [
            j for j in eligible
            if metadata["labels"][j] == metadata["labels"][i]
        ]
        negative = [
            j for j in eligible
            if metadata["labels"][j] != metadata["labels"][i]
        ]
        if not positive or not negative:
            continue
        denominator = torch.logsumexp(z[i] @ z[eligible].T / temperature, dim=0)
        # Average log probabilities, rather than log of average probability.
        values.append(denominator - (z[i] @ z[positive].T / temperature).mean())
    return torch.stack(values).mean(), len(values)


def test_masked_undirected_relations_are_absent_in_both_message_directions():
    edges = torch.tensor([[0, 1, 0, 1, 2, 3, 4, 0], [1, 0, 1, 2, 3, 4, 5, 5]])
    weights = torch.tensor([.2, .8, .3, .6, .7, .9, 1., .4])
    canonical, merged = canonicalize_graph(edges, 6, weights)
    masked = mask_relation_edges(
        edges, 6, weights, fraction=.5, generator=torch.Generator().manual_seed(6),
    )
    original = _pairs(canonical)
    hidden, visible = _pairs(masked.positive_edges), _pairs(masked.message_edges)
    assert hidden and visible and hidden.isdisjoint(visible)
    assert hidden | visible == original
    assert len(hidden) + len(visible) == len(original)
    expected_weights = dict(zip(map(tuple, canonical.T.tolist()), merged.tolist()))
    for pair, value in zip(masked.message_edges.T.tolist(), masked.message_weights):
        assert value.item() == pytest.approx(expected_weights[tuple(pair)])
    adjacency = normalized_adjacency(
        masked.message_edges, 6, masked.message_weights,
    ).to_dense()
    for source, target in hidden:
        assert adjacency[source, target].item() == 0
        assert adjacency[target, source].item() == 0
    assert torch.all(adjacency.diag() > 0)
    assert expected_weights[(0, 1)] == pytest.approx(.8)


def test_unobserved_pairs_exclude_the_entire_curated_graph():
    edges = torch.tensor([[0, 1, 1, 2, 3], [1, 0, 2, 3, 4]])
    sampled = sample_unobserved_pairs(
        edges, 5, 6, generator=torch.Generator().manual_seed(5),
    )
    assert sampled.shape == (2, 6)
    assert len(_pairs(sampled)) == 6
    assert (_pairs(sampled) & _pairs(edges)) == set()
    assert torch.all(sampled[0] < sampled[1])


@pytest.mark.parametrize(
    "loss_key,head_name,other_head",
    [
        ("relation_loss", "relation_decoder", "description_decoder"),
        ("description_loss", "description_decoder", "relation_decoder"),
    ],
)
def test_each_pretraining_objective_updates_e1_and_its_auxiliary_head_only(
    loss_key, head_name, other_head,
):
    model, source = _prior()
    result = model.pretraining_loss(generator=torch.Generator().manual_seed(2))
    assert torch.isfinite(result["loss"])
    assert result["loss"].item() == pytest.approx(
        (result["relation_loss"] + result["description_loss"]).item(),
    )
    assert _pairs(result["positive_edges"]).isdisjoint(_pairs(result["message_edges"]))
    assert _pairs(result["unobserved_pairs"]).isdisjoint(_pairs(model.edge_index))
    result[loss_key].backward()
    assert _has_gradient(model.encoder)
    assert _has_gradient(getattr(model, head_name))
    assert all(p.grad is None for p in getattr(model, other_head).parameters())
    assert source.grad is None
    assert model.text_features.grad is None
    assert not model.text_features.requires_grad
    assert "text_features" not in dict(model.named_parameters())


def test_frozen_e1_stays_eval_during_joint_disease_training_and_receives_no_gradient():
    pretrained, source = _prior()
    prior = pretrained.export_frozen_prior()
    model = TextGraphDiseaseModel(prior, disease_dim=8, projection_dim=4, dropout=.5)
    cached = prior().clone()
    model.train()
    assert model.training and model.disease_encoder.training
    assert all(not module.training for module in prior.modules())
    assert all(not p.requires_grad for p in prior.parameters())
    assert not prior().requires_grad
    assert torch.equal(cached, prior())
    counts = torch.arange(1, 73, dtype=torch.float32).reshape(4, 3, 6)
    outputs = model(counts)
    result = joint_disease_loss(
        outputs, [0, 0, 1, 1], ["A", "B", "C", "D"], ["T"] * 4, ["X"] * 4,
    )
    result["loss"].backward()
    assert _has_gradient(model.disease_encoder)
    assert _has_gradient(model.projection_head)
    assert _has_gradient(model.diagnosis_decoder)
    assert all(p.grad is None for p in prior.parameters())
    assert source.grad is None
    assert torch.equal(cached, prior())
    # Export is an independent snapshot, so later source changes cannot alter E1.
    assert all(a is not b for a, b in zip(pretrained.encoder.parameters(), prior.encoder.parameters()))
    with torch.no_grad():
        next(pretrained.encoder.parameters()).add_(1.)
    assert torch.equal(cached, prior())


def test_bag_readout_averages_valid_cell_embeddings_and_ignores_padding():
    pretrained, _ = _prior()
    model = TextGraphDiseaseModel(
        pretrained.export_frozen_prior(), disease_dim=8, projection_dim=4,
    ).eval()
    counts = torch.arange(1, 37, dtype=torch.float32).reshape(2, 3, 6)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    counts[~mask] = float("nan")
    outputs = model(counts, mask)
    expected = model.forward_cells(counts[mask])["cell_embedding"]
    torch.testing.assert_close(outputs["donor_embedding"][0], expected[:2].mean(dim=0))
    torch.testing.assert_close(outputs["donor_embedding"][1], expected[2])
    assert torch.all(outputs["cell_embeddings"][~mask] == 0)
    torch.testing.assert_close(outputs["contrastive_embedding"].norm(dim=1), torch.ones(2))
    assert outputs["logits"].shape == (2,)


def test_expression_readout_uses_per_cell_log_library_normalization():
    counts = torch.tensor([[1., 3.], [2., 2.]])
    genes = torch.tensor([[1., 0.], [0., 1.]])
    libraries = torch.tensor([10., 20.])
    weights = torch.log1p(counts * (10000. / libraries[:, None]))
    expected = weights / weights.sum(dim=1, keepdim=True)
    torch.testing.assert_close(expression_weighted_readout(counts, genes, libraries), expected)
    with pytest.raises(ValueError, match="library sizes"):
        expression_weighted_readout(counts, genes, torch.ones(2))


def test_contrastive_masks_exclude_all_same_donor_pairs_and_require_matched_context():
    masks = donor_contrastive_masks(**_metadata())
    assert torch.where(masks["candidates"][0])[0].tolist() == [2, 3, 6]
    assert torch.where(masks["positives"][0])[0].tolist() == [2]
    assert torch.where(masks["negatives"][0])[0].tolist() == [3, 6]
    assert torch.where(masks["positives"][2])[0].tolist() == [0, 1]
    assert not masks["candidates"][0, 1]
    assert not masks["candidates"].diag().any()
    assert torch.where(masks["valid_anchors"])[0].tolist() == [0, 1, 2, 3, 6]
    assert not masks["candidates"][4].any()  # Wrong context.
    assert not masks["candidates"][5].any()  # Wrong cell type.
    assert torch.equal(masks["candidates"], masks["positives"] | masks["negatives"])


def test_supcon_matches_independent_eligible_donor_oracle_with_multiple_positives():
    torch.manual_seed(11)
    embeddings = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    metadata = _metadata()
    result = donor_supcon_loss(embeddings, **metadata, temperature=.3)
    expected, valid_count = _supcon_oracle(embeddings, metadata, .3)
    torch.testing.assert_close(result["loss"], expected)
    assert result["valid_anchors"] == valid_count == 5
    assert result["excluded_anchors"] == 2
    result["loss"].backward()
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad[:4].abs().sum() > 0
    assert torch.all(embeddings.grad[[4, 5]] == 0)


def test_invalid_anchor_remains_an_eligible_negative_for_valid_anchors():
    embeddings = torch.tensor([[1., 0.], [.2, 1.], [-1., .3]], requires_grad=True)
    metadata = {
        "labels": [0, 0, 1], "donor_ids": ["A", "B", "C"],
        "cell_types": ["T"] * 3, "contexts": ["X"] * 3,
    }
    result = donor_supcon_loss(embeddings, **metadata, temperature=.4)
    expected, _ = _supcon_oracle(embeddings, metadata, .4)
    torch.testing.assert_close(result["loss"], expected)
    assert result["valid_anchors"] == 2
    assert result["excluded_anchors"] == 1
    result["loss"].backward()
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad[2].abs().sum() > 0


@pytest.mark.parametrize("temperature", [1e-6, .1])
def test_supcon_is_finite_with_extreme_logits_and_isolated_anchors(temperature):
    embeddings = torch.tensor(
        [[1., 0.], [1., 1e-4], [-1., 0.], [-1., 1e-4], [0., 1.], [0., -1.], [.1, 1.]],
        requires_grad=True,
    )
    result = donor_supcon_loss(embeddings, **_metadata(), temperature=temperature)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert torch.isfinite(embeddings.grad).all()


@pytest.mark.parametrize(
    "labels,donors,types,contexts",
    [
        ([0, 1], ["A", "B"], ["T", "T"], ["X", "X"]),  # No positives.
        ([0, 0], ["A", "B"], ["T", "T"], ["X", "X"]),  # No negatives.
        ([0, 0, 1], ["A", "A", "B"], ["T"] * 3, ["X"] * 3),
        ([0, 0, 1, 1], ["A", "B", "C", "D"], ["T"] * 4, ["X", "Y", "Z", "W"]),
    ],
)
def test_batches_without_valid_donor_contrasts_raise_or_explicitly_skip(
    labels, donors, types, contexts,
):
    embeddings = torch.ones(len(labels), 3, requires_grad=True)
    with pytest.raises(ValueError, match="no valid contrastive anchors"):
        donor_supcon_loss(embeddings, labels, donors, types, contexts)
    result = donor_supcon_loss(embeddings, labels, donors, types, contexts, empty="skip")
    assert result["loss"].item() == 0
    assert result["valid_anchors"] == 0
    assert result["excluded_anchors"] == len(labels)
    result["loss"].backward()
    assert torch.all(embeddings.grad == 0)


def test_donor_cannot_have_conflicting_diagnoses():
    with pytest.raises(ValueError, match="conflicting diagnosis"):
        donor_contrastive_masks([0, 1], ["A", "A"], ["T", "T"], ["X", "X"])


@pytest.mark.parametrize("temperature", [0., -1., float("inf"), float("nan")])
def test_invalid_temperatures_are_rejected(temperature):
    with pytest.raises(ValueError, match="temperature"):
        donor_supcon_loss(torch.ones(4, 2), [0, 0, 1, 1], ["A", "B", "C", "D"], ["T"] * 4, ["X"] * 4, temperature)


def test_diagnosis_loss_balances_classes_and_joint_loss_has_selected_weights():
    logits = torch.tensor([-2., 0., 2., -.5], requires_grad=True)
    labels = torch.tensor([0., 0., 0., 1.])
    losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    expected = .5 * (losses[:3].mean() + losses[3])
    torch.testing.assert_close(balanced_diagnosis_loss(logits, labels), expected)
    outputs = {"logits": logits, "contrastive_embedding": torch.tensor([[1., 0.], [1., 1.], [.1, 1.], [-1., 1.]], requires_grad=True)}
    result = joint_disease_loss(
        outputs, [0, 0, 1, 1], ["A", "B", "C", "D"], ["T"] * 4, ["X"] * 4,
        contrastive_weight=.3, classification_weight=.7,
    )
    torch.testing.assert_close(result["loss"], .3 * result["contrastive_loss"] + .7 * result["classification_loss"])
    assert math.isfinite(result["loss"].item())


def test_three_class_masks_and_supcon_use_all_other_diagnoses_as_negatives():
    # Global labels: Control=0, ASD=1, Dup15q=2.
    metadata = {
        "labels": [0, 0, 0, 1, 1, 2, 2, 2, 1],
        "donor_ids": ["A", "A", "B", "C", "D", "E", "F", "G", "H"],
        "cell_types": ["T"] * 8 + ["U"],
        "contexts": ["X"] * 7 + ["Y", "X"],
    }
    masks = donor_contrastive_masks(**metadata, num_classes=3)
    assert torch.where(masks["candidates"][0])[0].tolist() == [2, 3, 4, 5, 6]
    assert torch.where(masks["positives"][0])[0].tolist() == [2]
    assert torch.where(masks["negatives"][0])[0].tolist() == [3, 4, 5, 6]
    assert torch.where(masks["positives"][5])[0].tolist() == [6]
    assert torch.where(masks["negatives"][5])[0].tolist() == [0, 1, 2, 3, 4]
    assert torch.where(masks["valid_anchors"])[0].tolist() == list(range(7))
    torch.manual_seed(17)
    embeddings = torch.randn(9, 5, dtype=torch.float64, requires_grad=True)
    result = donor_supcon_loss(embeddings, **metadata, num_classes=3, temperature=.2)
    expected, valid_count = _supcon_oracle(embeddings, metadata, .2)
    torch.testing.assert_close(result["loss"], expected)
    assert result["valid_anchors"] == valid_count == 7
    assert result["excluded_anchors"] == 2
    result["loss"].backward()
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad[:7].abs().sum() > 0
    assert torch.all(embeddings.grad[7:] == 0)


@pytest.mark.parametrize("labels", [[0, 0, 0, 1, 2], [0, 0, 0, 2], [2, 2]])
def test_three_class_ce_balances_only_classes_present_in_the_batch(labels):
    torch.manual_seed(19)
    logits = torch.randn(len(labels), 3, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor(labels)
    individual = F.cross_entropy(logits, targets, reduction="none")
    expected = torch.stack([
        individual[targets == label].mean() for label in targets.unique()
    ]).mean()
    result = balanced_classification_loss(logits, targets)
    torch.testing.assert_close(result, expected)
    result.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_three_class_joint_loss_accepts_a_matched_stratum_with_two_present_classes():
    # A cell type/context can lack ASD while the classifier retains all 3 outputs.
    torch.manual_seed(23)
    labels = [0, 0, 2, 2]
    metadata = {
        "labels": labels, "donor_ids": ["A", "B", "C", "D"],
        "cell_types": ["T"] * 4, "contexts": ["X"] * 4,
    }
    logits = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    embeddings = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    result = joint_disease_loss(
        {"logits": logits, "contrastive_embedding": embeddings}, **metadata,
        classification_weight=.7, contrastive_weight=.3, temperature=.2,
    )
    expected_ce = F.cross_entropy(logits, torch.tensor(labels))
    expected_supcon, _ = _supcon_oracle(embeddings, metadata, .2)
    torch.testing.assert_close(result["classification_loss"], expected_ce)
    torch.testing.assert_close(result["contrastive_loss"], expected_supcon)
    torch.testing.assert_close(result["loss"], .7 * expected_ce + .3 * expected_supcon)
    assert result["valid_anchors"] == 4
    assert result["excluded_anchors"] == 0
    result["loss"].backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(embeddings.grad).all()
    # The absent class still participates in the softmax denominator.
    assert logits.grad[:, 1].abs().sum() > 0
    assert embeddings.grad.abs().sum() > 0


def test_three_class_model_joint_gradients_reach_e2_and_heads_with_e1_frozen():
    pretrained, source = _prior()
    model = TextGraphDiseaseModel(
        pretrained.export_frozen_prior(), disease_dim=8, projection_dim=4,
        dropout=.2, num_classes=3,
    ).train()
    assert all(not module.training for module in model.prior.modules())
    torch.manual_seed(29)
    outputs = model(torch.randint(1, 10, (6, 3, 6)).float())
    assert outputs["logits"].shape == (6, 3)
    result = joint_disease_loss(
        outputs, [0, 0, 1, 1, 2, 2], ["A", "B", "C", "D", "E", "F"],
        ["T"] * 6, ["X"] * 6,
    )
    assert result["valid_anchors"] == 6
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert _has_gradient(model.disease_encoder)
    assert _has_gradient(model.projection_head)
    assert _has_gradient(model.diagnosis_decoder)
    assert all(parameter.grad is None for parameter in model.prior.parameters())
    assert source.grad is None


@pytest.mark.parametrize("num_classes", [2, 3])
def test_cached_frozen_prior_readout_matches_count_bags_and_receives_no_gradient(num_classes):
    pretrained, _ = _prior()
    model = TextGraphDiseaseModel(
        pretrained.export_frozen_prior(), disease_dim=8, projection_dim=4,
        num_classes=num_classes,
    ).eval()
    counts = torch.arange(1, 37, dtype=torch.float32).reshape(2, 3, 6)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    readouts = torch.full((2, 3, model.prior.output_dim), float("nan"))
    readouts[mask] = expression_weighted_readout(counts[mask], model.prior())
    readouts.requires_grad_()
    direct = model(counts, mask)
    cached = model.forward_readout_bags(readouts, mask)
    assert direct.keys() == cached.keys()
    for key in direct:
        torch.testing.assert_close(cached[key], direct[key])
    cached["logits"].sum().backward()
    assert readouts.grad is None
    assert _has_gradient(model.disease_encoder)
    assert all(parameter.grad is None for parameter in model.prior.parameters())


@pytest.mark.parametrize("bad_label", [-1, 3, 1.5, float("nan")])
def test_three_class_contrasts_reject_labels_outside_the_global_class_vocabulary(bad_label):
    with pytest.raises(ValueError):
        donor_contrastive_masks(
            [0, 1, bad_label], ["A", "B", "C"], ["T"] * 3, ["X"] * 3,
            num_classes=3,
        )


def test_separate_batches_keep_classifier_only_donors_and_match_independent_losses():
    contrastive_batch = {
        "labels": [0, 0, 2, 2], "donor_ids": ["A", "B", "C", "D"],
        "cell_types": ["T"] * 4, "contexts": ["X"] * 4,
    }
    classification_batch = {
        "labels": [0, 0, 1, 2, 2],
        "donor_ids": ["A", "B", "ASD_singleton", "C", "D"],
        "cell_types": ["T", "T", "RareType", "T", "T"],
        "contexts": ["X", "X", "RareContext", "X", "X"],
    }
    # This donor lacks a same-diagnosis peer and a matched stratum for CL.
    classification_masks = donor_contrastive_masks(**classification_batch, num_classes=3)
    assert not classification_masks["valid_anchors"][2]
    assert not classification_masks["candidates"][2].any()
    contrastive_masks = donor_contrastive_masks(**contrastive_batch, num_classes=3)
    assert contrastive_masks["valid_anchors"].all()
    torch.manual_seed(31)
    embeddings = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    logits = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
    unused_contrastive_logits = torch.randn(4, 3, requires_grad=True)
    unused_classification_embeddings = torch.randn(5, 5, requires_grad=True)
    result = separate_batch_disease_loss(
        {"contrastive_embedding": embeddings, "logits": unused_contrastive_logits},
        contrastive_batch,
        {"logits": logits, "contrastive_embedding": unused_classification_embeddings},
        classification_batch,
        contrastive_weight=.3, classification_weight=.7, temperature=.2,
    )
    targets = torch.tensor(classification_batch["labels"])
    individual_ce = F.cross_entropy(logits, targets, reduction="none")
    expected_ce = torch.stack([
        individual_ce[targets == label].mean() for label in targets.unique()
    ]).mean()
    expected_supcon, _ = _supcon_oracle(embeddings, contrastive_batch, .2)
    torch.testing.assert_close(result["classification_loss"], expected_ce)
    torch.testing.assert_close(result["contrastive_loss"], expected_supcon)
    torch.testing.assert_close(result["loss"], .7 * expected_ce + .3 * expected_supcon)
    assert result["valid_anchors"] == 4 and result["excluded_anchors"] == 0
    result["loss"].backward()
    assert torch.isfinite(logits.grad).all() and torch.isfinite(embeddings.grad).all()
    assert logits.grad[2].abs().sum() > 0  # Unsupported CL donor still trains CE.
    assert embeddings.grad.abs().sum() > 0
    assert unused_contrastive_logits.grad is None
    assert unused_classification_embeddings.grad is None


def test_separate_minibatches_share_e2_and_keep_e1_frozen_across_supported_strata():
    pretrained, source = _prior()
    model = TextGraphDiseaseModel(
        pretrained.export_frozen_prior(), disease_dim=8, projection_dim=4,
        dropout=.2, num_classes=3,
    ).train()
    contrastive_batch = {
        "labels": [0, 0, 1, 1, 0, 0, 2, 2],
        "donor_ids": [f"CL_{i}" for i in range(8)],
        "cell_types": ["Exc"] * 4 + ["Inh"] * 4,
        "contexts": ["RegionA"] * 4 + ["RegionB"] * 4,
    }
    classification_batch = {
        "labels": [0, 0, 1, 2, 2],
        "donor_ids": ["CE_A", "CE_B", "ASD_singleton", "CE_C", "CE_D"],
        "cell_types": ["T", "T", "RareType", "T", "T"],
        "contexts": ["X", "X", "RareContext", "X", "X"],
    }
    masks = donor_contrastive_masks(**contrastive_batch, num_classes=3)
    assert masks["valid_anchors"].all()
    assert not masks["candidates"][:4, 4:].any()
    torch.manual_seed(37)
    contrastive_outputs = model(torch.randint(1, 10, (8, 2, 6)).float())
    classification_outputs = model(torch.randint(1, 10, (5, 3, 6)).float())
    contrastive_outputs["contrastive_embedding"].retain_grad()
    classification_outputs["logits"].retain_grad()
    result = separate_batch_disease_loss(
        contrastive_outputs, contrastive_batch, classification_outputs, classification_batch,
    )
    assert torch.isfinite(result["loss"])
    assert result["valid_anchors"] == 8
    result["loss"].backward()
    assert _has_gradient(model.disease_encoder)
    assert _has_gradient(model.projection_head)
    assert _has_gradient(model.diagnosis_decoder)
    assert torch.isfinite(contrastive_outputs["contrastive_embedding"].grad).all()
    assert classification_outputs["logits"].grad[2].abs().sum() > 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert all(not module.training for module in model.prior.modules())
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.prior.parameters())
    assert source.grad is None
