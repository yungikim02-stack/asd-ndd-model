"""Disease-name/attribute alignment without graph message passing.

The inherited v3 objectives, source feature order, parameters and random draws
are retained. External disease descriptions add a symmetric, ID-based
multi-positive objective. Fixed BioBERT features are buffers; there is no text
encoder fine-tuning or access to patient labels/expression in this module.

Callers provide canonical disease-name features in ``disease_features`` for
modern arms. A legacy reference may instead supply the original combined
name/description features and omit all disease attributes. An attribute's ID
is the disease to which it is assigned for this experiment; swapping these IDs
implements the text/diagnosis correspondence control without changing text.
"""
from __future__ import annotations

import math
from numbers import Integral
from pathlib import Path
import sys

import torch

V3_SRC = Path(__file__).resolve().parents[3] / "v3/src"
if str(V3_SRC) not in sys.path:
    sys.path.insert(0, str(V3_SRC))

from no_gnn_prior.model import NoGNNPriorPretrainer
from disease_prior.objectives import multi_positive_contrastive_loss


def _indices(values, length, name):
    value = torch.as_tensor(values)
    if value.ndim != 1 or len(value) != length:
        raise ValueError(f"{name} must have one index per disease attribute")
    if value.numel() and (value.dtype == torch.bool or value.is_floating_point()
                          or value.is_complex()):
        raise ValueError(f"{name} must contain integer indices")
    return value.long().detach().clone()


def _positive_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("disease_attribute_samples_per_disease must be a positive integer")
    return int(value)


class MultiViewNoGNNPrior(NoGNNPriorPretrainer):
    """The v3 prior plus balanced external disease text-view alignment.

    Attribute features have shape ``[M, text_dim]``; integer disease IDs index
    rows of ``disease_features`` and view IDs identify definition/mechanism/etc.
    Each disease must have the same available view IDs. Counts per view may
    differ: sampling balances views first, then samples a row with replacement.
    ``None`` for all three attribute arguments is the unchanged legacy arm.

    Names and new text attributes share ``encoder.project``. The inherited
    attribute projector remains in v3's original common objective only. All
    trainable layers are inherited unchanged; no new parameters or graph
    message-passing layers are introduced.
    """

    def __init__(self, gene_features, disease_features, gg_edge_index,
                 gg_edge_weight=None, dg_edge_index=None, dg_edge_weight=None,
                 relation_features=None, *, hidden_dim=128, layers=2,
                 dropout=.1, disease_attribute_features=None,
                 attribute_disease_indices=None, attribute_view_indices=None):
        super().__init__(gene_features, disease_features, gg_edge_index,
            gg_edge_weight, dg_edge_index, dg_edge_weight, relation_features,
            hidden_dim=hidden_dim, layers=layers, dropout=dropout)
        supplied = (disease_attribute_features is not None,
                    attribute_disease_indices is not None,
                    attribute_view_indices is not None)
        if any(supplied) and not all(supplied):
            raise ValueError("disease attribute features, disease IDs and view IDs must be supplied together")
        if not any(supplied):
            attributes = self.text_features.new_empty((0, self.text_dim))
            diseases = torch.empty(0, dtype=torch.long)
            views = torch.empty(0, dtype=torch.long)
        else:
            attributes = torch.as_tensor(disease_attribute_features,
                                         dtype=torch.float32).detach().clone()
            if attributes.ndim != 2 or attributes.shape[1] != self.text_dim:
                raise ValueError("disease_attribute_features must have shape [attributes, text_dim]")
            if (not torch.isfinite(attributes).all()
                    or (len(attributes) and (attributes.norm(dim=1) == 0).any())):
                raise ValueError("disease_attribute_features require finite nonzero feature rows")
            diseases = _indices(attribute_disease_indices, len(attributes), "attribute_disease_indices")
            views = _indices(attribute_view_indices, len(attributes), "attribute_view_indices")
            if len(attributes):
                if self.num_diseases < 2:
                    raise ValueError("disease attribute contrast requires at least two disease IDs")
                if (diseases < 0).any() or (diseases >= self.num_diseases).any():
                    raise ValueError("attribute disease index outside the declared disease universe")
                if (views < 0).any():
                    raise ValueError("attribute view indices must be nonnegative")
                reference = None
                for disease in range(self.num_diseases):
                    available = torch.unique(views[diseases == disease], sorted=True)
                    if not len(available):
                        raise ValueError("every disease must have at least one attribute")
                    if reference is None:
                        reference = available
                    elif not torch.equal(reference, available):
                        raise ValueError("every disease must have the same available attribute views")
        self.register_buffer("disease_attribute_features", attributes)
        self.register_buffer("attribute_disease_indices", diseases)
        self.register_buffer("attribute_view_indices", views)
        self.architecture.update(
            disease_attribute_alignment="symmetric_ID_multi_positive",
            disease_attribute_rows=len(attributes),
            additional_trainable_parameters=0,
        )

    @staticmethod
    def _independent_attribute_generator(generator):
        """Use the next *fourth* draw without advancing the parent's stream.

        v1/v3 consumes exactly three CPU seeds per objective call. A shadow
        generator starts at that same state and uses the fourth draw for the
        added objective. The real generator is consumed only by the parent,
        preserving its gene/edge draws and checkpoint RNG state across arms.
        """
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("E1 sampling requires a CPU torch.Generator")
        shadow = torch.Generator(device="cpu")
        shadow.set_state(torch.random.get_rng_state() if generator is None
                         else generator.get_state())
        seed = torch.randint(0, 2**63 - 1, (4,), generator=shadow,
                             device="cpu")[-1]
        return torch.Generator(device="cpu").manual_seed(int(seed))

    def sample_disease_attributes(self, *, generator=None,
                                  disease_attribute_samples_per_disease=8):
        """Return selected row IDs and masks; never sample patient material."""
        slots = _positive_count(disease_attribute_samples_per_disease)
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("disease attribute sampling requires a CPU torch.Generator")
        disease_ids = self.attribute_disease_indices.detach().cpu()
        view_ids = self.attribute_view_indices.detach().cpu()
        selected = []
        if len(disease_ids):
            for disease in range(self.num_diseases):
                available = torch.unique(view_ids[disease_ids == disease], sorted=True)
                # Randomly rotate which view receives a remainder slot. Full
                # cycles give exact balance when slots is divisible by view count.
                order = available[torch.randperm(len(available), generator=generator)]
                schedule = order.repeat((slots + len(order) - 1) // len(order))[:slots]
                for view in schedule:
                    rows = torch.where((disease_ids == disease) & (view_ids == view))[0]
                    position = torch.randint(len(rows), (1,), generator=generator).item()
                    selected.append(int(rows[position]))
        indices = torch.as_tensor(selected, dtype=torch.long,
                                  device=self.disease_attribute_features.device)
        sampled_diseases = self.attribute_disease_indices[indices]
        sampled_views = self.attribute_view_indices[indices]
        anchors = torch.arange(self.num_diseases, device=indices.device)
        positives = anchors[:, None] == sampled_diseases[None, :]
        return {"indices": indices, "disease_indices": sampled_diseases,
                "view_indices": sampled_views, "positive_mask": positives}

    def disease_attribute_contrastive_loss(self, *, generator=None,
                                           temperature=.1,
                                           disease_attribute_samples_per_disease=8):
        """Names to sampled views and views to names, equally weighting diseases."""
        sampled = self.sample_disease_attributes(generator=generator,
            disease_attribute_samples_per_disease=disease_attribute_samples_per_disease)
        if not len(sampled["indices"]):
            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError("temperature must be finite and positive")
            return {"loss": self.attribute_projector.weight.sum() * 0.,
                    "valid_anchors": 0, "reverse_valid_anchors": 0,
                    "sampled_attributes": 0, **sampled}
        names = self.encoder.project(self.text_features[self.num_genes:])
        attributes = self.encoder.project(
            self.disease_attribute_features[sampled["indices"]])
        forward = multi_positive_contrastive_loss(names, attributes,
            sampled["positive_mask"], temperature=temperature)
        reverse = multi_positive_contrastive_loss(attributes, names,
            sampled["positive_mask"].T, temperature=temperature)
        return {"loss": .5 * (forward["loss"] + reverse["loss"]),
                "valid_anchors": forward["valid_anchors"],
                "reverse_valid_anchors": reverse["valid_anchors"],
                "sampled_attributes": len(sampled["indices"]), **sampled}

    def pretraining_loss(self, *, generator=None, attribute_sample_size=256,
                         relation_sample_size=128, temperature=.1,
                         feature_weight=1., attribute_weight=.1,
                         relation_weight=1., disease_attribute_weight=1.,
                         disease_attribute_samples_per_disease=8):
        if not math.isfinite(disease_attribute_weight) or disease_attribute_weight < 0:
            raise ValueError("disease_attribute_weight must be finite and nonnegative")
        _positive_count(disease_attribute_samples_per_disease)
        attribute_rng = self._independent_attribute_generator(generator)
        original = super().pretraining_loss(generator=generator,
            attribute_sample_size=attribute_sample_size,
            relation_sample_size=relation_sample_size, temperature=temperature,
            feature_weight=feature_weight, attribute_weight=attribute_weight,
            relation_weight=relation_weight)
        added = self.disease_attribute_contrastive_loss(generator=attribute_rng,
            temperature=temperature,
            disease_attribute_samples_per_disease=disease_attribute_samples_per_disease)
        return {**original,
                "loss": original["loss"] + disease_attribute_weight * added["loss"],
                "disease_attribute_loss": added["loss"],
                "disease_attribute_valid_anchors": added["valid_anchors"],
                "disease_attribute_reverse_valid_anchors": added["reverse_valid_anchors"],
                "disease_attribute_sampled_attributes": added["sampled_attributes"]}


__all__ = ["MultiViewNoGNNPrior"]
