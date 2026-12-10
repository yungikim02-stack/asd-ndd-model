"""Loss-only ablations of the vendored, projection-only v3 first encoder.

No modules are added, removed, or reinitialized here.  In particular, disabling
an auxiliary loss keeps its head in the state dict while skipping its forward
computation.  The caller selects the four experimental arms through weights:

    baseline       feature=1.0, attribute=0.1, relation=1.0
    no_attribute   feature=1.0, attribute=0.0, relation=1.0
    no_feature     feature=0.0, attribute=0.1, relation=1.0
    relation_only  feature=0.0, attribute=0.0, relation=1.0

GG and DG contrastive losses are retained in every arm.  E1 consumes only
external, fixed text and relationship buffers, never patient expression or
diagnosis.  Exporting the trained prior freezes it for the unchanged E2.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "vendor/v3/src", ROOT / "vendor/v1/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from no_gnn_prior.model import (  # noqa: E402
    DiseasePriorClassifier,
    FrozenDiseaseGenePrior,
    NoGNNPriorPretrainer,
)
from disease_prior.objectives import symmetric_attribute_loss  # noqa: E402


class LossAblationPrior(NoGNNPriorPretrainer):
    """Preserve v3 initialization and relation sampling; switch only losses.

    The inherited constructor is intentionally untouched: it initializes the
    entire v1 parent and then removes the GNN exactly as the original v3 does.
    Zero weights are supported for feature and attribute losses.  The relation
    weight remains positive because both GG and DG supervision are the fixed
    component of these four ablation arms.
    """

    def pretraining_loss(self, *, generator=None, attribute_sample_size=256,
                         relation_sample_size=128, temperature=.1,
                         feature_weight=1., attribute_weight=.1,
                         relation_weight=1.):
        if min(attribute_sample_size, relation_sample_size) < 2:
            raise ValueError("contrastive sampling sizes must be at least two")
        if not all(math.isfinite(weight) and weight >= 0 for weight in
                   (feature_weight, attribute_weight, relation_weight)):
            raise ValueError("E1 objective weights must be finite and nonnegative")
        if relation_weight <= 0:
            raise ValueError("GG and DG relation supervision must remain enabled")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")

        # Use the original implementation verbatim for the unmodified arm.
        # This preserves the baseline loss, gradients, and RNG trajectory.
        if feature_weight > 0 and attribute_weight > 0:
            return super().pretraining_loss(
                generator=generator,
                attribute_sample_size=attribute_sample_size,
                relation_sample_size=relation_sample_size,
                temperature=temperature,
                feature_weight=feature_weight,
                attribute_weight=attribute_weight,
                relation_weight=relation_weight,
            )

        # Reserve exactly the same three master RNG draws, in the same order,
        # even when attribute computation is disabled.  Local attribute draws
        # can then be skipped without shifting GG/DG edge samples or flips.
        seeds = torch.randint(0, 2**63 - 1, (3,), generator=generator,
                              device="cpu")
        attribute_rng, gg_rng, dg_rng = [
            torch.Generator(device="cpu").manual_seed(int(seed))
            for seed in seeds
        ]
        h = self()
        zero = h.new_zeros(())

        attribute = {"loss": zero, "valid_anchors": 0}
        if attribute_weight > 0:
            selected_genes = self._draw(
                self.num_genes,
                max(1, attribute_sample_size - self.num_diseases),
                attribute_rng,
                h.device,
            )
            disease_rows = torch.arange(self.num_genes, len(h), device=h.device)
            selected = torch.cat((selected_genes, disease_rows))
            attribute = symmetric_attribute_loss(
                h[selected],
                self.attribute_projector(self.text_features[selected]),
                temperature=temperature,
            )

        feature = zero
        if feature_weight > 0:
            recovered = self.description_decoder(h)
            feature = (1 - F.cosine_similarity(
                recovered, self.text_features, dim=1)).mean()

        gg = self._relation_loss(h, 0, relation_sample_size, gg_rng, temperature)
        dg = self._relation_loss(h, 1, relation_sample_size, dg_rng, temperature)
        relational = gg["loss"] + dg["loss"]
        return {
            "loss": feature_weight * feature + attribute_weight * attribute["loss"]
                    + relation_weight * relational,
            "feature_loss": feature,
            "description_loss": feature,
            "attribute_loss": attribute["loss"],
            "relation_loss": relational,
            "gg_relation_loss": gg["loss"],
            "dg_relation_loss": dg["loss"],
            "attribute_valid_anchors": attribute["valid_anchors"],
            "gg_valid_anchors": gg["valid_anchors"],
            "dg_valid_anchors": dg["valid_anchors"],
        }


__all__ = ["LossAblationPrior", "NoGNNPriorPretrainer",
           "DiseasePriorClassifier", "FrozenDiseaseGenePrior"]
