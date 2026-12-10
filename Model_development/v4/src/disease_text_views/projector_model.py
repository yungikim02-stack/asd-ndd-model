"""Isolate the main text projector in the fixed-R2 knowledge prior.

The three arms retain the exact MultiViewNoGNNPrior auxiliary modules,
objectives, buffers and input ordering. Only ``encoder.project`` changes.
``simple`` is the original layer object, without reinitialization. New larger
projectors are initialized in a private CPU RNG scope so constructing them
does not advance the parent's random stream or change any retained tensor.

The gated projector follows the official MAP-KG ResidualProjector computation,
adapted to output 128 dimensions. This module does not reproduce MAP-KG's
BioBERT fine-tuning, multimodal inputs or relation fusion.
"""
from __future__ import annotations

import torch
from torch import nn

from .model import MultiViewNoGNNPrior


PROJECTOR_VARIANTS = ("simple", "mlp", "gated_residual")
MLP_HIDDEN_DIM = 987
GATED_HIDDEN_DIM = 768


class ParameterMatchedMLP(nn.Sequential):
    """Plain two-linear-layer control: 887,441 parameters at 768 -> 128.

    Its hidden width is chosen to match the gated residual arm's 887,424
    parameters, rather than to optimize a validation or test result.
    """

    def __init__(self, input_dim, output_dim, *, hidden_dim=MLP_HIDDEN_DIM,
                 dropout=.1):
        super().__init__(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )


class GatedResidualProjector(nn.Module):
    """MAP-KG-shaped nonlinear/linear mixture with a per-dimension gate."""

    def __init__(self, input_dim, output_dim, *, hidden_dim=GATED_HIDDEN_DIM,
                 dropout=.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.residual_proj = nn.Linear(input_dim, output_dim)
        self.gate = nn.Sequential(nn.Linear(input_dim, output_dim), nn.Sigmoid())

    def forward(self, values):
        gate = self.gate(values)
        return gate * self.mlp(values) + (1. - gate) * self.residual_proj(values)


class ProjectorNoGNNPrior(MultiViewNoGNNPrior):
    """Same R2 prior and losses, with exactly one configurable projector.

    The parent is constructed verbatim for every arm. Only larger projectors
    require extra initial random draws; ``fork_rng`` contains those draws.
    Thus the old auxiliary modules and the post-construction CPU RNG are
    identical for a given seed, regardless of the selected projector.
    """

    def __init__(self, *args, projector_variant="simple", **kwargs):
        if projector_variant not in PROJECTOR_VARIANTS:
            raise ValueError(f"projector_variant must be one of {PROJECTOR_VARIANTS}")
        super().__init__(*args, **kwargs)
        reference = self.encoder.project
        reference_parameters = sum(p.numel() for p in reference.parameters())
        output_dim = int(self.output_dim)
        dropout = float(self.architecture["dropout"])
        hidden_dim = None
        if projector_variant != "simple":
            # Parent and replacement layers are initialized on CPU. Preserve
            # the same post-parent stream used by any downstream caller.
            with torch.random.fork_rng(devices=[]):
                if projector_variant == "mlp":
                    hidden_dim = MLP_HIDDEN_DIM
                    replacement = ParameterMatchedMLP(self.text_dim, output_dim,
                        hidden_dim=hidden_dim, dropout=dropout)
                else:
                    hidden_dim = GATED_HIDDEN_DIM
                    replacement = GatedResidualProjector(self.text_dim, output_dim,
                        hidden_dim=hidden_dim, dropout=dropout)
            parameter = next(reference.parameters())
            self.encoder.project = replacement.to(device=parameter.device,
                                                  dtype=parameter.dtype)
        self.projector_variant = projector_variant
        projector_parameters = sum(p.numel() for p in self.encoder.project.parameters())
        self.architecture.update(
            model_class="disease_text_views.projector_model.ProjectorNoGNNPrior",
            projector_variant=projector_variant,
            projector_input_dim=int(self.text_dim),
            projector_output_dim=output_dim,
            projector_hidden_dim=hidden_dim,
            projector_parameters=projector_parameters,
            reference_projector_parameters=reference_parameters,
            projector_extra_parameters=projector_parameters-reference_parameters,
            total_trainable_parameters=sum(p.numel() for p in self.parameters()
                                           if p.requires_grad),
            only_main_projector_changed=True,
            replacement_initialization_preserves_parent_cpu_rng=True,
        )


__all__ = ["ProjectorNoGNNPrior", "ParameterMatchedMLP",
           "GatedResidualProjector", "PROJECTOR_VARIANTS"]
