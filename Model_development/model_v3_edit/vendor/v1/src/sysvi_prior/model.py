"""Project a fixed SysVI latent to the expression-weighted E1 readout width.

Cached input rows store ``[gene_prior_readout, sysvi_latent]`` as separate blocks.
After train-only standardization, a learned projector maps the SysVI block to
the gene-prior dimension. Their sum, divided by sqrt(2), enters the unchanged
v1 E2. The E1 prior and source SysVI latent stay frozen; the new projector and
the original v1 E2 are optimized.
Raw-count entry points are deliberately disabled: a raw-count H5AD alone does
not contain the integrated SysVI representation used by this model.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from disease_prior.model import DiseasePriorClassifier


class SysVIPriorClassifier(DiseasePriorClassifier):
    """V1 E2 with same-width projected gene-readout/SysVI feature fusion.

    ``train_mean`` and ``train_std`` must be computed on training donors only,
    in the same concatenated feature order. ``sysvi_dim=0`` provides the
    corresponding expression-readout-only model without changing the head.
    """

    def __init__(self, gene_embeddings, disease_embeddings, train_mean, train_std, *,
                 num_classes=3, sysvi_dim=30, disease_dim=128, projection_dim=64,
                 dropout=.1, initial_temperature=.1, input_mode=None,
                 sysvi_projector_dim=None, projection_fusion=None):
        if not isinstance(sysvi_dim, int) or isinstance(sysvi_dim, bool) or sysvi_dim < 0:
            raise ValueError("sysvi_dim must be a nonnegative integer")
        features = torch.as_tensor(gene_embeddings)
        if features.ndim != 2 or features.shape[1] < 1:
            raise ValueError("gene_embeddings must be [genes, prior features]")
        prior_dim = int(features.shape[1])
        input_dim = prior_dim + sysvi_dim
        expected_mode = "expression_plus_projected_sysvi" if sysvi_dim else "expression_only"
        expected_fusion = "sum_sqrt2" if sysvi_dim else "gene_only"
        if input_mode is not None and input_mode != expected_mode:
            raise ValueError("input_mode does not match sysvi_dim")
        if projection_fusion is not None and projection_fusion != expected_fusion:
            raise ValueError("projection_fusion does not match sysvi_dim")
        if sysvi_projector_dim is not None and sysvi_projector_dim != prior_dim:
            raise ValueError("SysVI projector must match the gene-prior readout dimension")
        mean = torch.as_tensor(train_mean, dtype=torch.float32).detach().clone()
        std = torch.as_tensor(train_std, dtype=torch.float32).detach().clone()
        if mean.shape != (input_dim,) or std.shape != mean.shape:
            raise ValueError("scaling vectors must match [gene readout, SysVI latent] width")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 1e-3).any():
            raise ValueError("train-only scaling must be finite with std >= 1e-3")

        # Preserve the original v1 E2, including its first Linear(prior_dim, D).
        # Cached features are wider, but only same-width fused values enter E2.
        super().__init__(gene_embeddings, disease_embeddings,
                         torch.zeros(prior_dim), torch.ones(prior_dim),
                         num_classes=num_classes, disease_dim=disease_dim,
                         projection_dim=projection_dim, dropout=dropout,
                         initial_temperature=initial_temperature)
        self.sysvi_dim = sysvi_dim
        self.input_dim = input_dim
        self.input_mode = expected_mode
        self.sysvi_projector_dim = prior_dim if sysvi_dim else None
        self.projection_fusion = expected_fusion
        self.z_projector = (nn.Sequential(nn.Linear(sysvi_dim, prior_dim, bias=False),
                                         nn.LayerNorm(prior_dim))
                            if sysvi_dim else None)
        self.train_mean = mean
        self.train_std = std
        self.architecture.update(sysvi_dim=sysvi_dim, input_mode=self.input_mode,
                                 sysvi_projector_dim=self.sysvi_projector_dim,
                                 projection_fusion=self.projection_fusion)

    def forward_readout_cells(self, readouts):
        if (readouts.ndim != 2 or readouts.shape[1] != self.input_dim
                or not torch.isfinite(readouts).all()):
            raise ValueError("readouts must be finite [cells, gene_readout_dim + sysvi_dim]")
        raw = readouts.detach()
        standardized = (raw - self.train_mean) / self.train_std
        gene_readout = standardized[:, :self.prior.output_dim]
        fused = gene_readout
        if self.z_projector is not None:
            projected = self.z_projector(standardized[:, self.prior.output_dim:])
            fused = (gene_readout + projected) / math.sqrt(2.)
        return {"prior_cell_embedding": raw,
                "fused_cell_embedding": fused,
                "cell_embedding": self.disease_encoder(fused)}

    def forward_readout_bags(self, readouts, cell_mask=None):
        if readouts.ndim != 3 or readouts.shape[2] != self.input_dim:
            raise ValueError("readout bags require [bags, cells, gene_readout_dim + sysvi_dim]")
        b, s, d = readouts.shape
        mask = (torch.ones((b, s), dtype=torch.bool, device=readouts.device)
                if cell_mask is None else
                torch.as_tensor(cell_mask, dtype=torch.bool, device=readouts.device))
        if mask.shape != (b, s) or (~mask.any(1)).any():
            raise ValueError("every donor bag needs at least one valid cell")
        valid = mask.reshape(-1)
        cell = self.forward_readout_cells(readouts.reshape(-1, d)[valid])["cell_embedding"]
        indices = valid.nonzero(as_tuple=True)[0]
        all_h = cell.new_zeros(b * s, self.disease_dim).index_copy(0, indices, cell).reshape(b, s, self.disease_dim)
        donor = all_h.sum(1) / mask.sum(1, keepdim=True)
        return {"cell_embeddings": all_h, "donor_embedding": donor,
                "contrastive_embedding": F.normalize(self.projection_head(donor), dim=-1),
                "logits": self.diagnosis_decoder(donor)}

    @staticmethod
    def _raw_input_error():
        raise ValueError("raw counts are not fused SysVI inputs; concatenate the expression-weighted "
                         "gene readout and SysVI latent, then use forward_readout_cells/bags")

    def forward_cells(self, counts, library_sizes=None):
        return self._raw_input_error()

    def forward_bags(self, counts, cell_mask=None, library_sizes=None):
        return self._raw_input_error()

    def forward(self, counts, cell_mask=None, library_sizes=None):
        return self._raw_input_error()

    @classmethod
    def from_checkpoint(cls, checkpoint):
        state = checkpoint["state_dict"]
        architecture = dict(checkpoint["architecture"])
        if "sysvi_dim" not in architecture:
            raise ValueError("checkpoint must explicitly record sysvi_dim")
        model = cls(state["prior.gene_embeddings"], state["prior.disease_embeddings"],
                    state["train_mean"], state["train_std"], **architecture)
        model.load_state_dict(state, strict=True)
        genes = checkpoint.get("gene_ids")
        if genes is not None:
            if len(genes) != len(model.prior.gene_embeddings) or len(set(genes)) != len(genes):
                raise ValueError("checkpoint gene IDs differ from the frozen prior")
            model.gene_ids = tuple(genes)
        return model
