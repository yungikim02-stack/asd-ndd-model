"""Frozen knowledge and expression-token branches for Model_murged v0.

The knowledge readout and the structural encoder see the same cells.  Only
the structural branch may feed the reconstruction head: otherwise an
unmasked full-transcriptome readout could bypass the masked-gene task.
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = ("knowledge", "structure", "fusion", "fusion_aux")


def _frozen_matrix(value: Tensor, name: str) -> Tensor:
    matrix = torch.as_tensor(value, dtype=torch.float32).detach().clone()
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    return matrix


class StructuralEncoder(nn.Module):
    """Selected-gene value tokens, shared gene MLP, and mean pooling.

    No diagnosis, donor, cell-type label, dataset identifier, or full-gene
    readout enters this module.  The gene prior is frozen, while its small
    adapter, value embedding, cell encoder, and auxiliary heads are learned.
    """

    def __init__(self, gene_prior: Tensor, n_cell_types: int, *, hidden: int = 128,
                 struct_dim: int = 64, dropout: float = .1):
        super().__init__()
        prior = _frozen_matrix(gene_prior, "gene_prior")
        self.register_buffer("gene_prior", prior)
        self.hidden, self.struct_dim = int(hidden), int(struct_dim)
        self.n_cell_types = int(n_cell_types)
        if min(self.hidden, self.struct_dim, self.n_cell_types) < 1:
            raise ValueError("hidden, struct_dim, and n_cell_types must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.gene_adapter = nn.Sequential(nn.Linear(prior.shape[1], self.hidden),
                                          nn.LayerNorm(self.hidden))
        if prior.shape[1] == self.hidden:
            nn.init.eye_(self.gene_adapter[0].weight)
            nn.init.zeros_(self.gene_adapter[0].bias)
        self.value = nn.Sequential(nn.Linear(1, self.hidden), nn.GELU(),
                                   nn.Linear(self.hidden, self.hidden))
        self.mask_vec = nn.Parameter(torch.zeros(self.hidden))
        self.phi = nn.Sequential(nn.Linear(self.hidden, self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, self.hidden), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(self.hidden, 2 * self.hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(2 * self.hidden, self.struct_dim))
        self.reconstruction = nn.Sequential(nn.Linear(self.struct_dim + self.hidden, 2 * self.hidden),
                                            nn.GELU(), nn.Linear(2 * self.hidden, 1))
        self.celltype_head = nn.Linear(self.struct_dim, self.n_cell_types)

    def encode(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """Encode cells without allocating the gene reconstruction tensor."""
        if x.ndim != 2 or x.shape[1] != len(self.gene_prior):
            raise ValueError("x must be [cells, selected genes] in the frozen prior order")
        if not x.is_floating_point() or not torch.isfinite(x).all() or (x < 0).any():
            raise ValueError("x must be finite nonnegative log1p CP10k values")
        if mask is not None and (mask.shape != x.shape or mask.dtype != torch.bool):
            raise ValueError("mask must be a boolean tensor with the same shape as x")
        values = self.value(x.unsqueeze(-1))
        if mask is not None:
            values = torch.where(mask.unsqueeze(-1), self.mask_vec.to(values.dtype), values)
        prior = self.gene_adapter(self.gene_prior)
        tokens = prior[None, :, :].to(values.dtype) + values
        return self.rho(self.phi(tokens).mean(dim=1))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> dict[str, Tensor]:
        z = self.encode(x, mask)
        prior = self.gene_adapter(self.gene_prior)
        batch, genes = x.shape
        # In particular, no global readout or fused representation enters here.
        decoder_input = torch.cat((z[:, None, :].expand(batch, genes, -1),
                                   prior[None, :, :].expand(batch, genes, -1).to(z.dtype)), dim=-1)
        return {"z_struct": z,
                "recon": self.reconstruction(decoder_input).squeeze(-1),
                "celltype_logits": self.celltype_head(z)}


class DiseasePrototypeHead(nn.Module):
    """Score every disease candidate and a learned Control prototype."""

    def __init__(self, disease_prior: Tensor, hidden: int, temperature: float = .1):
        super().__init__()
        prior = _frozen_matrix(disease_prior, "disease_prior")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.register_buffer("disease_prior", prior)
        self.projection = nn.Linear(prior.shape[1], hidden, bias=False)
        nn.init.eye_(self.projection.weight)
        self.control_prototype = nn.Parameter(torch.randn(hidden) / math.sqrt(hidden))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1. / temperature)))

    def prototypes(self) -> Tensor:
        projected = self.projection(self.disease_prior)
        return F.normalize(torch.cat((self.control_prototype[None, :], projected), dim=0).float(), dim=-1)

    def forward(self, embedding: Tensor) -> Tensor:
        scale = self.logit_scale.clamp(max=math.log(100.)).exp()
        return scale * (F.normalize(embedding.float(), dim=-1) @ self.prototypes().T)


class MergedModel(nn.Module):
    """Two-branch cell encoder followed by donor-bag prototype classification.

    ``fusion_aux`` and ``fusion`` have identical architectures.  Their
    auxiliary-loss policies are chosen by the trainer, not hidden in forward.
    Class zero is Control; remaining classes follow ``disease_prior`` rows.
    ``readout`` must already use train-only full-gene readout scaling.
    """

    def __init__(self, gene_prior: Tensor, disease_prior: Tensor, n_cell_types: int,
                 arm: str = "fusion_aux", hidden: int = 128,
                 struct_dim: int = 64, dropout: float = .1):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        genes = _frozen_matrix(gene_prior, "gene_prior")
        diseases = _frozen_matrix(disease_prior, "disease_prior")
        if genes.shape[1] != diseases.shape[1]:
            raise ValueError("gene and disease priors must have the same feature dimension")
        self.arm, self.hidden, self.struct_dim = arm, int(hidden), int(struct_dim)
        self.knowledge_dim = int(genes.shape[1])
        self.n_cell_types = int(n_cell_types)
        self.n_classes = len(diseases) + 1
        self.structure = StructuralEncoder(genes, self.n_cell_types, hidden=hidden,
                                           struct_dim=struct_dim, dropout=dropout)
        self.fusion = nn.Sequential(nn.Linear(self.knowledge_dim + self.struct_dim, self.hidden),
                                    nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(self.hidden, self.hidden), nn.LayerNorm(self.hidden))
        self.prototype_head = DiseasePrototypeHead(diseases, self.hidden)
        self.projection_head = nn.Sequential(nn.Linear(self.hidden, self.hidden), nn.GELU(),
                                             nn.Linear(self.hidden, self.struct_dim))
        self._structure_trainable = True
        self.architecture = {"arm": arm, "knowledge_dim": self.knowledge_dim,
                             "hidden": self.hidden, "struct_dim": self.struct_dim,
                             "n_genes": len(genes), "n_cell_types": self.n_cell_types,
                             "n_classes": self.n_classes, "dropout": float(dropout)}

    @property
    def gene_prior(self) -> Tensor:
        return self.structure.gene_prior

    @property
    def disease_prior(self) -> Tensor:
        return self.prototype_head.disease_prior

    def structure_parameters(self) -> Iterator[nn.Parameter]:
        return self.structure.parameters()

    def set_structure_trainable(self, trainable: bool) -> "MergedModel":
        self._structure_trainable = bool(trainable)
        self.structure.requires_grad_(self._structure_trainable)
        self.structure.train(self.training and self._structure_trainable)
        return self

    def train(self, mode: bool = True) -> "MergedModel":
        super().train(mode)
        if not self._structure_trainable:
            self.structure.eval()
        return self

    def forward(self, x: Tensor, readout: Tensor,
                mask: Tensor | None = None) -> dict[str, Tensor]:
        if readout.ndim != 2 or readout.shape != (len(x), self.knowledge_dim):
            raise ValueError("readout must be [cells, frozen full-gene prior dimension]")
        if not readout.is_floating_point() or not torch.isfinite(readout).all():
            raise ValueError("readout must contain finite train-standardized floating-point values")
        result = self.structure(x, mask)
        result.update(self.forward_features(readout, result["z_struct"]))
        return result

    def forward_features(self, readout: Tensor, z_struct: Tensor) -> dict[str, Tensor]:
        """Classify cached frozen-encoder features without decoding every gene.

        This is also differentiable when ``z_struct`` was freshly computed;
        deliberately do not detach it here.
        """
        if readout.ndim != 2 or readout.shape[1] != self.knowledge_dim:
            raise ValueError("readout must be [cells, frozen full-gene prior dimension]")
        if z_struct.ndim != 2 or z_struct.shape != (len(readout), self.struct_dim):
            raise ValueError("z_struct must be [cells, struct_dim]")
        if (not readout.is_floating_point() or not z_struct.is_floating_point() or
                not torch.isfinite(readout).all() or not torch.isfinite(z_struct).all()):
            raise ValueError("readout and z_struct must be finite floating-point features")
        knowledge = torch.zeros_like(readout) if self.arm == "structure" else readout
        structural = torch.zeros_like(z_struct) if self.arm == "knowledge" else z_struct
        # No detach here: optional joint diagnosis training must reach structure.
        cell = self.fusion(torch.cat((knowledge, structural.to(knowledge.dtype)), dim=-1))
        return {"cell_embedding": cell}

    def classify_bags(self, cell_embeddings: Tensor, bag_index: Tensor,
                      n_bags: int) -> dict[str, Tensor]:
        if cell_embeddings.ndim != 2 or cell_embeddings.shape[1] != self.hidden:
            raise ValueError("cell_embeddings must be [cells, hidden]")
        if not isinstance(n_bags, int) or n_bags < 1:
            raise ValueError("n_bags must be a positive integer")
        index = torch.as_tensor(bag_index, dtype=torch.long, device=cell_embeddings.device)
        if index.ndim != 1 or len(index) != len(cell_embeddings):
            raise ValueError("bag_index must contain one bag identifier per cell")
        if len(index) == 0 or (index < 0).any() or (index >= n_bags).any():
            raise ValueError("bag identifiers must be in [0, n_bags)")
        counts = torch.bincount(index, minlength=n_bags)
        if (counts == 0).any():
            raise ValueError("every donor bag must contain at least one cell")
        sums = cell_embeddings.new_zeros((n_bags, self.hidden)).index_add(0, index, cell_embeddings)
        donor = sums / counts[:, None].to(sums.dtype)
        return {"donor_embedding": donor,
                "logits": self.prototype_head(donor),
                "contrastive_embedding": F.normalize(self.projection_head(donor).float(), dim=-1)}
