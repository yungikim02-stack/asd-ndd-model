"""Independent, per-node LangCell projection for HJL v2.

The text-only calculation is identical to collaborator's original prior: normalize
the fixed LangCell features, apply Linear → GELU → Linear, substitute a shared
learned vector for missing gene descriptions, and apply a final LayerNorm.
Genes precede diseases in the joint output.  Graph supervision belongs to the
objective; this encoder accepts no graph and creates no message-passing layers.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _fixed_matrix(values, name):
    matrix = torch.as_tensor(values, dtype=torch.float32).detach().clone()
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError(f"{name} must be a nonempty node-by-feature matrix")
    if not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite text features")
    return matrix


class ProjectionOnlyDiseaseGenePrior(nn.Module):
    """Shared text projection over G gene rows followed by D disease rows.

    Real inputs are frozen 256-dimensional LangCell embeddings and ``d=128``.
    A different shared input width is allowed for controlled numerical checks.
    Every disease has a text description; ``gene_has_text`` marks the available
    gene descriptions.  The public ``n_genes`` and gene-only ``forward`` match
    the original CellModel contract, while ``forward_joint`` exposes G+D rows
    for independently defined relation objectives.
    """

    def __init__(self, gene_text, gene_has_text, disease_text, d=128):
        super().__init__()
        genes = _fixed_matrix(gene_text, "gene_text")
        diseases = _fixed_matrix(disease_text, "disease_text")
        if genes.shape[1] != diseases.shape[1]:
            raise ValueError("gene and disease features must share the same LangCell dimension")
        if genes.device != diseases.device:
            raise ValueError("gene and disease text features must be on the same device")
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError("d must be a positive integer")
        available = torch.as_tensor(gene_has_text, dtype=torch.bool, device=genes.device).detach().clone()
        if available.shape != (len(genes),):
            raise ValueError("gene_has_text must contain one flag per gene")

        self.mode = "text"
        self.n_genes = len(genes)
        self.n_diseases = len(diseases)
        self.n_nodes = self.n_genes + self.n_diseases
        self.d = d
        self.message_passing_layers = 0
        self.register_buffer("text_emb", F.normalize(torch.cat((genes, diseases)), dim=-1))
        self.register_buffer("has_text", torch.cat((
            available, torch.ones(self.n_diseases, dtype=torch.bool, device=available.device))))
        self.no_text = nn.Parameter(torch.zeros(d))
        self.text_mlp = nn.Sequential(nn.Linear(genes.shape[1], d), nn.GELU(), nn.Linear(d, d))
        self.out_norm = nn.LayerNorm(d)

    def _node_init(self):
        values = self.text_mlp(self.text_emb)
        return torch.where(self.has_text[:, None], values, self.no_text.expand_as(values))

    def forward_joint(self):
        return self.out_norm(self._node_init())

    def forward(self):
        return self.forward_joint()[:self.n_genes]
