"""Disease nodes and an edge-supervised objective for collaborator's v2 model.

Node rows are genes first and diseases second.  The inherited LangCell text
projection and relation-specific R-GCN layers are unchanged.  The graph supplied
by data preparation contains both the original GG edges and explicit DG/GD
message-passing edges; this module never infers or creates biological edges.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .bootstrap import activate_vendor

activate_vendor()
from prior import GenePriorEncoder


def _matrix(values, name):
    tensor = torch.as_tensor(values, dtype=torch.float32).detach().clone()
    if tensor.ndim != 2 or min(tensor.shape) < 1 or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be a finite nonempty matrix")
    return tensor


def _indices(values, name):
    tensor = torch.as_tensor(values)
    if tensor.ndim != 1 or tensor.dtype.is_floating_point or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return tensor.long().detach().clone()


class JointDiseaseGenePrior(GenePriorEncoder):
    """Original ``both`` prior over G+D nodes, with gene-only CellModel output.

    ``gene_text`` and ``disease_text`` use the same fixed LangCell feature space
    (256 dimensions in the real assets).  ``forward_joint`` exposes every node;
    ``forward`` returns only the G gene rows used to tokenize RNA expression.
    The supplied graph uses global node indices, with disease d at G+d.
    """

    def __init__(self, gene_text, gene_has_text, disease_text, graph, relation_text,
                 d=128, n_layers=2, dropout=.1):
        genes = _matrix(gene_text, "gene_text")
        diseases = _matrix(disease_text, "disease_text")
        relations = _matrix(relation_text, "relation_text")
        if genes.shape[1] != diseases.shape[1] or relations.shape[1] != genes.shape[1]:
            raise ValueError("gene, disease and relation texts must share one LangCell feature dimension")
        has_text = torch.as_tensor(gene_has_text, dtype=torch.bool).detach().clone()
        if has_text.shape != (len(genes),):
            raise ValueError("gene_has_text must have one entry per gene")
        if (genes[has_text].norm(dim=1) == 0).any() or (diseases.norm(dim=1) == 0).any():
            raise ValueError("available gene and disease text vectors must be nonzero")
        if not isinstance(d, int) or d < 1 or not isinstance(n_layers, int) or n_layers < 1:
            raise ValueError("d and n_layers must be positive integers")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in [0,1)")
        nodes = len(genes) + len(diseases)
        checked_graph = {name: _indices(graph[name], name) for name in ("src", "dst", "etype")}
        weights = torch.as_tensor(graph["weight"], dtype=torch.float32).detach().clone()
        count = len(checked_graph["src"])
        if any(len(checked_graph[name]) != count for name in ("dst", "etype")):
            raise ValueError("graph endpoint and edge-type arrays must have equal lengths")
        if weights.shape != (count,) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("graph weights must be finite positive values with one value per edge")
        n_rel = int(graph["n_rel"])
        if n_rel < 1 or len(relations) != n_rel:
            raise ValueError("relation_text rows must match graph n_rel")
        for name in ("src", "dst"):
            indices = checked_graph[name]
            if count and ((indices < 0).any() or (indices >= nodes).any()):
                raise ValueError(f"graph {name} contains an index outside the joint node universe")
        types = checked_graph["etype"]
        if count and ((types < 0).any() or (types >= n_rel).any()):
            raise ValueError("graph etype contains an index outside the relation vocabulary")
        checked_graph.update(weight=weights, n_rel=n_rel)
        super().__init__(
            nodes, d, "both", torch.cat((genes, diseases)),
            torch.cat((has_text, torch.ones(len(diseases), dtype=torch.bool, device=has_text.device))),
            checked_graph, relations, n_layers=n_layers, dropout=dropout,
        )
        # The inherited calculations use tensor row counts.  Public n_genes
        # intentionally retains CellModel's gene-only contract.
        self.n_genes = len(genes)
        self.n_diseases = len(diseases)
        self.n_nodes = nodes

    def forward_joint(self):
        return super().forward()

    def forward(self):
        return self.forward_joint()[:self.n_genes]


class DiseaseGeneContrastiveLoss(nn.Module):
    """Disease-query / all-gene-key multi-positive contrastive supervision.

    Existing external DG associations define positives.  Every other gene is
    an unobserved contrastive candidate, not a confirmed biological negative.
    Duplicate associations retain their maximum original positive edge weight.
    For each usable disease, positive negative-log-probabilities are averaged
    using those association weights; the resulting disease losses are averaged
    equally.  Thus a disease with more annotated genes has no larger row weight.
    All G genes appear in each softmax denominator, including every positive.
    """

    def __init__(self, disease_index, gene_index, weights, n_genes, n_diseases,
                 relation_text, d=128, temperature=.1):
        super().__init__()
        if not isinstance(n_genes, int) or n_genes < 2 or not isinstance(n_diseases, int) or n_diseases < 1:
            raise ValueError("n_genes must be at least two and n_diseases at least one")
        if not isinstance(d, int) or d < 1:
            raise ValueError("d must be a positive integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        disease_ids = _indices(disease_index, "disease_index")
        gene_ids = _indices(gene_index, "gene_index")
        edge_weights = torch.as_tensor(weights, dtype=torch.float32).detach().clone()
        if len(disease_ids) != len(gene_ids) or edge_weights.shape != (len(gene_ids),):
            raise ValueError("DG endpoint and edge-weight arrays must have equal lengths")
        if not torch.isfinite(edge_weights).all() or (edge_weights <= 0).any():
            raise ValueError("DG association weights must be finite and positive")
        if len(disease_ids) and ((disease_ids < 0).any() or (disease_ids >= n_diseases).any()):
            raise ValueError("DG disease index is outside the declared disease universe")
        if len(gene_ids) and ((gene_ids < 0).any() or (gene_ids >= n_genes).any()):
            raise ValueError("DG gene index is outside the declared gene universe")
        relation = torch.as_tensor(relation_text, dtype=torch.float32).detach().clone()
        if relation.ndim == 1:
            relation = relation[None, :]
        if relation.ndim != 2 or relation.shape[0] != 1 or relation.shape[1] < 1:
            raise ValueError("DG relation_text must be one fixed text feature vector")
        if not torch.isfinite(relation).all() or (relation.norm(dim=1) == 0).any():
            raise ValueError("DG relation_text must be finite and nonzero")
        positive_weights = torch.zeros(n_diseases * n_genes, dtype=torch.float32, device=edge_weights.device)
        positive_weights.scatter_reduce_(
            0, disease_ids * n_genes + gene_ids, edge_weights, reduce="amax", include_self=True,
        )
        positive_weights = positive_weights.reshape(n_diseases, n_genes)
        positive_mask = positive_weights > 0
        valid = positive_mask.any(1) & (~positive_mask).any(1)
        if not valid.any():
            raise ValueError("DG contrastive learning needs a disease with both a positive and an unobserved gene candidate")
        self.n_genes = n_genes
        self.n_diseases = n_diseases
        self.d = d
        self.temperature = float(temperature)
        self.register_buffer("relation_text", F.normalize(relation, dim=-1))
        self.register_buffer("positive_weights", positive_weights)
        self.register_buffer("positive_mask", positive_mask)
        self.register_buffer("valid_mask", valid)
        self.relation_projector = nn.Linear(relation.shape[1], d)
        self.query_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, joint_h):
        if joint_h.shape != (self.n_genes + self.n_diseases, self.d):
            raise ValueError("joint_h must contain G gene rows followed by D disease rows")
        if not torch.isfinite(joint_h).all():
            raise ValueError("joint_h must be finite")
        relation = self.relation_projector(self.relation_text).expand(self.n_diseases, -1)
        queries = self.query_mlp(torch.cat((joint_h[self.n_genes:], relation), dim=-1))
        # Keep the all-gene softmax in float32 even when the cell forward uses AMP.
        with torch.autocast(device_type=joint_h.device.type, enabled=False):
            cosine = F.normalize(queries.float(), dim=-1) @ F.normalize(joint_h[:self.n_genes].float(), dim=-1).T
            log_probability = F.log_softmax(cosine[self.valid_mask] / self.temperature, dim=-1)
            positive_weights = self.positive_weights[self.valid_mask].float()
            normalized_weights = positive_weights / positive_weights.sum(1, keepdim=True)
            per_disease_loss = -(log_probability * normalized_weights).sum(1)
            positive_mean = (cosine[self.valid_mask] * normalized_weights).sum(1).mean()
            negatives = ~self.positive_mask[self.valid_mask]
            negative_mean = ((cosine[self.valid_mask] * negatives).sum(1) / negatives.sum(1)).mean()
        return {
            "loss": per_disease_loss.mean(),
            "valid_diseases": int(self.valid_mask.sum().item()),
            "positive_mean_cosine": positive_mean.detach(),
            "negative_mean_cosine": negative_mean.detach(),
        }
