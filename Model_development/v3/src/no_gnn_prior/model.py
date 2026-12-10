"""Exact v1 objectives and classifier, with only E1 message passing removed.

The original GG/DG edges remain registered and supervise the unchanged
relation contrastive losses. They no longer aggregate neighboring features.
This is a v1 architecture ablation, not a reproduction of MAP-KG.
"""
from __future__ import annotations

from pathlib import Path
import sys

from torch import nn

V1_SRC = Path(__file__).resolve().parents[3] / 'v1/src'
if str(V1_SRC) not in sys.path:
    sys.path.insert(0, str(V1_SRC))

from disease_prior.model import (
    DiseaseGenePriorPretrainer,
    DiseasePriorClassifier,
    FrozenDiseaseGenePrior,
)


class ProjectionOnlyGeneDiseaseEncoder(nn.Module):
    """Retain v1's initialized Linear → LayerNorm → GELU projection only."""

    def __init__(self, project, output_dim):
        super().__init__()
        self.project = project
        self.output_dim = int(output_dim)

    def forward(self, text_features, gg_adjacency=None, dg_adjacency=None):
        # Keep the parent forward API while deliberately ignoring adjacency.
        return self.project(text_features.detach())


class NoGNNPriorPretrainer(DiseaseGenePriorPretrainer):
    """Initialize v1 verbatim, then discard its GG/DG message-passing layers.

    Constructing the whole parent before replacing its encoder preserves every
    retained initial tensor and the post-construction RNG state at a given seed.
    Parent loss, edge sampling, text reconstruction and export methods are used
    without overriding them. ``layers`` names the reference layers initialized
    and then removed, while ``architecture`` records zero active GNN layers.
    """

    def __init__(self, gene_features, disease_features, gg_edge_index, gg_edge_weight=None,
                 dg_edge_index=None, dg_edge_weight=None, relation_features=None, *,
                 hidden_dim=128, layers=2, dropout=.1):
        super().__init__(gene_features, disease_features, gg_edge_index, gg_edge_weight,
                         dg_edge_index, dg_edge_weight, relation_features,
                         hidden_dim=hidden_dim, layers=layers, dropout=dropout)
        project = self.encoder.project
        self.encoder = ProjectionOnlyGeneDiseaseEncoder(project, hidden_dim)
        self.message_passing_layers = 0
        self.removed_message_passing_layers = int(layers)
        self.architecture = {'hidden_dim': hidden_dim, 'dropout': dropout,
                             'message_passing_layers': 0,
                             'reference_first_encoder_layers': int(layers)}


__all__ = ['NoGNNPriorPretrainer', 'ProjectionOnlyGeneDiseaseEncoder',
           'DiseasePriorClassifier', 'FrozenDiseaseGenePrior']
