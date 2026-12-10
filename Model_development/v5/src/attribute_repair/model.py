"""V3 E1 repaired to align actual names and additional external attributes.

The node universe, primary projection, GG/DG relation objective and E2 class are
retained. Canonical exported vectors use the NAME path. Only explicitly valid
external attributes enter name–attribute positives; no unavailable-description
placeholder or repeated name is admitted as an additional attribute. This
changes several E1 design choices together and is not a one-factor ablation.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn

V3_SRC = Path(__file__).resolve().parents[3] / 'v3/src'
if str(V3_SRC) not in sys.path:
    sys.path.insert(0, str(V3_SRC))

from no_gnn_prior.model import NoGNNPriorPretrainer, DiseasePriorClassifier, FrozenDiseaseGenePrior
from disease_prior.objectives import symmetric_attribute_loss


class AttributeRepairPriorPretrainer(NoGNNPriorPretrainer):
    """Shared 768→128 name/attribute projection; unchanged relational CL.

    Invalid attribute rows must be zero and are never sampled. Names may be
    identifier fallbacks to retain the complete RNA universe, but that does not
    make them eligible for attribute contrastive supervision. Relation-only
    nodes remain usable by the inherited GG/DG loss.
    """

    def __init__(self, gene_name_features, disease_name_features, gg_edge_index,
                 gg_edge_weight=None, dg_edge_index=None, dg_edge_weight=None,
                 relation_features=None, *, gene_attribute_features,
                 disease_attribute_features, gene_attribute_mask,
                 disease_attribute_mask, hidden_dim=128, layers=2, dropout=.1):
        # Preserve V3's primary projector initialization and the retained E2 API.
        super().__init__(gene_name_features, disease_name_features, gg_edge_index,
                         gg_edge_weight, dg_edge_index, dg_edge_weight,
                         relation_features, hidden_dim=hidden_dim, layers=layers,
                         dropout=dropout)
        del self.attribute_projector
        del self.description_decoder
        attributes = []
        masks = []
        for values, mask_values, count, label in (
            (gene_attribute_features, gene_attribute_mask, self.num_genes, 'gene'),
            (disease_attribute_features, disease_attribute_mask, self.num_diseases, 'disease'),
        ):
            values = torch.as_tensor(values, dtype=torch.float32).detach().clone()
            mask = torch.as_tensor(mask_values, dtype=torch.bool).detach().clone()
            if values.shape != (count, self.text_dim) or mask.shape != (count,):
                raise ValueError(f'{label} attribute features/mask differ from canonical node order')
            if not torch.isfinite(values).all():
                raise ValueError(f'{label} attribute features must be finite')
            if mask.any() and (values[mask].norm(dim=1) == 0).any():
                raise ValueError(f'{label} real attributes must have nonzero features')
            if (~mask).any() and torch.count_nonzero(values[~mask]):
                raise ValueError(f'{label} unavailable attribute rows must be explicit zeros')
            attributes.append(values)
            masks.append(mask)
        self.register_buffer('attribute_features', torch.cat(attributes))
        self.register_buffer('attribute_mask', torch.cat(masks))
        self.register_buffer('eligible_gene_attribute_nodes', masks[0].nonzero(as_tuple=True)[0])
        self.register_buffer('eligible_disease_attribute_nodes',
                             masks[1].nonzero(as_tuple=True)[0] + self.num_genes)
        self.architecture.update(canonical_representation='name_path',
                                 real_name_attribute_alignment=True,
                                 unavailable_attribute_rows_excluded=True,
                                 description_reconstruction=False)

    def sample_attribute_nodes(self, sample_size, generator=None):
        """Sample genuine gene attributes and include every valid disease."""
        if isinstance(sample_size, bool) or int(sample_size) < 2:
            raise ValueError('attribute sample size must be at least two')
        disease = self.eligible_disease_attribute_nodes
        eligible = self.eligible_gene_attribute_nodes
        count = max(0, int(sample_size) - len(disease))
        chosen = self._draw(len(eligible), count, generator, eligible.device)
        return torch.cat((eligible[chosen], disease))

    def pretraining_loss(self, *, generator=None, attribute_sample_size=256,
                         relation_sample_size=128, temperature=.1,
                         feature_weight=0., attribute_weight=.1,
                         relation_weight=1.):
        if relation_sample_size < 2 or attribute_sample_size < 2:
            raise ValueError('contrastive sampling sizes must be at least two')
        if feature_weight != 0:
            raise ValueError('v5 removes text reconstruction; feature_weight must be zero')
        if not all(math.isfinite(v) and v > 0 for v in
                   (temperature, attribute_weight, relation_weight)):
            raise ValueError('temperature and active objective weights must be positive')
        # Keep the three independent sampler RNG streams used by V3. Attribute
        # eligibility changes must not perturb relation-edge draws.
        seeds = torch.randint(0, 2**63 - 1, (3,), generator=generator, device='cpu')
        attribute_rng, gg_rng, dg_rng = [torch.Generator(device='cpu').manual_seed(int(v)) for v in seeds]
        h = self()
        selected = self.sample_attribute_nodes(attribute_sample_size, attribute_rng)
        if len(selected) >= 2:
            if not self.attribute_mask[selected].all():
                raise AssertionError('unavailable attribute entered a positive pair')
            attribute_view = self.encoder.project(self.attribute_features[selected].detach())
            attribute = symmetric_attribute_loss(h[selected], attribute_view,
                                                 temperature=temperature)
        else:
            attribute = {'loss': h.sum() * 0., 'valid_anchors': 0}
        gg = self._relation_loss(h, 0, relation_sample_size, gg_rng, temperature)
        dg = self._relation_loss(h, 1, relation_sample_size, dg_rng, temperature)
        zero = h.sum() * 0.
        relational = gg['loss'] + dg['loss']
        return {'loss': attribute_weight * attribute['loss'] + relation_weight * relational,
                'feature_loss': zero, 'description_loss': zero,
                'attribute_loss': attribute['loss'], 'relation_loss': relational,
                'gg_relation_loss': gg['loss'], 'dg_relation_loss': dg['loss'],
                'attribute_valid_anchors': attribute['valid_anchors'],
                'attribute_gene_nodes': int((selected < self.num_genes).sum()),
                'attribute_disease_nodes': int((selected >= self.num_genes).sum()),
                'attribute_unavailable_nodes': 0,
                'gg_valid_anchors': gg['valid_anchors'],
                'dg_valid_anchors': dg['valid_anchors']}


__all__ = ['AttributeRepairPriorPretrainer', 'DiseasePriorClassifier', 'FrozenDiseaseGenePrior']
