"""V2 objectives: every contrastive anchor explicitly represents a disease.

E1 aligns disease nodes with their text and associated genes. E2 aligns a
donor's projected CELL representation with the actual diagnosis prototypes.
Prototype NCE is the standard cross entropy of cosine similarity logits; its
projection/anchors differ from the clinical classification head.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def multi_positive_contrastive_loss(queries, keys, positives, *, temperature=.1,
                                    row_weights=None, candidates=None):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if queries.ndim != 2 or keys.ndim != 2 or queries.shape[1] != keys.shape[1]:
        raise ValueError('queries and keys require shared feature dimensions')
    if not torch.isfinite(queries).all() or not torch.isfinite(keys).all():
        raise ValueError('contrastive views must be finite')
    positive = torch.as_tensor(positives, dtype=torch.bool, device=queries.device)
    candidate = torch.ones_like(positive) if candidates is None else torch.as_tensor(candidates, dtype=torch.bool, device=queries.device)
    if positive.shape != (len(queries), len(keys)) or candidate.shape != positive.shape or (positive & ~candidate).any():
        raise ValueError('known positives must be valid query/key candidates')
    weights = queries.new_ones(len(queries)) if row_weights is None else torch.as_tensor(row_weights, dtype=queries.dtype, device=queries.device)
    if weights.shape != (len(queries),) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('anchor weights must be finite positive values')
    valid = positive.any(1) & (candidate & ~positive).any(1)
    if not valid.any():
        return {'loss': (queries.sum() + keys.sum()) * 0., 'valid_anchors': 0}
    logits = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T / temperature
    logp = F.log_softmax(logits[valid].masked_fill(~candidate[valid], float('-inf')), dim=-1)
    mask = positive[valid]
    losses = -logp.masked_fill(~mask, 0.).sum(1) / mask.sum(1)
    weights = weights[valid]
    return {'loss': (weights * losses).sum() / weights.sum(), 'valid_anchors': int(valid.sum().item())}


def disease_attribute_alignment(graph_diseases, projected_disease_text, *, temperature=.1):
    """Only disease rows participate; genes never become attribute CL anchors."""
    if graph_diseases.shape != projected_disease_text.shape or graph_diseases.ndim != 2 or len(graph_diseases) < 2:
        raise ValueError('at least two matched disease/text rows are required')
    eye = torch.eye(len(graph_diseases), dtype=torch.bool, device=graph_diseases.device)
    first = multi_positive_contrastive_loss(graph_diseases, projected_disease_text, eye, temperature=temperature)
    second = multi_positive_contrastive_loss(projected_disease_text, graph_diseases, eye, temperature=temperature)
    return {'loss': .5 * (first['loss'] + second['loss']), 'valid_anchors': first['valid_anchors']}


def disease_prototype_nce_from_logits(logits, labels):
    """Class-balanced diagnosis-prototype NCE, separate from clinical CE logits."""
    if logits.ndim != 2 or logits.shape[1] < 2 or not torch.isfinite(logits).all():
        raise ValueError('finite all-diagnosis prototype logits are required')
    labels = torch.as_tensor(labels, device=logits.device)
    if (labels.ndim != 1 or len(labels) != len(logits) or len(labels) == 0
            or not torch.isfinite(labels).all() or not (labels == labels.long()).all()
            or (labels < 0).any() or (labels >= logits.shape[1]).any()):
        raise ValueError('one valid diagnosis target is required per donor bag')
    labels = labels.long()
    values = F.cross_entropy(logits, labels, reduction='none')
    loss = torch.stack([values[labels == label].mean() for label in labels.unique()]).mean()
    return {'loss': loss, 'valid_anchors': len(labels), 'disease_anchors_used': len(labels),
            'disease_candidates': logits.shape[1],
            'positive_definition': 'actual training diagnosis prototype',
            'negative_definition': 'the other declared diagnosis prototypes'}


def joint_disease_objective(outputs, labels, *, contrastive_weight=.1):
    if not math.isfinite(contrastive_weight) or contrastive_weight <= 0:
        raise ValueError('mandatory disease contrastive weight must be positive')
    logits = outputs['logits']
    targets = torch.as_tensor(labels, dtype=torch.long, device=logits.device)
    if logits.ndim != 2 or not torch.isfinite(logits).all():
        raise ValueError('finite clinical logits required')
    cl = disease_prototype_nce_from_logits(outputs['disease_nce_logits'], labels)
    values = F.cross_entropy(logits, targets, reduction='none')
    ce = torch.stack([values[targets == label].mean() for label in targets.unique()]).mean()
    return {'loss': ce + contrastive_weight * cl['loss'], 'classification_loss': ce,
            'contrastive_loss': cl['loss'], 'valid_contrastive_anchors': cl['valid_anchors']}
