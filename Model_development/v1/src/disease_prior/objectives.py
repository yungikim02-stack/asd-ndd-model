"""Contrastive objectives for externally supplied knowledge, without patient labels.

Unobserved graph pairs used as contrastive candidates are not experimentally
confirmed biological negatives. Patient diagnosis supervision belongs to E2.
"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def multi_positive_contrastive_loss(queries, keys, positives, *, temperature=.1,
                                    row_weights=None, candidates=None):
    """Mean positive log probability; all supplied known positives are retained.

    An anchor needs both a positive and an unobserved candidate. Anchors for
    which every candidate is positive contribute no ranking information and
    are omitted. This avoids calling another known linked gene a negative.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if queries.ndim != 2 or keys.ndim != 2 or queries.shape[1] != keys.shape[1]:
        raise ValueError('queries and keys require a shared feature dimension')
    if not torch.isfinite(queries).all() or not torch.isfinite(keys).all():
        raise ValueError('contrastive features must be finite')
    positive = torch.as_tensor(positives, dtype=torch.bool, device=queries.device)
    if positive.shape != (len(queries), len(keys)):
        raise ValueError('positive mask does not match query/key rows')
    candidate = (torch.ones_like(positive) if candidates is None else
                 torch.as_tensor(candidates, dtype=torch.bool, device=queries.device))
    if candidate.shape != positive.shape or (positive & ~candidate).any():
        raise ValueError('every positive must be an eligible candidate')
    if row_weights is not None:
        weights = torch.as_tensor(row_weights, dtype=queries.dtype, device=queries.device)
        if weights.shape != (len(queries),) or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('row weights must be finite and positive')
    else:
        weights = queries.new_ones(len(queries))
    valid = positive.any(1) & (candidate & ~positive).any(1)
    if not valid.any():
        return {'loss': (queries.sum() + keys.sum()) * 0., 'valid_anchors': 0}
    logits = F.normalize(queries, dim=-1) @ F.normalize(keys, dim=-1).T / temperature
    log_probability = F.log_softmax(logits[valid].masked_fill(~candidate[valid], float('-inf')), dim=-1)
    mask = positive[valid]
    losses = -log_probability.masked_fill(~mask, 0.).sum(1) / mask.sum(1)
    selected = weights[valid]
    return {'loss': (losses * selected).sum() / selected.sum(),
            'valid_anchors': int(valid.sum().item())}


def symmetric_attribute_loss(graph_embeddings, text_embeddings, *, temperature=.1):
    """Align a node's GNN view and fixed-input-text view, not name vs definition."""
    if graph_embeddings.shape != text_embeddings.shape or graph_embeddings.ndim != 2:
        raise ValueError('attribute views must have equal [nodes, features] shapes')
    eye = torch.eye(len(graph_embeddings), dtype=torch.bool, device=graph_embeddings.device)
    first = multi_positive_contrastive_loss(graph_embeddings, text_embeddings, eye,
                                           temperature=temperature)
    second = multi_positive_contrastive_loss(text_embeddings, graph_embeddings, eye,
                                            temperature=temperature)
    return {'loss': .5 * (first['loss'] + second['loss']),
            'valid_anchors': first['valid_anchors']}
