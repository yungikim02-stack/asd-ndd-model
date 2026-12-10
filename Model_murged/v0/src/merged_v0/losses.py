"""Numerically stable structural and donor-level objectives for merged v0."""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def masked_reconstruction_loss(recon: Tensor, x: Tensor, mask: Tensor) -> Tensor:
    """Mean squared error only at masked genes; an empty mask has zero loss."""
    if recon.shape != x.shape or mask.shape != x.shape or mask.dtype != torch.bool:
        raise ValueError("recon, x, and boolean mask must have the same shape")
    if not bool(mask.any()):
        return recon.float().sum() * 0.
    return F.mse_loss(recon[mask].float(), x[mask].float())


def balanced_cross_entropy(logits: Tensor, labels: Tensor) -> Tensor:
    """Bag-mean CE; donor/class balancing is supplied by the bag sampler.

    No additional inverse-cell-frequency weights are applied here.  A second
    weighting would change the already-balanced sampling objective.
    """
    if logits.ndim != 2 or labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError("logits must be [bags, classes] and labels [bags]")
    if len(labels) == 0:
        return logits.float().sum() * 0.
    return F.cross_entropy(logits.float(), labels.long())


def donor_supervised_contrastive(embeddings: Tensor, diagnosis: Tensor,
                                 donor: Tensor, celltype: Tensor, region: Tensor,
                                 temp: float = .1) -> Tensor:
    """SupCon within type/region, with all same-donor comparisons excluded.

    Positives are a different donor with the same diagnosis, cell type, and
    region.  Negatives have another diagnosis but the same type and region.
    Rows without positives do not contribute.  Computing log-softmax only on
    usable rows avoids all-masked-row NaNs and their backward gradients.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be [bags, dimensions]")
    if not math.isfinite(temp) or temp <= 0:
        raise ValueError("temp must be finite and positive")
    labels = []
    for name, value in (("diagnosis", diagnosis), ("donor", donor),
                        ("celltype", celltype), ("region", region)):
        value = torch.as_tensor(value, device=embeddings.device)
        if value.ndim != 1 or len(value) != len(embeddings):
            raise ValueError(f"{name} must have one identifier per bag")
        labels.append(value)
    dx, dn, ct, rg = labels
    candidate = ((dn[:, None] != dn[None, :]) &
                 (ct[:, None] == ct[None, :]) &
                 (rg[:, None] == rg[None, :]))
    positive = candidate & (dx[:, None] == dx[None, :])
    n_positive = positive.sum(dim=1)
    usable = n_positive > 0
    if not bool(usable.any()):
        return embeddings.float().sum() * 0.
    z = F.normalize(embeddings.float(), dim=-1)
    scores = (z[usable] @ z.T) / temp
    scores = scores.masked_fill(~candidate[usable], float("-inf"))
    log_probability = scores - torch.logsumexp(scores, dim=1, keepdim=True)
    positives = torch.where(positive[usable], log_probability, torch.zeros_like(log_probability))
    return -(positives.sum(dim=1) / n_positive[usable]).mean()
