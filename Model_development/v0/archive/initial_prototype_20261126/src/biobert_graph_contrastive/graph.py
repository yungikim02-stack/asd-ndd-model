"""Undirected curated graphs, hidden-edge training and sampled unobserved pairs."""
from dataclasses import dataclass
import math
import torch


def canonicalize_graph(edge_index, num_nodes, edge_weight=None):
    edges = torch.as_tensor(edge_index)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if edges.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("edge indices must be integers")
    edges = edges.long()
    if num_nodes < 2:
        raise ValueError("at least two gene nodes are required")
    if edges.numel() and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("edge refers to an unknown gene index")
    if edges.numel() and (edges[0] == edges[1]).any():
        raise ValueError("audit input self-relations separately; computational self loops are added internally")
    weights = torch.ones(edges.shape[1], dtype=torch.float32, device=edges.device) if edge_weight is None else torch.as_tensor(edge_weight, dtype=torch.float32, device=edges.device)
    if weights.shape != (edges.shape[1],) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("edge weights must be finite positive values with shape [E]")
    pairs = torch.sort(edges, dim=0).values
    keys = pairs[0] * num_nodes + pairs[1]
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    merged = torch.zeros(len(unique), dtype=weights.dtype, device=weights.device)
    if len(unique):
        merged.scatter_reduce_(0, inverse, weights, reduce="amax", include_self=True)
    return torch.stack((unique // num_nodes, unique % num_nodes)), merged


def normalized_adjacency(edge_index, num_nodes, edge_weight=None, *, dtype=torch.float32):
    """D^-1/2 (A+I) D^-1/2, without allocating a dense gene-by-gene array."""
    edges, weights = canonicalize_graph(edge_index, num_nodes, edge_weight)
    loops = torch.arange(num_nodes, device=edges.device)
    indices = torch.cat((edges, edges.flip(0), torch.stack((loops, loops))), dim=1)
    values = torch.cat((weights, weights, torch.ones(num_nodes, device=weights.device))).to(dtype)
    degree = torch.zeros(num_nodes, dtype=dtype, device=values.device)
    degree.index_add_(0, indices[0], values)
    values = values * degree.rsqrt()[indices[0]] * degree.rsqrt()[indices[1]]
    return torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes), device=values.device).coalesce()


@dataclass
class MaskedRelations:
    message_edges: torch.Tensor
    message_weights: torch.Tensor
    positive_edges: torch.Tensor


def mask_relation_edges(edge_index, num_nodes, edge_weight=None, fraction=.2, generator=None):
    edges, weights = canonicalize_graph(edge_index, num_nodes, edge_weight)
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("mask fraction must be strictly between zero and one")
    if edges.shape[1] < 2:
        raise ValueError("masked-relation pretraining requires at least two distinct relations")
    count = min(edges.shape[1] - 1, max(1, int(round(edges.shape[1] * fraction))))
    order = torch.randperm(edges.shape[1], generator=generator, device="cpu").to(edges.device)
    hidden, visible = order[:count], order[count:]
    # Pairs are canonical BEFORE masking; their reciprocal cannot remain visible.
    return MaskedRelations(edges[:, visible], weights[visible], edges[:, hidden])


def sample_unobserved_pairs(edge_index, num_nodes, count, generator=None):
    """Sample pairs absent from the reference graph, not proven biological negatives."""
    if count < 1:
        raise ValueError("at least one unobserved pair is required")
    original_device = torch.as_tensor(edge_index).device
    edges, _ = canonicalize_graph(torch.as_tensor(edge_index).cpu(), num_nodes)
    known = edges[0] * num_nodes + edges[1]
    if count > num_nodes * (num_nodes - 1) // 2 - len(known):
        raise ValueError("not enough unobserved pairs in this graph")
    selected = torch.empty(0, dtype=torch.long)
    for _ in range(200):
        pairs = torch.randint(num_nodes, (2, max(32, 6 * (count - len(selected)))), generator=generator)
        pairs = torch.sort(pairs, dim=0).values
        keys = torch.unique(pairs[0, pairs[0] != pairs[1]] * num_nodes + pairs[1, pairs[0] != pairs[1]])
        if len(known):
            positions = torch.searchsorted(known, keys)
            present = (positions < len(known)) & (known[positions.clamp_max(len(known)-1)] == keys)
            keys = keys[~present]
        selected = torch.unique(torch.cat((selected, keys)))
        if len(selected) >= count:
            # Avoid taking only low-index genes from the sorted key array.
            selected = selected[torch.randperm(len(selected), generator=generator)[:count]]
            return torch.stack((selected // num_nodes, selected % num_nodes)).to(original_device)
    raise RuntimeError("unobserved-pair sampling did not converge; use a smaller sample")
