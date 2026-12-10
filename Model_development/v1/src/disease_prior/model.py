"""MAP-inspired external disease–gene prior and an expression-only E2 classifier.

E1 sees only fixed external text features and curated graph relationships. It
exports frozen gene vectors and disease prototypes. E2 never receives a target
diagnosis or chooses a diagnosis-conditioned input: it scores every class.
The Control prototype is learned from training supervision rather than invented
from a list of supposedly normal genes.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .objectives import multi_positive_contrastive_loss, symmetric_attribute_loss


def _features(values, name):
    values = torch.as_tensor(values, dtype=torch.float32).detach().clone()
    if values.ndim != 2 or min(values.shape) < 1 or not torch.isfinite(values).all():
        raise ValueError(f'{name} must be finite [nodes, features]')
    if (values.norm(dim=1) == 0).any():
        raise ValueError(f'{name} requires nonzero feature rows')
    return values


def _edges(edge_index, edge_weight, source_nodes, target_nodes, *, undirected=False):
    pairs = torch.as_tensor(edge_index)
    if pairs.ndim != 2 or pairs.shape[0] != 2 or pairs.dtype.is_floating_point:
        raise ValueError('integer edge_index with shape [2, edges] required')
    pairs = pairs.long()
    weights = (torch.ones(pairs.shape[1], device=pairs.device) if edge_weight is None else
               torch.as_tensor(edge_weight, dtype=torch.float32, device=pairs.device))
    if weights.shape != (pairs.shape[1],) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('edge weights must be finite positive values')
    if pairs.numel() and ((pairs < 0).any() or pairs[0].max() >= source_nodes or pairs[1].max() >= target_nodes):
        raise ValueError('edge endpoint outside the declared node universe')
    if undirected:
        if source_nodes != target_nodes or (pairs[0] == pairs[1]).any():
            raise ValueError('GG graph requires distinct nodes without source self edges')
        pairs = pairs.sort(dim=0).values
    keys = pairs[0] * target_nodes + pairs[1]
    unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    merged = torch.zeros(len(unique), dtype=weights.dtype, device=weights.device)
    if len(unique):
        merged.scatter_reduce_(0, inverse, weights, reduce='amax', include_self=True)
    return torch.stack((unique // target_nodes, unique % target_nodes)), merged


def _adjacency(pairs, weights, nodes, *, self_loops):
    indices = torch.cat((pairs, pairs.flip(0)), dim=1)
    values = torch.cat((weights, weights))
    if self_loops:
        node = torch.arange(nodes, device=pairs.device)
        indices = torch.cat((indices, torch.stack((node, node))), dim=1)
        values = torch.cat((values, weights.new_ones(nodes)))
    degree = weights.new_zeros(nodes)
    if len(values):
        degree.index_add_(0, indices[0], values)
        inv = degree.clamp_min(1e-12).rsqrt()
        values = values * inv[indices[0]] * inv[indices[1]]
    return torch.sparse_coo_tensor(indices, values, (nodes, nodes), device=pairs.device).coalesce()


class TypedGeneDiseaseEncoder(nn.Module):
    """Separate GG and DG message channels with shared parameters across arms.

    DG messages are computationally bidirectional; the association is not
    asserted to be a directed causal effect. Only GG supplies self loops.
    """
    def __init__(self, text_dim, hidden_dim=128, layers=2, dropout=.1):
        super().__init__()
        if min(text_dim, hidden_dim, layers) < 1:
            raise ValueError('encoder dimensions and layer count must be positive')
        self.output_dim = hidden_dim
        self.project = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gg_messages = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.dg_messages = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_features, gg_adjacency, dg_adjacency):
        h = self.project(text_features.detach())
        for gg, dg, norm in zip(self.gg_messages, self.dg_messages, self.norms):
            update = gg(torch.sparse.mm(gg_adjacency, h)) + dg(torch.sparse.mm(dg_adjacency, h))
            h = norm(h + self.dropout(F.gelu(update)))
        return h


class DiseaseGenePriorPretrainer(nn.Module):
    """External-knowledge-only E1; gene rows first, disease rows second.

    ``dg_edge_index`` uses local typed indices: row 0 indexes diseases, row 1
    indexes genes. ``relation_features`` rows are GG then DG association text.
    Every canonical gene is retained, including isolated genes.
    """
    def __init__(self, gene_features, disease_features, gg_edge_index, gg_edge_weight=None,
                 dg_edge_index=None, dg_edge_weight=None, relation_features=None, *,
                 hidden_dim=128, layers=2, dropout=.1):
        super().__init__()
        genes = _features(gene_features, 'gene_features')
        diseases = _features(disease_features, 'disease_features')
        if genes.shape[1] != diseases.shape[1]:
            raise ValueError('gene and disease text feature widths must agree')
        self.num_genes, self.num_diseases = len(genes), len(diseases)
        self.output_dim = hidden_dim
        self.text_dim = int(genes.shape[1])
        self.architecture = {'hidden_dim': hidden_dim, 'layers': layers, 'dropout': dropout}
        self.register_buffer('text_features', torch.cat((genes, diseases)))
        gg, gg_weight = _edges(gg_edge_index, gg_edge_weight, len(genes), len(genes), undirected=True)
        if dg_edge_index is None:
            dg_edge_index = torch.empty((2, 0), dtype=torch.long)
        dg, dg_weight = _edges(dg_edge_index, dg_edge_weight, len(diseases), len(genes))
        self.register_buffer('gg_edge_index', gg)
        self.register_buffer('gg_edge_weight', gg_weight)
        self.register_buffer('dg_edge_index', dg)
        self.register_buffer('dg_edge_weight', dg_weight)
        nodes = len(genes) + len(diseases)
        combined_dg = torch.stack((dg[0] + len(genes), dg[1]))
        self.register_buffer('gg_adjacency', _adjacency(gg, gg_weight, nodes, self_loops=True))
        self.register_buffer('dg_adjacency', _adjacency(combined_dg, dg_weight, nodes, self_loops=False))
        # Full observed directed GG membership prevents known neighbours from
        # becoming false negatives when another edge is sampled in a batch.
        gg_directed = torch.cat((gg, gg.flip(0)), dim=1)
        self.register_buffer('gg_known_keys', torch.unique(gg_directed[0] * len(genes) + gg_directed[1], sorted=True))
        self.register_buffer('dg_known_keys', dg[0] * len(genes) + dg[1])
        if relation_features is None:
            raise ValueError('two externally encoded relation text feature rows are required')
        relations = _features(relation_features, 'relation_features')
        if relations.shape != (2, self.text_dim):
            raise ValueError('relation_features must be [2, text_dim]: GG then DG')
        self.register_buffer('relation_features', relations)
        self.encoder = TypedGeneDiseaseEncoder(self.text_dim, hidden_dim, layers, dropout)
        self.attribute_projector = nn.Linear(self.text_dim, hidden_dim)
        self.description_decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, self.text_dim))
        self.relation_projector = nn.Linear(self.text_dim, hidden_dim)
        self.relation_conditioner = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))

    def forward(self):
        return self.encoder(self.text_features, self.gg_adjacency, self.dg_adjacency)

    @staticmethod
    def _draw(total, count, generator, device):
        return torch.randperm(total, generator=generator, device='cpu')[:min(total, count)].to(device)

    def _relation_loss(self, h, relation_index, sample_size, generator, temperature):
        pairs = self.gg_edge_index if relation_index == 0 else self.dg_edge_index
        weights = self.gg_edge_weight if relation_index == 0 else self.dg_edge_weight
        if not pairs.shape[1]:
            return {'loss': h.sum() * 0., 'valid_anchors': 0}
        indices = self._draw(pairs.shape[1], sample_size, generator, h.device)
        source, target = pairs[:, indices].clone()
        selected_weights = weights[indices]
        if relation_index == 0:
            flip = torch.randint(2, (len(source),), generator=generator, device='cpu').bool().to(h.device)
            source, target = torch.where(flip, target, source), torch.where(flip, source, target)
            known = self.gg_known_keys
            query_nodes = source
        else:
            known = self.dg_known_keys
            query_nodes = source + self.num_genes
        candidates = target.unique(sorted=True)
        keys = source[:, None] * self.num_genes + candidates[None, :]
        location = torch.searchsorted(known, keys)
        positives = (location < len(known)) & (known[location.clamp_max(len(known) - 1)] == keys)
        relation = self.relation_projector(self.relation_features[relation_index]).expand(len(source), -1)
        queries = self.relation_conditioner(torch.cat((h[query_nodes], relation), dim=1))
        eligible = source[:, None] != candidates[None, :] if relation_index == 0 else None
        return multi_positive_contrastive_loss(queries, h[candidates], positives,
            temperature=temperature, row_weights=selected_weights, candidates=eligible)

    def pretraining_loss(self, *, generator=None, attribute_sample_size=256,
                         relation_sample_size=128, temperature=.1, feature_weight=1.,
                         attribute_weight=.1, relation_weight=1.):
        if min(attribute_sample_size, relation_sample_size) < 2:
            raise ValueError('contrastive sampling sizes must be at least two')
        if not all(math.isfinite(v) and v > 0 for v in (feature_weight, attribute_weight, relation_weight)):
            raise ValueError('all E1 objective weights must be finite and positive')
        # Consume the same master RNG budget in every arm, including empty DG.
        # Conditional DG sampling must not shift later GG/attribute draws.
        seeds = torch.randint(0, 2**63 - 1, (3,), generator=generator, device='cpu')
        attribute_rng, gg_rng, dg_rng = [torch.Generator(device='cpu').manual_seed(int(seed)) for seed in seeds]
        h = self()
        # Always include disease descriptions in the attribute objective.
        selected_genes = self._draw(self.num_genes, max(1, attribute_sample_size - self.num_diseases), attribute_rng, h.device)
        disease_rows = torch.arange(self.num_genes, len(h), device=h.device)
        selected = torch.cat((selected_genes, disease_rows))
        attribute = symmetric_attribute_loss(h[selected], self.attribute_projector(self.text_features[selected]), temperature=temperature)
        recovered = self.description_decoder(h)
        feature = (1 - F.cosine_similarity(recovered, self.text_features, dim=1)).mean()
        gg = self._relation_loss(h, 0, relation_sample_size, gg_rng, temperature)
        dg = self._relation_loss(h, 1, relation_sample_size, dg_rng, temperature)
        relational = gg['loss'] + dg['loss']
        return {'loss': feature_weight * feature + attribute_weight * attribute['loss'] + relation_weight * relational,
                'feature_loss': feature, 'description_loss': feature,
                'attribute_loss': attribute['loss'], 'relation_loss': relational,
                'gg_relation_loss': gg['loss'], 'dg_relation_loss': dg['loss'],
                'attribute_valid_anchors': attribute['valid_anchors'],
                'gg_valid_anchors': gg['valid_anchors'], 'dg_valid_anchors': dg['valid_anchors']}

    def export_frozen_prior(self):
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                h = self()
                return FrozenDiseaseGenePrior(h[:self.num_genes], h[self.num_genes:])
        finally:
            self.train(was_training)


class FrozenDiseaseGenePrior(nn.Module):
    def __init__(self, gene_embeddings, disease_embeddings):
        super().__init__()
        genes = _features(gene_embeddings, 'gene_embeddings')
        diseases = _features(disease_embeddings, 'disease_embeddings')
        if genes.shape[1] != diseases.shape[1]:
            raise ValueError('gene and disease prior dimensions must agree')
        self.register_buffer('gene_embeddings', genes)
        self.register_buffer('disease_embeddings', diseases)
        self.output_dim = int(genes.shape[1])
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self):
        return self.gene_embeddings


def expression_weighted_readout(counts, gene_embeddings, library_sizes=None):
    if counts.ndim != 2 or counts.shape[1] != len(gene_embeddings):
        raise ValueError('counts must be [cells, canonical genes]')
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('counts must be finite and nonnegative')
    selected_totals = counts.sum(1)
    if (selected_totals <= 0).any():
        raise ValueError('every cell needs positive counts')
    totals = selected_totals if library_sizes is None else torch.as_tensor(library_sizes, dtype=counts.dtype, device=counts.device)
    if totals.shape != selected_totals.shape or not torch.isfinite(totals).all() or (totals + 1e-4 < selected_totals).any():
        raise ValueError('full library totals must cover the selected genes')
    weights = torch.log1p(counts * (10000. / totals).unsqueeze(1))
    return weights / weights.sum(1, keepdim=True) @ gene_embeddings


class DiseasePrototypeHead(nn.Module):
    """All-candidate classifier; only Control has a free class-specific vector."""
    def __init__(self, disease_embeddings, disease_dim, initial_temperature=.1):
        super().__init__()
        if not math.isfinite(initial_temperature) or initial_temperature <= 0:
            raise ValueError('initial temperature must be finite and positive')
        values = _features(disease_embeddings, 'disease_embeddings')
        self.register_buffer('disease_embeddings', values)
        self.prototype_projection = nn.Linear(values.shape[1], disease_dim, bias=False)
        nn.init.eye_(self.prototype_projection.weight)
        self.control_prototype = nn.Parameter(torch.randn(disease_dim) / math.sqrt(disease_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1. / initial_temperature)))

    def prototypes(self):
        disease = self.prototype_projection(self.disease_embeddings.detach())
        return F.normalize(torch.cat((self.control_prototype[None, :], disease)), dim=-1)

    def forward(self, donor_embeddings):
        return self.logit_scale.clamp(max=math.log(100.)).exp() * (F.normalize(donor_embeddings, dim=-1) @ self.prototypes().T)


class DiseasePriorClassifier(nn.Module):
    """V0-compatible E2, scoring all diagnoses without a diagnosis input."""
    def __init__(self, gene_embeddings, disease_embeddings, train_mean, train_std, *,
                 num_classes=14, disease_dim=128, projection_dim=64, dropout=.1,
                 initial_temperature=.1):
        super().__init__()
        self.prior = FrozenDiseaseGenePrior(gene_embeddings, disease_embeddings)
        if num_classes != len(self.prior.disease_embeddings) + 1:
            raise ValueError('classes must be Control followed by every frozen disease prototype')
        self.num_classes, self.disease_dim = int(num_classes), int(disease_dim)
        self.disease_encoder = nn.Sequential(nn.Linear(self.prior.output_dim, disease_dim), nn.LayerNorm(disease_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(disease_dim, disease_dim), nn.LayerNorm(disease_dim))
        self.projection_head = nn.Sequential(nn.Linear(disease_dim, disease_dim), nn.GELU(), nn.Linear(disease_dim, projection_dim))
        self.diagnosis_decoder = DiseasePrototypeHead(self.prior.disease_embeddings, disease_dim, initial_temperature)
        mean = torch.as_tensor(train_mean, dtype=torch.float32).detach().clone()
        std = torch.as_tensor(train_std, dtype=torch.float32).detach().clone()
        if mean.shape != (self.prior.output_dim,) or std.shape != mean.shape:
            raise ValueError('scaling vectors must have the prior dimension')
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 1e-3).any():
            raise ValueError('train-only scaling must be finite with std >= 1e-3')
        self.register_buffer('train_mean', mean)
        self.register_buffer('train_std', std)
        self.architecture = {'num_classes': num_classes, 'disease_dim': disease_dim,
            'projection_dim': projection_dim, 'dropout': dropout, 'initial_temperature': initial_temperature}

    def forward_readout_cells(self, readouts):
        if readouts.ndim != 2 or readouts.shape[1] != self.prior.output_dim or not torch.isfinite(readouts).all():
            raise ValueError('readouts must be finite [cells, frozen_prior_dim]')
        raw = readouts.detach()
        return {'prior_cell_embedding': raw,
                'cell_embedding': self.disease_encoder((raw - self.train_mean) / self.train_std)}

    def forward_readout_bags(self, readouts, cell_mask=None):
        if readouts.ndim != 3 or readouts.shape[2] != self.prior.output_dim:
            raise ValueError('readout bags require [bags, cells, frozen_prior_dim]')
        b, s, d = readouts.shape
        mask = (torch.ones((b, s), dtype=torch.bool, device=readouts.device) if cell_mask is None else
                torch.as_tensor(cell_mask, dtype=torch.bool, device=readouts.device))
        if mask.shape != (b, s) or (~mask.any(1)).any():
            raise ValueError('every donor bag needs at least one valid cell')
        valid = mask.reshape(-1)
        cell = self.forward_readout_cells(readouts.reshape(-1, d)[valid])['cell_embedding']
        indices = valid.nonzero(as_tuple=True)[0]
        all_h = cell.new_zeros(b * s, self.disease_dim).index_copy(0, indices, cell).reshape(b, s, self.disease_dim)
        donor = all_h.sum(1) / mask.sum(1, keepdim=True)
        return {'cell_embeddings': all_h, 'donor_embedding': donor,
                'contrastive_embedding': F.normalize(self.projection_head(donor), dim=-1),
                'logits': self.diagnosis_decoder(donor)}

    def forward_cells(self, counts, library_sizes=None):
        return self.forward_readout_cells(expression_weighted_readout(counts, self.prior(), library_sizes))

    def forward_bags(self, counts, cell_mask=None, library_sizes=None):
        if counts.ndim != 3 or counts.shape[-1] != len(self.prior.gene_embeddings):
            raise ValueError('count bags require [bags, cells, canonical genes]')
        b, s, g = counts.shape
        mask = (torch.ones((b, s), dtype=torch.bool, device=counts.device) if cell_mask is None else
                torch.as_tensor(cell_mask, dtype=torch.bool, device=counts.device))
        if mask.shape != (b, s) or (~mask.any(1)).any():
            raise ValueError('every donor bag needs at least one valid cell')
        if library_sizes is not None and torch.as_tensor(library_sizes).shape != (b, s):
            raise ValueError('library_sizes requires [bags, cells]')
        valid = mask.reshape(-1)
        library = (None if library_sizes is None else
                   torch.as_tensor(library_sizes, device=counts.device).reshape(-1)[valid])
        values = expression_weighted_readout(counts.reshape(-1, g)[valid], self.prior(), library)
        all_readout = values.new_zeros(b * s, self.prior.output_dim).index_copy(0, valid.nonzero(as_tuple=True)[0], values)
        return self.forward_readout_bags(all_readout.reshape(b, s, -1), mask)

    def forward(self, counts, cell_mask=None, library_sizes=None):
        return self.forward_bags(counts, cell_mask, library_sizes)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        state = checkpoint['state_dict']
        model = cls(state['prior.gene_embeddings'], state['prior.disease_embeddings'],
                    state['train_mean'], state['train_std'], **checkpoint['architecture'])
        model.load_state_dict(state, strict=True)
        genes = checkpoint.get('gene_ids')
        if genes is not None:
            if len(genes) != len(model.prior.gene_embeddings) or len(set(genes)) != len(genes):
                raise ValueError('checkpoint gene IDs differ from the frozen prior')
            model.gene_ids = tuple(genes)
        return model
