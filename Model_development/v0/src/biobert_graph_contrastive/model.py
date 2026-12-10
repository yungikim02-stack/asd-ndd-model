"""Two encoders with an explicitly frozen text/graph prior during disease training."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .graph import canonicalize_graph, normalized_adjacency, mask_relation_edges, sample_unobserved_pairs


class GeneGraphEncoder(nn.Module):
    def __init__(self, text_dim, hidden_dim=128, layers=2, dropout=.1):
        super().__init__()
        if min(text_dim, hidden_dim, layers) < 1:
            raise ValueError("encoder dimensions and layers must be positive")
        self.output_dim = hidden_dim
        self.project = nn.Sequential(nn.Linear(text_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.messages = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_features, edge_index, edge_weight=None):
        if text_features.ndim != 2 or not torch.isfinite(text_features).all():
            raise ValueError("text features must be a finite [genes, text_dim] matrix")
        adjacency = normalized_adjacency(edge_index, len(text_features), edge_weight, dtype=text_features.dtype)
        h = self.project(text_features.detach())
        for message, norm in zip(self.messages, self.norms):
            update = message(torch.sparse.mm(adjacency, h))
            h = norm(h + self.dropout(F.gelu(update)))
        return h


class GenePriorPretrainer(nn.Module):
    def __init__(self, text_features, edge_index, edge_weight=None, hidden_dim=128, layers=2, dropout=.1):
        super().__init__()
        features = torch.as_tensor(text_features, dtype=torch.float32).detach().clone()
        if features.ndim != 2 or not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
            raise ValueError("each gene requires a finite nonzero BioBERT feature vector")
        edges, weights = canonicalize_graph(edge_index, len(features), edge_weight)
        self.register_buffer("text_features", features)
        self.register_buffer("edge_index", edges)
        self.register_buffer("edge_weight", weights.detach().clone())
        self.encoder = GeneGraphEncoder(features.shape[1], hidden_dim, layers, dropout)
        self.relation_decoder = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.description_decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, features.shape[1]))

    def score_relations(self, h, pairs):
        a, b = h[pairs[0]], h[pairs[1]]
        return self.relation_decoder(torch.cat((a*b, (a-b).abs()), dim=-1)).squeeze(-1)

    def pretraining_loss(self, mask_fraction=.2, negative_ratio=1., relation_weight=1., description_weight=1., generator=None):
        if not math.isfinite(negative_ratio) or negative_ratio <= 0:
            raise ValueError("negative ratio must be positive")
        if not all(math.isfinite(v) and v > 0 for v in (relation_weight,description_weight)):
            raise ValueError("both user-selected pretraining losses must have positive weights")
        masked = mask_relation_edges(self.edge_index, len(self.text_features), self.edge_weight, mask_fraction, generator)
        negatives = sample_unobserved_pairs(self.edge_index, len(self.text_features), max(1, int(math.ceil(masked.positive_edges.shape[1]*negative_ratio))), generator)
        h = self.encoder(self.text_features, masked.message_edges, masked.message_weights)
        positive_logits = self.score_relations(h, masked.positive_edges)
        negative_logits = self.score_relations(h, negatives)
        relation_loss = .5*(F.binary_cross_entropy_with_logits(positive_logits, torch.ones_like(positive_logits)) + F.binary_cross_entropy_with_logits(negative_logits, torch.zeros_like(negative_logits)))
        recovered = self.description_decoder(h)
        description_loss = (1-F.cosine_similarity(recovered, self.text_features, dim=1)).mean()
        return {"loss":relation_weight*relation_loss + description_weight*description_loss,
                "relation_loss":relation_loss, "description_loss":description_loss,
                "message_edges":masked.message_edges, "positive_edges":masked.positive_edges,
                "unobserved_pairs":negatives}

    def export_frozen_prior(self):
        return FrozenGenePrior(copy.deepcopy(self.encoder), self.text_features, self.edge_index, self.edge_weight)


class FrozenGenePrior(nn.Module):
    """Snapshot of the FIRST encoder; disease gradients never update this module."""
    def __init__(self, encoder, text_features, edge_index, edge_weight=None):
        super().__init__()
        self.encoder = encoder
        for p in self.encoder.parameters():
            p.requires_grad_(False)
            p.grad = None
        self.encoder.eval()
        self.register_buffer("text_features", text_features.detach().clone())
        edges, weights = canonicalize_graph(edge_index, len(text_features), edge_weight)
        self.register_buffer("edge_index", edges)
        self.register_buffer("edge_weight", weights.detach().clone())
        with torch.no_grad():
            h = self.encoder(self.text_features, edges, weights)
        self.register_buffer("gene_embeddings", h.detach().clone())
        self.output_dim = encoder.output_dim
        self.train(False)

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self):
        return self.gene_embeddings


def expression_weighted_readout(counts, gene_embeddings, library_sizes=None):
    """Per-cell logCP10K weighted mean of fixed gene vectors. No label input."""
    if counts.ndim != 2 or counts.shape[1] != len(gene_embeddings):
        raise ValueError("counts must be [cells, genes] in the exact cached gene order")
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("counts must be finite nonnegative raw counts")
    selected_totals = counts.sum(dim=1)
    if (selected_totals <= 0).any():
        raise ValueError("every valid cell needs positive counts among represented genes")
    library_sizes = selected_totals if library_sizes is None else torch.as_tensor(library_sizes, dtype=counts.dtype, device=counts.device)
    if library_sizes.shape != selected_totals.shape or not torch.isfinite(library_sizes).all() or (library_sizes+1e-4 < selected_totals).any():
        raise ValueError("library sizes must be finite full-gene totals >= selected counts")
    weights = torch.log1p(counts * (10000./library_sizes).unsqueeze(-1))
    weights = weights/weights.sum(dim=1, keepdim=True)
    return weights @ gene_embeddings


class TextGraphDiseaseModel(nn.Module):
    def __init__(self, frozen_prior, disease_dim=128, projection_dim=64, dropout=.1, num_classes=2):
        super().__init__()
        if not isinstance(frozen_prior, FrozenGenePrior):
            raise TypeError("use a pretrained, explicitly frozen first encoder")
        self.prior = frozen_prior
        if not isinstance(num_classes,int) or isinstance(num_classes,bool) or num_classes<2:
            raise ValueError("num_classes must be an integer >= 2")
        self.num_classes = num_classes
        self.disease_dim = disease_dim
        self.disease_encoder = nn.Sequential(nn.Linear(frozen_prior.output_dim, disease_dim), nn.LayerNorm(disease_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(disease_dim, disease_dim), nn.LayerNorm(disease_dim))
        self.projection_head = nn.Sequential(nn.Linear(disease_dim, disease_dim), nn.GELU(), nn.Linear(disease_dim, projection_dim))
        self.diagnosis_decoder = nn.Sequential(nn.Linear(disease_dim, max(8,disease_dim//2)), nn.GELU(), nn.Linear(max(8,disease_dim//2),1 if num_classes==2 else num_classes))

    def forward_cells(self, counts, library_sizes=None):
        readout = expression_weighted_readout(counts, self.prior(), library_sizes)
        return self.forward_readout_cells(readout)

    def forward_readout_cells(self, readouts):
        if readouts.ndim != 2 or readouts.shape[1] != self.prior.output_dim or not torch.isfinite(readouts).all():
            raise ValueError("readouts must be finite cell embeddings of the frozen first encoder")
        return {"prior_cell_embedding":readouts.detach(), "cell_embedding":self.disease_encoder(readouts.detach())}

    def forward_readout_bags(self, readouts, cell_mask=None):
        """Use precomputed FIRST-encoder readouts, with no cohort-level fitting."""
        if readouts.ndim != 3 or readouts.shape[2] != self.prior.output_dim:
            raise ValueError("readout bags must have shape [bags, cells, frozen_prior_dim]")
        b,s,d = readouts.shape
        mask = torch.ones((b,s),dtype=torch.bool,device=readouts.device) if cell_mask is None else torch.as_tensor(cell_mask,dtype=torch.bool,device=readouts.device)
        if mask.shape != (b,s) or (~mask.any(dim=1)).any():
            raise ValueError("every donor bag needs at least one valid cell")
        valid = mask.reshape(-1)
        cell = self.forward_readout_cells(readouts.reshape(-1,d)[valid])
        indices = valid.nonzero(as_tuple=True)[0]
        all_h = cell["cell_embedding"].new_zeros(b*s,self.disease_dim).index_copy(0,indices,cell["cell_embedding"])
        all_h = all_h.reshape(b,s,self.disease_dim)
        donor = all_h.sum(dim=1)/mask.sum(dim=1,keepdim=True)
        projection = F.normalize(self.projection_head(donor),dim=-1)
        return {"cell_embeddings":all_h,"donor_embedding":donor,
                "contrastive_embedding":projection,"logits":self.diagnosis_decoder(donor).squeeze(-1)}

    def forward_bags(self, counts, cell_mask=None, library_sizes=None):
        """One bag = one donor x cell type x context; diseases are never inputs."""
        if counts.ndim != 3:
            raise ValueError("bag counts must have shape [bags, cells, genes]")
        b, s, g = counts.shape
        mask = torch.ones((b,s),dtype=torch.bool,device=counts.device) if cell_mask is None else torch.as_tensor(cell_mask,dtype=torch.bool,device=counts.device)
        if mask.shape != (b,s) or (~mask.any(dim=1)).any():
            raise ValueError("every donor bag needs at least one valid cell")
        if library_sizes is not None and torch.as_tensor(library_sizes).shape != (b,s):
            raise ValueError("bag library sizes must have shape [bags, cells]")
        valid = mask.reshape(-1)
        library = None if library_sizes is None else torch.as_tensor(library_sizes,device=counts.device).reshape(-1)[valid]
        cell = self.forward_cells(counts.reshape(-1,g)[valid], library)
        indices = valid.nonzero(as_tuple=True)[0]
        all_h = cell["cell_embedding"].new_zeros(b*s,self.disease_dim).index_copy(0,indices,cell["cell_embedding"])
        all_h = all_h.reshape(b,s,self.disease_dim)
        donor = all_h.sum(dim=1)/mask.sum(dim=1,keepdim=True)
        projection = F.normalize(self.projection_head(donor),dim=-1)
        return {"cell_embeddings":all_h, "donor_embedding":donor,
                "contrastive_embedding":projection, "logits":self.diagnosis_decoder(donor).squeeze(-1)}

    def forward(self, counts, cell_mask=None, library_sizes=None):
        return self.forward_bags(counts, cell_mask, library_sizes)
