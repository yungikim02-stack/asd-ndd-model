"""Disease-anchored E1 and knowledge/evidence token fusion for v2.

The upstream cache retains every gene through frozen disease-guided pooling.
This Transformer attends over those evidence summaries and candidate disease
memory tokens, not over 78,414 individual genes end to end. No forward method
accepts a donor's target diagnosis.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

V1_SRC = Path(__file__).resolve().parents[3] / 'v1/src'
if str(V1_SRC) not in sys.path:
    sys.path.insert(0, str(V1_SRC))
from disease_prior.model import DiseaseGenePriorPretrainer, FrozenDiseaseGenePrior
from .objectives import disease_attribute_alignment, disease_prototype_nce_from_logits


class DiseaseOnlyPriorPretrainer(DiseaseGenePriorPretrainer):
    """GG remains message-passing structure; every CL anchor is a disease.

The whole-gene feature reconstruction is non-contrastive. No GG contrastive
or gene-only attribute contrastive objective is evaluated in this subclass.
"""
    def pretraining_loss(self, *, generator=None, relation_sample_size=128,
                         temperature=.1, feature_weight=1., attribute_weight=.1,
                         relation_weight=1., attribute_sample_size=None):
        if relation_sample_size < 2:
            raise ValueError('disease-gene contrastive sampling requires at least two edges')
        if not all(math.isfinite(value) and value > 0 for value in (feature_weight, attribute_weight, relation_weight)):
            raise ValueError('every selected disease objective weight must be positive')
        if not self.dg_edge_index.shape[1]:
            raise ValueError('v2 requires an actual external disease-gene contrastive prior')
        h = self()
        disease_rows = slice(self.num_genes, len(h))
        attributes = disease_attribute_alignment(h[disease_rows],
            self.attribute_projector(self.text_features[disease_rows]), temperature=temperature)
        relations = self._relation_loss(h, 1, relation_sample_size, generator, temperature)
        if relations['valid_anchors'] <= 0 or attributes['valid_anchors'] != self.num_diseases:
            raise RuntimeError('mandatory disease contrastive learning has no valid anchors')
        recovered = self.description_decoder(h)
        feature = (1 - F.cosine_similarity(recovered, self.text_features, dim=1)).mean()
        loss = feature_weight * feature + attribute_weight * attributes['loss'] + relation_weight * relations['loss']
        return {'loss': loss, 'feature_loss': feature, 'description_loss': feature,
                'disease_attribute_loss': attributes['loss'], 'attribute_loss': attributes['loss'],
                'dg_relation_loss': relations['loss'], 'relation_loss': relations['loss'],
                'disease_attribute_valid_anchors': attributes['valid_anchors'],
                'attribute_valid_anchors': attributes['valid_anchors'],
                'dg_valid_anchors': relations['valid_anchors'],
                'gene_only_contrastive_anchors': 0, 'gg_valid_anchors': 0}


class DiseaseTransformerClassifier(nn.Module):
    """Common evidence cache + candidate memory, with three matched variants.

Cache order: global RNA readout, then each disease-guided readout in the same
order as disease prototypes. All variants use REAL disease targets for NCE.
The random-memory control changes only the input memory branch.
"""
    VARIANTS = ('mlp_fusion', 'transformer_real', 'transformer_random_memory')

    def __init__(self, gene_embeddings, disease_embeddings, train_mean, train_std, *,
                 variant='transformer_real', num_classes=14, disease_dim=128,
                 projection_dim=None, dropout=.1, transformer_layers=2,
                 transformer_heads=4, initial_temperature=.1,
                 random_memory_seed=20261201):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError('unknown v2 fusion variant')
        if (not math.isfinite(initial_temperature) or initial_temperature <= 0
                or not math.isfinite(dropout) or not 0 <= dropout < 1):
            raise ValueError('temperature and dropout must be valid')
        if transformer_layers < 1 or transformer_heads < 1 or disease_dim % transformer_heads:
            raise ValueError('positive Transformer layers and compatible head count required')
        self.prior = FrozenDiseaseGenePrior(gene_embeddings, disease_embeddings)
        if num_classes != len(self.prior.disease_embeddings) + 1:
            raise ValueError('Control must precede all real disease prototypes')
        if projection_dim not in (None, self.prior.output_dim):
            raise ValueError('disease alignment projection must match the fixed real disease prior')
        self.variant = variant
        self.num_classes, self.disease_dim = int(num_classes), int(disease_dim)
        self.expression_tokens = self.num_classes
        self.readout_dim = self.expression_tokens * self.prior.output_dim
        self.token_count = 1 + 2 * self.num_classes
        self.contrastive_temperature = float(initial_temperature)
        mean = torch.as_tensor(train_mean, dtype=torch.float32).detach().clone().reshape(-1)
        std = torch.as_tensor(train_std, dtype=torch.float32).detach().clone().reshape(-1)
        if (mean.shape != (self.readout_dim,) or std.shape != mean.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or (std < 1e-3).any()):
            raise ValueError('train-only scaling must cover every evidence feature with std>=1e-3')
        self.register_buffer('train_mean', mean)
        self.register_buffer('train_std', std)
        self.expression_projector = nn.Sequential(nn.Linear(self.prior.output_dim, disease_dim),
            nn.LayerNorm(disease_dim), nn.GELU())
        self.knowledge_projector = nn.Linear(self.prior.output_dim, disease_dim, bias=False)
        self.control_memory = nn.Parameter(torch.randn(self.prior.output_dim) / math.sqrt(self.prior.output_dim))
        self.cell_token = nn.Parameter(torch.randn(1, 1, disease_dim) * .02)
        self.type_embeddings = nn.Parameter(torch.randn(2, disease_dim) * .02)
        self.disease_slot_embeddings = nn.Parameter(torch.randn(num_classes, disease_dim) * .02)
        # Private RNG leaves initial shared parameters matched for real/random.
        memory_rng = torch.Generator(device='cpu').manual_seed(random_memory_seed)
        random_memory = F.normalize(torch.randn(self.prior.disease_embeddings.shape,
            generator=memory_rng, dtype=torch.float32), dim=-1)
        self.register_buffer('random_disease_memory', random_memory)
        # Initialize shared heads before the architecture-dependent RNG draws.
        # This also matches common heads between MLP and Transformer variants.
        self.output_norm = nn.LayerNorm(disease_dim)
        self.projection_head = nn.Sequential(nn.Linear(disease_dim, disease_dim), nn.GELU(),
            nn.Linear(disease_dim, self.prior.output_dim))
        self.diagnosis_decoder = nn.Sequential(nn.Linear(disease_dim, max(8, disease_dim // 2)),
            nn.GELU(), nn.Linear(max(8, disease_dim // 2), num_classes))
        if variant == 'mlp_fusion':
            # Match only the fusion module's parameter count; all shared input
            # projectors, slots, CE head and disease-NCE head are unchanged.
            budget = transformer_layers * (12 * disease_dim ** 2 + 13 * disease_dim) + 2 * disease_dim
            width = max(1, round((budget - 3 * disease_dim) /
                (self.token_count * disease_dim + disease_dim + 3)))
            self.fusion = nn.Sequential(nn.Linear(self.token_count * disease_dim, width),
                nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(width, disease_dim), nn.LayerNorm(disease_dim))
            self.mlp_hidden_dim = width
        else:
            layer = nn.TransformerEncoderLayer(d_model=disease_dim, nhead=transformer_heads,
                dim_feedforward=4 * disease_dim, dropout=dropout, activation='gelu',
                batch_first=True, norm_first=True)
            self.fusion = nn.TransformerEncoder(layer, num_layers=transformer_layers,
                norm=nn.LayerNorm(disease_dim), enable_nested_tensor=False)
            # PyTorch clones layer initial weights. Reinitialize each layer's
            # matrix weights independently; real/random consume identical RNG.
            for block in self.fusion.layers:
                for parameter in block.parameters():
                    if parameter.ndim > 1:
                        nn.init.xavier_uniform_(parameter)
            self.mlp_hidden_dim = None
        self.architecture = {'variant': variant, 'num_classes': num_classes,
            'disease_dim': disease_dim, 'projection_dim': self.prior.output_dim,
            'dropout': dropout, 'transformer_layers': transformer_layers,
            'transformer_heads': transformer_heads, 'initial_temperature': initial_temperature,
            'random_memory_seed': random_memory_seed}

    def real_disease_anchors(self):
        """Class order is Control, then the fixed REAL disease prior in every arm."""
        return F.normalize(torch.cat((self.control_memory[None], self.prior.disease_embeddings.detach())), dim=-1)

    def input_knowledge_memory(self):
        disease = (self.random_disease_memory if self.variant == 'transformer_random_memory'
                   else self.prior.disease_embeddings.detach())
        memory = torch.cat((self.control_memory[None], disease), dim=0)
        return self.knowledge_projector(F.normalize(memory, dim=-1))

    def _readouts(self, readouts):
        if readouts.ndim == 3:
            if readouts.shape[1:] != (self.expression_tokens, self.prior.output_dim):
                raise ValueError('evidence tokens must retain all declared disease slots')
            readouts = readouts.reshape(len(readouts), self.readout_dim)
        if readouts.ndim != 2 or readouts.shape[1] != self.readout_dim or not torch.isfinite(readouts).all():
            raise ValueError('readouts must be finite [cells, all evidence features]')
        return readouts.detach()

    def forward_readout_cells(self, readouts):
        raw = self._readouts(readouts)
        standardized = ((raw - self.train_mean) / self.train_std).reshape(
            len(raw), self.expression_tokens, self.prior.output_dim)
        evidence = self.expression_projector(standardized)
        slots = self.disease_slot_embeddings[None]
        expression_tokens = evidence + slots + self.type_embeddings[0]
        memory = self.input_knowledge_memory()[None].expand(len(raw), -1, -1)
        memory_tokens = memory + slots + self.type_embeddings[1]
        cell = self.cell_token.expand(len(raw), -1, -1) + evidence[:, :1]
        tokens = torch.cat((cell, expression_tokens, memory_tokens), dim=1)
        if self.variant == 'mlp_fusion':
            fused = self.fusion(tokens.reshape(len(raw), -1))
        else:
            fused = self.fusion(tokens)[:, 0]
        embedding = self.output_norm(fused + evidence[:, 0])
        return {'prior_cell_embedding': raw[:, :self.prior.output_dim],
                'cell_embedding': embedding}

    def disease_contrastive_logits(self, donor_embeddings):
        q = F.normalize(self.projection_head(donor_embeddings), dim=-1)
        return q, q @ self.real_disease_anchors().T / self.contrastive_temperature

    def forward_readout_bags(self, readouts, cell_mask=None):
        if readouts.ndim == 4:
            if readouts.shape[2:] != (self.expression_tokens, self.prior.output_dim):
                raise ValueError('bag evidence tokens must retain all declared slots')
            readouts = readouts.reshape(readouts.shape[0], readouts.shape[1], self.readout_dim)
        if readouts.ndim != 3 or readouts.shape[-1] != self.readout_dim:
            raise ValueError('readout bags must be [bags,cells,all evidence features]')
        b, s, d = readouts.shape
        mask = (torch.ones((b, s), dtype=torch.bool, device=readouts.device) if cell_mask is None
                else torch.as_tensor(cell_mask, dtype=torch.bool, device=readouts.device))
        if mask.shape != (b, s) or (~mask.any(1)).any():
            raise ValueError('each donor bag needs at least one valid cell')
        valid = mask.reshape(-1)
        values = self.forward_readout_cells(readouts.reshape(-1, d)[valid])['cell_embedding']
        all_values = values.new_zeros(b * s, self.disease_dim).index_copy(0,
            valid.nonzero(as_tuple=True)[0], values).reshape(b, s, self.disease_dim)
        donor = all_values.sum(1) / mask.sum(1, keepdim=True)
        projected, contrastive_logits = self.disease_contrastive_logits(donor)
        return {'cell_embeddings': all_values, 'donor_embedding': donor,
                'contrastive_embedding': projected, 'disease_nce_logits': contrastive_logits,
                'logits': self.diagnosis_decoder(donor)}

    def disease_nce_loss(self, outputs, labels):
        return disease_prototype_nce_from_logits(outputs['disease_nce_logits'], labels)

    def forward(self, readouts, cell_mask=None):
        return self.forward_readout_bags(readouts, cell_mask)

    @classmethod
    def from_checkpoint(cls, checkpoint):
        state = checkpoint['state_dict']
        model = cls(state['prior.gene_embeddings'], state['prior.disease_embeddings'],
                    state['train_mean'], state['train_std'], **checkpoint['architecture'])
        model.load_state_dict(state, strict=True)
        if checkpoint.get('gene_ids') is not None:
            genes = tuple(checkpoint['gene_ids'])
            if len(genes) != len(model.prior.gene_embeddings) or len(set(genes)) != len(genes):
                raise ValueError('checkpoint gene identifiers do not match the frozen prior')
            model.gene_ids = genes
        return model
