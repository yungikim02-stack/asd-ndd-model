"""Frozen text/graph readout followed by train-standardized disease learning.

The graph encoder is pretrained separately without diagnoses. Its fixed gene
outputs are stored as buffers, not disease-stage parameters. E2, projection and
K-class decoder are the only trainable modules. Reusable graph and donor-bag
components live in this model's own source tree.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys

import torch
from torch import nn

CORE_SRC = Path(__file__).resolve().parents[1]


def load_core(name='model'):
    path=str(CORE_SRC.resolve())
    if path not in sys.path:sys.path.insert(0,path)
    module=importlib.import_module(f'biobert_graph_contrastive.{name}')
    if Path(module.__file__).resolve()!=CORE_SRC/'biobert_graph_contrastive'/f'{name}.py':
        raise RuntimeError('core import resolved outside Model_development/v0/src')
    return module


# Backwards-compatible function name for pre-relocation caller code.
load_v1=load_core
legacy=load_core()


class CachedFrozenGenePrior(legacy.FrozenGenePrior):
    """Inference outputs of the real frozen E1, with no trainable parameters."""
    def __init__(self, gene_embeddings):
        nn.Module.__init__(self)
        values=torch.as_tensor(gene_embeddings,dtype=torch.float32).detach().clone()
        if values.ndim!=2 or min(values.shape)<1 or not torch.isfinite(values).all():
            raise ValueError('frozen gene vectors must be finite [genes, readout_dim]')
        self.register_buffer('gene_embeddings',values)
        self.output_dim=int(values.shape[1])
        self.train(False)


class AllBrainDiseaseModel(legacy.TextGraphDiseaseModel):
    def __init__(self, gene_embeddings, train_mean, train_std, *, num_classes,
                 disease_dim=128,projection_dim=64,dropout=.1):
        prior=CachedFrozenGenePrior(gene_embeddings)
        super().__init__(prior,disease_dim=disease_dim,projection_dim=projection_dim,
            dropout=dropout,num_classes=num_classes)
        # All tasks use K-class cross entropy, including K=2.
        self.diagnosis_decoder=nn.Sequential(nn.Linear(disease_dim,max(8,disease_dim//2)),
            nn.GELU(),nn.Linear(max(8,disease_dim//2),num_classes))
        mean=torch.as_tensor(train_mean,dtype=torch.float32).detach().clone()
        std=torch.as_tensor(train_std,dtype=torch.float32).detach().clone()
        if mean.shape!=(prior.output_dim,) or std.shape!=mean.shape:
            raise ValueError('train mean/std must have the frozen readout dimension')
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std<1e-3).any():
            raise ValueError('train-only scaling must be finite with std >= 1e-3')
        self.register_buffer('train_mean',mean)
        self.register_buffer('train_std',std)
        self.architecture={'num_classes':num_classes,'disease_dim':disease_dim,
            'projection_dim':projection_dim,'dropout':dropout}

    def forward_readout_cells(self, readouts):
        if readouts.ndim!=2 or readouts.shape[1]!=self.prior.output_dim or not torch.isfinite(readouts).all():
            raise ValueError('readouts must be finite [cells, frozen_prior_dim]')
        raw=readouts.detach()
        standardized=(raw-self.train_mean)/self.train_std
        return {'prior_cell_embedding':raw,'cell_embedding':self.disease_encoder(standardized)}

    @classmethod
    def from_checkpoint(cls, checkpoint):
        state=checkpoint['state_dict']
        model=cls(state['prior.gene_embeddings'],state['train_mean'],state['train_std'],
            **checkpoint['architecture'])
        model.load_state_dict(state,strict=True)
        genes=checkpoint.get('gene_ids')
        if genes is not None:
            if len(genes)!=len(model.prior.gene_embeddings) or len(set(genes))!=len(genes):
                raise ValueError('checkpoint gene IDs do not match the frozen prior')
            model.gene_ids=tuple(genes)
        return model
