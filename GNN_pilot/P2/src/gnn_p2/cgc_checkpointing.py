"""Optional exact CGCompass microbatch activation checkpointing.

Loss bags, nodes, edges and parameterization are unchanged. Reentrant checkpoint
preserves dropout RNG. BN running buffers update only on the original forward,
while recomputation uses the identical current-microbatch training statistics.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from asd_ndd.gnn_benchmark.encoders import cgc_bin_values


def install_cgc_checkpointing():
    from .runtime import TorchEncoder
    if getattr(TorchEncoder.encode_cgc,"_exact_cgc_checkpoint",False):
        return
    original=TorchEncoder.encode_cgc

    def encode_checkpointed(self,values,indices=None):
        if not self.training or not torch.is_grad_enabled():
            return original(self,values,indices)
        values=np.asarray(values)
        indices=np.arange(len(values)) if indices is None else np.asarray(indices)
        pieces=[]
        batch_size=int(self.config.get("cgc_batch_size",32))
        length=len(self.token_ids)
        for start in range(0,len(indices),batch_size):
            batch=indices[start:start+batch_size]
            binned=cgc_bin_values(values[batch][:,self.cgc_indices])
            v=torch.tensor(np.column_stack([np.zeros(len(batch)),binned]),dtype=torch.float32,
                           device=self.device_name,requires_grad=True)
            tokens=self.token_ids.unsqueeze(0).expand(len(batch),-1)
            text=self.text_features.unsqueeze(0).expand(len(batch),-1,-1)
            edges=torch.cat([self.gene_edges+i*length for i in range(len(batch))],dim=1)
            attrs=self.gene_edge_attr.repeat(1,len(batch))

            def function(v,tokens=tokens,text=text,edges=edges,attrs=attrs):
                recomputing=torch.is_grad_enabled()
                tracked=[]
                if recomputing:
                    for layer in self.native.modules():
                        if isinstance(layer,nn.modules.batchnorm._BatchNorm):
                            tracked.append((layer,layer.track_running_stats))
                            layer.track_running_stats=False
                try:
                    z=self.native._encode(tokens,v,text,
                        src_key_padding_mask=torch.zeros_like(tokens,dtype=torch.bool),
                        batch_labels=None,edge_index=edges,edge_attr=attrs)
                    return F.normalize(z[:,0],p=2,dim=1)
                finally:
                    for layer,flag in tracked:layer.track_running_stats=flag

            pieces.append(checkpoint(function,v,use_reentrant=True,preserve_rng_state=True))
        return torch.cat(pieces)

    encode_checkpointed._exact_cgc_checkpoint=True
    encode_checkpointed._original=original
    TorchEncoder.encode_cgc=encode_checkpointed
