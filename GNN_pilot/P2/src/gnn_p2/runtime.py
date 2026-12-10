"""Differentiable encoders and frozen count re-encoding for pipeline P2.

Every context is retained, including the final tail. Disjoint batching preserves
the per-context native graph operations; scNET's attention scaling remains a
separate operation for each context, because it uses context-wise mean/std.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy import sparse
import torch
from torch import nn
import torch.nn.functional as F

from asd_ndd.gnn_benchmark.encoders import (
    configuration, build_scnet_full, build_scgnn_modules,
    build_cgc_full, build_scgae_full, cgc_bin_values,
)
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.data import transform_common_count_row


def _batch_edges(contexts, count, device):
    edges = [torch.as_tensor(c["edge_index"], dtype=torch.long, device=device) + i * count
             for i, c in enumerate(contexts)]
    return torch.cat(edges, dim=1)


def _adjacency(edge, size):
    try:
        from torch_sparse import SparseTensor
        return SparseTensor(row=edge[1], col=edge[0], sparse_sizes=(size, size))
    except ImportError:
        return edge


class TorchEncoder(nn.Module):
    def __init__(self, model: str, data: dict, config: dict | None = None, device="cpu"):
        super().__init__()
        self.model_name = model
        self.config = configuration(config)
        self.device_name = device
        self.n_genes = data["x"].shape[1]
        self.context_size = len(data["contexts"][0]["indices"])
        self.contexts = data["contexts"]
        self.n_cells = len(data["obs"])
        self.context_rows = np.stack([v["indices"] for v in self.contexts])
        self.real_mask = np.stack([v["valid_mask"] for v in self.contexts])
        self.real_rows = self.context_rows[self.real_mask]
        self.real_order = np.argsort(self.real_rows)
        if not np.array_equal(self.real_rows[self.real_order], np.arange(self.n_cells)):
            raise ValueError("Every cell must appear once in the output context mask.")
        self.register_buffer("batch_cell_edges", _batch_edges(self.contexts, self.context_size, device))
        self.register_buffer("context_row_tensor", torch.tensor(self.context_rows, dtype=torch.long, device=device))
        self.register_buffer("real_mask_tensor", torch.tensor(self.real_mask, dtype=torch.bool, device=device))
        self.register_buffer("real_order_tensor", torch.tensor(self.real_order, dtype=torch.long, device=device))
        self.cell_sparse = _adjacency(self.batch_cell_edges, len(self.contexts) * self.context_size)
        if model == "scnet":
            native = build_scnet_full(self.n_genes, self.context_size, self.config)
            self.mutual = native.encoder
            self.cell_encoder = native.cols_encoder
            ppi = np.load(Path(data["root"]) / "ppi_edges.npy")
            if ppi.shape[0] != 2 or ppi.size == 0 or ppi.max() >= self.n_genes:
                raise ValueError("A valid nonempty, execution-gene-indexed PPI is required.")
            p = torch.tensor(ppi, dtype=torch.long, device=device)
            self.register_buffer("ppi_edges", p)
            p = torch.cat([p + i * self.n_genes for i in range(len(self.contexts))], dim=1)
            self.register_buffer("batch_ppi_edges", p)
            self.ppi_sparse = _adjacency(p, len(self.contexts) * self.n_genes)
            baseline = np.asarray(data["x"])[self.context_rows]
            self.register_buffer("context_mean", torch.tensor(baseline.mean(axis=1, keepdims=True), device=device))
            self.register_buffer("context_std", torch.tensor(baseline.std(axis=1, keepdims=True, ddof=1) + 1e-5, device=device))
            self.output_dim = int(self.config["latent_dim"])
        elif model == "scgnn":
            native = build_scgnn_modules(self.n_genes, self.config)
            feature = native["feature"]
            self.feature = nn.Sequential(feature.fc1, nn.ReLU(), feature.fc2, nn.ReLU())
            self.gat = native["graph"].gat
            self.output_dim = int(self.config["latent_dim"])
        elif model == "cgc":
            archive = np.load(Path(data["root"]) / "cgc_priors.npz")
            self.cgc_indices = archive["execution_indices"].astype(np.int64)
            self.register_buffer("token_ids", torch.tensor(archive["token_ids"], dtype=torch.long, device=device))
            self.register_buffer("text_features", torch.tensor(archive["text_embeddings"], dtype=torch.float32, device=device))
            self.register_buffer("gene_edges", torch.tensor(archive["edge_index"], dtype=torch.long, device=device))
            self.register_buffer("gene_edge_attr", torch.tensor(archive["edge_attr"], dtype=torch.float32, device=device))
            self.native = build_cgc_full(int(archive["vocab_size"]), self.config, native_losses=False)
            self.output_dim = int(self.config["cgc_hidden"])
        elif model == "gcn":
            from torch_geometric.nn import GCNConv
            self.conv1 = GCNConv(self.n_genes, int(self.config["hidden_dim"]))
            self.conv2 = GCNConv(int(self.config["hidden_dim"]), int(self.config["latent_dim"]))
            self.output_dim = int(self.config["latent_dim"])
        elif model == "mlp":
            self.mlp = nn.Sequential(nn.Linear(self.n_genes, int(self.config["hidden_dim"])),
                                     nn.ReLU(), nn.Dropout(float(self.config["dropout"])),
                                     nn.Linear(int(self.config["hidden_dim"]), int(self.config["latent_dim"])))
            self.output_dim = int(self.config["latent_dim"])
        else:
            raise ValueError(model)
        self.to(device)

    def _restore_order(self, z):
        return z.reshape(len(self.contexts), self.context_size, -1)[self.real_mask_tensor][self.real_order_tensor]

    def encode_cgc(self, values, indices=None):
        # values have fixed selected-gene order and fixed biological graph.
        values = np.asarray(values)
        indices = np.arange(len(values)) if indices is None else np.asarray(indices)
        z_parts = []
        batch_size = int(self.config.get("cgc_batch_size", 32))
        length = len(self.token_ids)
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            binned = cgc_bin_values(values[batch][:, self.cgc_indices])
            x = torch.tensor(np.column_stack([np.zeros(len(batch)), binned]), dtype=torch.float32, device=self.device_name)
            token_ids = self.token_ids.unsqueeze(0).expand(len(batch), -1)
            text = self.text_features.unsqueeze(0).expand(len(batch), -1, -1)
            edges = torch.cat([self.gene_edges + i * length for i in range(len(batch))], dim=1)
            attrs = self.gene_edge_attr.repeat(1, len(batch))
            output = self.native._encode(token_ids, x, text,
                                         src_key_padding_mask=torch.zeros_like(token_ids, dtype=torch.bool),
                                         batch_labels=None, edge_index=edges, edge_attr=attrs)
            z_parts.append(F.normalize(output[:, 0], p=2, dim=1))
        return torch.cat(z_parts)

    def forward(self, x, indices=None):
        if self.model_name == "cgc":
            return self.encode_cgc(x, indices)
        if not torch.is_tensor(x):
            x = torch.as_tensor(np.asarray(x).copy(), dtype=torch.float32, device=self.device_name)
        if self.model_name == "mlp":
            return self.mlp(x if indices is None else x[indices])
        blocks = x[self.context_row_tensor]
        if self.model_name == "scnet":
            h = ((blocks - self.context_mean) / self.context_std).transpose(1, 2)
            m, g, c = h.shape
            for cell_layer, gene_layer in zip(self.mutual.cols_layers, self.mutual.rows_layers):
                cell = cell_layer(h.transpose(1, 2).reshape(m*c, g), self.cell_sparse)
                gene = gene_layer(cell.reshape(m, c, g).transpose(1, 2).reshape(m*g, c), self.ppi_sparse)
                h = gene.reshape(m, g, c)
            features = h.transpose(1, 2).reshape(m*c, g)
            h_cell = self.cell_encoder.encoder(features, self.cell_sparse)
            outputs = []
            for block, context in enumerate(self.contexts):
                start = block*c
                edge = torch.as_tensor(context["edge_index"], dtype=torch.long, device=x.device)
                result, _ = self.cell_encoder.atten_layer(h_cell[start:start+c], edge, return_attention_weights=True)
                outputs.append(result)
            z = self._restore_order(torch.cat(outputs))
        elif self.model_name == "scgnn":
            feature = self.feature(blocks.reshape(-1, self.n_genes))
            z, _ = self.gat((feature, self.batch_cell_edges))
            z = self._restore_order(z)
        elif self.model_name == "gcn":
            h = F.relu(self.conv1(blocks.reshape(-1, self.n_genes), self.cell_sparse))
            h = F.dropout(h, p=float(self.config["dropout"]), training=self.training)
            z = self._restore_order(self.conv2(h, self.cell_sparse))
        else:
            raise ValueError(self.model_name)
        return z if indices is None else z[indices]

    def encode_context(self, x, block):
        """Frozen local inference, exactly the disconnected context's operators."""
        if not torch.is_tensor(x):
            x=torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32,device=self.device_name)
        context=self.contexts[int(block)]
        edge=torch.as_tensor(context["edge_index"],dtype=torch.long,device=self.device_name)
        adjacency=_adjacency(edge,len(x))
        if self.model_name=="scnet":
            h=((x-self.context_mean[block])/self.context_std[block]).T
            h=self.mutual(h,adjacency,_adjacency(self.ppi_edges,self.n_genes))
            h=self.cell_encoder.encoder(h.T,adjacency)
            return self.cell_encoder.atten_layer(h,edge,return_attention_weights=True)[0]
        if self.model_name=="scgnn":
            return self.gat((self.feature(x),edge))[0]
        if self.model_name=="gcn":
            h=F.relu(self.conv1(x,adjacency))
            return self.conv2(h,adjacency)
        if self.model_name=="mlp":
            return self.mlp(x)
        raise ValueError(self.model_name)


class TensorFlowEncoder:
    def __init__(self, data, config=None):
        import tensorflow as tf
        self.tf = tf
        self.config = configuration(config)
        self.contexts = data["contexts"]
        self.rows = np.stack([c["indices"] for c in self.contexts])
        self.valid = np.stack([c["valid_mask"] for c in self.contexts])
        self.real_order = np.argsort(self.rows[self.valid])
        total = self.rows.size
        self.full = build_scgae_full(data["x"].shape[1], total, self.config)
        self.encoder = self.full.encoder
        edges = np.concatenate([c["edge_index"] + i*self.rows.shape[1] for i, c in enumerate(self.contexts)], axis=1)
        # Spektral dense convention is target(row),source(column).
        self.adj = tf.sparse.reorder(tf.SparseTensor(edges[::-1].T, np.ones(edges.shape[1], np.float32), [total,total]))
        self.output_dim = int(self.config["latent_dim"])
        self.gat_layers=[layer for layer in self.encoder.layers
                         if type(layer).__name__ in {"GraphAttention","GATConv"}]

    def __call__(self, x, training=False):
        tf=self.tf
        blocks=tf.gather(tf.convert_to_tensor(x,dtype=tf.float32),self.rows.reshape(-1))
        z=self.encoder([blocks,self.adj],training=training)
        return tf.gather(tf.boolean_mask(z,self.valid.reshape(-1)),self.real_order)

    def encode_context(self,x,block):
        tf=self.tf
        edge=self.contexts[int(block)]["edge_index"]
        count=len(x)
        a=tf.sparse.reorder(tf.SparseTensor(edge[::-1].T,np.ones(edge.shape[1],np.float32),[count,count]))
        h=tf.convert_to_tensor(x,dtype=tf.float32)
        for layer in self.gat_layers:
            h=layer([h,a],training=False)
        return h


def modified_execution_row(data, query_index, count_row, normalization):
    full = transform_common_count_row(data, query_index, count_row, normalization, hvg=False)
    return full[np.asarray(data["gene_indices"],np.int64)]


class FrozenPredictor:
    def __init__(self, encoder, data, baseline, model, device="cpu"):
        self.encoder=encoder;self.data=data;self.baseline=np.asarray(baseline)
        self.model=model;self.device=device
        self.x=np.asarray(data["x"]).copy()
        self.context_index=np.empty(len(self.x),np.int64)
        self.context_position=np.empty(len(self.x),np.int64)
        for block,context in enumerate(data["contexts"]):
            for position in np.flatnonzero(context["valid_mask"]):
                index=int(context["indices"][position])
                self.context_index[index]=block;self.context_position[index]=position

    def reencode(self, query_index, modified_count_row, normalization="library_fixed",force=False):
        row=modified_execution_row(self.data,int(query_index),modified_count_row,normalization)
        if not force and np.array_equal(row,self.x[int(query_index)]):
            return self.baseline[int(query_index)].copy()
        if self.model not in {"mlp","cgc"}:
            block=int(self.context_index[query_index]);position=int(self.context_position[query_index])
            x=self.x[self.data["contexts"][block]["indices"]].copy();x[position]=row
            if self.model=="scgae":
                return self.encoder.encode_context(x,block).numpy()[position]
            self.encoder.eval()
            with torch.no_grad():
                return self.encoder.encode_context(x,block).cpu().numpy()[position]
        x=self.x.copy();x[int(query_index)]=row
        self.encoder.eval()
        with torch.no_grad():
            if self.model in {"mlp","cgc"}:
                return self.encoder(x,indices=[int(query_index)]).cpu().numpy()[0]
            return self.encoder(x).cpu().numpy()[int(query_index)]

    def __call__(self, query_index, modified_count_row, normalization="library_fixed"):
        return self.reencode(query_index,modified_count_row,normalization)


def validate_frozen_predictor(predictor,atol=1e-5,rtol=1e-4):
    """Actually execute original-count paths; do not use the unchanged-row cache."""
    obs=predictor.data["obs"]
    selected=[]
    for _,part in obs.groupby("cell_type",sort=True):
        selected.extend(part.index.to_numpy()[:2])
    selected.extend([int(predictor.data["contexts"][-1]["indices"][0])])
    results=[]
    for index in sorted(set(selected)):
        index=int(index)
        actual=predictor.reencode(index,predictor.data["counts"].getrow(index),"library_fixed",force=True)
        expected=predictor.baseline[index]
        result={"query_index":index,"max_abs_error":float(np.max(np.abs(actual-expected))),
                "l2_error":float(np.linalg.norm(actual-expected)),
                "passed":bool(np.allclose(actual,expected,atol=atol,rtol=rtol))}
        results.append(result)
    return {"passed":all(r["passed"] for r in results),"atol":atol,"rtol":rtol,
            "unchanged_row_cache_bypassed":True,"queries":results}
