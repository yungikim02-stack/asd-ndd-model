"""Official-source factories shared by the P1 and P2 benchmark runners.

These are size-limited, from-scratch architecture experiments, not released
checkpoint performance. Upstream files stay read-only. The only import shim
below supplies the unused FlashMHA symbol when the ordinary Transformer is used.
The scGAE factory rebuilds the published functional encoder/decoders without its
unused, incompatible ClusteringLayer, using Spektral's renamed GATConv API.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
SOURCE = PROJECT / "GNN_pilot/assets/source"
DEFAULTS = {
    "hidden_dim": 128, "latent_dim": 32, "dropout": 0.2,
    "context_size": 256, "scnet_layers": 2,
    "scgnn_heads": 2, "scgnn_gat_hidden": 32,
    "scgae_hidden": 64, "scgae_decoder": [64, 128, 256],
    "cgc_hidden": 64, "cgc_heads": 4, "cgc_ffn": 128,
    "cgc_transformer_layers": 2, "cgc_gnn_layers": 3,
    "cgc_gene_cap": 128,
}


def configuration(config: dict | None = None) -> dict:
    return {**DEFAULTS, **(config or {})}


def _module(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    if not path.is_file():
        raise FileNotFoundError(f"Official source has not been prepared: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def load_scnet_module():
    return _module(SOURCE / "scNET/scNET/MultyGraphModel.py", "_gnn_native_scnet")


def load_scgnn_module():
    root = SOURCE / "scGNN2"
    # The official code uses absolute imports inside its auto_encoders package.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("auto_encoders.model")
    from auto_encoders.train import loss_function_graph
    module.native_loss_function_graph = loss_function_graph
    return module


def load_cgc_module():
    root = SOURCE / "CGCompass/src/models"
    name = "_gnn_native_cgc"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(root)]
        sys.modules[name] = package
    # gene_model imports FlashMHA unconditionally, even with its fast backend off.
    try:
        from flash_attn.flash_attention import FlashMHA  # noqa: F401
    except ImportError:
        import torch.nn as nn
        flash = sys.modules.setdefault("flash_attn", types.ModuleType("flash_attn"))
        if not hasattr(flash, "__path__"):
            flash.__path__ = []
        optional = types.ModuleType("flash_attn.flash_attention")
        class UnavailableFlashMHA(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                raise RuntimeError("FlashAttention is unavailable; this benchmark requires use_fast_transformer=False.")
        optional.FlashMHA = UnavailableFlashMHA
        sys.modules["flash_attn.flash_attention"] = optional
    return _module(root / "gene_model.py", name + ".gene_model")


def build_scnet_full(n_genes: int, n_context: int, config: dict | None = None):
    c = configuration(config)
    model = load_scnet_module().scNET(
        col_dim=int(n_genes), row_dim=int(n_context),
        inter_row_dim=int(c["hidden_dim"]), embd_row_dim=int(c["latent_dim"]),
        inter_col_dim=int(c["hidden_dim"]), embd_col_dim=int(c["latent_dim"]),
        lambda_rows=1.0, lambda_cols=1.0, num_layers=int(c["scnet_layers"]),
        drop_p=float(c["dropout"]),
    )
    return model


def build_scgnn_modules(n_genes: int, config: dict | None = None) -> dict:
    c = configuration(config)
    native = load_scgnn_module()
    return {
        "feature": native.Feature_AE(int(n_genes)),
        "graph": native.Graph_AE(128, int(c["latent_dim"]),
                                 gat_dropout=float(c["dropout"]),
                                 multi_heads=int(c["scgnn_heads"]),
                                 gat_hid_embed=int(c["scgnn_gat_hidden"])),
        "cluster_class": native.Cluster_AE,
        "native_loss_function_graph": native.native_loss_function_graph,
    }


def build_scgae_full(n_features: int, n_cells: int, config: dict | None = None):
    """Published GAT/DBL encoder/decoder graph with the optional cluster off.

    Unlike upstream SCGAE.__init__, this omits ClusteringLayer(shape=None), which
    is not used in either planned representation condition. GraphAttention was
    renamed GATConv in Spektral. The mathematical GAT and DBL paths are retained.
    """
    # Spektral 0.6 uses removed NumPy aliases only for the corresponding builtins.
    for name, builtin in [("float", float), ("int", int), ("bool", bool), ("object", object)]:
        if name not in np.__dict__:
            setattr(np, name, builtin)
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Input, Dense, Dropout, Lambda
    from tensorflow.keras.initializers import GlorotUniform
    try:
        from spektral.layers import GraphAttention as NativeGAT
        gat_kwargs = {"attn_heads": 1}
        compatibility = "GraphAttention"
    except ImportError:
        from spektral.layers import GATConv as NativeGAT
        gat_kwargs = {"attn_heads": 1, "concat_heads": True,
                      "add_self_loops": True}
        compatibility = "GraphAttention renamed to GATConv; sparse adjacency; unused clustering omitted"
    native_layers = _module(SOURCE / "scGAE/layers.py", "_gnn_native_scgae_layers")
    c = configuration(config)
    x = Input(shape=(int(n_features),), name="expression")
    a = Input(shape=(int(n_cells),), sparse=True, name="adjacency")
    h = Dropout(0.2)(x)
    h = NativeGAT(channels=int(c["scgae_hidden"]), activation="relu",
                  kernel_initializer=GlorotUniform(seed=7), **gat_kwargs)([h, a])
    z = NativeGAT(channels=int(c["latent_dim"]),
                  kernel_initializer=GlorotUniform(seed=7), **gat_kwargs)([h, a])
    encoder = Model([x, a], z, name="scgae_encoder")
    z_input = Input(shape=(int(c["latent_dim"]),))
    ha = Dense(32, activation=None)(z_input)
    ha = native_layers.Bilinear()(ha)
    a_out = Lambda(lambda value: tf.nn.sigmoid(value))(ha)
    decoder_a = Model(z_input, a_out, name="scgae_decoderA_DBL")
    z_x = Input(shape=(int(c["latent_dim"]),))
    hx = z_x
    for width in c["scgae_decoder"]:
        hx = Dense(int(width), activation="relu")(hx)
    x_out = Dense(int(n_features))(hx)
    decoder_x = Model(z_x, x_out, name="scgae_decoderX")
    return types.SimpleNamespace(encoder=encoder, decoderA=decoder_a,
                                 decoderX=decoder_x,
                                 compatibility=compatibility,
                                 n_features=n_features, n_cells=n_cells)


def build_cgc_full(ntokens: int, config: dict | None = None,
                   native_losses: bool = False, num_batches: int = 1):
    c = configuration(config)
    native = load_cgc_module()
    return native.GeneModel(
        ntoken=int(ntokens), d_model=int(c["cgc_hidden"]),
        nhead=int(c["cgc_heads"]), d_hid=int(c["cgc_ffn"]),
        nlayers=int(c["cgc_transformer_layers"]), dropout=float(c["dropout"]),
        do_mvg=bool(native_losses), do_mvc=bool(native_losses),
        do_ecs=bool(native_losses), do_dab=bool(native_losses),
        do_cce=False, do_cls=False, explicit_zero_prob=False,
        use_batch_labels=bool(native_losses), num_batch_labels=int(num_batches),
        domain_spec_batchnorm=False, use_gnn=True, use_embed=True,
        nlayers_gnn=int(c["cgc_gnn_layers"]), n_message=3, n_edge_layers=3,
        use_fast_transformer=False, ecs_threshold=0.8, cell_emb_style="cls",
    )


def source_provenance() -> dict[str, Any]:
    relevant = {
        "scNET": ["scNET/scNET/MultyGraphModel.py"],
        "scGNN2": ["scGNN2/auto_encoders/model.py", "scGNN2/auto_encoders/gat.py"],
        "scGAE": ["scGAE/scgae.py", "scGAE/layers.py"],
        "CGCompass": ["CGCompass/src/models/gene_model.py", "CGCompass/src/models/gene_gnn.py"],
    }
    result = {}
    for model, files in relevant.items():
        result[model] = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
                         for name in files if (SOURCE / name).exists()}
    return result


def cgc_bin_values(values: np.ndarray, bins: int = 51) -> np.ndarray:
    """Native positive quantile bins; deterministic right ties for paired input.

    The upstream random tie breaker is explicitly replaced, so unchanged and
    perturbed encodings never redraw a different quantile tie assignment.
    """
    values = np.asarray(values, np.float32)
    one_row = values.ndim == 1
    values = np.atleast_2d(values)
    output = np.zeros_like(values)
    for i, row in enumerate(values):
        positive = row > 0
        if positive.any():
            boundaries = np.quantile(row[positive], np.linspace(0, 1, bins - 1))
            output[i, positive] = np.searchsorted(boundaries, row[positive], side="right").clip(1, bins - 1)
    return output[0] if one_row else output


def local_edges(edge_index: np.ndarray, indices: np.ndarray,
                num_nodes: int | None = None, self_loops: bool = True) -> np.ndarray:
    """Fixed induced context graph, preserving every real cell exactly once."""
    edge_index = np.asarray(edge_index, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if num_nodes is None:
        num_nodes = int(max(edge_index.max(initial=-1), indices.max(initial=-1)) + 1)
    inverse = np.full(num_nodes, -1, np.int64)
    inverse[indices] = np.arange(len(indices))
    src, dst = inverse[edge_index[0]], inverse[edge_index[1]]
    keep = (src >= 0) & (dst >= 0)
    result = np.stack([src[keep], dst[keep]])
    if self_loops:
        loop = np.arange(len(indices))
        result = np.concatenate([result, np.stack([loop, loop])], axis=1)
    return np.unique(result, axis=1)


def fixed_contexts(pca: np.ndarray, context_size: int = 256) -> list[np.ndarray]:
    """Stable label-free PCA ordering, bounded blocks; tail is retained.

    This is an explicit context-budget approximation. Edges between different
    blocks are omitted, so it is never described as the complete global graph.
    """
    pca = np.asarray(pca)
    order = np.argsort(pca[:, 0], kind="stable")
    return [order[i:i + context_size] for i in range(0, len(order), context_size)]
