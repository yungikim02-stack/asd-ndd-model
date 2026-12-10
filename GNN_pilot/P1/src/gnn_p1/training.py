"""Native-loss training with official model components and bounded contexts.

Every adaptation is explicit: 512 genes, fixed 256-cell contexts, smaller hidden
dimensions, and a fixed optimizer-update budget. These are not released model
scores or full-cohort/global-graph reproductions. No diagnostic labels are read
by the P1 optimization code; batch_capture is only used by native CGCompass DAB.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from asd_ndd.gnn_benchmark.data import write_json, transform_common_count_row
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.encoders import (
    configuration, build_scnet_full, build_scgnn_modules, build_scgae_full,
    build_cgc_full, source_provenance,
)

PROJECT = Path(__file__).resolve().parents[4]
IMPLEMENTATION_SHA256 = __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()
MODEL_NAMES = {"scnet": "scNET", "scgnn": "scGNN2_GAT", "scgae": "scGAE_representation",
               "cgc": "CGCompass_native_objectives", "gcn": "GCN_AE", "mlp": "MLP_AE"}


def _seed(seed: int, threads: int = 4):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _knn_edge(x: np.ndarray, k: int = 25) -> np.ndarray:
    n = len(x)
    idx = NearestNeighbors(n_neighbors=min(k + 1, n), n_jobs=1).fit(x).kneighbors(x, return_distance=False)
    source = np.repeat(np.arange(n), idx.shape[1])
    target = idx.ravel()
    pairs = np.stack([source, target])
    return np.unique(np.concatenate([pairs, pairs[::-1]], axis=1), axis=1)


def _adjacency(edge: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((n, n), np.float32)
    a[edge[0], edge[1]] = 1
    np.fill_diagonal(a, 1)
    return a


def _ppi(genes: np.ndarray) -> np.ndarray:
    path = PROJECT / "GNN_pilot/assets/source/scNET/scNET/Data/format_h_sapiens.csv"
    net = pd.read_csv(path, usecols=["g1_symbol", "g2_symbol", "conn"])
    net = net.loc[net.conn.ge(.5) & net.g1_symbol.ne(net.g2_symbol)]
    lookup = {g: i for i, g in enumerate(genes)}
    net = net.loc[net.g1_symbol.isin(lookup) & net.g2_symbol.isin(lookup)]
    a = np.array([net.g1_symbol.map(lookup), net.g2_symbol.map(lookup)], np.int64)
    if a.shape[1] < 2:
        raise ValueError("Fewer than two actual PPI edges in the predeclared feature panel.")
    return np.unique(np.concatenate([a, a[::-1]], axis=1), axis=1)


class Progress:
    def __init__(self, out: Path, model: str, seed: int, requested: int):
        self.out, self.model, self.seed, self.requested = out, model, seed, requested
        self.start = time.time(); self.step = 0; self.stage = "initialize"
        self.rows = []
        out.mkdir(parents=True, exist_ok=True)
        self.stream = (out / "training_history.tsv").open("w", buffering=1)
        self.writer = csv.DictWriter(self.stream, fieldnames=["step", "stage", "loss", "elapsed_seconds", "components"], delimiter="\t")
        self.writer.writeheader()
        self.update(0, "initialize", None)

    def update(self, step: int, stage: str, loss: float | None, components=None, state="running"):
        self.step, self.stage = step, stage
        if loss is not None and not np.isfinite(loss):
            raise FloatingPointError(f"Nonfinite native loss at {stage}/{step}: {loss}")
        if step == 0 or step % 25 == 0 or state != "running":
            row = dict(step=step, stage=stage, loss=loss, elapsed_seconds=round(time.time()-self.start, 3),
                       components=json.dumps(components or {}, allow_nan=False))
            self.writer.writerow(row)
            write_json(self.out / "status.json", dict(state=state, model=self.model, seed=self.seed,
                completed_updates=step, requested_updates=self.requested, stage=stage,
                loss=loss, elapsed_seconds=row["elapsed_seconds"], updated_at_unix=time.time()))
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def close(self):
        self.stream.close()


class NativeRuntime:
    """Official components plus complete, fixed-context frozen input replay."""
    def __init__(self, prepared: Path | str, model: str, seed: int, device="cpu", config=None):
        import torch
        self.data = load_execution_data(prepared)
        self.prepared = str(Path(prepared).resolve())
        self.model_name, self.seed, self.device = model, int(seed), str(device)
        self.config = configuration(config)
        self.x = np.asarray(self.data["x"], dtype=np.float32)
        self.genes = self.data["feature_genes"]
        self.gene_indices = np.asarray(self.data["gene_indices"], np.int64)
        self.contexts = self.data["contexts"]
        self.objects: dict[str, Any] = {}
        self.extra: dict[str, Any] = {}
        self.context_of = np.full(len(self.x), -1, np.int64)
        for i, context in enumerate(self.contexts):
            self.context_of[context["indices"][context["valid_mask"]]] = i
        if (self.context_of < 0).any():
            raise ValueError("Some primary cells have no real fixed-context output.")
        self.torch_edges = [torch.as_tensor(c["edge_index"], dtype=torch.long, device=device) for c in self.contexts]
        self.step = 0
        if model == "scnet":
            self.objects["model"] = build_scnet_full(self.x.shape[1], len(self.contexts[0]["indices"]), self.config).to(device)
            ppi_file = Path(self.prepared)/"ppi_edges.npy"
            self.extra["ppi_edges"] = np.load(ppi_file) if ppi_file.exists() else _ppi(self.genes)
            self.ppi_edge = torch.as_tensor(self.extra["ppi_edges"], dtype=torch.long, device=device)
            self.extra["context_means"] = [self.x[c["indices"]].mean(0) for c in self.contexts]
            self.extra["context_stds"] = [np.maximum(self.x[c["indices"]].std(0, ddof=1), 1e-5) for c in self.contexts]
        elif model == "scgae":
            self.objects["model"] = build_scgae_full(self.x.shape[1], len(self.contexts[0]["indices"]), self.config)
        elif model == "scgnn":
            self.native = build_scgnn_modules(self.x.shape[1], self.config)
            self.objects["feature_0"] = self.native["feature"].to(device)
            self.objects["graph_0"] = self.native["graph"].to(device)
            self.extra["cycles"] = 0
            self.extra["stage_graphs"] = {}
            self.extra["cluster_labels"] = {}
        elif model == "cgc":
            self._initialize_cgc()
        elif model in {"gcn", "mlp"}:
            from torch import nn
            from torch_geometric.nn import GCNConv
            class Baseline(nn.Module):
                def __init__(self, input_dim, hidden_dim, latent_dim, graph):
                    super().__init__(); self.graph = graph
                    self.l1 = GCNConv(input_dim, hidden_dim) if graph else nn.Linear(input_dim, hidden_dim)
                    self.l2 = GCNConv(hidden_dim, latent_dim) if graph else nn.Linear(hidden_dim, latent_dim)
                    self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))
                def encode(self, x, edge):
                    h = self.l1(x, edge) if self.graph else self.l1(x)
                    h = torch.relu(h)
                    return self.l2(h, edge) if self.graph else self.l2(h)
            self.objects["model"] = Baseline(self.x.shape[1], self.config["hidden_dim"], self.config["latent_dim"], model=="gcn").to(device)
        else:
            raise ValueError(model)

    def _initialize_cgc(self):
        """Root prepares the same prior/token assets for both pipelines."""
        import torch
        candidates = [Path(self.prepared)/"cgc_priors.npz",Path(self.prepared)/"cgc_assets.npz", Path(self.prepared)/"cgc_inputs.npz"]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"CGCompass selected prior assets missing: {candidates}")
        with np.load(path, allow_pickle=False) as z:
            self.extra["cgc_assets"] = {k: z[k].copy() for k in z.files}
        a = self.extra["cgc_assets"]
        self.extra["cgc_asset_path"] = str(path)
        self.cgc_gene_indices = np.asarray(a.get("gene_indices", a.get("common_gene_indices")), np.int64)
        batch, categories = pd.factorize(self.data["obs"]["batch_capture"].astype(str), sort=True)
        if set(categories)=={"not_available"}:
            raise ValueError("CGCompass DAB requires real technical batch metadata.")
        self.extra["batch_categories"] = categories.tolist(); self.extra["batch_ids"] = batch.astype(np.int64)
        ntokens = int(a.get("vocab_size", a.get("ntokens", 44859)))
        self.objects["model"] = build_cgc_full(ntokens, self.config, native_losses=True, num_batches=len(categories)).to(self.device)
        self.extra["cgc_raw_x"] = self.data["expression"][:, self.cgc_gene_indices].toarray().astype(np.float32)

    def _tensor(self, x, dtype=None):
        import torch
        return torch.as_tensor(np.asarray(x), dtype=dtype or torch.float32, device=self.device)

    def _context_x(self, block, changed=None):
        ctx = self.contexts[block]
        x = self.x[ctx["indices"]].copy()
        if changed is not None:
            q, row = changed
            positions = np.flatnonzero(ctx["indices"] == q)
            x[positions] = row
        return x

    def _scgnn_transform(self, x, indices, until=None):
        """Replay frozen feature/cluster decoders; no refitting or cache bypass."""
        import torch
        cycles = self.extra["cycles"] if until is None else until
        value = x
        for cycle in range(cycles + 1):
            feature = self.objects[f"feature_{cycle}"]
            z, reconstruction = feature(value)
            if cycle == cycles:
                return z, reconstruction
            labels = self.extra["cluster_labels"][str(cycle+1)][indices]
            next_value = torch.empty_like(reconstruction)
            for label in np.unique(labels):
                mask_np = labels == label
                mask = torch.as_tensor(mask_np, device=self.device)
                module = self.objects[f"cluster_{cycle+1}_{int(label)}"]
                next_value[mask] = module(reconstruction[mask])[1]
            value = next_value
        raise AssertionError("unreachable")

    def _cgc_batch(self, rows, changed=None, mask=False):
        import torch
        from asd_ndd.gnn_benchmark.encoders import cgc_bin_values
        a = self.extra["cgc_assets"]
        x = self.extra["cgc_raw_x"][rows].copy()
        if changed is not None:
            q, common_row = changed
            x[np.asarray(rows)==q] = common_row[self.cgc_gene_indices]
        values_np = cgc_bin_values(x)
        token_ids = np.asarray(a.get("token_ids", a.get("gene_token_ids")), np.int64)
        if len(token_ids) == len(self.cgc_gene_indices):
            token_ids = np.r_[1, token_ids]
        if values_np.shape[1] == len(self.cgc_gene_indices):
            values_np = np.c_[np.zeros(len(rows), np.float32), values_np]
        values = self._tensor(values_np)
        truth = values.clone()
        positions = torch.zeros_like(values, dtype=torch.bool)
        if mask:
            positions[:, 1:] = torch.rand_like(values[:, 1:]) < .4
            if not positions.any(): positions[0, 1] = True
            values = values.masked_fill(positions, -3)
        edge = np.asarray(a.get("edge_index", a.get("gene_edge_index")), np.int64)
        attr = np.asarray(a.get("edge_attr", a.get("gene_edge_attr")), np.float32)
        if attr.shape[0] != 3 and attr.shape[1] == 3: attr = attr.T
        width = len(token_ids)
        edge_b = np.concatenate([edge + i*width for i in range(len(rows))], axis=1)
        attr_b = np.tile(attr, (1, len(rows)))
        text = np.asarray(a.get("text_embeddings", a.get("gene_embeddings", a.get("embeddings"))), np.float32)
        if text.shape[0] == len(self.cgc_gene_indices): text = np.vstack([np.zeros((1,768),np.float32), text])
        args = dict(src=self._tensor(np.tile(token_ids,(len(rows),1)), torch.long), values=values,
            embed=self._tensor(np.tile(text[None], (len(rows),1,1))),
            src_key_padding_mask=torch.zeros_like(values,dtype=torch.bool),
            batch_labels=self._tensor(self.extra["batch_ids"][rows],torch.long),
            edge_index=self._tensor(edge_b,torch.long), edge_attr=self._tensor(attr_b))
        return args, truth, positions

    def encode_context(self, block, changed=None):
        import torch
        ctx = self.contexts[block]
        x_np = self._context_x(block, changed)
        if self.model_name == "scgae":
            import tensorflow as tf
            model = self.objects["model"]
            a = _adjacency(ctx["edge_index"], len(x_np))
            adj = tf.sparse.from_dense(a)
            return np.asarray(model.encoder([x_np, adj], training=False),np.float32)
        if self.model_name == "cgc":
            rows = ctx["indices"]
            result=[]
            common_change=None
            if changed is not None:
                q, _ = changed
                common_change=self.extra.pop("_changed_common",None)
            for start in range(0,len(rows),8):
                ids=rows[start:start+8]
                args,_,_=self._cgc_batch(ids, changed=common_change, mask=False)
                result.append(torch.nn.functional.normalize(self.objects["model"](**args)["cell_emb"],dim=1).detach().cpu().numpy())
            return np.concatenate(result)
        x=self._tensor(x_np)
        if self.model_name == "scnet":
            x=(x-self._tensor(self.extra["context_means"][block]))/self._tensor(self.extra["context_stds"][block])
            module=self.objects["model"]
            mutual=module.encoder(x.T,self.torch_edges[block],self.ppi_edge)
            return module.cols_encoder(mutual.T,self.torch_edges[block],infrance=True).detach().cpu().numpy()
        if self.model_name == "scgnn":
            z,_=self._scgnn_transform(x,ctx["indices"])
            stage=str(self.extra["cycles"])
            edges=self.extra["stage_graphs"].get(stage)
            edge=self._tensor(edges[block] if edges is not None else ctx["edge_index"],torch.long)
            return self.objects[f"graph_{stage}"](z,edge,use_GAT=True)[0].detach().cpu().numpy()
        return self.objects["model"].encode(x,self.torch_edges[block]).detach().cpu().numpy()

    def eval(self):
        for obj in self.objects.values():
            if hasattr(obj,"eval"): obj.eval()

    def encode_all(self):
        import torch
        self.eval(); output=None
        with torch.no_grad():
            for i,ctx in enumerate(self.contexts):
                z=self.encode_context(i)
                if output is None: output=np.zeros((len(self.x),z.shape[1]),np.float32)
                output[ctx["indices"][ctx["valid_mask"]]]=z[ctx["valid_mask"]]
        if output is None or not np.isfinite(output).all():
            raise FloatingPointError("Invalid complete-cohort embedding.")
        return output

    def reencode(self, query_index, modified_count_row, normalization="library_fixed"):
        import torch
        q=int(query_index)
        common=transform_common_count_row(self.data,q,modified_count_row,normalization,hvg=False)
        if self.model_name=="cgc":
            self.eval()
            with torch.no_grad():
                args,_,_=self._cgc_batch(np.array([q]),changed=(q,common),mask=False)
                module=self.objects["model"]
                hidden=module._encode(**args)
                return torch.nn.functional.normalize(module._get_cell_emb_from_layer(hidden),dim=1)[0].detach().cpu().numpy()
        x=common[self.gene_indices]
        block=int(self.context_of[q]); self.eval()
        if self.model_name=="cgc":self.extra["_changed_common"]=(q,common)
        with torch.no_grad():z=self.encode_context(block,(q,x))
        local=np.flatnonzero(self.contexts[block]["indices"]==q)[0]
        return np.asarray(z[local],np.float32)

    def save(self, out: Path, updates: int):
        import torch
        states={}
        for name,obj in self.objects.items():
            if self.model_name=="scgae":
                states[name]={k:getattr(obj,k).get_weights() for k in ["encoder","decoderA","decoderX"]}
            else:states[name]={k:v.detach().cpu() for k,v in obj.state_dict().items()}
        extra={k:v for k,v in self.extra.items() if not k.startswith("_")}
        checkpoint=dict(version=1,pipeline="P1",model=self.model_name,seed=self.seed,
            prepared=self.prepared,config=self.config,states=states,extra=extra,updates=updates,
            execution_gene_indices=self.gene_indices,execution_manifest=self.data["execution_manifest"])
        tmp=out/"checkpoint.pt.tmp";torch.save(checkpoint,tmp);tmp.replace(out/"checkpoint.pt")


def load_runtime(run_dir, prepared_dir=None, device="cpu"):
    if device=="cpu":
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
    state=torch.load(Path(run_dir)/"checkpoint.pt",map_location="cpu",weights_only=False)
    runtime=NativeRuntime(prepared_dir or state["prepared"],state["model"],state["seed"],device,state["config"])
    if "execution_gene_indices" in state and not np.array_equal(state["execution_gene_indices"],runtime.gene_indices):
        raise ValueError("Prepared execution gene order changed after this checkpoint was trained.")
    if "execution_manifest" in state and state["execution_manifest"] != runtime.data["execution_manifest"]:
        raise ValueError("Prepared execution features/contexts changed after checkpoint fitting.")
    runtime.extra=state["extra"]
    if runtime.model_name=="scnet":
        runtime.ppi_edge=runtime._tensor(runtime.extra["ppi_edges"],torch.long)
    if runtime.model_name=="cgc":
        a=runtime.extra["cgc_assets"]
        runtime.cgc_gene_indices=np.asarray(a.get("gene_indices",a.get("common_gene_indices")),np.int64)
    if runtime.model_name=="scgnn":
        for name in state["states"]:
            if name.startswith("feature_"):obj=build_scgnn_modules(runtime.x.shape[1],runtime.config)["feature"]
            elif name.startswith("graph_"):obj=build_scgnn_modules(runtime.x.shape[1],runtime.config)["graph"]
            else:obj=runtime.native["cluster_class"](runtime.x.shape[1])
            runtime.objects[name]=obj.to(device)
    for name,weights in state["states"].items():
        if runtime.model_name=="scgae":
            for key,arrays in weights.items():getattr(runtime.objects[name],key).set_weights(arrays)
        else:runtime.objects[name].load_state_dict(weights)
    runtime.step=state["updates"];runtime.eval()
    return runtime


def load_predictor(run_dir, prepared_dir=None):
    return load_runtime(run_dir,prepared_dir).reencode


def _scnet_loss(runtime, block):
    """Official three native terms, with a defined zero-variance correlation.

    Undefined corrcoef(0,0) is set to zero with an epsilon-normalized dot product;
    the definition equals Pearson correlation for nonconstant rows. Native cell
    splitting does not produce a globally pruned graph, so attention history is
    not accumulated across unrelated local contexts.
    """
    import torch
    import torch.nn.functional as F
    from torch_geometric.utils import negative_sampling
    ctx=runtime.contexts[block]; model=runtime.objects["model"]
    x=runtime._tensor(runtime._context_x(block))
    x=(x-runtime._tensor(runtime.extra["context_means"][block]))/runtime._tensor(runtime.extra["context_stds"][block])
    mutual=model.encoder(x.T,runtime.torch_edges[block],runtime.ppi_edge)
    rz=model.rows_encoder(mutual,runtime.ppi_edge)
    row_loss=model.recon_loss(rz,runtime.ppi_edge,sig=True)
    cz=model.cols_encoder(mutual.T,runtime.torch_edges[block],infrance=True)
    out=model.feature_decodr(cz)
    out=(out-out.mean(0))/(out.std(0)+1e-15)
    centered=out.T-out.T.mean(1,keepdim=True)
    normalized=centered/(centered.square().sum(1,keepdim=True)+1e-8).sqrt()
    corr=(normalized@normalized.T).clamp(-1,1)
    negative=negative_sampling(runtime.ppi_edge,num_nodes=len(runtime.genes))
    p=corr[runtime.ppi_edge[0],runtime.ppi_edge[1]].sigmoid()
    q=corr[negative[0],negative[1]].sigmoid()
    reg=-torch.log(p+1e-15).mean()-torch.log(1-q+1e-15).mean()
    valid=torch.as_tensor(ctx["valid_mask"],device=runtime.device)
    mse=F.mse_loss(out[valid],x[valid])
    return row_loss+mse+reg,dict(ppi=float(row_loss.detach()),expression=float(mse.detach()),ppi_expression_regularizer=float(reg.detach()))


def _native_step_loop(runtime, updates, progress):
    import torch
    import torch.nn.functional as F
    model=runtime.objects["model"]
    learning_rate=1e-4 if runtime.model_name=="scnet" else 1e-3
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate,weight_decay=1e-5 if runtime.model_name=="scnet" else 0)
    for step in range(1,updates+1):
        block=(step-1)%len(runtime.contexts); ctx=runtime.contexts[block]
        model.train();optimizer.zero_grad(set_to_none=True)
        if runtime.model_name=="scnet":
            loss,parts=_scnet_loss(runtime,block)
        elif runtime.model_name=="cgc":
            rng=np.random.default_rng(runtime.seed+step)
            rows=rng.choice(len(runtime.x),size=min(8,len(runtime.x)),replace=False)
            args,truth,mask=runtime._cgc_batch(rows,mask=True)
            output=model(**args)
            mvg=F.mse_loss(output["mlm_output"][mask],truth[mask])
            mvc=F.mse_loss(output["mvc_output"],truth)
            ecs=output["loss_ecs"]
            dab=F.cross_entropy(output["dab_output"],args["batch_labels"])
            loss=mvg+mvc+10*ecs+dab
            parts={name:float(term.detach()) for name,term in [("MVG",mvg),("MVC",mvc),("ECS",ecs),("DAB",dab)]}
        else:
            x=runtime._tensor(runtime._context_x(block))
            z=model.encode(x,runtime.torch_edges[block]);recon=model.decoder(z)
            valid=torch.as_tensor(ctx["valid_mask"],device=runtime.device)
            loss=F.mse_loss(recon[valid],x[valid]);parts=dict(expression=float(loss.detach()))
        if not torch.isfinite(loss):raise FloatingPointError(f"Nonfinite {runtime.model_name} native loss at {step}")
        loss.backward();optimizer.step();runtime.step=step
        progress.update(step,"native_joint_loss",float(loss.detach()),parts)


def _train_scgae(runtime, updates, progress, threads):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    tf.random.set_seed(runtime.seed)
    model=runtime.objects["model"]
    variables=model.encoder.trainable_weights+model.decoderA.trainable_weights+model.decoderX.trainable_weights
    optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3)
    adjacencies=[]
    targets=[]
    for ctx in runtime.contexts:
        a=_adjacency(ctx["edge_index"],len(ctx["indices"]))
        adjacencies.append(tf.sparse.from_dense(a));targets.append(a)
    @tf.function(reduce_retracing=True)
    def train_step(x,a,target,valid):
        with tf.GradientTape() as tape:
            z=model.encoder([x,a],training=True)
            out_x=model.decoderX(z,training=True)
            out_a=model.decoderA(z,training=True)
            expression=tf.reduce_mean(tf.square(tf.boolean_mask(out_x-x,valid)))
            delta_a=tf.boolean_mask(tf.boolean_mask(out_a-target,valid,axis=0),valid,axis=1)
            adjacency=tf.reduce_mean(tf.square(delta_a))
            loss=expression+.4*adjacency
        grads=tape.gradient(loss,variables)
        optimizer.apply_gradients([(g,v) for g,v in zip(grads,variables) if g is not None])
        return loss,expression,adjacency
    for step in range(1,updates+1):
        block=(step-1)%len(runtime.contexts);ctx=runtime.contexts[block]
        loss,lx,la=train_step(runtime._context_x(block),adjacencies[block],targets[block],ctx["valid_mask"])
        runtime.step=step
        progress.update(step,"native_expression_plus_adjacency",float(loss),dict(expression=float(lx),adjacency=float(la)))


def _graph_stage(runtime, cycle, n_steps, progress):
    import torch
    import torch.nn.functional as F
    from torch import optim
    module=runtime.objects[f"graph_{cycle}"]
    optimizer=optim.Adam(module.parameters(),lr=1e-2)
    graphs=[]; features=[]
    runtime.eval()
    with torch.no_grad():
        for ctx in runtime.contexts:
            z,_=runtime._scgnn_transform(runtime._tensor(runtime.x[ctx["indices"]]),ctx["indices"],until=cycle)
            zn=z.detach().cpu().numpy()
            graph=_knn_edge(zn,k=min(25,len(zn)-1))
            graphs.append(graph);features.append(z.detach())
    runtime.extra["stage_graphs"][str(cycle)]=graphs
    for local_step in range(n_steps):
        block=local_step%len(runtime.contexts);ctx=runtime.contexts[block]
        edge=runtime._tensor(graphs[block],torch.long)
        truth=runtime._tensor(_adjacency(graphs[block],len(ctx["indices"])))
        valid=torch.as_tensor(ctx["valid_mask"],device=runtime.device)
        module.train();optimizer.zero_grad(set_to_none=True)
        _,_,reconstruction=module(features[block],edge,use_GAT=True)
        loss=F.binary_cross_entropy_with_logits(reconstruction[valid][:,valid],truth[valid][:,valid])
        loss.backward();optimizer.step();runtime.step+=1
        progress.update(runtime.step,f"graph_{cycle}",float(loss.detach()),dict(adjacency_BCE=float(loss.detach())))


def _feature_stage(runtime, cycle, n_steps, progress, inputs):
    import torch
    import torch.nn.functional as F
    module=runtime.objects[f"feature_{cycle}"]
    optimizer=torch.optim.Adam(module.parameters(),lr=1e-3)
    for local_step in range(n_steps):
        block=local_step%len(runtime.contexts);ctx=runtime.contexts[block]
        real=ctx["indices"][ctx["valid_mask"]]
        x=runtime._tensor(inputs[real])
        module.train();optimizer.zero_grad(set_to_none=True)
        _,recon=module(x)
        # Official default load_LTMG=None returns a zero TRS matrix. We do not
        # pretend to have fitted LTMG. This is exactly its pre-EM loss choice.
        loss=F.mse_loss(recon,x,reduction="sum")*(.1 if cycle==0 else 1.)
        loss.backward();optimizer.step();runtime.step+=1
        progress.update(runtime.step,f"feature_{cycle}",float(loss.detach()),dict(LTMG_fitted=False,TRS="official_default_zero"))


def _scgnn_complete_features(runtime,cycle):
    import torch
    features=np.zeros((len(runtime.x),128),np.float32)
    reconstructed=np.zeros_like(runtime.x)
    runtime.eval()
    with torch.no_grad():
        for ctx in runtime.contexts:
            z,r=runtime._scgnn_transform(runtime._tensor(runtime.x[ctx["indices"]]),ctx["indices"],until=cycle)
            valid=ctx["valid_mask"];ids=ctx["indices"][valid]
            features[ids]=z.detach().cpu().numpy()[valid]
            reconstructed[ids]=r.detach().cpu().numpy()[valid]
    return features,reconstructed


def _cluster_stage(runtime,cycle,n_steps,progress):
    import torch
    from sklearn.cluster import KMeans
    import igraph as ig
    _,reconstructed=_scgnn_complete_features(runtime,cycle-1)
    runtime.eval()
    embeddings=np.zeros((len(runtime.x),runtime.config["latent_dim"]),np.float32)
    global_edges=[]
    with torch.no_grad():
        for block,ctx in enumerate(runtime.contexts):
            z=runtime.encode_context(block)
            embeddings[ctx["indices"][ctx["valid_mask"]]]=z[ctx["valid_mask"]]
            e=runtime.extra["stage_graphs"][str(cycle-1)][block]
            src=ctx["indices"][e[0]];dst=ctx["indices"][e[1]]
            global_edges.extend(zip(src.tolist(),dst.tolist()))
    graph=ig.Graph(n=len(runtime.x),edges=global_edges,directed=False)
    graph.simplify(multiple=True,loops=True)
    ig.set_random_number_generator(random.Random(runtime.seed+cycle))
    k_louvain=len(graph.community_multilevel())
    k=max(2,min(30,round(k_louvain*.5)))
    labels=KMeans(n_clusters=k,random_state=0,n_init=10).fit_predict(embeddings)
    runtime.extra["cluster_labels"][str(cycle)]=labels
    cluster_class=runtime.native["cluster_class"]
    native_loss=runtime.native["native_loss_function_graph"]
    adjacency=sparse.csr_matrix((np.ones(len(global_edges),np.float32),np.asarray(global_edges).T),shape=(len(runtime.x),len(runtime.x)))
    adjacency.data[:]=1
    sums=np.asarray(adjacency.sum(1)).ravel();adjacency=sparse.diags(1/np.maximum(sums,1))@adjacency
    result=np.zeros_like(runtime.x)
    for label in range(k):
        rows=np.flatnonzero(labels==label)
        model=cluster_class(runtime.x.shape[1]).to(runtime.device)
        model.load_state_dict(runtime.objects[f"feature_{cycle-1}"].state_dict())
        runtime.objects[f"cluster_{cycle}_{label}"]=model
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        # Full inferred cluster in each stage update preserves the native
        # graph/celltype regularizer rather than truncating it to arbitrary cells.
        x=runtime._tensor(reconstructed[rows]);original=runtime._tensor(runtime.x[rows])
        reg=dict(graph_regu=runtime._tensor(adjacency[rows][:,rows].toarray()),
            celltype_regu=runtime._tensor(np.full((len(rows),len(rows)),1/len(rows),np.float32)),
            x_dropout=original,LTMG_regu=torch.zeros_like(x))
        count=n_steps//k+int(label<n_steps%k)
        for _ in range(count):
            model.train();optimizer.zero_grad(set_to_none=True)
            _,recon=model(x)
            loss=native_loss(recon,x,regulationMatrix=reg,regularizer_type="Celltype",param=dict(n_feature_orig=runtime.x.shape[1]))
            loss=loss+sum(p.abs().sum() for p in model.parameters())
            loss.backward();optimizer.step();runtime.step+=1
            progress.update(runtime.step,f"cluster_{cycle}_{label}",float(loss.detach()),dict(cluster_count=k,cluster_cells=len(rows)))
        model.eval()
        with torch.no_grad():result[rows]=model(x)[1].detach().cpu().numpy()
    return result


def _train_scgnn(runtime,updates,progress):
    # Short preflight explicitly checks only initial stages; production uses
    # the pre-registered two completed EM cycles and exactly 3,000 updates.
    if updates<12:
        n_feature=max(1,updates//2);n_graph=updates-n_feature
        _feature_stage(runtime,0,n_feature,progress,runtime.x)
        _graph_stage(runtime,0,n_graph,progress)
        return
    f0=updates//6;g0=updates//6
    per=(updates-f0-g0)//2
    residual=updates-f0-g0-2*per
    _feature_stage(runtime,0,f0,progress,runtime.x)
    _graph_stage(runtime,0,g0,progress)
    for cycle in [1,2]:
        budget=per+(residual if cycle==2 else 0)
        cluster_steps=budget//2;feature_steps=(budget-cluster_steps)//2;graph_steps=budget-cluster_steps-feature_steps
        x_input=_cluster_stage(runtime,cycle,cluster_steps,progress)
        fresh=build_scgnn_modules(runtime.x.shape[1],runtime.config)
        runtime.objects[f"feature_{cycle}"]=fresh["feature"].to(runtime.device)
        runtime.objects[f"feature_{cycle}"].load_state_dict(runtime.objects[f"feature_{cycle-1}"].state_dict())
        runtime.objects[f"graph_{cycle}"]=fresh["graph"].to(runtime.device)
        runtime.extra["cycles"]=cycle
        _feature_stage(runtime,cycle,feature_steps,progress,x_input)
        _graph_stage(runtime,cycle,graph_steps,progress)


def run(prepared,model,seed,updates,out,device="cpu",threads=4):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/"manifest.json").exists() and (out/"embedding.npy").exists():
        previous=json.loads((out/"manifest.json").read_text())
        if previous.get("status")=="complete" and previous["optimizer_updates"]==updates and previous["seed"]==seed and previous["model"]==model:
            return out
        if previous.get("status")=="complete":
            raise ValueError("Output already contains a completed different P1 configuration; use a new run directory.")
    if device=="cpu":os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    if model=="scgae":
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS",str(threads))
        os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
        import tensorflow as tf
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    _seed(seed,threads)
    if model=="scgae":
        tf.keras.utils.set_random_seed(seed)
    progress=Progress(out,model,seed,updates)
    try:
        runtime=NativeRuntime(prepared,model,seed,device)
        if model=="scgae":_train_scgae(runtime,updates,progress,threads)
        elif model=="scgnn":_train_scgnn(runtime,updates,progress)
        else:_native_step_loop(runtime,updates,progress)
        if runtime.step!=updates:raise AssertionError((runtime.step,updates))
        runtime.save(out,updates)
        embedding=runtime.encode_all()
        np.save(out/"embedding.npy",embedding)
        q=0
        no_op=runtime.reencode(q,runtime.data["counts"].getrow(q),"library_fixed")
        delta=float(np.max(np.abs(no_op-embedding[q])))
        if not np.allclose(no_op,embedding[q],rtol=2e-4,atol=2e-5):
            raise AssertionError(f"Frozen original input is not reproduced: {delta}")
        manifest=dict(status="complete",pipeline="P1",model=model,model_label=MODEL_NAMES[model],
            dataset=runtime.data["manifest"]["dataset"],seed=seed,optimizer_updates=updates,
            prepared=str(Path(prepared).resolve()),embedding_shape=list(embedding.shape),
            fitting_scope="full_primary_cohort_label_free_transductive_fixed_context_budget_variant",
            native_objectives_preserved=True,pretrained_checkpoint_loaded=False,diagnosis_used_in_encoder_loss=False,
            execution_manifest=runtime.data["execution_manifest"],architecture=runtime.config,
            sources=source_provenance(),frozen_reencode_noop_max_abs=delta,
            implementation_sha256=IMPLEMENTATION_SHA256,
            convergence_status="fixed_budget_completed_not_a_demonstration_of_convergence",
            adaptations=["512-gene predeclared target-reserved panel","fixed 256-cell PCA contexts; bounded graph approximation",
                "smaller hidden dimensions; not a full published-model reproduction","tail fillers are context only; excluded from direct cell targets and output"],
            native_loss_details={"scnet":"PPI edges + expression MSE + epsilon-stable Pearson/PPI regularizer; no integrated pruning in native cell-split mode",
                "scgnn":"official Feature/Cluster/GAT modules and losses; default unfit TRS=0; two native-stage budget cycles",
                "scgae":"official GAT/DBL/MLP representation objective 0.4 adjacency MSE + expression MSE",
                "cgc":"official MVG + MVC + 10 ECS + DAB; 40% masks; technical batch_capture; fixed gene prior topology",
                "gcn":"two-layer GCN + expression decoder MSE","mlp":"two-layer MLP + expression decoder MSE"}[model],
            elapsed_seconds=round(time.time()-progress.start,3),state="completed")
        if model=="scnet":
            manifest["frozen_ppi_edges"]=int(runtime.extra["ppi_edges"].shape[1])
            manifest["frozen_ppi_sha256"]=__import__("hashlib").sha256(runtime.extra["ppi_edges"].tobytes()).hexdigest()
        write_json(out/"manifest.json",manifest)
        progress.update(updates,"complete",None,state="complete")
        return out
    except Exception as exc:
        write_json(out/"status.json",dict(state="failed",model=model,seed=seed,completed_updates=progress.step,
            requested_updates=updates,error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc(),updated_at_unix=time.time()))
        raise
    finally:
        progress.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True);parser.add_argument("--model",required=True,choices=list(MODEL_NAMES))
    parser.add_argument("--seed",type=int,default=20261111);parser.add_argument("--updates",type=int,default=3000)
    parser.add_argument("--out",required=True);parser.add_argument("--device",default="cpu");parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args(argv)
    run(args.prepared,args.model,args.seed,args.updates,args.out,args.device,args.threads)


if __name__=="__main__":main()
