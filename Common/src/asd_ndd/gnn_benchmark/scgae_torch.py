"""Mathematical PyTorch port of Spektral 0.6 GraphAttention's sparse path.

This module does NOT use PyG GATConv. It keeps the native parameter layouts,
attention equations, loop handling, segment-softmax epsilon, attention dropout,
bias placement and head reduction. The two-layer scGAE encoder is copied from an
actually constructed TensorFlow encoder; Torch initialization is not substituted
for the TensorFlow initialization. Adoption by a production runner is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def canonical_sparse_edges(edge_index: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Native sparse_add_self_loops: replace diagonal, then reorder target/source.

    Input follows source,target convention. Non-diagonal duplicate entries are
    retained, exactly as Spektral's SparseTensor-index implementation does.
    Sparse adjacency VALUES are not used by native sparse GraphAttention.
    """
    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape 2×E in source,target order.")
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n_nodes):
        raise ValueError("Graph index lies outside its feature matrix.")
    off_diagonal = edge_index[:, edge_index[0] != edge_index[1]]
    loop = torch.arange(n_nodes, dtype=torch.long, device=edge_index.device)
    edges = torch.cat([off_diagonal, torch.stack([loop, loop])], dim=1)
    order = torch.argsort(edges[1] * n_nodes + edges[0], stable=True)
    return edges[:, order]


def segment_softmax(values: torch.Tensor, targets: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Spektral ops.unsorted_segment_softmax, including its 1e-9 denominator."""
    index = targets[:, None].expand(-1, values.shape[1])
    maximum = torch.full((n_nodes, values.shape[1]), -torch.inf,
                         dtype=values.dtype, device=values.device)
    maximum = maximum.scatter_reduce(0, index, values, reduce="amax", include_self=True)
    exponent = torch.exp(values - maximum[targets])
    denominator = torch.zeros_like(maximum).scatter_add(0, index, exponent) + 1e-9
    return exponent / denominator[targets]


class Spektral06GraphAttention(nn.Module):
    """Exact sparse-single native GAT equations and native TF weight shapes."""
    def __init__(self, input_dim: int, channels: int, heads: int = 1,
                 concat_heads: bool = True, dropout_rate: float = .5,
                 activation: str = "linear", use_bias: bool = True):
        super().__init__()
        self.input_dim = int(input_dim)
        self.channels = int(channels)
        self.heads = int(heads)
        self.concat_heads = bool(concat_heads)
        self.dropout_rate = float(dropout_rate)
        self.activation = activation
        self.kernel = nn.Parameter(torch.empty(self.input_dim, self.heads, self.channels))
        self.attn_kernel_self = nn.Parameter(torch.empty(self.channels, self.heads, 1))
        self.attn_kernel_neighs = nn.Parameter(torch.empty(self.channels, self.heads, 1))
        output_dim = self.channels * self.heads if concat_heads else self.channels
        self.bias = nn.Parameter(torch.zeros(output_dim)) if use_bias else None
        # Only a safe constructor default. from_tensorflow overwrites every value.
        nn.init.xavier_uniform_(self.kernel.view(self.input_dim, -1))
        nn.init.xavier_uniform_(self.attn_kernel_self.view(self.channels, -1))
        nn.init.xavier_uniform_(self.attn_kernel_neighs.view(self.channels, -1))
        self.copied_from_tensorflow = False

    @classmethod
    def from_tensorflow(cls, layer):
        import tensorflow as tf
        activation = tf.keras.activations.serialize(layer.activation)
        if activation is None:
            activation = "linear"
        if activation not in {"relu", "linear", "elu", "sigmoid", "tanh"}:
            raise ValueError(f"Unsupported native activation: {activation}")
        value = cls(int(layer.kernel.shape[0]), int(layer.channels), int(layer.attn_heads),
                    bool(layer.concat_heads), float(layer.dropout_rate), activation, bool(layer.use_bias))
        with torch.no_grad():
            value.kernel.copy_(torch.from_numpy(layer.kernel.numpy()))
            value.attn_kernel_self.copy_(torch.from_numpy(layer.attn_kernel_self.numpy()))
            value.attn_kernel_neighs.copy_(torch.from_numpy(layer.attn_kernel_neighs.numpy()))
            if value.bias is not None:
                value.bias.copy_(torch.from_numpy(layer.bias.numpy()))
        value.copied_from_tensorflow = True
        return value

    def forward(self, x, edge_index, canonical=False, attention_dropout_mask=None):
        edges = edge_index if canonical else canonical_sparse_edges(edge_index, len(x))
        source, target = edges[0], edges[1]
        h = (x @ self.kernel.reshape(self.input_dim, self.heads * self.channels)).reshape(-1, self.heads, self.channels)
        attention_self = (h * self.attn_kernel_self.permute(2, 1, 0)).sum(-1)
        attention_neighbor = (h * self.attn_kernel_neighs.permute(2, 1, 0)).sum(-1)
        logits = F.leaky_relu(attention_self[target] + attention_neighbor[source], negative_slope=.2)
        alpha = segment_softmax(logits, target, len(x))
        if self.training:
            if attention_dropout_mask is None:
                alpha = F.dropout(alpha, p=self.dropout_rate, training=True)
            else:
                # Optional shared Bernoulli mask for mathematical training checks.
                # Mask entries must be 0/1; inverted dropout matches Keras Dropout.
                alpha = alpha * attention_dropout_mask.to(alpha) / (1 - self.dropout_rate)
        messages = alpha[:, :, None] * h[source]
        out = torch.zeros((len(x), self.heads, self.channels), dtype=h.dtype, device=h.device)
        out = out.index_add(0, target, messages)
        out = out.reshape(len(x), -1) if self.concat_heads else out.mean(1)
        if self.bias is not None:
            out = out + self.bias
        if self.activation == "relu":
            out = F.relu(out)
        elif self.activation == "elu":
            out = F.elu(out)
        elif self.activation == "sigmoid":
            out = torch.sigmoid(out)
        elif self.activation == "tanh":
            out = torch.tanh(out)
        elif self.activation != "linear":
            raise ValueError(self.activation)
        return out


class ScGAETorchEncoder(nn.Module):
    """Outer input dropout and the exact native encoder's attention layers."""
    def __init__(self, layers, input_dropout=.2):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.input_dropout = float(input_dropout)
        self.output_dim = layers[-1].channels * (layers[-1].heads if layers[-1].concat_heads else 1)

    @classmethod
    def from_tensorflow(cls, encoder):
        import tensorflow as tf
        layers = [layer for layer in encoder.layers if type(layer).__name__ == "GraphAttention"]
        if not layers:
            raise ValueError("Expected native Spektral 0.6 GraphAttention layers, not a different GAT implementation.")
        dropout = [layer for layer in encoder.layers if isinstance(layer, tf.keras.layers.Dropout)]
        rate = float(dropout[0].rate) if dropout else 0.
        result = cls([Spektral06GraphAttention.from_tensorflow(layer) for layer in layers], rate)
        return result

    def forward(self, x, edge_index, canonical=False, dropout_masks=None):
        edges = edge_index if canonical else canonical_sparse_edges(edge_index, len(x))
        if self.training:
            if dropout_masks is not None and "input" in dropout_masks:
                x = x * dropout_masks["input"].to(x) / (1 - self.input_dropout)
            else:
                x = F.dropout(x, p=self.input_dropout, training=True)
        for i, layer in enumerate(self.layers):
            mask = None if dropout_masks is None else dropout_masks.get(f"attention_{i}")
            x = layer(x, edges, canonical=True, attention_dropout_mask=mask)
        return x


def _tf_parameter_pairs(tf_encoder, torch_encoder):
    native = [layer for layer in tf_encoder.layers if type(layer).__name__ == "GraphAttention"]
    result = []
    for i, (a, b) in enumerate(zip(native, torch_encoder.layers)):
        for name in ["kernel", "attn_kernel_self", "attn_kernel_neighs", "bias"]:
            if getattr(b, name, None) is not None:
                result.append((f"layer_{i}.{name}", getattr(a, name), getattr(b, name)))
    return result


def _fixture_groups(data, context):
    """Real donor labels/bags within this context, for numerical checks only."""
    obs = data["obs"].iloc[context["indices"]].reset_index(drop=True)
    real = np.asarray(context["valid_mask"], bool)
    donors, labels, bags = [], [], []
    for donor in sorted(set(obs.loc[real, "donor_id"])):
        rows = np.flatnonzero(real & obs.donor_id.eq(donor).to_numpy())
        if len(rows):
            donors.append(str(donor)); labels.append(int(obs.iloc[rows[0]].y)); bags.append(rows[:min(8, len(rows))])
    if set(labels) != {0, 1}:
        raise ValueError("Fixture context lacks one diagnosis; select another context for the loss check.")
    return donors, np.asarray(labels, np.int64), bags


def validate_cpu(prepared, output=None, seed=20261111, threads=2):
    """Check actual 256-cell contexts, including tail filler, against native TF.

    This is a numerical encoder/loss fixture, not a diagnosis performance study.
    Its donor bags may include multiple cell types; the common-loss formula is
    tested in one numerical stratum and no AUROC is computed.
    """
    import tensorflow as tf
    from .encoders import build_scgae_full, configuration
    from .execution import load_execution_data
    from .data import write_json, sha256_file

    torch.set_num_threads(threads)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    tf.keras.utils.set_random_seed(seed)
    torch.manual_seed(seed)
    data = load_execution_data(prepared)
    n = len(data["contexts"][0]["indices"])
    tf_model = build_scgae_full(data["x"].shape[1], n, configuration()).encoder
    port = ScGAETorchEncoder.from_tensorflow(tf_model).eval()
    tf_head = tf.keras.layers.Dense(1)
    tf_head(tf.zeros((1, port.output_dim)))
    head_kernel = nn.Parameter(torch.from_numpy(tf_head.kernel.numpy()).clone())
    head_bias = nn.Parameter(torch.from_numpy(tf_head.bias.numpy()).clone())
    parameter_pairs = _tf_parameter_pairs(tf_model, port)
    parameter_pairs += [("head.kernel", tf_head.kernel, head_kernel), ("head.bias", tf_head.bias, head_bias)]
    contexts = [0, len(data["contexts"])//2, len(data["contexts"])-1]
    cases = []
    initial_weights = {name: parameter.detach().clone() for name, _, parameter in parameter_pairs}
    for block in contexts:
        context = data["contexts"][block]
        _, y, bags = _fixture_groups(data, context)
        x_np = np.asarray(data["x"])[context["indices"]].copy()
        edge_np = np.asarray(context["edge_index"], np.int64)
        tf_x = tf.Variable(x_np)
        tf_a = tf.sparse.reorder(tf.SparseTensor(edge_np[::-1].T, np.ones(edge_np.shape[1], np.float32), [n,n]))
        with tf.GradientTape() as tape:
            tf_z = tf_model([tf_x, tf_a], training=False)
            tf_bank = tf.stack([tf.reduce_mean(tf.gather(tf_z, bag), axis=0) for bag in bags])[None]
            tf_s = tf.squeeze(tf_head(tf_bank), -1)
            pos = tf.boolean_mask(tf_s, y==1, axis=1)
            neg = tf.boolean_mask(tf_s, y==0, axis=1)
            tf_diag = .5*(tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.ones_like(pos),logits=pos))+
                          tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.zeros_like(neg),logits=neg)))
            tf_rank = tf.reduce_mean(tf.nn.relu(1-(pos[:,:,None]-neg[:,None,:])))
            tf_loss = tf_diag+tf_rank
        tf_gradients = tape.gradient(tf_loss, [v for _,v,_ in parameter_pairs]+[tf_x])
        for _,_,p in parameter_pairs:
            p.grad = None
        torch_x = torch.tensor(x_np, requires_grad=True)
        torch_z = port(torch_x, torch.tensor(edge_np))
        bank = torch.stack([torch_z[bag].mean(0) for bag in bags])[None]
        scores = (bank@head_kernel+head_bias).squeeze(-1)
        yt = torch.tensor(y)
        diag = .5*(F.binary_cross_entropy_with_logits(scores[:,yt==1],torch.ones_like(scores[:,yt==1]))+
                    F.binary_cross_entropy_with_logits(scores[:,yt==0],torch.zeros_like(scores[:,yt==0])))
        # Explicit form, identical to the production common objective.
        rank = F.relu(1-(scores[:,yt==1].unsqueeze(-1)-scores[:,yt==0].unsqueeze(-2))).mean()
        loss = diag+rank
        loss.backward()
        output_error = float(np.max(np.abs(tf_z.numpy()-torch_z.detach().numpy())))
        gradient_rows=[]
        for (name,_,parameter), expected in zip(parameter_pairs,tf_gradients[:-1]):
            actual = parameter.grad.detach().numpy()
            expected = tf.convert_to_tensor(expected).numpy()
            gradient_rows.append({"parameter":name,"max_abs_error":float(np.max(np.abs(actual-expected))),
                                  "passed":bool(np.allclose(actual,expected,atol=1e-5,rtol=1e-5))})
        input_expected=tf_gradients[-1].numpy()
        input_actual=torch_x.grad.detach().numpy()
        input_error=float(np.max(np.abs(input_expected-input_actual)))
        case={"context":block,"cells":n,"real_cells":int(context["valid_mask"].sum()),
              "tail_fillers":int((~context["valid_mask"]).sum()),"diagnosis_groups":len(bags),
              "output_max_abs_error":output_error,"output_passed":bool(np.allclose(tf_z.numpy(),torch_z.detach().numpy(),atol=1e-5,rtol=1e-5)),
              "tf_loss":float(tf_loss),"torch_loss":float(loss.detach()),
              "loss_passed":bool(np.isclose(float(tf_loss),float(loss.detach()),atol=1e-5,rtol=1e-5)),
              "parameter_gradients":gradient_rows,"input_gradient_max_abs_error":input_error,
              "input_gradient_passed":bool(np.allclose(input_expected,input_actual,atol=1e-5,rtol=1e-5))}
        case["passed"]=case["output_passed"] and case["loss_passed"] and case["input_gradient_passed"] and all(r["passed"] for r in gradient_rows)
        cases.append(case)
    unchanged=all(torch.equal(initial_weights[name],parameter.detach()) for name,_,parameter in parameter_pairs)
    result={"status":"passed" if all(c["passed"] for c in cases) and unchanged else "failed",
            "dataset":data["manifest"]["dataset"],"native_backend":"Spektral 0.6 GraphAttention sparse-single",
            "pytorch_uses_PyG_GATConv":False,"native_weights_copied_without_transposition":True,
            "input_dropout":port.input_dropout,"attention_dropout":[l.dropout_rate for l in port.layers],
            "dropout_off_numerical_equivalence":True,"stochastic_training_trajectory_equivalence_claimed":False,
            "adjacency":"source,target COO; remove diagonal/add exactly one loop; sort target/source; ignore sparse values exactly as Spektral",
            "segment_softmax_epsilon":1e-9,"parameters_unchanged_during_validation":unchanged,"cases":cases,
            "port_source_sha256":sha256_file(Path(__file__)),"optimizer_equivalence":"not_tested; prototype only",
            "production_training_or_loader_modified":False}
    if output is not None:
        write_json(output,result)
    return result


def benchmark_full_cohort(prepared, output=None, seed=20261111, threads=2, repeats=3):
    """Compare the actual P2 full-cohort loss/gradients, then time fwd/backward.

    Production modules are imported read-only. No optimizer update is performed;
    these measurements cannot change any production model or saved checkpoint.
    Training-mode timing uses each backend's own dropout RNG, not identical masks.
    """
    import sys
    import tensorflow as tf
    from .execution import load_execution_data
    from .data import write_json, sha256_file
    root=Path(__file__).resolve().parents[4]
    p2_source=root/"GNN_pilot/P2/src"
    if str(p2_source) not in sys.path:
        sys.path.insert(0,str(p2_source))
    from gnn_p2.runtime import TensorFlowEncoder
    from gnn_p2.training import split_sampler,tf_common_loss,torch_common_loss
    torch.set_num_threads(threads)
    tf.keras.utils.set_random_seed(seed)
    torch.manual_seed(seed)
    data=load_execution_data(prepared)
    native=TensorFlowEncoder(data)
    port=ScGAETorchEncoder.from_tensorflow(native.encoder).eval()
    native_head=tf.keras.layers.Dense(1)
    native_head(tf.zeros((1,port.output_dim)))
    head_kernel=nn.Parameter(torch.from_numpy(native_head.kernel.numpy()).clone())
    head_bias=nn.Parameter(torch.from_numpy(native_head.bias.numpy()).clone())
    pairs=_tf_parameter_pairs(native.encoder,port)+[("head.kernel",native_head.kernel,head_kernel),("head.bias",native_head.bias,head_bias)]
    first_split=data["splits"][0]["id"]
    _,_,_,y,_,_,sample=split_sampler(data,first_split,seed,8)
    bags=np.stack([np.stack(row) for row in sample()])
    tf_bags=tf.constant(bags,tf.int64)
    torch_bags=torch.tensor(bags)
    torch_y=torch.tensor(y)
    rows=np.stack([c["indices"] for c in data["contexts"]])
    valid=np.stack([c["valid_mask"] for c in data["contexts"]]).reshape(-1)
    order=np.argsort(rows.reshape(-1)[valid])
    edges=np.concatenate([c["edge_index"]+i*rows.shape[1] for i,c in enumerate(data["contexts"])],axis=1)
    torch_edges=canonical_sparse_edges(torch.tensor(edges),rows.size)
    torch_x=torch.tensor(np.asarray(data["x"])[rows].reshape(-1,data["x"].shape[1]).copy())
    tf_x=tf.constant(np.asarray(data["x"]))
    def torch_objective(training):
        port.train(training)
        for _,_,p in pairs:p.grad=None
        z=port(torch_x,torch_edges,canonical=True)[valid][order]
        bank=z[torch_bags].mean(2)
        logits=(bank@head_kernel+head_bias).squeeze(-1)
        parts=torch_common_loss(logits,torch_y)
        parts[0].backward()
        return z,parts,[p.grad.detach().cpu().numpy().copy() for _,_,p in pairs]
    def native_objective(training):
        with tf.GradientTape() as tape:
            z=native(tf_x,training=training)
            bank=tf.reduce_mean(tf.gather(z,tf_bags),axis=2)
            logits=tf.squeeze(native_head(bank),-1)
            parts=tf_common_loss(tf,logits,y)
        gradients=tape.gradient(parts[0],[v for _,v,_ in pairs])
        return z,parts,[tf.convert_to_tensor(g).numpy() for g in gradients]
    tz,tp,tg=native_objective(False)
    pz,pp,pg=torch_objective(False)
    max_output=float(np.max(np.abs(tz.numpy()-pz.detach().numpy())))
    gradients=[{"parameter":name,"max_abs_error":float(np.max(np.abs(a-b))),
                "passed":bool(np.allclose(a,b,atol=1e-5,rtol=1e-5))}
               for (name,_,_),a,b in zip(pairs,tg,pg)]
    parts=[{"part":name,"native":float(a),"torch":float(b.detach()),
            "passed":bool(np.isclose(float(a),float(b.detach()),atol=1e-5,rtol=1e-5))}
           for name,a,b in zip(["total","BCE","ranking","active_hinge"],tp,pp)]
    timings=[]
    for mode,fn in [("native_tf_eager",native_objective),("torch_exact_sparse",torch_objective)]:
        fn(True)
        start=time.monotonic()
        for _ in range(repeats):fn(True)
        timings.append({"backend":mode,"training_fwd_backward_seconds":(time.monotonic()-start)/repeats})
    passed=max_output<=1e-5 and all(r["passed"] for r in gradients+parts)
    result={"status":"passed" if passed else "failed","dataset":data["manifest"]["dataset"],
            "cells":len(data["x"]),"context_cells":int(rows.size),"edges_including_loops":int(torch_edges.shape[1]),
            "split":first_split,"real_native_P2_bags_and_loss":True,"output_max_abs_error":max_output,
            "loss_parts":parts,"parameter_gradients":gradients,"timings":timings,
            "speedup_vs_tf_eager":timings[0]["training_fwd_backward_seconds"]/timings[1]["training_fwd_backward_seconds"],
            "optimizer_update_performed":False,"dropout_off_gradient_equivalence":passed,
            "training_dropout_RNG_matches":False,"production_core_modified":False,
            "port_source_sha256":sha256_file(Path(__file__))}
    if output is not None:write_json(output,result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seed",type=int,default=20261111)
    parser.add_argument("--benchmark-full",action="store_true")
    args=parser.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]=str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    result=(benchmark_full_cohort(args.prepared,args.out,args.seed,args.threads)
            if args.benchmark_full else validate_cpu(args.prepared,args.out,args.seed,args.threads))
    print(json.dumps(result,indent=2),flush=True)
    if result["status"]!="passed":
        raise SystemExit(1)


if __name__=="__main__":main()
