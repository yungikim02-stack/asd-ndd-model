#!/usr/bin/env python3
"""Compare native Spektral0.6 and exact Torch sparse edge/head semantics."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"Common/src"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]="2"
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    import numpy as np
    import tensorflow as tf
    import torch
    from asd_ndd.gnn_benchmark.encoders import build_scgae_full
    from asd_ndd.gnn_benchmark.execution import load_execution_data
    from asd_ndd.gnn_benchmark.scgae_torch import Spektral06GraphAttention
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    # Loading the actual scGAE factory also installs its NumPy/API compatibility.
    native=build_scgae_full(16,256)
    native_layer=next(l for l in native.encoder.layers if type(l).__name__=="GraphAttention")
    layer_class=type(native_layer)
    tf.keras.utils.set_random_seed(20261111)
    torch.set_num_threads(2)
    data=load_execution_data(args.prepared)
    context=data["contexts"][-1]
    x=np.asarray(data["x"])[context["indices"],:16].copy()
    base=context["edge_index"]
    # Force asymmetric orientations, missing/duplicate loops, duplicate off-
    # diagonal entries and arbitrary sparse values. No clinical result is made.
    directed=base[:,base[0]>base[1]][:,:511]
    loops=np.array([[0,0,13,29],[0,0,13,29]],np.int64)
    edge=np.concatenate([directed,directed[:,:9],loops],axis=1)
    values=np.linspace(.1,7.,edge.shape[1],dtype=np.float32)
    adjacency=tf.sparse.reorder(tf.SparseTensor(edge[::-1].T,values,[256,256]))
    cases=[]
    for heads,concat in [(1,True),(3,True),(3,False)]:
        tf_layer=layer_class(channels=7,attn_heads=heads,concat_heads=concat,activation="elu",dropout_rate=.5)
        tf_layer([tf.zeros_like(tf.constant(x)),adjacency],training=False)
        port=Spektral06GraphAttention.from_tensorflow(tf_layer).eval()
        tf_x=tf.Variable(x)
        names=["kernel","attn_kernel_self","attn_kernel_neighs","bias"]
        with tf.GradientTape() as tape:
            tz=tf_layer([tf_x,adjacency],training=False)
            loss=tf.reduce_mean(tf.square(tz))
        gradients=tape.gradient(loss,[getattr(tf_layer,n) for n in names]+[tf_x])
        px=torch.tensor(x,requires_grad=True)
        pz=port(px,torch.tensor(edge))
        pz.square().mean().backward()
        checks=[]
        for name,expected in zip(names,gradients[:-1]):
            actual=getattr(port,name).grad.numpy();expected=tf.convert_to_tensor(expected).numpy()
            checks.append({"parameter":name,"max_abs_error":float(np.max(np.abs(actual-expected))),
                           "passed":bool(np.allclose(actual,expected,atol=1e-5,rtol=1e-5))})
        out_error=float(np.max(np.abs(tz.numpy()-pz.detach().numpy())))
        inp_error=float(np.max(np.abs(gradients[-1].numpy()-px.grad.numpy())))
        cases.append({"heads":heads,"concat_heads":concat,"output_max_abs_error":out_error,
                      "input_gradient_max_abs_error":inp_error,"parameter_gradients":checks,
                      "passed":out_error<1e-5 and inp_error<1e-5 and all(c["passed"] for c in checks)})
    result={"status":"passed" if all(c["passed"] for c in cases) else "failed",
            "sparse_edges_are_asymmetric":True,"duplicate_offdiagonal_retained":True,
            "diagonal_replaced_by_one_loop":True,"arbitrary_sparse_values_ignored":True,
            "fixture":"actual last 256-cell context, first16 expression genes; deliberately altered edge semantics",
            "cases":cases,"port_source_sha256":sha256_file(ROOT/"Common/src/asd_ndd/gnn_benchmark/scgae_torch.py")}
    write_json(args.out,result)
    print(json.dumps(result,indent=2),flush=True)
    if result["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
