#!/usr/bin/env python3
"""Read-only saved-checkpoint audit. No optimizer or new training is used."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/"Common/src"),str(ROOT/"GNN_pilot/P1/src")]


def summary(x):
    import numpy as np
    x=np.asarray(x,dtype=np.float64)
    return {"shape":list(x.shape),"min":float(x.min()),"max":float(x.max()),
            "mean":float(x.mean()),"std":float(x.std()),"l2":float(np.linalg.norm(x)),
            "zero_fraction":float(np.mean(x==0)),"finite":bool(np.isfinite(x).all())}


def audit(dataset,run,out):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from asd_ndd.gnn_benchmark.data import write_json,sha256_file
    from gnn_p1.training import load_runtime,_adjacency
    manifest=json.loads((run/"manifest.json").read_text())
    if manifest.get("preprocessing_backend"):
        raise ValueError("This historical audit is only for the archived unscaled checkpoint.")
    runtime=load_runtime(run,device="cpu")
    data=runtime.data
    model=runtime.objects["model"]
    layers=[l for l in model.encoder.layers if type(l).__name__=="GraphAttention"]
    if len(layers)!=2:raise ValueError("Expected two native GraphAttention layers.")
    before=[a.copy() for a in model.encoder.get_weights()+model.decoderA.get_weights()+model.decoderX.get_weights()]
    probe=tf.keras.Model(model.encoder.inputs,[layers[0].output,model.encoder.output])
    z=np.load(run/"embedding.npy").astype(np.float64)
    hidden=np.zeros((len(z),int(layers[0].output_dim)),np.float64)
    preactivation=np.zeros_like(hidden)
    replay=np.zeros_like(z)
    block_rows=[]
    for block,context in enumerate(runtime.contexts):
        x=runtime._context_x(block)
        a=_adjacency(context["edge_index"],len(x))
        adj=tf.sparse.from_dense(a)
        h,q=probe([x,adj],training=False)
        # Native private path returns aggregation before bias and activation.
        # Keras learning_phase is inference here; all dropout is off.
        raw=layers[0]._call_single(tf.constant(x),adj)[0]
        raw=tf.reshape(raw,(len(x),-1))+layers[0].bias
        if not np.allclose(tf.nn.relu(raw).numpy(),h.numpy(),atol=1e-6,rtol=1e-6):
            raise ValueError("Native preactivation reconstruction mismatch.")
        valid=context["valid_mask"];ids=context["indices"][valid]
        hidden[ids]=h.numpy()[valid];preactivation[ids]=raw.numpy()[valid];replay[ids]=q.numpy()[valid]
        block_rows.append({"context":block,"real_cells":int(valid.sum()),"hidden_positive_fraction":float(np.mean(h.numpy()[valid]>0)),
                           "hidden_all_zero_cell_fraction":float(np.mean(np.all(h.numpy()[valid]==0,axis=1))),
                           "preactivation_max":float(raw.numpy()[valid].max())})
    z64=z.astype(np.float64)
    obs=data["obs"].copy();obs["donor_id"]=obs.donor_id.astype(str)
    donor=[];centers=[];type_centers=[]
    for group,part in obs.groupby("donor_id",sort=True):
        rows=part.index.to_numpy();q=z64[rows];norms=np.linalg.norm(q,axis=1)
        center=q.mean(0);centers.append(center)
        donor.append({"donor_id":group,"condition":str(part.iloc[0].condition),"cells":len(rows),
                      "cell_norm_mean":norms.mean(),"cell_norm_min":norms.min(),"cell_norm_max":norms.max(),
                      "within_donor_max_dim_variance":q.var(0).max(),"centroid_norm":np.linalg.norm(center),
                      "unique_cell_vectors":len(np.unique(q,axis=0))})
    for (_,_),part in obs.groupby(["donor_id","cell_type"],sort=True):
        type_centers.append(z64[part.index.to_numpy()].mean(0))
    pd.DataFrame(donor).to_csv(out/f"{dataset}_donor_statistics.tsv",sep="\t",index=False)
    pd.DataFrame(block_rows).to_csv(out/f"{dataset}_context_layers.tsv",sep="\t",index=False)
    final_bias=layers[-1].bias.numpy().astype(np.float64)
    norm=np.linalg.norm(z64,axis=1)
    variables=[{"name":v.name,**summary(v.numpy())} for v in model.encoder.trainable_variables]
    gradient_fixtures=[]
    for block in [0,len(runtime.contexts)//2,len(runtime.contexts)-1]:
        context=runtime.contexts[block];x=tf.constant(runtime._context_x(block))
        target=tf.constant(_adjacency(context["edge_index"],len(x)));adj=tf.sparse.from_dense(target)
        valid=context["valid_mask"]
        variables_native=model.encoder.trainable_weights+model.decoderA.trainable_weights+model.decoderX.trainable_weights
        with tf.GradientTape() as tape:
            q=model.encoder([x,adj],training=False)
            expression=tf.reduce_mean(tf.square(tf.boolean_mask(model.decoderX(q,training=False)-x,valid)))
            delta=model.decoderA(q,training=False)-target
            adjacency=tf.reduce_mean(tf.square(tf.boolean_mask(tf.boolean_mask(delta,valid,axis=0),valid,axis=1)))
            loss=expression+.4*adjacency
        gradients=tape.gradient(loss,variables_native)
        rows=[{"name":v.name,"present":g is not None,"gradient_norm":float(tf.linalg.global_norm([g])) if g is not None else None}
              for v,g in zip(variables_native,gradients)]
        # Merely observe training-mode activations with fixed weights; no update.
        ht,zt=probe([x,adj],training=True)
        gradient_fixtures.append({"context":block,"eval_loss":float(loss),"expression_MSE":float(expression),
                                  "adjacency_MSE":float(adjacency),"gradients":rows,
                                  "training_mode_hidden_positive_fraction":float(np.mean(ht.numpy()[valid]>0)),
                                  "training_mode_unique_embedding_vectors":len(np.unique(zt.numpy()[valid],axis=0))})
    after=model.encoder.get_weights()+model.decoderA.get_weights()+model.decoderX.get_weights()
    unchanged=all(np.array_equal(a,b) for a,b in zip(before,after))
    if not unchanged:raise ValueError("Audit unexpectedly mutated saved model variables.")
    x=np.asarray(data["x"],np.float64)
    result={"dataset":dataset,"run":str(run),"checkpoint_sha256":sha256_file(run/"checkpoint.pt"),
            "embedding_sha256":sha256_file(run/"embedding.npy"),"zero_optimizer_updates_performed":True,
            "checkpoint_weights_unchanged":unchanged,"stored_embedding_replay_max_abs_error":float(np.max(np.abs(z-replay))),
            "cell_embedding":{"cells":len(z),"dim":z.shape[1],"exact_unique_vectors":len(np.unique(z,axis=0)),
                              "zero_vector_fraction":float(np.mean(np.all(z==0,axis=1))),
                              "zero_centered_vector_fraction":float(np.mean(np.all(z==z[0],axis=1))),
                              "max_dimension_variance_float64":float(z.var(0).max()),
                              "row_minus_first_max_abs":float(np.abs(z-z[0]).max()),
                              "norm_quantiles":np.quantile(norm,[0,.25,.5,.75,1]).tolist(),
                              "norm_below_1e_8_fraction":float(np.mean(norm<1e-8))},
            "donor_embedding":{"groups":len(centers),"max_dim_variance":float(np.var(centers,axis=0).max()),
                               "donor_celltype_max_dim_variance":float(np.var(type_centers,axis=0).max())},
            "first_hidden":{"all_zero_cell_fraction":float(np.mean(np.all(hidden==0,axis=1))),
                            "positive_element_fraction":float(np.mean(hidden>0)),
                            "never_active_units":int(np.sum(np.all(hidden==0,axis=0))),
                            "preactivation":summary(preactivation)},
            "encoder_output_vs_final_bias_max_abs_error":float(np.max(np.abs(z64-final_bias))),
            "final_activation":tf.keras.activations.serialize(layers[-1].activation),
            "encoder_variables":variables,"fixed_checkpoint_gradient_fixtures":gradient_fixtures,
            "input":{"negative_fraction":float(np.mean(x<0)),"min":float(x.min()),"max":float(x.max()),
                     "gene_mean_quantiles":np.quantile(x.mean(0),[0,.25,.5,.75,1]).tolist(),
                     "gene_std_quantiles":np.quantile(x.std(0),[0,.25,.5,.75,1]).tolist(),
                     "gene_standardization_applied":False},
            "native_definition":{"scgae_py":"SCGAE.embedding returns self.encoder([count,adj_n]); last GAT activation unspecified/linear",
                                 "normalize_default":"preprocessing.normalize(... scale=True) calls scanpy.pp.scale",
                                 "current_input_difference":"common nonnegative logCP10K; native gene centering/scaling not performed",
                                 "current_adjacency_difference":"binary fixed-context sparse adjacency; upstream GAT builds dense adjacency input and normally receives norm_adj"}}
    write_json(out/f"{dataset}_checkpoint_audit.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",default=str(ROOT/"GNN_pilot/P1/results/archive/checks/audits/scgae_collapse_20261111"))
    parser.add_argument("--archive-root",default=str(ROOT/"GNN_pilot/P1/results/archive/superseded/archived_unscaled_scgae_20261111"))
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["TF_CPP_MIN_LOG_LEVEL"]="2"
    os.environ["TF_NUM_INTRAOP_THREADS"]="2"
    os.environ["TF_NUM_INTEROP_THREADS"]="1"
    os.environ["OMP_NUM_THREADS"]="2"
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    root=Path(args.archive_root)
    results=[]
    for dataset in ["velmeshev","perez"]:
        results.append(audit(dataset,root/dataset/"all_splits/seed_20261111",out))
    print(json.dumps([{d['dataset']:{'unique':d['cell_embedding']['exact_unique_vectors'],
                                   'hidden_zero':d['first_hidden']['all_zero_cell_fraction'],
                                   'replay_maxerror':d['stored_embedding_replay_max_abs_error'],
                                   'final_bias_error':d['encoder_output_vs_final_bias_max_abs_error']}} for d in results],indent=2))


if __name__=="__main__":main()
