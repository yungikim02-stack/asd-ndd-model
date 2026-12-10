#!/usr/bin/env python3
"""Read-only source prototype: graph compilation of the same scGAE loss."""
from pathlib import Path
import os,sys,time,json
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np,tensorflow as tf
from asd_ndd.gnn_benchmark.execution import load_execution_data
from gnn_p2.runtime import TensorFlowEncoder
from gnn_p2.training import split_sampler,tf_common_loss
from asd_ndd.gnn_benchmark.data import write_json
try:
 tf.config.threading.set_intra_op_parallelism_threads(2)
 tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:pass
tf.random.set_seed(20261111)
data=load_execution_data(ROOT/'Common/data/metadata/gnn_benchmark_v1/perez')
_,_,_,y,_,_,sample=split_sampler(data,'pair_0',20261111,8)
bags=tf.constant(np.stack([np.stack(row) for row in sample()]),tf.int64)
encoder=TensorFlowEncoder(data)
head=tf.keras.layers.Dense(1);head(tf.zeros((1,encoder.output_dim)))
variables=encoder.encoder.trainable_variables+head.trainable_variables
x=tf.constant(np.asarray(data['x']))
optimizer=tf.keras.optimizers.AdamW(1e-4,weight_decay=1e-4);optimizer.build(variables)
def objective(rows,training):
 with tf.GradientTape() as tape:
  z=encoder(x,training=training)
  bank=tf.reduce_mean(tf.gather(z,rows),axis=2)
  scores=tf.squeeze(head(bank),-1)
  parts=tf_common_loss(tf,scores,y)
 gradients=tape.gradient(parts[0],variables)
 return parts,gradients
compiled_eval=tf.function(lambda rows:objective(rows,False),autograph=False)
start=time.monotonic();a,ga=objective(bags,False);eager_initial=time.monotonic()-start
start=time.monotonic();b,gb=compiled_eval(bags);trace=time.monotonic()-start
maxerr=max(float(tf.reduce_max(tf.abs(u-v))) for u,v in zip(ga,gb))
def eager_train(rows):
 parts,g=objective(rows,True);optimizer.apply_gradients(zip(g,variables));return parts
compiled_train=tf.function(eager_train,autograph=False)
start=time.monotonic();compiled_train(bags);train_trace=time.monotonic()-start
results=[]
for mode,fn in [('eager',eager_train),('compiled',compiled_train),('eager',eager_train),('compiled',compiled_train)]:
 start=time.monotonic()
 for _ in range(3):fn(bags)
 seconds=(time.monotonic()-start)/3
 results.append({'mode':mode,'seconds_per_update':seconds})
report={'same_native_scgae_encoder':True,'same_donor_mean_and_loss':True,'core_sources_modified':False,
        'dropout_off_eval_loss_eager':float(a[0]),'dropout_off_eval_loss_compiled':float(b[0]),
        'max_abs_gradient_error':maxerr,'eval_gradient_equivalent_at_1e_5':maxerr<1e-5,
        'eager_initial_seconds':eager_initial,'eval_trace_seconds':trace,'train_trace_seconds':train_trace,
        'timings':results,'scope':'prototype only; not a production model or changed training configuration'}
write_json(ROOT/'GNN_pilot/P2/results/archive/probes/tf_compilation_probe.json',report)
print(json.dumps(report,indent=2),flush=True)
