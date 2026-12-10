#!/usr/bin/env python3
"""Compare plain/checkpointed CGCompass loss, gradients, BN and RNG."""
from pathlib import Path
import os,sys,json,time
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np,torch
from torch import nn
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.data import write_json,sha256_file
from gnn_p2.runtime import TorchEncoder
from gnn_p2.training import split_sampler,torch_common_loss
from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
torch.set_num_threads(2);torch.manual_seed(20261111)
data=load_execution_data(ROOT/'Common/data/metadata/gnn_benchmark_v1/perez')
_,_,_,y,_,_,sample=split_sampler(data,'pair_0',20261111,4)
bags=sample();selected=np.unique(np.concatenate([i for row in bags for i in row]))
inverse=np.full(len(data['obs']),-1,np.int64);inverse[selected]=np.arange(len(selected))
model_a=TorchEncoder('cgc',data);head_a=nn.Linear(model_a.output_dim,1)
model_b=TorchEncoder('cgc',data);head_b=nn.Linear(model_b.output_dim,1)
model_b.load_state_dict(model_a.state_dict());head_b.load_state_dict(head_a.state_dict())
rng=torch.get_rng_state().clone()
before_core={p:sha256_file(ROOT/p) for p in ['GNN_pilot/P2/src/gnn_p2/runtime.py','GNN_pilot/P2/src/gnn_p2/training.py']}
def run(model,head):
 model.train();head.train();torch.set_rng_state(rng.clone())
 z=model(data['x'],selected)
 bank=torch.stack([torch.stack([z[torch.as_tensor(inverse[i])].mean(0) for i in row]) for row in bags])
 logits=head(bank).squeeze(-1)
 loss,*_=torch_common_loss(logits,torch.tensor(y))
 loss.backward()
 gradients={n:p.grad.detach().clone() if p.grad is not None else None for n,p in list(model.named_parameters())+[('head.'+n,p) for n,p in head.named_parameters()]}
 buffers={n:t.clone() for n,t in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
 return float(loss),gradients,buffers,torch.get_rng_state().clone(),z.detach().clone()
start=time.monotonic();loss_a,ga,ba,ra,za=run(model_a,head_a);plain_seconds=time.monotonic()-start
install_cgc_checkpointing()
start=time.monotonic();loss_b,gb,bb,rb,zb=run(model_b,head_b);checkpoint_seconds=time.monotonic()-start
errors={n:float((g-gb[n]).abs().max()) for n,g in ga.items() if g is not None}
passed_grad=all(torch.allclose(g,gb[n],atol=1e-5,rtol=1e-4) for n,g in ga.items() if g is not None)
report={'original_loss':loss_a,'checkpoint_loss':loss_b,'max_output_error':float((za-zb).abs().max()),
 'max_parameter_gradient_error':max(errors.values()),'parameter_gradient_allclose':passed_grad,
 'none_gradient_patterns_equal':all((ga[n] is None)==(gb[n] is None) for n in ga),
 'batchnorm_buffers_equal':all(torch.equal(ba[n],bb[n]) for n in ba),
 'rng_after_backward_equal':torch.equal(ra,rb),'plain_seconds':plain_seconds,'checkpoint_seconds':checkpoint_seconds,
 'cells':len(selected),'microbatch_size':32,'loss_bag_fixture_size':4,
 'core_sources_unchanged':all(sha256_file(ROOT/p)==h for p,h in before_core.items()),
 'gradient_errors':errors,'scope':'equivalence prototype only; not production weights'}
report['passed']=report['parameter_gradient_allclose'] and report['none_gradient_patterns_equal'] and report['batchnorm_buffers_equal'] and report['rng_after_backward_equal'] and abs(loss_a-loss_b)<1e-6
write_json(ROOT/'GNN_pilot/P2/results/archive/checks/cgc_checkpoint_equivalence.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='gradient_errors'},indent=2),flush=True)
