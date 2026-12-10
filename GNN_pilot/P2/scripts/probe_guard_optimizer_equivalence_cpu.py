#!/usr/bin/env python3
from pathlib import Path
import os,sys,json
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
import numpy as np,torch
from torch import nn
from asd_ndd.gnn_benchmark.execution import load_execution_data
from asd_ndd.gnn_benchmark.data import write_json
from gnn_p2.runtime import TorchEncoder
from gnn_p2.training import split_sampler,torch_common_loss
from gnn_p2.gradient_guard import encoder_gradients_finite
from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
torch.set_num_threads(2);torch.manual_seed(20261111);install_cgc_checkpointing()
data=load_execution_data(ROOT/'Common/data/metadata/gnn_benchmark_v1/perez')
_,_,_,y,_,_,sample=split_sampler(data,'pair_0',20261111,4)
bags=sample();selected=np.unique(np.concatenate([i for row in bags for i in row]));inverse=np.full(len(data['obs']),-1,np.int64);inverse[selected]=np.arange(len(selected))
a=TorchEncoder('cgc',data);ha=nn.Linear(a.output_dim,1)
b=TorchEncoder('cgc',data);hb=nn.Linear(b.output_dim,1);b.load_state_dict(a.state_dict());hb.load_state_dict(ha.state_dict())
rng=torch.get_rng_state().clone();records=[];gradients=[]
for mode,encoder,head in [('original',a,ha),('single_sync',b,hb)]:
 torch.set_rng_state(rng.clone());encoder.train();head.train()
 optimizer=torch.optim.AdamW(list(encoder.parameters())+list(head.parameters()),lr=1e-4,weight_decay=1e-4)
 z=encoder(data['x'],selected)
 bank=torch.stack([torch.stack([z[torch.as_tensor(inverse[i])].mean(0) for i in row]) for row in bags]);loss,*_=torch_common_loss(head(bank).squeeze(-1),torch.tensor(y));loss.backward()
 snapshot={n:p.grad.clone() if p.grad is not None else None for n,p in encoder.named_parameters()}
 rng_before=torch.get_rng_state().clone()
 if mode=='original':
  for p in encoder.parameters():
   if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('nonfinite')
 else:
  if not encoder_gradients_finite(encoder):raise FloatingPointError('nonfinite')
 unchanged=all((snapshot[n] is None and p.grad is None) or (p.grad is not None and torch.equal(p.grad,snapshot[n])) for n,p in encoder.named_parameters())
 rng_same=torch.equal(rng_before,torch.get_rng_state())
 optimizer.step();gradients.append(snapshot);records.append({'mode':mode,'loss':float(loss),'gradients_unchanged_by_guard':unchanged,'rng_unchanged_by_guard':rng_same})
errs=[]
for group,aa,bb in [('encoder',a,b),('head',ha,hb)]:
 for n,p in aa.state_dict().items():
  q=bb.state_dict()[n]
  if p.is_floating_point() and p.numel():errs.append(float((p-q).abs().max()))
  else:assert torch.equal(p,q)
report={'device':'cpu','actual_cgc_model':True,'cells':len(selected),'records':records,
 'max_one_update_state_error':max(errs),'max_input_parameter_gradient_error':max(float((g-gradients[1][n]).abs().max()) for n,g in gradients[0].items() if g is not None),
 'passed':max(errs)==0 and records[0]['loss']==records[1]['loss'] and all(r['gradients_unchanged_by_guard'] and r['rng_unchanged_by_guard'] for r in records)}
write_json(ROOT/'GNN_pilot/P2/results/archive/probes/single_sync_guard_optimizer_cpu.json',report);print(json.dumps(report,indent=2),flush=True)
