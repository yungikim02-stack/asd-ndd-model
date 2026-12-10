#!/usr/bin/env python3
from pathlib import Path
import os,sys,subprocess,json
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'GNN_pilot/P2/results/archive/probes/single_sync_guard_probe_v2'
(OUT/'logs').mkdir(parents=True,exist_ok=True)
for mode,updates in [('single_sync',1),('original',10),('single_sync',10)]:
 name=f'{mode}_{updates}'
 with (OUT/'logs'/f'{name}.log').open('w') as stream:
  p=subprocess.run([str(ROOT/'.envs/gnn/bin/python'),str(ROOT/'GNN_pilot/P2/scripts/probe_single_sync_case.py'),'--mode',mode,'--updates',str(updates)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
 print(name,'exit',p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
import torch
from torch import nn
from asd_ndd.gnn_benchmark.data import write_json
from gnn_p2.gradient_guard import encoder_gradients_finite
checks={}
def native_finite(module):
 for p in module.parameters():
  if p.grad is not None and not torch.isfinite(p.grad).all():return False
 return True
for case in ['finite','nan','inf','no_gradients']:
 m=nn.Linear(4,2)
 if case!='no_gradients':
  for p in m.parameters():p.grad=torch.ones_like(p)
  if case=='nan':m.weight.grad[0,0]=float('nan')
  if case=='inf':m.bias.grad[0]=float('inf')
 before=[p.grad.clone() if p.grad is not None else None for p in m.parameters()]
 a=native_finite(m);b=bool(encoder_gradients_finite(m))
 unchanged=all((p.grad is None and s is None) or (p.grad is not None and torch.allclose(p.grad,s,equal_nan=True)) for p,s in zip(m.parameters(),before))
 checks[case]={'original_accept':a,'single_sync_accept':b,'gradients_unchanged':unchanged}
 assert a==b and unchanged
r={name:json.loads((OUT/name/'gpu_probe.json').read_text()) for name in ['original_1','single_sync_1','original_10','single_sync_10']}
a=torch.load(OUT/'original_1/checkpoint.pt',map_location='cpu')
b=torch.load(OUT/'single_sync_1/checkpoint.pt',map_location='cpu')
maxerr=0.;close=True;bn_equal=True
for group in ['encoder','head']:
 assert a[group].keys()==b[group].keys()
 for name,value in a[group].items():
  other=b[group][name]
  if value.is_floating_point():
   maxerr=max(maxerr,float((value-other).abs().max()) if value.numel() else 0.)
   close=close and bool(torch.allclose(value,other,atol=3e-6,rtol=1e-5))
  else:close=close and torch.equal(value,other)
  if 'running_' in name or 'num_batches_tracked' in name:bn_equal=bn_equal and torch.equal(value,other)
report={'status':'completed','trials':r,'acceptance_checks':checks,'one_update_state_max_abs_error':maxerr,
 'one_update_state_allclose':close,'one_update_batchnorm_buffers_equal':bn_equal,
 'one_update_loss_difference':abs(r['original_1']['first_loss']-r['single_sync_1']['first_loss']),
 'speedup':r['original_10']['steady_seconds_per_update']/r['single_sync_10']['steady_seconds_per_update'],
 'passed':close and abs(r['original_1']['first_loss']-r['single_sync_1']['first_loss'])<1e-6 and all(x['status']=='completed' and x['core_sources_unchanged'] for x in r.values()),
 'scope':'one-update equivalence and isolated 10-update GPU microbenchmark; no production source edited'}
write_json(OUT/'report.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='trials'},indent=2),flush=True)
