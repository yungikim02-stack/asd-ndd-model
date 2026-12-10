#!/usr/bin/env python3
"""Bounded GPU proof/benchmark for exactly one AST safety-check substitution."""
from pathlib import Path
import os,sys,json,time,gc,threading,subprocess,csv
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
OUT=ROOT/'GNN_pilot/P2/results/archive/probes/single_sync_guard_probe_v1';OUT.mkdir(parents=True,exist_ok=True)
result={'pid':os.getpid(),'gpu':'0','allocator_fraction':.05,'own_limit_mib':2048,'peak_own_nvidia_mib':0,'other_processes_modified':False}
stop=threading.Event()
def save():
 (OUT/'probe.json').write_text(json.dumps(result,indent=2))
def monitor():
 while not stop.is_set():
  try:
   rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
   for row in rows.strip().splitlines():
    pid,mem=[v.strip() for v in row.split(',')]
    if pid==str(os.getpid()):
     m=int(mem);result['peak_own_nvidia_mib']=max(result['peak_own_nvidia_mib'],m)
     if m>2048:result.update(status='own_memory_limit_stop');save();os._exit(72)
  except Exception as error:result['monitor_error']=repr(error)
  stop.wait(.5)
watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
try:
 import torch
 from torch import nn
 torch.cuda.set_per_process_memory_fraction(.05,0)
 torch.set_num_threads(2)
 from asd_ndd.gnn_benchmark.data import write_json,sha256_file
 from asd_ndd.gnn_benchmark.encoders import load_cgc_module
 from gnn_p2.training import train as original
 from gnn_p2.gradient_guard import build_single_sync_train,encoder_gradients_finite
 from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
 install_cgc_checkpointing();load_cgc_module()
 transformed,backend=build_single_sync_train(OUT/'generated_train.py')
 write_json(OUT/'execution_backend.json',backend)
 before={p:sha256_file(ROOT/p) for p in ['GNN_pilot/P2/src/gnn_p2/runtime.py','GNN_pilot/P2/src/gnn_p2/training.py']}
 # Exact accept/reject and no-gradient-mutation fixtures on this same GPU.
 def native_finite(module):
  for p in module.parameters():
   if p.grad is not None and not torch.isfinite(p.grad).all():return False
  return True
 checks={}
 for case in ['finite','nan','inf','no_gradients']:
  m=nn.Linear(4,2).cuda()
  if case!='no_gradients':
   for p in m.parameters():p.grad=torch.ones_like(p)
   if case=='nan':m.weight.grad[0,0]=float('nan')
   if case=='inf':m.bias.grad[0]=float('inf')
  snapshot=[p.grad.clone() if p.grad is not None else None for p in m.parameters()]
  a=native_finite(m);b=bool(encoder_gradients_finite(m))
  unchanged=all((p.grad is None and s is None) or (p.grad is not None and torch.allclose(p.grad,s,equal_nan=True)) for p,s in zip(m.parameters(),snapshot))
  checks[case]={'original_accept':a,'single_sync_accept':b,'gradients_unchanged':unchanged}
  assert a==b and unchanged
 result['acceptance_checks']=checks
 timings={}
 for label,fn,n in [('original_1',original,1),('single_sync_1',transformed,1),('original_10',original,10),('single_sync_10',transformed,10)]:
  gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(0)
  path=OUT/label
  backend_meta={**backend,'active_transform':label.startswith('single_sync'),'activation_checkpointing':True}
  write_json(path/'execution_backend.json',backend_meta)
  start=time.monotonic()
  metadata=fn(ROOT/'Common/data/metadata/gnn_benchmark_v1/velmeshev','cgc','seed_20261105_fold_0',20261111,n,path,device='cuda:0',threads=2)
  torch.cuda.synchronize()
  with (path/'training.tsv').open() as stream:logs=list(csv.DictReader(stream,delimiter='\t'))
  first=next(row for row in logs if int(row['update'])==1)
  final=logs[-1]
  timings[label]={'training_loss_first':float(first['loss']),'last_loss':float(final['loss']),
   'wall_seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),
   'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'frozen_reencoding_validated':metadata['frozen_reencoding_validated']}
  if n>1:timings[label]['steady_seconds_per_update']=(float(final['elapsed_seconds'])-float(first['elapsed_seconds']))/(n-1)
  result['timings']=timings;save()
 # Check complete one-update weights and buffers, not merely one scalar loss.
 a=torch.load(OUT/'original_1/checkpoint.pt',map_location='cpu')
 b=torch.load(OUT/'single_sync_1/checkpoint.pt',map_location='cpu')
 max_error=0.;allclose=True;bn_equal=True
 for group in ['encoder','head']:
  assert a[group].keys()==b[group].keys()
  for name,t in a[group].items():
   other=b[group][name]
   if t.is_floating_point():
    error=float((t-other).abs().max()) if t.numel() else 0.
    max_error=max(max_error,error)
    allclose=allclose and bool(torch.allclose(t,other,atol=3e-6,rtol=1e-5))
   else:allclose=allclose and torch.equal(t,other)
   if 'running_' in name or 'num_batches_tracked' in name:bn_equal=bn_equal and torch.equal(t,other)
 result.update(status='completed',one_update_state_max_abs_error=max_error,one_update_state_allclose=allclose,
               one_update_batchnorm_buffers_equal=bn_equal,one_update_loss_equal=timings['original_1']['training_loss_first']==timings['single_sync_1']['training_loss_first'],
               core_sources_unchanged=all(sha256_file(ROOT/p)==h for p,h in before.items()),backend=backend)
 result['passed']=allclose and result['one_update_loss_equal'] and result['core_sources_unchanged'] and backend['outside_guard_ast_identical']
except Exception as error:
 import traceback
 result.update(status='failed',error=repr(error),traceback=traceback.format_exc())
 print(traceback.format_exc(),flush=True)
finally:
 stop.set();watcher.join(timeout=3);save();print(json.dumps(result,indent=2),flush=True)
