#!/usr/bin/env python3
"""One isolated GPU trial; safe for Torch's once-per-process interop setting."""
from pathlib import Path
import os,sys,json,time,threading,subprocess,csv,argparse
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['original','single_sync'],required=True);parser.add_argument('--updates',type=int,required=True);parser.add_argument('--label');args=parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['OMP_NUM_THREADS']='2';os.environ['MKL_NUM_THREADS']='2'
OUT=ROOT/'GNN_pilot/P2/results/archive/probes/single_sync_guard_probe_v2'/(args.label or f'{args.mode}_{args.updates}');OUT.mkdir(parents=True,exist_ok=True)
result={'pid':os.getpid(),'mode':args.mode,'updates':args.updates,'gpu':'0','fraction':.05,'own_limit_mib':2048,'peak_own_nvidia_mib':0,'other_processes_modified':False}
stop=threading.Event()
def save():(OUT/'gpu_probe.json').write_text(json.dumps(result,indent=2))
def monitor():
 while not stop.is_set():
  try:
   rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
   for row in rows.strip().splitlines():
    pid,mem=[s.strip() for s in row.split(',')]
    if pid==str(os.getpid()):
     used=int(mem);result['peak_own_nvidia_mib']=max(result['peak_own_nvidia_mib'],used)
     if used>2048:result['status']='own_memory_limit_stop';save();os._exit(72)
  except Exception as error:result['monitor_error']=repr(error)
  stop.wait(.5)
watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
try:
 import torch
 torch.cuda.set_per_process_memory_fraction(.05,0);torch.set_num_threads(2)
 from asd_ndd.gnn_benchmark.data import write_json,sha256_file
 from asd_ndd.gnn_benchmark.encoders import load_cgc_module
 from gnn_p2.training import train as original
 from gnn_p2.gradient_guard import build_single_sync_train
 from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
 install_cgc_checkpointing();load_cgc_module()
 transformed,backend=build_single_sync_train(OUT/'generated_train.py')
 backend.update(active_transform=args.mode=='single_sync',activation_checkpointing=True)
 write_json(OUT/'execution_backend.json',backend)
 before={p:sha256_file(ROOT/p) for p in ['GNN_pilot/P2/src/gnn_p2/runtime.py','GNN_pilot/P2/src/gnn_p2/training.py']}
 fn=transformed if args.mode=='single_sync' else original
 begin=time.monotonic()
 metadata=fn(ROOT/'Common/data/metadata/gnn_benchmark_v1/velmeshev','cgc','seed_20261105_fold_0',20261111,args.updates,OUT,device='cuda:0',threads=2)
 torch.cuda.synchronize()
 with (OUT/'training.tsv').open() as stream:logs=list(csv.DictReader(stream,delimiter='\t'))
 first=next(row for row in logs if int(row['update'])==1);last=logs[-1]
 result.update(status='completed',wall_seconds=time.monotonic()-begin,
  first_loss=float(first['loss']),last_loss=float(last['loss']),
  peak_allocated_bytes=torch.cuda.max_memory_allocated(0),peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
  frozen_reencoding_validated=metadata['frozen_reencoding_validated'],
  core_sources_unchanged=all(sha256_file(ROOT/p)==h for p,h in before.items()),backend=backend)
 if args.updates>1:result['steady_seconds_per_update']=(float(last['elapsed_seconds'])-float(first['elapsed_seconds']))/(args.updates-1)
except Exception as error:
 import traceback
 result.update(status='failed',error=repr(error),traceback=traceback.format_exc());print(traceback.format_exc(),flush=True)
finally:
 stop.set();watcher.join(timeout=3);save();print(json.dumps(result,indent=2),flush=True)
