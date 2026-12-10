#!/usr/bin/env python3
"""Isolated, bounded GPU probe. Never signals or modifies another process."""
from pathlib import Path
import json,os,subprocess,sys,threading,time,traceback
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'Common/src'),str(ROOT/'GNN_pilot/P2/src')]
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
MODEL=sys.argv[1] if len(sys.argv)>1 else 'scnet'
if MODEL not in {'scnet','scgnn','cgc','gcn','mlp'}:raise ValueError(MODEL)
CHECKPOINT='--checkpoint' in sys.argv
VARIANT=MODEL+('_checkpoint' if CHECKPOINT else '')
OUT=ROOT/f'GNN_pilot/P2/results/archive/probes/cuda_memory_probe_{VARIANT}_v1'
OUT.mkdir(parents=True,exist_ok=True)
result={'pid':os.getpid(),'model':MODEL,'gpu_visible':'0','per_process_allocator_fraction':0.05,
        'own_process_limit_mib':2048,'other_processes_modified':False,'peak_own_nvidia_mib':0,
        'activation_checkpointing':CHECKPOINT}
stop=threading.Event()
def save():
    (OUT/'gpu_probe.json').write_text(json.dumps(result,indent=2))
def monitor():
    while not stop.is_set():
        try:
            rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=3)
            for row in rows.strip().splitlines():
                pid,mem=[s.strip() for s in row.split(',')]
                if pid==str(os.getpid()):
                    used=int(mem);result['peak_own_nvidia_mib']=max(result['peak_own_nvidia_mib'],used)
                    if used>result['own_process_limit_mib']:
                        result.update(status='stopped_own_process_memory_limit',current_own_mib=used)
                        save();os._exit(72)
            save()
        except Exception as error:
            result['monitor_last_error']=repr(error)
        stop.wait(.5)
watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
try:
    import torch
    torch.cuda.set_per_process_memory_fraction(0.05,device=0)
    torch.cuda.reset_peak_memory_stats(0)
    from gnn_p2.training import train,load_predictor
    from gnn_p2.runtime import validate_frozen_predictor
    if CHECKPOINT:
        from gnn_p2.cgc_checkpointing import install_cgc_checkpointing
        install_cgc_checkpointing()
    started=time.monotonic()
    m=train(ROOT/'Common/data/metadata/gnn_benchmark_v1/velmeshev',MODEL,
            'seed_20261105_fold_0',20261111,2,OUT,device='cuda:0',threads=2)
    torch.cuda.synchronize()
    pred=load_predictor(OUT,device='cuda:0')
    v=validate_frozen_predictor(pred)
    result.update(status='completed',wall_seconds=time.monotonic()-started,
                  training_seconds=m['elapsed_seconds'],frozen_reload_validation=v,
                  peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(0),
                  peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0))
except Exception as error:
    result.update(status='failed',error=repr(error),traceback=traceback.format_exc())
    if 'torch' in globals() and torch.cuda.is_initialized():
        result.update(peak_allocator_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      peak_allocator_reserved_bytes=torch.cuda.max_memory_reserved(0))
    print(traceback.format_exc(),flush=True)
finally:
    stop.set();watcher.join(timeout=4);save()
    print(json.dumps(result,indent=2),flush=True)
