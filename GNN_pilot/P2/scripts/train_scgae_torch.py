#!/usr/bin/env python3
"""Separate exact Spektral-equations Torch P2 backend."""
from pathlib import Path
import argparse,json,os,sys,traceback
PROJECT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(PROJECT/'Common/src'),str(PROJECT/'GNN_pilot/P2/src')]
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--model',default='scgae',choices=['scgae']);p.add_argument('--split-id',required=True);p.add_argument('--seed',type=int,default=20261111);p.add_argument('--updates',type=int,default=3000);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);p.add_argument('--config');a=p.parse_args()
    if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ['OMP_NUM_THREADS']=str(a.threads);os.environ['MKL_NUM_THREADS']=str(a.threads)
    import torch
    if a.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.05,device=a.device)
    config={}
    if a.config:
        import yaml
        config=yaml.safe_load(Path(a.config).read_text());config=config.get('model_config',config)
    from gnn_p2.scgae_torch_training import train,BACKEND
    from asd_ndd.gnn_benchmark.data import write_json
    out=Path(a.out)
    try:
        m=train(a.prepared,a.split_id,a.seed,a.updates,out,a.device,a.threads,config)
        print(json.dumps({k:m[k] for k in ['status','model','dataset','backend','completed_updates','elapsed_seconds']}),flush=True)
    except Exception as error:
        old=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
        write_json(out/'status.json',{**old,'status':'failed','backend':BACKEND,'error':repr(error),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
