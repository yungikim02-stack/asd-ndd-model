#!/usr/bin/env python3
"""Prepare iPSC-selected external gene/SCZ knowledge with frozen LangCell."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(CUDA_VISIBLE_DEVICES='GPU-00000000-0000-4000-8000-000000000002',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='4'
# Keep the training environment unchanged. The existing LangCell-capable
# environment is used only to construct these fixed external text features.
if importlib.util.find_spec('transformers') is None and not (ROOT/'assets/knowledge_manifest.json').exists():
    encoder_python=Path('/workspace/asd-ndd-model/.envs/gnn/bin/python')
    if not encoder_python.exists():raise RuntimeError('Frozen LangCell preparation requires the existing gnn environment')
    os.execv(str(encoder_python),[str(encoder_python),*sys.argv])
sys.path.insert(0,str(ROOT/'src'))
from ipsc_knowledge import prepare

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--allow-missing-tf',action='store_true')
    args=parser.parse_args()
    assets=args.root/'assets';assets.mkdir(parents=True,exist_ok=True)
    with (assets/'knowledge.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=prepare(args.root,device=args.device,batch_size=args.batch_size,allow_missing_tf=args.allow_missing_tf)
    print(json.dumps({'complete':result['complete'],'genes':result['gene_count'],'SCZ':result['DG'],'PPI':result['PPI'],'TF':result['TF']},ensure_ascii=False,indent=2))
