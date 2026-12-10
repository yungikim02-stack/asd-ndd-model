#!/usr/bin/env python
"""Resume the staged pipeline; completed model/stage markers are reused."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Common/src'))
from asd_ndd.disease_signal.common import config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'LLM_pilot/configs/disease_signal_v1.yaml')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--langcell-workers',type=int,default=6)
    args=parser.parse_args();cfg=config(args.config)
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'logs').mkdir(exist_ok=True)
    base=['--config',str(args.config),'--output',str(args.output)]
    analysis=ROOT/'.envs/analysis/bin/python';models=ROOT/'.envs/models/bin/python'
    optimized=ROOT/'.envs/langcell_cpu/bin/python'
    if optimized.exists():models=optimized

    def step(name,extra=None,python=analysis):
        print('STAGE',name,extra or [],flush=True)
        with (args.output/'logs'/f'{name}_{"_".join(extra or []) or "all"}.log').open('a') as f:
            subprocess.run([str(python),str(ROOT/'LLM_pilot/scripts/04_disease_signal/disease_signal.py'),{'60_prepare_disease_signal.py': 'prepare', '61_evaluate_neighborhoods.py': 'neighbors', '62_validate_disease_axis.py': 'axis', '63_run_input_perturbation.py': 'perturb', '64_run_text_controls.py': 'text-controls', '65_summarize_disease_signal.py': 'report', '66_validate_disease_signal.py': 'verify', '68_status_disease_signal.py': 'status'}[name],*base,*(extra or [])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

    for name in ['60_prepare_disease_signal.py','61_evaluate_neighborhoods.py','62_validate_disease_axis.py']:
        step(name)
    for dataset in cfg['datasets']:
        for model in ['genept','scelmo','pca','biolord']:
            step('63_run_input_perturbation.py',['--dataset',dataset,'--model',model])
    workers=[]
    for i in range(args.langcell_workers):
        env=os.environ.copy();env.update(ASD_PERT_SHARDS=str(args.langcell_workers),ASD_PERT_SHARD_INDEX=str(i),ASD_LANGCELL_THREADS='2',PYTHONWARNINGS='ignore::FutureWarning')
        if optimized.exists():env['ASD_LANGCELL_SDPA']='1'
        log=(args.output/'logs'/f'langcell_shard_{i}.log').open('a')
        p=subprocess.Popen([str(models),str(ROOT/'LLM_pilot/scripts/04_disease_signal/disease_signal.py'),'perturb',*base,'--model','langcell'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
        workers.append((p,log))
    failed=[]
    for p,log in workers:
        code=p.wait();log.close()
        if code:failed.append(code)
    if failed:raise RuntimeError(f'LangCell workers failed: {failed}; completed group chunks are resumable')
    step('63_run_input_perturbation.py',['--model','langcell'],python=models)
    for name in ['64_run_text_controls.py','65_summarize_disease_signal.py','66_validate_disease_signal.py']:
        step(name)
    print('Completed stages; inspect stage availability for unavailable text controls.',flush=True)


if __name__=='__main__':main()
