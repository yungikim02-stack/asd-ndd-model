#!/usr/bin/env python
"""Precompute independent model folders using the comparison runner's functions.

This helper is for an owned batch coordinator: it temporarily pauses the two
specified Python coordinators while their R children continue, fills distinct
model folders, then resumes them to assemble and validate their comparisons.
"""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[key]="4"
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util
import json
from pathlib import Path
import signal
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Common/src'))
import h5py
import numpy as np
import pandas as pd
import yaml
from anndata._io.specs import read_elem
spec=importlib.util.spec_from_file_location('comparison_runner',ROOT/'LLM_pilot/scripts/03_comparison/compare_models.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def worker(dataset,model):
    output=ROOT/'LLM_pilot/results/benchmarks'/f'{dataset}_singlets_metrics_v1'
    config=yaml.safe_load((output/'config.yaml').read_text());setting=config['datasets'][dataset]
    source=ROOT/'LLM_pilot/results/analyses'/f"{setting['prefix']}_{model}"
    dest=output/'models'/model;dest.mkdir(parents=True,exist_ok=True)
    print('PRECOMPUTE',dataset,model,flush=True)
    with h5py.File(ROOT/setting['input'],'r') as f:obs=read_elem(f['obs'])
    run=json.loads((source/'embeddings'/f'{model}.run.json').read_text())
    with h5py.File(source/'embeddings'/f'{model}.h5ad','r') as f:
        other=read_elem(f['obs']);assert other.index.equals(obs.index)
        for key in ['donor_id','condition','cell_type',setting['context_key'],'batch_capture','batch_sequencing']:
            assert np.array_equal(other[key].astype(str),obs[key].astype(str))
        z=np.asarray(f['obsm'][run['obsm_key']],dtype=np.float32)
    assert np.isfinite(z).all() and (np.linalg.norm(z,axis=1)>0).all()
    folds=pd.read_csv(source/'tables/donor_folds.tsv',sep='\t',dtype={'donor_id':str})
    folds=dict(zip(folds.donor_id,folds.fold))
    if not (dest/'core_completed.json').exists():
        purity,ref=runner.knn_purity(z,obs,setting['context_key'],config['knn']['reference_cap_per_group_type_context'],config['knn']['query_cap_per_group_type_context'],config['knn']['ks'],config['seed'])
        runner.save_table(purity,dest/'knn_purity.tsv')
        runner.save_table(pd.DataFrame({'cell_id':obs.index[ref]}),dest/'knn_reference_cells.tsv')
        runner.save_table(runner.batch_asw(z,obs,setting['context_key'],config['batch_asw']['cap_per_group_type_context'],config['seed']),dest/'batch_asw.tsv')
        cl,pred,cn=runner.classification(z,obs,folds,setting,config['seed'])
        for name,frame in [('classification.tsv',cl),('heldout_predictions.tsv',pred),('classification_group_counts.tsv',cn)]:runner.save_table(frame,dest/name)
        dt,null,status,sample=runner.distributions(z,obs,setting,config)
        for name,frame in [('distribution.tsv',dt),('distribution_null.tsv',null),('distribution_status.tsv',status),('distribution_cells.tsv',sample)]:runner.save_table(frame,dest/name)
        runner.write_json(dest/'core_completed.json',{'status':'completed','cell_hash':runner.digest('\n'.join(obs.index.astype(str)).encode()),'seed':config['seed']})
    runner.run_milo(z,obs,setting,config,dest)
    print('PRECOMPUTE DONE',dataset,model,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owned-coordinators',type=int,nargs='+',required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();paused=[]
    try:
        for pid in args.owned_coordinators:
            path=Path('/proc')/str(pid)/'cmdline'
            if not path.exists():raise RuntimeError('Coordinator already exited')
            command=path.read_bytes().decode(errors='replace')
            if 'LLM_pilot/scripts/03_comparison/compare_models.py' not in command or 'metrics_20261109/benchmarks/' not in command:
                raise RuntimeError('Refuse to pause an unrelated process')
            os.kill(pid,signal.SIGSTOP);paused.append(pid)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(worker,ds,model) for ds in ['velmeshev','perez'] for model in ['scelmo','langcell','biolord','pca']]
            for future in as_completed(futures):future.result()
    finally:
        for pid in paused:
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass


if __name__=='__main__':main()
