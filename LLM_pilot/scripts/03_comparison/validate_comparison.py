#!/usr/bin/env python
"""Check comparable cells, numerical ranges, group permutations and DA outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'Common/src'))
import numpy as np
import pandas as pd
import yaml
from asd_ndd.evaluation import bh_adjust,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve()
    config=yaml.safe_load((root/'config.yaml').read_text())
    manifest=json.loads((root/'manifest.json').read_text())
    dataset=manifest['dataset'];settings=config['datasets'][dataset]
    checks={};references={};models=config['models']
    checks['completed_five_models']=manifest['status']=='completed' and len(manifest['sources'])==5
    checks['same_source_cell_ids']=len({s['cell_id_sha256'] for s in manifest['sources']})==1
    table=pd.read_csv(root/'comparison.tsv',sep='\t')
    checks['five_distinct_summary_rows']=len(table)==5 and set(table.model)==set(models)
    distances=pd.read_csv(root/'distribution_all_models.tsv',sep='\t')
    for primary in (True,False):
        mask=distances.metric.eq('energy') if primary else distances.metric.ne('energy')
        checks[f'correct_BH_family_{primary}']=np.allclose(bh_adjust(distances.loc[mask,'p']),distances.loc[mask,'q_bh'])
    for model in models:
        out=root/'models'/model
        for filename in ['knn_reference_cells.tsv','distribution_cells.tsv']:
            content=(out/filename).read_bytes()
            if filename not in references:references[filename]=content
            checks[f'{model}_{filename}_shared']=content==references[filename]
        purity=pd.read_csv(out/'knn_purity.tsv',sep='\t')
        checks[f'{model}_purity_range']=bool(purity.purity.between(0,1).all())
        batch=pd.read_csv(out/'batch_asw.tsv',sep='\t')
        checks[f'{model}_batch_range']=bool(batch.loc[batch.status=='completed','asw'].between(0,1).all())
        checks[f'{model}_unestimable_batch_is_NA']=bool(batch.loc[batch.status!='completed','asw'].isna().all())
        d=distances[distances.model==model]
        checks[f'{model}_distances_nonnegative']=bool((d.observed>=0).all())
        checks[f'{model}_p_q_range']=bool(d.p.between(0,1).all() and d.q_bh.between(0,1).all())
        checks[f'{model}_null_z']=np.allclose((d.observed-d.null_mean)/d.null_sd,d.null_z,rtol=1e-8,atol=1e-8)
        if dataset=='perez':
            checks[f'{model}_exact_3v3']=bool(d.exact.all() and (d.permutations==20).all() and (d.p>=.1-1e-12).all())
        c=pd.read_csv(out/'classification.tsv',sep='\t')
        ok=c[c.status=='completed']
        checks[f'{model}_auc_range']=bool(ok.auroc.between(0,1).all())
        checks[f'{model}_lodo_holds_one_group']=bool((ok.loc[ok.scheme=='lodo','splits']==ok.loc[ok.scheme=='lodo','groups']).all())
        native=pd.read_csv(ROOT/'LLM_pilot/results/analyses'/f"{settings['prefix']}_{model}"/'tables/donor_classification.tsv',sep='\t')
        native=native[native.predictor=='embedding'].set_index('cell_type')
        pooled=ok[(ok.scope=='all_contexts_pooled')&(ok.scheme=='shared_3fold')].set_index('cell_type')
        checks[f'{model}_native_auc_reproduced']=bool(np.allclose(native.auroc,pooled.loc[native.index,'pooled_oof_auroc']))
        milo=pd.read_csv(out/'milo/milo_neighborhoods.tsv',sep='\t')
        checks[f'{model}_milo_completed']=json.loads((out/'milo/milo_run.json').read_text())['status']=='completed'
        checks[f'{model}_milo_finite']=bool(np.isfinite(milo[['logFC','PValue','SpatialFDR']].to_numpy()).all())
        checks[f'{model}_milo_fdr_range']=bool(milo.SpatialFDR.between(0,1).all())
        checks[f'{model}_milo_original_cell_counts']=json.loads((out/'milo/milo_run.json').read_text())['original_cell_counts'] is True
    primary=pd.read_csv(root/'primary_anchor_comparison.tsv',sep='\t')
    expected=21 if dataset=='velmeshev' else 6
    checks['primary_common_groups']=bool((primary.groups==expected).all() and (primary.types==3).all())
    checks['required_figures']=all((root/'figures'/f).is_file() for f in ['five_model_metrics.png','native_auc_uncertainty.png','energy_by_context_cell_type.png'])
    checks={k:bool(v) for k,v in checks.items()}
    answer={'status':'passed' if all(checks.values()) else 'failed','checks':checks,
        'passed':sum(checks.values()),'total':len(checks),
        'validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(root/'validation.json',answer)
    print(json.dumps({'status':answer['status'],'passed':answer['passed'],'total':answer['total'],
                     'failed':[k for k,v in checks.items() if not v]}))
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
