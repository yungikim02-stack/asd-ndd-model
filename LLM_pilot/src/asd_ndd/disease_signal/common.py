from pathlib import Path
from itertools import combinations
import hashlib
import json
import time
import h5py
import numpy as np
import pandas as pd
import yaml
from anndata._io.specs import read_elem
from asd_ndd.evaluation import write_json, stable_seed, bh_adjust
from asd_ndd.metrics.resampling import label_assignments

ROOT = Path(__file__).resolve().parents[4]


def config(path=None):
    return yaml.safe_load(Path(path or ROOT/'LLM_pilot/configs/disease_signal_v1.yaml').read_text())


def save_table(frame, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep='\t', index=False, na_rep='NA')


def folder(run, dataset, model):
    dest = Path(run)/dataset/model
    for name in ['figures', 'tables', 'metrics', 'artifacts', 'logs']:
        (dest/name).mkdir(parents=True, exist_ok=True)
    return dest


def load_obs(cfg, dataset):
    with h5py.File(ROOT/cfg['datasets'][dataset]['input'], 'r') as f:
        obs = read_elem(f['obs'])
    for key in ['donor_id', 'condition', 'cell_type']:
        obs[key] = obs[key].astype(str)
    obs['context'] = obs[cfg['datasets'][dataset]['context']].astype(str)
    return obs


def load_representation(cfg, dataset, model, obs=None):
    path = ROOT/'LLM_pilot/results/analyses'/f"{cfg['datasets'][dataset]['prefix']}_{model}"/'embeddings'/f'{model}.h5ad'
    record = json.loads(path.with_suffix('.run.json').read_text())
    with h5py.File(path, 'r') as f:
        other = read_elem(f['obs'])
        z = np.asarray(f['obsm'][record['obsm_key']], dtype=np.float32)
    if obs is not None:
        assert other.index.equals(obs.index), 'Cell order mismatch'
        for key in ['donor_id', 'condition', 'cell_type']:
            assert np.array_equal(other[key].astype(str), obs[key].astype(str))
    assert np.isfinite(z).all() and np.all(np.linalg.norm(z, axis=1)>0)
    return z, record


def cohort(obs, cfg, dataset):
    counts = obs.groupby(['context','cell_type','donor_id','condition'], observed=True).size().rename('cells').reset_index()
    counts['eligible'] = counts.cells >= cfg['min_cells']
    return counts


def panel(obs, counts, cap, seed):
    eligible = set(map(tuple, counts.loc[counts.eligible, ['context','cell_type','donor_id']].to_numpy()))
    rng = np.random.default_rng(seed)
    rows = []
    for key, ids in obs.groupby(['context','cell_type','donor_id'], observed=True, sort=True).indices.items():
        if key in eligible:
            rows.extend(rng.choice(ids, min(cap,len(ids)), replace=False))
    return np.sort(rows).astype(int)


def shared_labels(run, dataset):
    base = Path(run)/'shared'/dataset
    groups = pd.read_csv(base/'groups.tsv',sep='\t',dtype={'donor_id':str})
    labels = np.load(base/'labels.npy')
    return groups, labels, json.loads((base/'labels.json').read_text())['exact']


def randomization(observed, null, exact, two_sided=False):
    null=np.asarray(null,float)
    if not np.isfinite(observed) or not np.isfinite(null).all():
        return dict(p=np.nan, null_valid=int(np.isfinite(null).sum()),
                    null_total=len(null), p_status='suppressed_unestimable_assignment')
    comparison=np.abs(null) if two_sided else null
    value=abs(observed) if two_sided else observed
    count=np.count_nonzero(comparison >= value-max(1e-12,abs(value)*1e-10))
    p=count/len(null) if exact else (count+1)/(len(null)+1)
    return dict(p=float(p),null_valid=len(null),null_total=len(null),p_status='exploratory_unblocked_group_exchangeability_required')


def prepare(cfg, run):
    run=Path(run)
    run.mkdir(parents=True,exist_ok=True)
    cfg_path=run/'config.yaml'
    if cfg_path.exists():
        assert yaml.safe_load(cfg_path.read_text())==cfg,'Refuse config change in an existing run'
    else:
        cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    sources=[]
    for dataset, setting in cfg['datasets'].items():
        obs=load_obs(cfg,dataset);counts=cohort(obs,cfg,dataset)
        base=run/'shared'/dataset;base.mkdir(parents=True,exist_ok=True)
        save_table(counts,base/'cohort.tsv')
        groups=obs[['donor_id','condition']].drop_duplicates().sort_values('donor_id').reset_index(drop=True)
        assert not groups.donor_id.duplicated().any()
        groups['label']=groups.condition.eq(setting['disease']).astype(int)
        save_table(groups,base/'groups.tsv')
        null,exact=label_assignments(groups.label.to_numpy(),cfg['permutations'],np.random.default_rng(cfg['seed']))
        np.save(base/'labels.npy',np.vstack([groups.label.to_numpy(),null]))
        write_json(base/'labels.json',dict(exact=exact,null_assignments=len(null),unit=setting['unit'],
                   shared_across_models_types_contexts=True,diagnosis_blind_reference_sampling=True))
        rows=panel(obs,counts,cfg['neighborhood']['reference_cells_per_group_type_context'],cfg['seed'])
        save_table(pd.DataFrame({'row':rows,'cell_id':obs.index[rows]}),base/'reference_cells.tsv')
        for model in cfg['models']:
            z,record=load_representation(cfg,dataset,model,obs)
            dest=folder(run,dataset,model)
            source=ROOT/'LLM_pilot/results/analyses'/f"{setting['prefix']}_{model}"/'embeddings'/f'{model}.h5ad'
            item=dict(dataset=dataset,model=model,input=str((ROOT/setting['input']).resolve()),
                      source_embedding=str(source.resolve()),cells=len(obs),dimensions=z.shape[1],
                      cell_id_sha256=hashlib.sha256('\n'.join(obs.index).encode()).hexdigest(),
                      fit_scope=record['fit_scope'],asset_hash=record.get('asset_sha256',record.get('checkpoint_sha256')))
            write_json(dest/'metrics/source.json',item);sources.append(item)
        print('PREPARED',dataset,len(obs),len(groups),flush=True)
    write_json(run/'manifest.json',dict(status='prepared',sources=sources,seed=cfg['seed'],
               created_epoch=time.time(),existing_results_modified=False))


def cli(stage):
    import argparse
    parser=argparse.ArgumentParser(description=stage)
    parser.add_argument('--config',type=Path,default=ROOT/'LLM_pilot/configs/disease_signal_v1.yaml')
    parser.add_argument('--output',type=Path,required=True,help='Run folder, e.g. LLM_pilot/results/benchmarks/disease_signal_v1/run_001')
    parser.add_argument('--dataset',choices=['velmeshev','perez'])
    parser.add_argument('--model',choices=['genept','scelmo','langcell','pca','biolord'])
    args=parser.parse_args()
    return args,config(args.config)
