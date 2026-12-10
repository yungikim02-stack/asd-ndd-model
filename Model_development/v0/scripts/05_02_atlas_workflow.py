#!/usr/bin/env python3
"""Separate, resumable v0 tasks for the five explicitly approved RNA atlases."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
KST = ZoneInfo('Asia/Seoul')


def now():
    return datetime.now(KST).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    p = Path(path).resolve(); s = p.stat()
    return dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino)


def write_json(path, data):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + f'.{os.getpid()}.partial')
    def plain(value):
        if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [plain(v) for v in value]
        if isinstance(value,Path):return str(value)
        if isinstance(value,float) and not math.isfinite(value):return None
        if type(value).__module__.startswith('numpy') and hasattr(value,'item'):return plain(value.item())
        return value
    temporary.write_text(json.dumps(plain(data), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(p)


def write_frozen_text(path, value):
    """Immutable feature contracts may be reused, never silently replaced."""
    path=Path(path)
    if path.exists():
        if path.read_text()!=value:raise ValueError(f'frozen gene metadata changed: {path}')
    else:path.write_text(value)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def effective_config(config, ds):
    return {**config['globals'], **ds, 'assets': config['assets']}


def dataset_by_key(config, key):
    return next(ds for ds in config['datasets'] if ds['key'] == key)


def boolean(series):
    import numpy as np
    if series.dtype == bool:
        return series.to_numpy()
    return series.astype(str).str.lower().isin(['true', '1']).to_numpy(dtype=np.bool_)


def create_gene_universe(config):
    """Only source feature axes enter this prior contract, never target labels."""
    import pandas as pd
    from atlas_inputs import inspect_gene_universe
    output = Path(config['results_root']) / 'gene_universe'
    sources = output / 'sources'; sources.mkdir(parents=True, exist_ok=True)
    union = {}; source_hashes = {}; conflicts = []
    for ds in config['datasets']:
        var = inspect_gene_universe(ds)
        if not var.index.is_unique or len(var) == 0:
            raise ValueError('source gene axes must be nonempty and unique after harmonization')
        var.index = var.index.astype(str); var.index.name = 'gene_id'
        path = sources / f"{ds['key']}.var.tsv"
        write_frozen_text(path,var.to_csv(sep='\t')); source_hashes[ds['id']] = sha(path)
        for gene, row in var.iterrows():
            symbol = str(row.get('symbol', '') or '')
            if gene not in union:
                union[gene] = dict(gene_id=gene, symbol=symbol,
                                  id_mapping_status=str(row.get('id_mapping_status', '')),
                                  mito=bool(row.get('mito', False)))
            elif symbol and union[gene]['symbol'] and symbol != union[gene]['symbol']:
                conflicts.append(dict(gene_id=gene, first=union[gene]['symbol'],
                                      additional=symbol, dataset=ds['id']))
            elif symbol:
                union[gene]['symbol'] = symbol
    table = pd.DataFrame(list(union.values()))
    path = output / 'genes.tsv'; write_frozen_text(path,table.to_csv(sep='\t',index=False))
    record = dict(schema_version=1, complete=True, gene_universe_only=True,
                  clinical_master=False, gene_count=len(table), genes_path=str(path),
                  var_tsv_sha256=sha(path),
                  gene_orderhash=hashlib.sha256('\n'.join(table.gene_id).encode()).hexdigest(),
                  source_var_hashes=source_hashes, source_symbol_conflicts=conflicts,
                  diagnoses_used=False, expression_used=False, all_source_genes_retained=True)
    manifest = output / 'gene_universe_manifest.json'
    write_frozen_text(manifest,json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return manifest


def prepare_dataset(config, key):
    from atlas_inputs import prepare_dataset as prepare
    ds = dataset_by_key(config, key)
    status = Path(ds['report_dir']) / 'preparation_status.json'
    def progress(record):
        write_json(status, {**record, 'dataset': key, 'pid': os.getpid(), 'updated_KST': now()})
    global_config = {**config['globals'], 'gene_reference': config['assets']['gene_reference']}
    progress(dict(status='starting', complete=False))
    try:
        result = prepare(ds, global_config, progress=progress)
        progress(dict(status='complete', complete=True, manifest=result))
        return result
    except BaseException as error:
        progress(dict(status='failed', complete=False, error=repr(error), traceback=traceback.format_exc()))
        raise


def prepare_readouts(config, key, device='cuda:0'):
    import h5py
    import numpy as np
    import pandas as pd
    from anndata._io.specs import read_elem
    from data_preparation import load_gene_prior, iter_csr_chunks, sparse_expression_readout, guard_physical_gpu0
    ds = dataset_by_key(config, key)
    dataset_path = Path(ds['prepared_data_dir']) / 'dataset_manifest.json'
    data = read_json(dataset_path)
    if not data or data.get('complete') is not True or data.get('counts_location') != 'X' or data.get('normalization') != 'none':
        raise ValueError('complete unnormalized count dataset is required')
    count_path = Path(data['output']); prior = Path(config['results_root']) / 'shared_prior/frozen_gene_prior.npz'
    output = Path(ds['results_dir']) / 'prepared'; output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'preparation_manifest.json'
    signature = dict(dataset_manifest_sha256=sha(dataset_path), count_file=identity(count_path),
                     prior_sha256=sha(prior), source_metadata_sha256=sha(data['metadata_path']), config=config,
                     readout_algorithm_sha256=sha(HERE/'scripts/data_preparation.py'),
                     adapter_function_sha256=hashlib.sha256(inspect.getsource(prepare_readouts).encode()).hexdigest())
    old = read_json(manifest_path)
    if old and old.get('complete') is True:
        if old.get('source_signature') != signature:
            raise ValueError('readout cache belongs to different inputs or settings')
        for item in old['files'].values():
            if sha(item['path']) != item['sha256']:
                raise ValueError('completed readout cache changed')
        return old
    guard_physical_gpu0(device)
    genes, embeddings, provenance = load_gene_prior(prior)
    positions = {gene: i for i, gene in enumerate(genes)}
    with h5py.File(count_path, 'r') as handle:
        var = read_elem(handle['var']); shape = tuple(map(int, handle['X'].attrs['shape']))
        ordered_cell_ids = read_elem(handle['obs']).index.astype(str).tolist()
        if shape[0] == 0:
            raise ValueError('no cells remain after the explicitly selected QC')
        if any(str(g) not in positions for g in var.index):
            raise ValueError('a count gene is absent from the full frozen gene universe')
        vectors = embeddings[[positions[str(g)] for g in var.index]]
        partial = output / 'readouts.npy.partial'
        cache = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                         shape=(shape[0], embeddings.shape[1]))
        status_path = Path(ds['report_dir']) / 'readout_status.json'; started = time.monotonic()
        for start, stop, block in iter_csr_chunks(handle['X'], max_nnz=config['globals']['max_chunk_nnz'], max_rows=1024):
            cache[start:stop] = sparse_expression_readout(block, vectors, device=device)[0]
            if start == 0 or stop == shape[0] or stop // 8192 != start // 8192:
                write_json(status_path, dict(status='encoding', complete=False, pid=os.getpid(),
                           encoded_cells=stop, cells=shape[0], elapsed_seconds=time.monotonic()-started,
                           updated_KST=now(), physical_gpu=0))
        cache.flush(); del cache
    if identity(count_path) != signature['count_file']:
        raise RuntimeError('counts changed during readout construction')
    partial.replace(output / 'readouts.npy')
    meta = pd.read_csv(data['metadata_path'], sep='\t', keep_default_na=False)
    if len(meta) != shape[0] or not meta.cell_id.is_unique or meta.cell_id.astype(str).tolist() != ordered_cell_ids:
        raise ValueError('metadata/readout row alignment is invalid')
    small_units = []
    if {'identity_id','target_label','context_id','unit_id','supervision_eligible'} <= set(meta):
        eligible = boolean(meta.supervision_eligible)
        eligible_meta = meta.loc[eligible]
        sizes = eligible_meta.groupby(['identity_id','target_label','context_id'],dropna=False).cell_id.transform('size')
        supported = set(eligible_meta.loc[sizes.ge(config['globals'].get('classification_min_cells',3)), 'unit_id'])
        too_small = eligible & ~meta.unit_id.isin(supported).to_numpy()
        small_units = sorted(meta.loc[too_small,'unit_id'].unique())
        meta.loc[too_small,'supervision_eligible'] = False
        meta.loc[too_small,'supervision_exclusion'] = 'insufficient_cells_in_any_classification_context'
    meta_path = output / 'metadata.tsv.gz'; meta.to_csv(meta_path, sep='\t', index=False, compression='gzip')
    record = dict(schema_version=1, complete=True, dataset=key, readouts_path=str(output/'readouts.npy'),
                  metadata_path=str(meta_path), cells=shape[0], readout_dim=embeddings.shape[1],
                  gene_prior_path=str(prior), gene_ids_path=str(Path(config['results_root'])/'gene_universe/genes.tsv'),
                  prior=provenance, source_signature=signature, source_dataset_manifest=str(dataset_path),
                  normalization='per-cell log1p(CP10K), weighted gene prior mean; no cohort fitting',
                  full_gene_RNA_denominator=True, split_fitting_performed=False,
                  small_classification_units_not_supervised=small_units,
                  files={k:dict(path=str(p),sha256=sha(p)) for k,p in
                         [('readouts',output/'readouts.npy'),('metadata',meta_path)]})
    write_json(manifest_path, record)
    return record


def co_culture_components(source_root):
    """Build conservative components from all author metadata, before QC."""
    import pandas as pd
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    def join(a, b):
        a, b = find(a), find(b)
        if a != b: parent[max(a,b)] = min(a,b)
    for day in [11,30,52]:
        path = Path(source_root)/'metadata'/f'day{day}.obs.tsv.gz'
        for block in pd.read_csv(path, sep='\t', usecols=['donor_id','pool_id'], dtype=str,
                                 keep_default_na=False, chunksize=100000):
            for donor,pool in block.drop_duplicates().itertuples(index=False,name=None):
                if not donor or not pool: raise ValueError('empty original donor/pool ID')
                join('donor:'+donor, 'pool:'+pool)
    roots = sorted({find(x) for x in parent}); names={r:f'component_{i:02d}' for i,r in enumerate(roots)}
    return {node[6:]:names[find(node)] for node in parent if node.startswith('donor:')}


def build_folds(metadata, ds, global_config, *, component_map=None):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    selected = metadata.loc[boolean(metadata.supervision_eligible)].copy()
    selected = selected.loc[selected.target_label.isin(ds['class_names'])]
    if selected.empty: raise ValueError('no eligible supervised cells after QC')
    method = ds['split_method']; folds=[]
    if method == 'leave_one_time_out':
        times = sorted(selected.time_point.astype(str).unique())
        if len(times) != 3: raise ValueError('KO requires all three approved stimulation times after QC')
        for i,held in enumerate(times):
            train = selected.loc[selected.time_point.astype(str).ne(held)]
            test = selected.loc[selected.time_point.astype(str).eq(held)]
            if set(train.library_id) & set(test.library_id):
                raise ValueError('a KO capture crosses training and held-out time')
            folds.append(dict(id=f'fold_{i:02d}',train_time_points=[t for t in times if t!=held],
                              test_time_points=[held],evaluation_unit='new_time_capture_in_observed_lines'))
    else:
        if method == 'stratified_identity':
            counts=selected.groupby('identity_id').target_label.nunique()
            if (counts!=1).any(): raise ValueError('clinical/sample identity has conflicting targets')
            units=selected.groupby('identity_id',sort=True).target_label.first()
            n=int(ds['n_splits'])
            if units.value_counts().min()<n:
                raise ValueError('QC leaves too few identities for the approved stratified folds')
            cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=global_config['split_seed'])
            for i,(a,b) in enumerate(cv.split(units.index,units.values)):
                folds.append(dict(id=f'fold_{i:02d}',train_identity_ids=units.index[a].tolist(),
                                  test_identity_ids=units.index[b].tolist(),evaluation_unit='provided_identity_id'))
        elif method == 'co_culture_component':
            component_map=component_map if component_map is not None else co_culture_components(ds['source_root'])
            ids=sorted(selected.identity_id.unique()); missing=set(ids)-set(component_map)
            if missing: raise ValueError('some post-QC lines have no author pool membership')
            groups=defaultdict(list)
            for ident in ids: groups[component_map[ident]].append(ident)
            if len(groups)<2: raise ValueError('QC leaves fewer than two independent co-culture components')
            for i,held in enumerate(sorted(groups)):
                test=groups[held];train=sorted(set(ids)-set(test))
                folds.append(dict(id=f'fold_{i:02d}',train_identity_ids=train,test_identity_ids=test,
                                  held_out_component=held,evaluation_unit='co_culture_connected_component'))
        else: raise ValueError('unknown approved splitting method')
    covered=[]
    for fold in folds:
        if 'train_identity_ids' in fold:
            train=selected.loc[selected.identity_id.isin(fold['train_identity_ids'])]
            test=selected.loc[selected.identity_id.isin(fold['test_identity_ids'])]
            if set(train.identity_id)&set(test.identity_id):raise ValueError('identity leakage')
        else:
            train=selected.loc[selected.time_point.isin(fold['train_time_points'])]
            test=selected.loc[selected.time_point.isin(fold['test_time_points'])]
        if set(train.target_label)!=set(ds['class_names']):raise ValueError('a training fold loses an approved class')
        coverage=train.groupby('target_label').identity_id.nunique().to_dict()
        if any(coverage.get(label,0)<2 for label in ds['class_names']):
            raise ValueError('fewer than two training identities for a target class; cannot keep approved SupCon design')
        fold.update(train_cells=len(train),test_cells=len(test),training_identities_per_class=coverage,
                    checkpoint_policy='last_fixed_updates',validation_or_test_selects_checkpoint=False)
        covered.extend(test.cell_id.tolist())
    if len(covered)!=len(selected) or len(set(covered))!=len(selected):
        raise ValueError('each supervised cell must be held out exactly once')
    return folds


def dataset_folds(config, key):
    import pandas as pd
    ds=dataset_by_key(config,key); path=Path(ds['results_dir'])/'prepared/preparation_manifest.json'
    prepared=read_json(path); meta=pd.read_csv(prepared['metadata_path'],sep='\t',keep_default_na=False)
    folds=build_folds(meta,ds,config['globals'])
    record=dict(complete=True,folds=folds,seed=config['globals']['split_seed'],
                metadata_sha256=sha(prepared['metadata_path']),class_names=ds['class_names'],
                notes=config['scientific_limits'])
    write_json(Path(ds['results_dir'])/'folds.json',record)
    return folds


def train(config, key, fold_id, seed, device):
    from atlas_training import train_fold
    ds=dataset_by_key(config,key)
    fold=next(f for f in read_json(Path(ds['results_dir'])/'folds.json')['folds'] if f['id']==fold_id)
    return train_fold(Path(ds['results_dir'])/'prepared/preparation_manifest.json',
                      Path(config['results_root'])/'shared_prior/frozen_gene_prior.npz',
                      effective_config(config,ds),fold,int(seed),
                      Path(ds['results_dir'])/fold_id/f'seed_{seed}',device=device)


def write_eta(config, state):
    path=Path(config['report_root'])/'ETA.md'
    lines=['# 5개 아틀라스 v0 진행 현황','',f'갱신: {now()} (KST)','',
           f"전체 상태: {state['status']}",
           '전체 완료 시각은 QC와 첫 학습의 실측 전까지 산출하지 않는다. GPU0 사용 중이면 기다린다.',
           '동일한 2,000회 학습·3개 seed를 사용하며, 표본 분할 수는 실제 QC 후 확정한다.','',
           '| 자료 | 준비 | readout | 완료 학습 | 오류 |','|---|---|---|---:|---|']
    for key,item in state['datasets'].items():
        lines.append(f"| {key} | {item.get('preparation','pending')} | {item.get('readouts','pending')} | {item.get('completed_runs',0)}/{item.get('expected_runs','?')} | {item.get('error','')} |")
    lines.extend(['','기존 전체 뇌질환 통합본과 별도의 실험이다. KO는 두 line을 본 상태의 새 시간 일반화이며 새 donor 일반화가 아니다.'])
    path.write_text('\n'.join(lines)+'\n')


class AdoptedPrior:
    """Observe the same approved detached bootstrap without launching a copy."""
    def __init__(self,pid,config_path,manifest):
        self.pid=int(pid);self.config_path=str(Path(config_path).resolve());self.manifest=Path(manifest)
    def poll(self):
        try:
            command=Path(f'/proc/{self.pid}/cmdline').read_bytes()
            proc_state=Path(f'/proc/{self.pid}/stat').read_text().split()[2]
            if b'atlas_prior.py' in command and self.config_path.encode() in command and proc_state!='Z':return None
        except FileNotFoundError:pass
        record=read_json(self.manifest,{})
        return 0 if record.get('complete') is True else 1
    @property
    def returncode(self):return self.poll()


def run(config_path, poll_seconds=20):
    from run_workflow import gpu0_available
    from gpu0_lease import try_acquire
    config_path=Path(config_path).resolve(); config=read_json(config_path)
    if config.get('target_authorized') is not True or config['globals']['physical_gpu']!=0:
        raise ValueError('approved targets and physical GPU0 are required')
    source=read_json(config['source_collection_status'])
    if not source or source.get('status')!='complete' or source.get('complete_files')!=46:
        raise ValueError('all 46 selected source files must be verified')
    report=Path(config['report_root']); report.mkdir(parents=True,exist_ok=True)
    lock=(report/'workflow.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=read_json(report/'workflow_status.json',{})
    adopted=None
    for child in previous.get('active_children',[]):
        try:cmd=Path(f"/proc/{child['pid']}/cmdline").read_bytes()
        except FileNotFoundError:continue
        if b'atlas_prior.py' in cmd and str(config_path).encode() in cmd and previous.get('prior_pid')==child['pid']:
            adopted=AdoptedPrior(child['pid'],config_path,Path(config['results_root'])/'shared_prior/prior_manifest.json')
        elif b'atlas_workflow.py' in cmd or b'atlas_prior.py' in cmd:
            raise RuntimeError('an earlier workflow child remains active; refusing duplicate execution')
    state=dict(schema_version=1,model_name='v0',experiment_name=config['experiment_name'],
               pid=os.getpid(),status='preparing',complete=False,started_KST=now(),
               config=str(config_path),config_sha256=sha(config_path),physical_gpu=0,
               datasets={d['key']:dict(preparation='pending',readouts='pending',completed_runs=0) for d in config['datasets']},
               prior='pending',active_children=[],jobs=[])
    def record():
        state['updated_KST']=now();write_json(report/'workflow_status.json',state);write_eta(config,state)
    record()
    universe=create_gene_universe(config)
    qc_python=PROJECT/'.envs/data_qc/bin/python';model_python=PROJECT/'.envs/gnn/bin/python'
    priority={'notaras':0,'jerber':1,'ko':2,'nrxn1':3,'ndd':4}
    pending_cpu=sorted(config['datasets'],key=lambda d:priority[d['key']])
    cpu=[];gpu=None;pending_gpu=[];scheduled=set();prior_done=False;leases={}
    if adopted is not None:
        job=dict(kind='prior',dataset=None,pid=adopted.pid,log=str(Path(config['log_root'])/'bootstrap_prior.log'),
                 started_KST=previous.get('updated_KST',now()),adopted_bootstrap=True)
        state['jobs'].append(job);gpu=(adopted,job);state['prior']='running'
    def spawn(kind,command,dataset=None,**extra):
        env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        lease=None
        if kind!='prepare':
            lease=try_acquire(f"{config['experiment_name']}:{kind}:{dataset or 'shared'}")
            if lease is None:return None
            ready,info=gpu0_available()
            if not ready:
                lease.release();return None
            env.update(CUDA_VISIBLE_DEVICES=info['uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID')
        log=Path(config['log_root'])/(f"{kind}_{dataset or 'shared'}_{len(state['jobs']):03d}.log")
        log.parent.mkdir(parents=True,exist_ok=True)
        try:
            with log.open('ab') as out:process=subprocess.Popen(command,cwd=HERE,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                                                               pass_fds=(lease.fileno(),) if lease else ())
        except BaseException:
            if lease:lease.release()
            raise
        if lease:leases[process.pid]=lease
        job=dict(kind=kind,dataset=dataset,pid=process.pid,log=str(log),started_KST=now(),command=command,**extra)
        state['jobs'].append(job);return process,job
    try:
        while True:
            if sha(config_path)!=state['config_sha256']:raise RuntimeError('approved config changed mid-run')
            while pending_cpu and len(cpu)<2:
                ds=pending_cpu.pop(0);key=ds['key']
                result=spawn('prepare',[str(qc_python),'-u',__file__,'prepare','--config',str(config_path),'--dataset',key],key)
                cpu.append(result);state['datasets'][key]['preparation']='running'
            for item in list(cpu):
                process,job=item
                if process.poll() is None:continue
                cpu.remove(item);key=job['dataset'];job.update(exit_code=process.returncode,finished_KST=now())
                if process.returncode:
                    state['datasets'][key].update(preparation='failed',error=f"Source/QC failed; {job['log']}")
                else:state['datasets'][key]['preparation']='complete'
            if gpu is not None:
                process,job=gpu
                if process.poll() is not None:
                    lease=leases.pop(process.pid,None)
                    if lease:lease.release()
                    job.update(exit_code=process.returncode,finished_KST=now());gpu=None;key=job['dataset']
                    if process.returncode:
                        if job['kind']=='prior':raise RuntimeError(f"Shared prior failed; {job['log']}")
                        state['datasets'][key]['error']=f"{job['kind']} failed; {job['log']}"
                        if job['kind']=='readouts':state['datasets'][key]['readouts']='failed'
                    elif job['kind']=='prior':prior_done=True;state['prior']='complete'
                    elif job['kind']=='readouts':
                        state['datasets'][key]['readouts']='complete'
                        try:
                            folds=dataset_folds(config,key)
                            state['datasets'][key]['expected_runs']=len(folds)*len(config['globals']['seeds'])
                            for fold in folds:
                                for seed in config['globals']['seeds']:
                                    pending_gpu.append(('train',key,fold['id'],seed))
                        except Exception as error:state['datasets'][key]['error']=f'Fold design invalid after QC: {error}'
                    elif job['kind']=='train':state['datasets'][key]['completed_runs']+=1
            if prior_done:
                for ds in config['datasets']:
                    key=ds['key'];item=state['datasets'][key]
                    if item['preparation']=='complete' and key not in scheduled:
                        pending_gpu.append(('readouts',key,None,None));scheduled.add(key)
            if gpu is None:
                if not prior_done:
                    gpu=spawn('prior',[str(model_python),'-u',str(HERE/'scripts/atlas_prior.py'),'--gene-universe',str(universe),'--config',str(config_path),'--output',str(Path(config['results_root'])/'shared_prior'),'--device','cuda:0'])
                    if gpu:state['prior']='running'
                elif pending_gpu:
                    kind,key,fold,seed=pending_gpu[0]
                    args=[str(model_python),'-u',__file__,kind,'--config',str(config_path),'--dataset',key,'--device','cuda:0']
                    if kind=='train':args+=['--fold',fold,'--seed',str(seed)]
                    gpu=spawn(kind,args,key,fold=fold,seed=seed)
                    if gpu:
                        pending_gpu.pop(0)
                        if kind=='readouts':state['datasets'][key]['readouts']='running'
            state['active_children']=[job for process,job in cpu]+([gpu[1]] if gpu else [])
            state['status']='running' if state['active_children'] else 'waiting_for_GPU0'
            record()
            if not pending_cpu and not cpu and prior_done and not pending_gpu and gpu is None:break
            time.sleep(poll_seconds)
        state['status']='analysis_runs_finished'
        # The report stage verifies manifests rather than inferring completion from exit status.
        record()
        from atlas_report import write_report
        result=write_report(config_path)
        state.update(status='complete' if result['complete'] else 'complete_with_dataset_failures',complete=result['complete'],report=result)
        record();return state
    except BaseException as error:
        state.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        record();raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['run','prepare','readouts','train','genes'])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--dataset');parser.add_argument('--fold');parser.add_argument('--seed',type=int)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--poll-seconds',type=int,default=20)
    args=parser.parse_args();config=read_json(args.config)
    if args.stage=='run':result=run(args.config,args.poll_seconds)
    elif args.stage=='genes':result=str(create_gene_universe(config))
    elif args.stage=='prepare':result=prepare_dataset(config,args.dataset)
    elif args.stage=='readouts':result=prepare_readouts(config,args.dataset,args.device)
    else:result=train(config,args.dataset,args.fold,args.seed,args.device)
    print(json.dumps(result,ensure_ascii=False,default=str),flush=True)


if __name__=='__main__':main()
