"""Run all five native versions on one immutable corrected-expression input.

External E1 results and all older studies remain read-only. Only E2 is refit.
Each run is resumable, identity-bound and independent of the SSH client.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

VERSIONS = ('v0', 'v1', 'v2', 'v3', 'v4')
NAME = 'scvi3000_20261203'
SEEDS = (20261203, 20261204, 20261205)


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


def bind(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError(f'Existing experiment identity differs: {path}')
    else:
        save(path, value)
    return digest(value)


def validate(config):
    if tuple(config['versions']) != VERSIONS or tuple(config['seeds']) != SEEDS:
        raise ValueError('Exactly v0-v4 and the three predeclared E2 seeds are required')
    fixed = dict(name=NAME, expected_runs=15, expected_cells=69740,
        expected_donors=93, n_genes=3000, use_sysvi=False, prior_frozen=True,
        E1_retrained=False, E2_updates=2580, validation_every=258,
        input_expression_mode='hjl_scvi_corrected', physical_gpu=0,
        learning_rate=1e-4,weight_decay=.01,contrastive_weight=.1,temperature=.1,
        cells_per_bag=32,classification_min_cells=3,contrastive_min_cells=20,
        donors_per_class=2)
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError('Fixed corrected-expression comparison settings changed')
    if config['expected_split_donors'] != {'train':55, 'val':19, 'test':19}:
        raise ValueError('Preserve the original donor splits')
    if config['physical_gpu_uuid'] != 'GPU-00000000-0000-4000-8000-000000000001':
        raise ValueError('Physical GPU0 identity changed')


class Progress:
    def __init__(self, root):
        self.root = Path(root); self.started = time.monotonic()
        self.completed = 0; self.durations = []

    def __call__(self, stage, **details):
        if 'elapsed_seconds' in details:
            details['training_elapsed_seconds'] = details.pop('elapsed_seconds')
        record = dict(complete=stage == 'complete', stage=stage,
            updated_KST=now(), pid=os.getpid(), completed_runs=self.completed,
            total_runs=15, elapsed_seconds=round(time.monotonic()-self.started, 2), **details)
        if self.durations and self.completed < 15:
            record['estimated_remaining_seconds'] = round((15-self.completed)*sum(self.durations)/len(self.durations))
            record['ETA_basis'] = 'mean completed native E2 runs; differing Transformer cost and reporting additional'
        save(self.root/'reports/status.json', record)
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def dependencies(project, root):
    for p in (project/'Model_development/v0/scripts', project/'Model_development/v0/src',
              project/'Model_development/v1/src', project/'Model_development/v2/src',
              project/'Model_murged/v0/src', root/'src'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import numpy as np
    import pandas as pd
    import torch
    from . import models
    from . import data
    from merged_v0 import workflow as gpu_helpers
    # A private module instance preserves the proven checkpoint/evaluation loop
    # without mutating an existing workflow's globals or source files.
    source = project/'Model_development/v0/scripts/train_model.py'
    spec = importlib.util.spec_from_file_location('scvi3000_private_training', source)
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    training.disease_update = models.disease_update
    original_save = training._save_checkpoint

    def save_checkpoint(path, checkpoint):
        checkpoint = dict(checkpoint)
        checkpoint['input_preprocessing'] = 'HJL corrected log1p CP10k3000 directly -> fixed-prior weighted readout -> train-only scaler; no second log/CP10K; no SysVI latent'
        checkpoint['model_name'] = 'scvi3000_' + Path(path).parent.parent.name
        checkpoint['input_mode'] = 'hjl_scvi_corrected'
        checkpoint['use_sysvi'] = False
        original_save(path, checkpoint)
    training._save_checkpoint = save_checkpoint
    return dict(np=np, pd=pd, torch=torch, models=models, data=data,
                training=training, gpu_helpers=gpu_helpers)


def scientific_sources(project, root):
    files = [Path(__file__), root/'src/scvi3000_comparison/models.py',
        root/'src/scvi3000_comparison/data.py', project/'Model_development/v0/scripts/train_model.py',
        project/'Model_development/v1/src/disease_prior/model.py',
        project/'Model_development/v1/src/disease_prior/objectives.py',
        project/'Model_development/v2/src/disease_transformer/model.py',
        project/'Model_development/v2/src/disease_transformer/objectives.py',
        project/'Model_development/v0/src/biobert_graph_contrastive/model.py',
        project/'Model_development/v2/scripts/01_01_prepare_expression_evidence.py',
        project/'Model_murged/v0/src/merged_v0/workflow.py']
    # Include the actual package files loaded by the native v0 class too.
    import all_brain_model
    from biobert_graph_contrastive import objectives
    files += [Path(all_brain_model.__file__),Path(objectives.__file__)]
    for path in (project/'Model_development/v0/src/all_brain_model').glob('*.py'):
        files.append(path)
    return {str(path.resolve()):sha(path) for path in files}


def prepare_readouts(root, config, prepared, deps, protocol, progress):
    np = deps['np']; metadata = prepared['metadata']; n = len(metadata)
    train = metadata.loc[metadata.model_split.eq('train')].copy()
    keys = ['donor_id','broad_cell_type','coarse_region']
    sizes = train.groupby(keys, observed=True).donor_id.transform('size').to_numpy(float)
    groups = train.drop_duplicates(keys).groupby('donor_id', observed=True).size()
    weights = 1/(len(groups)*train.donor_id.map(groups).to_numpy(float)*sizes)
    tr = train.master_row.to_numpy(int)
    if not np.isclose(weights.sum(), 1):
        raise ValueError('Train-only donor/group weights do not sum to one')
    result = {}
    for version in VERSIONS:
        folder = root/'prepared'/version; folder.mkdir(parents=True, exist_ok=True)
        marker = folder/'readout_manifest.json'; width = 384 if version == 'v2' else 128
        if marker.exists():
            m = read(marker)
            if m.get('complete') is not True or m['protocol'] != protocol:
                raise ValueError('Readout cache identity changed')
            for name, expected in m['outputs_sha256'].items():
                if sha(folder/name) != expected:
                    raise ValueError('Completed corrected readout changed')
        else:
            progress('preparing_corrected_readout_CPU', version=version, width=width)
            path = folder/'readouts.npy'; tmp = folder/'readouts.npy.partial'
            values = np.lib.format.open_memmap(tmp, mode='w+', dtype='float32', shape=(n,width))
            prior = prepared['priors'][version]
            for start in range(0,n,config['readout_chunk_rows']):
                stop = min(n,start+config['readout_chunk_rows'])
                values[start:stop] = deps['models'].build_readout(version,
                    prepared['x'][start:stop], prior['gene'], prior['disease'])
            values.flush(); del values; os.replace(tmp,path)
            values = np.load(path, mmap_mode='r')
            selected = np.asarray(values[tr], dtype=np.float64)
            mean = np.sum(selected*weights[:,None], axis=0, dtype=np.float64)
            std = np.sqrt(np.maximum(np.sum((selected-mean)**2*weights[:,None], axis=0),0)).clip(1e-3)
            for name, array in [('train_mean.npy',mean.astype('float32')),('train_std.npy',std.astype('float32'))]:
                deps['data']._npy(folder/name, array)
            names = ['readouts.npy','train_mean.npy','train_std.npy']
            save(marker,dict(complete=True,protocol=protocol,shape=[n,width],
                version=version,source_units=config['input_units'],use_sysvi=False,
                additional_log_or_library_normalization=False,train_only_scaler=True,
                scaler_weighting='equal donor, equal type/region group, equal cells',
                outputs_sha256={name:sha(folder/name) for name in names}))
        result[version] = np.load(folder/'readouts.npy',mmap_mode='r')
        if result[version].shape != (n,width):
            raise ValueError('Corrected readout shape changed')
    return result


def sampler_protocol(training, metadata, seed, updates):
    import numpy as np
    cache = np.arange(len(metadata),dtype='float32')[:,None]
    sampler = training.DonorBagSampler(cache, metadata, num_classes=3, seed=seed,
        cells_per_bag=32,classification_min_cells=3,contrastive_min_cells=20,donors_per_class=2)
    exposure = hashlib.sha256()
    for _ in range(updates):
        for batch in (sampler.classification_batch(),sampler.contrastive_batch()):
            if batch is not None:
                exposure.update(batch['readouts'].numpy().tobytes())
                exposure.update(batch['cell_mask'].numpy().tobytes())
    return dict(final_state=sampler.state_dict(), sampled_rows_sha256=exposure.hexdigest())


def dataset_donor_predictions(model, embeddings, metadata, split, device, deps):
    """Exact mean embedding -> clinical head, then equal group probability mean."""
    torch,np,pd = deps['torch'],deps['np'],deps['pd']
    selected = metadata.loc[metadata.model_split.eq(split)]
    records = []; model.eval()
    with torch.no_grad():
        for key,frame in selected.groupby(['donor_id','dataset','broad_cell_type','coarse_region'],observed=True,sort=True):
            if len(frame)<3:
                continue
            ids = frame.master_row.to_numpy(int)
            mean = np.asarray(embeddings[ids],dtype=np.float64).mean(0).astype('float32')
            probability = torch.softmax(model.diagnosis_decoder(torch.as_tensor(mean[None],device=device)),dim=-1)[0].cpu().numpy()
            records.append(dict(donor_id=key[0],dataset=key[1],broad_cell_type=key[2],coarse_region=key[3],
                class_index=int(frame.class_index.iloc[0]),split=split,cells=len(frame),
                **{f'probability_{i}':float(p) for i,p in enumerate(probability)}))
    groups = pd.DataFrame(records)
    if groups.empty:
        raise ValueError('No source-specific clinical groups')
    columns = [f'probability_{i}' for i in range(3)]
    donors = groups.groupby(['donor_id','dataset'],observed=True,sort=True)[columns].mean()
    donors['class_index'] = groups.groupby(['donor_id','dataset'],observed=True).class_index.first()
    donors['n_groups'] = groups.groupby(['donor_id','dataset'],observed=True).size()
    donors['split'] = split
    return donors.reset_index(),groups


def fit_grid(root, config, prepared, caches, deps, protocol, progress):
    np,torch,training = deps['np'],deps['torch'],deps['training']
    metadata = prepared['metadata'];view = training.training_view(metadata,3)
    if len(view)!=69740:
        raise ValueError('Every current cell must remain eligible')
    trajectories = {str(seed):sampler_protocol(training,view,seed,2580) for seed in SEEDS}
    save(root/'results/paired_sampling_protocol.json',trajectories)
    settings = training.TrainingSettings(max_updates=2580,validation_every=258,
        patience=11,learning_rate=1e-4,contrastive_weight=.1,temperature=.1)
    runs = []
    for version in VERSIONS:
        prior = prepared['priors'][version]; cache = caches[version]
        mean = np.load(root/'prepared'/version/'train_mean.npy')
        std = np.load(root/'prepared'/version/'train_std.npy')
        for seed in SEEDS:
            folder = root/'results'/version/f'seed_{seed}'; folder.mkdir(parents=True,exist_ok=True)
            identity = dict(protocol=protocol,version=version,seed=seed,settings=vars(settings),
                readout_sha256=sha(root/'prepared'/version/'readouts.npy'),
                sampled_rows_sha256=trajectories[str(seed)]['sampled_rows_sha256'])
            binding = bind(folder/'run_identity.json',identity)
            marker = folder/'run_manifest.json'
            started = time.monotonic()
            if marker.exists() and read(marker).get('complete'):
                result = read(marker)
                if result['binding'] != binding:
                    raise ValueError('Finished model belongs to another study')
                for name,entry in result['output_files'].items():
                    if sha(folder/name) != entry['sha256']:
                        raise ValueError('Finished model artifact changed')
            else:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                torch.set_num_threads(config['torch_threads']);torch.cuda.reset_peak_memory_stats()
                model = deps['models'].make_classifier(version,prior['gene'],prior['disease'],mean,std).to('cuda:0')
                model.gene_ids = prepared['genes']
                sampler = training.DonorBagSampler(cache,view,num_classes=3,seed=seed,
                    cells_per_bag=32,classification_min_cells=3,contrastive_min_cells=20,donors_per_class=2)
                progress('E2_training_started',version=version,seed=seed,readout_dim=cache.shape[1])
                result = training.optimize_model(model,cache,view,folder,device='cuda:0',seed=seed,
                    settings=settings,sampler=sampler,progress=lambda row:progress('E2_training',version=version,
                        **{k:v for k,v in row.items() if k not in ('stage','model_name')}))
                if result['updates_completed']!=2580 or digest(sampler.state_dict())!=digest(trajectories[str(seed)]['final_state']):
                    raise ValueError('Fixed E2 budget or matched donor sampling changed')
                embedding_path = folder/'cell_embeddings.npy'
                training.export_cell_embeddings(model,cache,embedding_path,device='cuda:0',
                    chunk_rows=config['inference_batch_size'])
                embeddings = np.load(embedding_path,mmap_mode='r')
                for split in ('val','test'):
                    donors,groups = dataset_donor_predictions(model,embeddings,metadata,split,'cuda:0',deps)
                    donors.to_csv(folder/f'{split}_dataset_donor_predictions.tsv',sep='\t',index=False)
                    groups.to_csv(folder/f'{split}_dataset_group_predictions.tsv',sep='\t',index=False)
                # Both checkpoint kinds explicitly identify the adapted RNA
                # semantics and native E2 class. Exact reload is verified.
                for filename in ('best_model.pt','last_state.pt'):
                    checkpoint = torch.load(folder/filename,map_location='cpu',weights_only=False)
                    checkpoint.update(version=version,gene_ids=prepared['genes'],binding=binding,
                        prior_frozen=True,use_sysvi=False,readout_dim=cache.shape[1],
                        model_class=f'{model.__class__.__module__}.{model.__class__.__name__}')
                    if filename=='best_model.pt':
                        restored = deps['models'].make_classifier(version,prior['gene'],prior['disease'],mean,std).to('cuda:0')
                        restored.load_state_dict(checkpoint['state_dict']);restored.eval();model.eval()
                        with torch.no_grad():
                            rows = torch.as_tensor(np.asarray(cache[:16]).copy(),device='cuda:0')
                            if not torch.equal(restored.forward_readout_cells(rows)['cell_embedding'],model.forward_readout_cells(rows)['cell_embedding']):
                                raise ValueError('Exact native checkpoint reload changed cell embeddings')
                        del restored
                    training._save_checkpoint(folder/filename,checkpoint)
                tracked = ['best_model.pt','last_state.pt','training.tsv','validation_history.json',
                    'cell_embeddings.npy','val_donor_predictions.tsv','test_donor_predictions.tsv',
                    'val_group_predictions.tsv','test_group_predictions.tsv',
                    'val_dataset_donor_predictions.tsv','test_dataset_donor_predictions.tsv',
                    'val_dataset_group_predictions.tsv','test_dataset_group_predictions.tsv']
                result.update(complete=True,binding=binding,version=version,arm=version,
                    model_name=f'{version}_scvi3000',
                    E1_retrained=False,prior_frozen=True,use_sysvi=False,cells=69740,genes=3000,
                    readout_dim=cache.shape[1],readout_path=str((root/'prepared'/version/'readouts.npy').resolve()),
                    input_expression_mode='hjl_scvi_corrected',additional_log_or_library_normalization=False,
                    E2_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    dataset_prediction_aggregation='mean cell embedding per donor/dataset/type/region -> head -> equal mean group probabilities per donor/dataset',
                    physical_gpu=0,CUDA_VISIBLE_DEVICES=config['physical_gpu_uuid'],
                    peak_cuda_allocated_mib=round(torch.cuda.max_memory_allocated()/(1024**2),3),
                    run_elapsed_seconds=round(time.monotonic()-started,3),
                    new_confirmatory_test_cohort=False,
                    output_files={name:{'sha256':sha(folder/name),'bytes':(folder/name).stat().st_size} for name in tracked})
                save(folder/'evaluation.json',result);save(marker,result)
                del model,sampler,embeddings;torch.cuda.empty_cache()
            runs.append(dict(version=version,arm=version,seed=seed,path=str(folder.resolve())))
            progress.completed=len(runs);progress.durations.append(result['run_elapsed_seconds'])
            save(root/'results/training_runs.json',dict(complete=False,runs=runs,expected_runs=15,protocol=protocol))
            progress('run_complete',version=version,seed=seed)
    save(root/'results/training_runs.json',dict(complete=True,runs=runs,expected_runs=15,
        E2_updates_per_run=2580,E1_retrained=False,prior_frozen=True,use_sysvi=False,
        matched_donor_sampling_verified=True,protocol=protocol,completed_KST=now()))


def execute(root, config, prepare_only=False):
    validate(config); root=Path(root).resolve();project=Path(config['project_root']).resolve()
    for name in ('prepared','results','reports','logs'):(root/name).mkdir(parents=True,exist_ok=True)
    lock=(root/'reports/worker.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress=Progress(root);deps=dependencies(project,root)
    deps['torch'].set_num_threads(config['torch_threads'])
    progress('validating_corrected_RNA_and_frozen_priors_CPU')
    prepared=deps['data'].prepare(project,root,config)
    sources=scientific_sources(project,root)
    protocol=bind(root/'results/protocol_identity.json',dict(config=config,
        data_binding=prepared['binding'],scientific_sources=sources))
    save(root/'reports/configuration.json',config)
    caches=prepare_readouts(root,config,prepared,deps,protocol,progress)
    if deps['torch'].cuda.is_initialized():
        raise RuntimeError('Preparation unexpectedly initialized CUDA')
    if prepare_only:
        progress('CPU_preflight_complete',training_started=False);return 0
    with deps['gpu_helpers'].gpu_lease(config,progress) as observed:
        # The unchanged long-lived low-memory job may coexist; other jobs are
        # neither interrupted nor silently accepted by the identity guard.
        for path,expected in sources.items():
            if sha(path)!=expected:raise ValueError('Code changed while waiting for GPU')
        torch=deps['torch']
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=config['physical_gpu_uuid']:
            raise RuntimeError('Unexpected GPU visibility')
        if torch.cuda.device_count()!=1:raise RuntimeError('Only physical GPU0 must be visible')
        torch.cuda.set_per_process_memory_fraction(config['gpu_memory_fraction'],0)
        save(root/'reports/gpu_runtime.json',dict(physical_gpu=0,uuid=config['physical_gpu_uuid'],
            memory_fraction=config['gpu_memory_fraction'],observation=observed,started_KST=now()))
        fit_grid(root,config,prepared,caches,deps,protocol,progress)
    progress('evaluating_saved_models_CPU')
    from .evaluation import evaluate
    final=evaluate(root,config,progress=progress)
    progress('complete',**{k:v for k,v in final.items() if k not in ('complete','stage')})
    return 0


def main(argv=None):
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=root)
    parser.add_argument('--config',type=Path,default=root/'config.json')
    parser.add_argument('--detach',action='store_true');parser.add_argument('--worker',action='store_true')
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--status',action='store_true')
    args=parser.parse_args(argv);config=read(args.config);validate(config)
    root=args.root.resolve()
    for name in ('prepared','results','reports','logs'):(root/name).mkdir(parents=True,exist_ok=True)
    if args.status:
        path=root/'reports/status.json'
        print(json.dumps(read(path) if path.exists() else {'stage':'not_started'},ensure_ascii=False,indent=2));return 0
    if args.detach and not args.worker:
        launch=root/'reports/launch.json'
        if launch.exists():
            old=read(launch)
            try:
                command=(Path('/proc')/str(old['pid'])/'cmdline').read_bytes().decode().replace('\0',' ')
                if str(root/'scripts/02_run.py') in command:
                    print(json.dumps(old,ensure_ascii=False,indent=2));return 0
            except OSError:pass
        command=[sys.executable,'-u',str(root/'scripts/02_run.py'),'--worker','--root',str(root),'--config',str(args.config.resolve())]
        if args.prepare_only:command.append('--prepare-only')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=config['physical_gpu_uuid'],CUDA_DEVICE_ORDER='PCI_BUS_ID',
            OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMBA_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        with (root/'logs/workflow.log').open('a') as stream:
            child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=child.pid,command=command,launched_KST=now(),survives_disconnect=True,
            expected_runs=15,physical_gpu=0,log=str(root/'logs/workflow.log'))
        save(launch,record);print(json.dumps(record,ensure_ascii=False,indent=2));return 0
    try:
        return execute(root,config,args.prepare_only)
    except BaseException as error:
        save(root/'reports/failure.json',dict(complete=False,error=repr(error),failed_KST=now(),pid=os.getpid()))
        raise

