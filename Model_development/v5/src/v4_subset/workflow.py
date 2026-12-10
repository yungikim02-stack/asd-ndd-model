"""Fresh v3/v5 E1+E2 comparison on the unchanged v4 reduced SysVI cohort.

This module owns only its named v5 experiment outputs. v3/v4/v5 source assets,
cohort integration, external graphs and previous fits are read-only.
"""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

NAME = 'v3_v5_v4_subset_20261202'
ARMS = ('v3_original', 'v5_repaired')
CLASSES = ('Control','ASD','Dup15q')
ROOT = Path(__file__).resolve().parents[2]

def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def identity(path,contents=False):
    path=Path(path).resolve();s=path.stat()
    d=dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino)
    if contents:d['sha256']=sha(path)
    return d
def bind(path,value):
    path=Path(path)
    if path.exists():
        if read(path)!=value:raise ValueError(f'Immutable comparison binding changed: {path}')
    else:save(path,value)
    return digest(value)
def resolve(root,value):
    p=Path(value);return p if p.is_absolute() else Path(root)/p

def paths(root,s):
    d={k:resolve(root,s[k]) for k in ('output','report','logs','assets')}
    for p in d.values():
        if not p.resolve().is_relative_to(Path(root).resolve()) or NAME not in p.parts:raise ValueError('New outputs must stay in isolated v5 comparison folders')
        p.mkdir(parents=True,exist_ok=True)
    return d

def config(path):
    s=read(path)
    required=dict(name=NAME,arms=list(ARMS),retained_cells=69740,retained_donors=93,retained_genes=30031,
        donor_split_counts=dict(train=55,val=19,test=19),physical_gpu=0,
        physical_gpu_uuid='GPU-00000000-0000-4000-8000-000000000001',GG_edges=151194,DG_edges=918,
        gpu_policy='bounded_shared_gpu0',gpu_memory_fraction=.15,first_encoder_updates=1000,E2_updates=2580,
        seeds=[20261126,20261127,20261128],class_labels=list(CLASSES),BioBERT_frozen=True,message_passing_layers=0)
    if any(s.get(k)!=v for k,v in required.items()):raise ValueError('Fixed v4-cohort v3/v5 comparison protocol changed')
    return s

def dependencies(root,s):
    for p in (Path(s['v4_root'])/'src',Path(root)/'src'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    from disease_text_views import workflow as wf
    d=wf.dependencies(Path(s['v4_root']),s)
    from no_gnn_prior.model import NoGNNPriorPretrainer
    from attribute_repair.model import AttributeRepairPriorPretrainer
    from disease_text_views import selected_gpu
    d.update(wf=wf,V3Prior=NoGNNPriorPretrainer,V5Prior=AttributeRepairPriorPretrainer,gpu=selected_gpu)
    return d

class Progress:
    def __init__(self,folder,s):self.folder=Path(folder);self.settings=s;self.started=time.monotonic();self.completed_runs=0;self.run_times=[]
    def __call__(self,stage,**detail):
        v=dict(complete=False,stage=stage,updated_KST=now(),pid=os.getpid(),physical_gpu=0,model='v3_v5_v4_subset',completed_runs=self.completed_runs,total_runs=6,elapsed_seconds=round(time.monotonic()-self.started,2))
        if 'elapsed_seconds' in detail:detail['training_elapsed_seconds']=detail.pop('elapsed_seconds')
        v.update(detail)
        if self.run_times:
            rem=sum(self.run_times)/len(self.run_times)*max(0,6-self.completed_runs)
            v.update(estimated_remaining_seconds=round(rem),ETA_KST=datetime.fromtimestamp(time.time()+rem,ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),ETA_basis='mean completed fresh E1+readout+E2 runs; report time additional')
        save(self.folder/'status.json',v);print(json.dumps(v,ensure_ascii=False,allow_nan=False),flush=True)

def process_record(pid):
    p=Path('/proc')/str(pid)
    try:
        stat=(p/'stat').read_text()
        return dict(pid=int(pid),starttime_ticks=stat[stat.rfind(')')+2:].split()[19],cmdline_sha256=hashlib.sha256((p/'cmdline').read_bytes()).hexdigest())
    except FileNotFoundError:return None

def shared_gpu_probe(s,runner=None):
    """Bounded coexistence with one pinned existing job; never edit its lease."""
    check=lambda args: subprocess.check_output(args,text=True,timeout=10) if runner is None else runner(args)
    try:
        rows=list(csv.reader(check(['nvidia-smi','--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).splitlines()))
        row=next(r for r in rows if int(r[0].strip())==0)
        if row[1].strip()!=s['physical_gpu_uuid']:raise ValueError('Physical GPU0 UUID changed')
        memory,free,util=map(float,[row[2],row[3],row[4]])
        proc=list(csv.reader(check(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader']).splitlines()))
        pids=sorted({int(r[0].strip()) for r in proc if len(r)==2 and r[1].strip()==s['physical_gpu_uuid'] and int(r[0].strip())!=os.getpid()})
        allowed=s['allowed_external_process'];unexpected=[]
        for pid in pids:
            observed=process_record(pid)
            expected={k:allowed[k] for k in ('pid','starttime_ticks','cmdline_sha256')}
            if observed!=expected:unexpected.append(pid)
        ok=not unexpected and memory<=s['max_external_memory_mib'] and free>=s['min_free_memory_mib'] and util<=s['max_initial_utilization_percent']
        return dict(available=ok,physical_gpu=0,observed_uuid=row[1].strip(),memory_mib=memory,free_memory_mib=free,utilization_percent=util,external_pids=pids,unexpected_pids=unexpected,policy='bounded_shared_gpu0')
    except Exception as e:return dict(available=False,physical_gpu=0,reason='query_or_identity_failed',error=repr(e))

def wait_gpu(s,progress):
    while True:
        a=shared_gpu_probe(s)
        if a['available']:
            time.sleep(s['gpu_confirmation_seconds']);b=shared_gpu_probe(s)
            if b['available']:progress('bounded_shared_gpu0_ready',availability=b);return b
        progress('waiting_bounded_shared_gpu0',availability=a);time.sleep(s['gpu_poll_seconds'])

def prepare(root,s,deps,progress,config_path,load_weights=True):
    np,pd,sp=deps['np'],deps['pd'],deps['sparse'];d=paths(root,s);old=Path(s['reference_prepared']);a=Path(s['reference_encoded']);r=Path(s['repaired_assets'])
    progress('validating_frozen_v4_inputs')
    validation=read(old/'data_validation.json');manifest=read(a/'encoded_manifest.json');wm=read(old/'weights_manifest.json')
    if not all(v.get('complete') is True for v in (validation,manifest,wm)):raise ValueError('Frozen v4 prepared sources are incomplete')
    if validation['execution_binding']!=manifest['execution_binding'] or validation['execution_binding']!=wm['execution_binding']:raise ValueError('v4 source bindings disagree')
    if identity(old/'expression_weights.npz')!=wm['weights_identity']:raise ValueError('Frozen v4 RNA weight cache changed')
    for name,h in manifest['outputs_sha256'].items():
        if sha(a/name)!=h:raise ValueError('Frozen v4 BioBERT/graph input changed')
    repair=read(r/'asset_manifest.json')
    if not repair.get('complete') or repair.get('patient_data_used') is not False or repair.get('graphs_changed') is not False:raise ValueError('v5 repaired assets lack external-only provenance')
    for name in ('gene_name_features.npy','gene_attribute_features.npy','gene_attribute_mask.npy','disease_name_features.npy','disease_attribute_features.npy','disease_attribute_mask.npy','nodes.tsv','disease_nodes.tsv'):
        if name in repair['files'] and sha(r/name)!=repair['files'][name]['sha256']:raise ValueError('Frozen v5 asset changed')
    meta=pd.read_csv(old/'metadata.tsv',sep='\t',keep_default_na=False)
    genes=tuple(pd.read_csv(old/'genes.tsv',sep='\t').gene_id.astype(str));latent=np.load(old/'shared_sysvi.npy',allow_pickle=False)
    if len(meta)!=69740 or len(genes)!=30031 or len(set(genes))!=30031 or latent.shape!=(69740,30):raise ValueError('Unexpected v4 reduced data shape')
    donors=meta.drop_duplicates('donor_id')
    if donors.model_split.value_counts().to_dict()!=s['donor_split_counts'] or set(meta.diagnosis)!=set(CLASSES) or meta.groupby('donor_id').diagnosis.nunique().max()!=1:raise ValueError('v4 reduced diagnoses/splits changed')
    if set(meta.donor_id)&set(s['excluded_donors']):raise ValueError('Excluded mixed-diagnosis donor returned')
    fullgenes=pd.read_csv(s['canonical_gene_ids'],sep='\t',usecols=['gene_id'],keep_default_na=False).gene_id.tolist()
    repaired_gene_ids=pd.read_csv(r/'nodes.tsv',sep='\t',usecols=['gene_id'],keep_default_na=False).gene_id.astype(str).tolist()
    if tuple(repaired_gene_ids)!=tuple(fullgenes):raise ValueError('Repaired name/attribute gene order differs from original canonical IDs')
    positions=deps['core'].map_gene_positions(genes,fullgenes)
    disease_table=pd.read_csv(r/'disease_nodes.tsv',sep='\t',keep_default_na=False)
    dp=[int(disease_table.loc[disease_table.class_label.eq(c),'class_index'].iloc[0])-1 for c in CLASSES[1:]]
    allinputs={n:np.load(a/(n+'.npy'),allow_pickle=False) for n in ('gene_features','legacy_features','gg_index','gg_weight','dg_index','dg_weight','relation_features')}
    for prefix,pos in (('gene',positions),('disease',dp)):
        for suffix in ('name_features','attribute_features','attribute_mask'):
            key=f'{prefix}_{suffix}';full=np.load(r/(key+'.npy'),mmap_mode='r',allow_pickle=False)
            allinputs[key]=np.asarray(full[pos]).copy()
    if allinputs['gg_index'].shape!=(2,151194) or allinputs['dg_index'].shape!=(2,918):raise ValueError('Original v4 GG/DG edge counts changed')
    if int(allinputs['gene_attribute_mask'].sum())!=17520 or not allinputs['disease_attribute_mask'].all():raise ValueError('Expected 17520 genuine gene attributes and both disease definitions')
    # Source order is canonical master; exact row indexing is shared by both arms.
    for prefix,n in (('gene',30031),('disease',2)):
        names,attrs,mask=[allinputs[f'{prefix}_{x}'] for x in ('name_features','attribute_features','attribute_mask')]
        if names.shape!=(n,768) or attrs.shape!=names.shape or mask.shape!=(n,) or mask.dtype!=np.bool_:raise ValueError('v5 name/attribute alignment changed')
        if not np.isfinite(names).all() or not np.isfinite(attrs).all() or np.any(attrs[~mask]!=0):raise ValueError('Invalid missing attribute treatment')
    tracked=[Path(__file__),Path(root)/'scripts/02_02_run_v4_subset_comparison.py',Path(s['v3_root'])/'src/no_gnn_prior/model.py',Path(root)/'src/attribute_repair/model.py',Path(s['v4_root'])/'src/disease_text_views/workflow.py',Path(s['v1_root'])/'src/sysvi_prior/model.py',Path(s['v0_root'])/'scripts/train_model.py',Path(s['v1_root'])/'src/disease_prior/model.py',Path(s['v1_root'])/'src/disease_prior/objectives.py',Path(s['v1_root'])/'scripts/06_02_sysvi_prior_workflow.py',Path(s['v0_root'])/'scripts/run_full_master_ablations.py',Path(s['v0_root'])/'scripts/data_preparation.py']
    sourcefiles=[old/n for n in ('metadata.tsv','genes.tsv','shared_sysvi.npy','data_validation.json','weights_manifest.json')]+[a/'encoded_manifest.json',r/'asset_manifest.json',r/'disease_nodes.tsv',Path(s['source_split'])]
    record=dict(config_sha256=sha(config_path),settings=s,scientific_code_sha256={str(p.resolve()):sha(p) for p in tracked},source_files={str(p.resolve()):identity(p,True) for p in sourcefiles},weights_identity=wm['weights_identity'],source_v4_binding=validation['execution_binding'],v5_inputs_array_sha256={k:deps['base'].array_sha(v) for k,v in allinputs.items()},all_30031_genes_used=True,E1_uses_patient_labels=False,E1_uses_patient_expression=False,E1_changes_are_bundle=True)
    binding=bind(d['output']/'protocol_identity.json',record)
    for key,values in allinputs.items():deps['wf'].atomic_npy(d['assets']/(key+'.npy'),values)
    meta.to_csv(d['output']/'metadata.tsv',sep='\t',index=False);pd.DataFrame({'gene_id':genes}).to_csv(d['output']/'genes.tsv',sep='\t',index=False)
    deps['wf'].atomic_npy(d['output']/'shared_sysvi.npy',latent)
    save(d['output']/'data_validation.json',{**validation,'execution_binding':binding,'source_v4_binding':validation['execution_binding'],'genes':30031,'gg_edges':151194,'dg_edges':918,'both_E1_E2_refit':True})
    save(d['assets']/'asset_manifest.json',dict(complete=True,execution_binding=binding,genes=30031,diseases=2,gg_edges=151194,dg_edges=918,gene_attributes=int(allinputs['gene_attribute_mask'].sum()),disease_attributes=int(allinputs['disease_attribute_mask'].sum()),patient_data_used_for_text=False,arrays_sha256={k:deps['base'].array_sha(v) for k,v in allinputs.items()}))
    progress('loading_frozen_expression_weights',path=str(old/'expression_weights.npz'))
    weights=sp.load_npz(old/'expression_weights.npz') if load_weights else None
    if weights is not None and weights.shape!=(69740,30031):raise ValueError('Frozen expression weights shape changed')
    view=deps['training'].training_view(meta,3)
    for col in ('diagnosis','cell_diagnosis_original','source_row'):view[col]=meta[col].to_numpy()
    return dict(binding=binding,genes=genes,metadata=view,latent=latent,weights=weights,assets=d['assets'],output=d['output'],inputs=allinputs)

def train_prior(root,s,p,arm,seed,deps,progress,device):
    np,torch,training=deps['np'],deps['torch'],deps['training'];f=p['output']/arm/f'seed_{seed}'/'prior';f.mkdir(parents=True,exist_ok=True)
    binding=bind(f/'prior_identity.json',dict(protocol=p['binding'],arm=arm,seed=seed,updates=1000,feature_weight=1. if arm=='v3_original' else 0.,attribute_weight=.1,relation_weight=1.))
    marker=f/'prior_manifest.json'
    if marker.exists() and read(marker).get('complete'):
        m=read(marker)
        if m['binding']!=binding or any(sha(f/n)!=h for n,h in m['outputs_sha256'].items()):raise ValueError('Completed E1 cache changed')
        return np.load(f/'gene_embeddings.npy'),np.load(f/'disease_embeddings.npy')
    training.set_seed(seed);x=p['inputs'];common=dict(gg_edge_index=torch.as_tensor(x['gg_index']),gg_edge_weight=x['gg_weight'],dg_edge_index=torch.as_tensor(x['dg_index']),dg_edge_weight=x['dg_weight'],relation_features=x['relation_features'],hidden_dim=128,layers=2,dropout=.1)
    if arm=='v3_original':model=deps['V3Prior'](x['gene_features'],x['legacy_features'],**common)
    elif arm=='v5_repaired':model=deps['V5Prior'](x['gene_name_features'],x['disease_name_features'],gene_attribute_features=x['gene_attribute_features'],disease_attribute_features=x['disease_attribute_features'],gene_attribute_mask=x['gene_attribute_mask'],disease_attribute_mask=x['disease_attribute_mask'],**common)
    else:raise ValueError('Unknown comparison arm')
    model=model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=s['first_encoder_learning_rate'],weight_decay=.01);generator=torch.Generator(device='cpu').manual_seed(seed)
    last=f/'last_state.pt';history=[];first=1
    if last.exists():
        st=torch.load(last,map_location=device,weights_only=False)
        if st['binding']!=binding:raise ValueError('E1 resume protocol differs')
        model.load_state_dict(st['state_dict']);opt.load_state_dict(st['optimizer']);generator.set_state(st['generator'].cpu());torch.set_rng_state(st['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in st['cuda_rng']]);history=st['history'];first=st['update']+1
    for update in range(first,1001):
        model.train();opt.zero_grad(set_to_none=True)
        losses=model.pretraining_loss(generator=generator,attribute_sample_size=256,relation_sample_size=128,temperature=.1,feature_weight=1. if arm=='v3_original' else 0.,attribute_weight=.1,relation_weight=1.)
        if not torch.isfinite(losses['loss']):raise ValueError('Nonfinite E1 loss')
        losses['loss'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        row=dict(update=update,**{k:float(v.detach()) if torch.is_tensor(v) else v for k,v in losses.items()});history.append(row)
        if update%25==0:progress('E1_training',arm=arm,seed=seed,update=update,target_updates=1000,loss=row['loss'])
        if update%100==0:
            training._save_checkpoint(last,dict(binding=binding,update=update,state_dict=model.state_dict(),optimizer=opt.state_dict(),generator=generator.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),history=history))
            deps['pd'].DataFrame(history).to_csv(f/'training.tsv',sep='\t',index=False)
    frozen=model.export_frozen_prior();gene=frozen.gene_embeddings.cpu().numpy();disease=frozen.disease_embeddings.cpu().numpy()
    for n,v in (('gene_embeddings.npy',gene),('disease_embeddings.npy',disease)):deps['wf'].atomic_npy(f/n,v)
    training._save_checkpoint(f/'first_encoder.pt',dict(model_name=arm,state_dict=model.cpu().state_dict(),architecture=model.architecture,arm=arm,seed=seed,execution_binding=binding,gene_ids=p['genes'],disease_labels=CLASSES[1:],updates=1000))
    tracked=('gene_embeddings.npy','disease_embeddings.npy','first_encoder.pt','training.tsv')
    save(marker,dict(complete=True,binding=binding,arm=arm,seed=seed,updates=1000,genes=len(gene),diseases=len(disease),no_GNN=True,BioBERT_frozen=True,patient_diagnoses_used=False,patient_expression_used=False,canonical_export='description_path' if arm=='v3_original' else 'name_path',trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),outputs_sha256={n:sha(f/n) for n in tracked}))
    del model,opt,frozen;torch.cuda.empty_cache();return gene,disease


def readouts(*args, **kwargs):
    return args[3]["wf"].readouts(*args, **kwargs)

def export_or_verify_embeddings(*args, **kwargs):
    return args[3]["wf"].export_or_verify_embeddings(*args, **kwargs)

def run_grid(root, settings, prepared, deps, progress, device):
    np, torch, training, base = (deps[k] for k in ("np", "torch", "training", "base"))
    output = prepared["output"]
    train_settings = training.TrainingSettings(max_updates=2580, validation_every=258,
        patience=11, learning_rate=1e-4, contrastive_weight=.1, temperature=.1)
    trajectories = {}
    for seed in settings["seeds"]:
        trajectories[str(seed)] = deps["core"].sampler_trajectory(training, prepared["metadata"], seed,
            dict(max_updates=2580, cells_per_bag=32, classification_min_cells=3,
                 contrastive_min_cells=20, donors_per_class=2))
    save(output / "paired_sampling_protocol.json", trajectories)
    runs = []
    for arm in settings["arms"]:
        for seed in settings["seeds"]:
            started = time.monotonic()
            folder = output / arm / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            gene, disease = train_prior(root, settings, prepared, arm, seed, deps, progress, device)
            cache = readouts(folder, prepared, gene, deps, progress, arm, seed, device)
            run_identity = dict(protocol=prepared["binding"], arm=arm, seed=seed,
                E1_gene_sha256=base.array_sha(gene), E1_disease_sha256=base.array_sha(disease),
                sampling_trajectory_sha256=trajectories[str(seed)]["trajectory_sha256"],
                settings=vars(train_settings), readouts=identity(folder / "readouts.npy", True))
            run_binding = bind(folder / "run_identity.json", run_identity)
            manifest = folder / "run_manifest.json"
            if manifest.exists() and read(manifest).get("complete"):
                result = read(manifest)
                if result["execution_binding"] != run_binding:
                    raise ValueError("Finished E2 belongs to another prior/protocol")
                for name, record in result["output_files"].items():
                    if sha(folder / name) != record["sha256"]:
                        raise ValueError("Completed E2 output bytes changed")
            else:
                training.set_seed(seed)
                model = deps["Classifier"](gene, disease, np.load(folder / "train_mean.npy"),
                    np.load(folder / "train_std.npy"), num_classes=3, sysvi_dim=30,
                    disease_dim=128, projection_dim=64, dropout=.1, initial_temperature=.1,
                    input_mode="expression_plus_projected_sysvi", sysvi_projector_dim=128,
                    projection_fusion="sum_sqrt2").to(device)
                base.assign_gene_ids(model, prepared["genes"])
                sampler = training.DonorBagSampler(cache, prepared["metadata"], num_classes=3,
                    seed=seed, cells_per_bag=32, classification_min_cells=3,
                    contrastive_min_cells=20, donors_per_class=2)
                result = training.optimize_model(model, cache, prepared["metadata"], folder,
                    device=device, seed=seed, settings=train_settings, sampler=sampler,
                    progress=lambda row: progress("E2_training", arm=arm, seed=seed,
                        **{k: v for k, v in row.items() if k not in ("stage", "seed", "model_name")}))
                if result["updates_completed"] != 2580:
                    raise ValueError("Fixed E2 budget was not completed")
                if digest(sampler.state_dict()) != digest(trajectories[str(seed)]["final_state"]):
                    raise ValueError("Actual E2 sample sequence differs from paired protocol")
                for name in ("best_model.pt", "last_state.pt"):
                    checkpoint = torch.load(folder / name, map_location="cpu", weights_only=False)
                    checkpoint.update(model_name=arm, model_class="sysvi_prior.model.SysVIPriorClassifier",
                        architecture=model.architecture, execution_binding=run_binding,
                        gene_ids=prepared["genes"], arm=arm, seed=seed)
                    if name == "best_model.pt":
                        restored = deps["Classifier"].from_checkpoint(checkpoint).to(device).eval()
                        model.eval()
                        with torch.no_grad():
                            probe = torch.as_tensor(np.array(cache[:32], copy=True), device=device)
                            first = model.forward_readout_cells(probe)["cell_embedding"]
                            second = restored.forward_readout_cells(probe)["cell_embedding"]
                            if not torch.equal(first, second):
                                raise ValueError("Checkpoint exact reload changed embeddings")
                        del restored
                    training._save_checkpoint(folder / name, checkpoint)
                tracked = ["best_model.pt", "last_state.pt", "training.tsv",
                    "validation_history.json", "test_donor_predictions.tsv", "test_group_predictions.tsv",
                    "val_donor_predictions.tsv", "val_group_predictions.tsv"]
                if seed == settings["primary_seed"]:
                    export_or_verify_embeddings(model, cache, folder / "cell_embeddings.npy", deps,
                        device=device, progress=lambda row: progress("embedding_export", arm=arm, seed=seed,
                            **{k: v for k, v in row.items() if k not in ("stage", "seed", "model_name")}))
                    tracked.append("cell_embeddings.npy")
                result.update(complete=True, model_name=arm, arm=arm, variant=arm,
                    execution_binding=run_binding, cells=len(prepared["metadata"]), genes=len(gene),
                    donor_policy="exclude_three_predeclared_mixed_donors",
                    same_retained_donor_split=True, E1_newly_trained=True, E1_seed=seed,
                    sysvi_is_transductive=True, test_used_for_selection=False,
                    source_data_modified=False, new_confirmatory_test_cohort=False,
                    paired_sampler_final_state_match=True,
                    sampler_trajectory_sha256=trajectories[str(seed)]["trajectory_sha256"],
                    sampler_final_state_sha256=digest(sampler.state_dict()),
                    physical_gpu=0, gpu_policy="bounded_shared_gpu0",
                    output_files={name: identity(folder / name, True) for name in tracked})
                save(folder / "evaluation.json", result)
                save(manifest, result)
                del model, sampler
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
            runs.append(dict(arm=arm, seed=seed, path=str(folder.resolve())))
            progress.completed_runs = len(runs)
            progress.run_times.append(time.monotonic() - started)
            save(output / "training_runs.json", dict(complete=False, runs=runs,
                 expected_runs=len(ARMS) * len(settings["seeds"]), execution_binding=prepared["binding"]))
            progress("run_complete", arm=arm, seed=seed)
    save(output / "training_runs.json", dict(complete=True, runs=runs,
        expected_runs=len(runs), E1_updates_per_run=1000, E2_updates_per_run=2580,
        completed_KST=now(), execution_binding=prepared["binding"]))
    return runs


def execute(root,s,config_path,preflight=False):
    root=Path(root).resolve();d=paths(root,s)
    lock=(d['report']/'worker.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress=Progress(d['report'],s);deps=dependencies(root,s);deps['torch'].set_num_threads(s['torch_threads'])
    if preflight:
        prepared=prepare(root,s,deps,progress,config_path,load_weights=False)
        record=dict(complete=True,stage='preflight_complete',updated_KST=now(),execution_binding=prepared['binding'],GPU_policy=s['gpu_policy'],availability=shared_gpu_probe(s),genes=len(prepared['genes']),cells=len(prepared['metadata']))
        save(d['report']/'preflight.json',record);print(json.dumps(record,ensure_ascii=False));return 0
    availability=wait_gpu(s,progress)
    gpu=deps['gpu'].verify_selected_gpu(0,s['physical_gpu_uuid'],torch_module=deps['torch'])
    deps['torch'].cuda.set_per_process_memory_fraction(s['gpu_memory_fraction'],0)
    save(d['output']/'gpu_runtime.json',dict(**gpu,policy=s['gpu_policy'],per_process_memory_fraction=s['gpu_memory_fraction'],availability=availability,allowed_existing_process=s['allowed_external_process'],existing_job_or_exclusive_lease_modified=False))
    prepared=prepare(root,s,deps,progress,config_path)
    run_grid(root,s,prepared,deps,progress,'cuda:0')
    save(d['output']/'training_manifest.json',read(d['output']/'training_runs.json'))
    progress('evaluating_and_writing_report')
    command=[sys.executable,str(resolve(root,s['report_script'])),'--root',str(root),'--config',str(config_path)]
    subprocess.run(command,check=True,cwd=root,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    save(d['report']/'status.json',dict(complete=True,stage='complete',updated_KST=now(),pid=os.getpid(),total_runs=6,completed_runs=6,report=str(d['report']/'report.md'),physical_gpu=0))
    return 0

def active_pid(pid):
    if not pid:return False
    try:
        p=Path('/proc')/str(pid);st=(p/'stat').read_text();return st[st.rfind(')')+2:].split()[0]!='Z'
    except OSError:return False

def supervisor(root,s,path):
    d=paths(root,s);log=d['logs']/'workflow.log';script=Path(root)/'scripts/02_02_run_v4_subset_comparison.py'
    with (d['report']/'supervisor.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for attempt in range(1,4):
            command=[sys.executable,'-u',str(script),'--worker','--root',str(root),'--config',str(path)]
            env={**os.environ,'CUDA_VISIBLE_DEVICES':s['physical_gpu_uuid'],'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
            with log.open('a') as handle:
                child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT)
                save(d['report']/'supervisor_status.json',dict(complete=False,stage='worker_running',pid=os.getpid(),worker_pid=child.pid,attempt=attempt,updated_KST=now(),log=str(log)))
                rc=child.wait()
            if rc==0:
                save(d['report']/'supervisor_status.json',dict(complete=True,stage='complete',pid=os.getpid(),worker_pid=child.pid,attempt=attempt,updated_KST=now()));return 0
            save(d['report']/'supervisor_status.json',dict(complete=False,stage='worker_failed',pid=os.getpid(),worker_pid=child.pid,attempt=attempt,returncode=rc,updated_KST=now()))
            if attempt<3:time.sleep(20)
        return rc

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT);parser.add_argument('--config',type=Path,default=ROOT/'configs/v4_subset_comparison_20261202.json')
    for flag in ('detach','supervisor','worker','status','preflight'):parser.add_argument('--'+flag,action='store_true')
    parser.add_argument('--prepare-only',dest='preflight',action='store_true',help='alias for --preflight; verify inputs without training')
    args=parser.parse_args(argv);args.root=args.root.resolve();args.config=args.config.resolve();s=config(args.config);d=paths(args.root,s)
    if args.status:
        out={}
        for name in ('status','supervisor_status','launch','preflight','failure'):
            f=d['report']/(name+'.json')
            if f.exists():out[name]=read(f)
        print(json.dumps(out or dict(stage='not_started'),ensure_ascii=False,indent=2));return 0
    if args.detach:
        launch=d['report']/'launch.json'
        if launch.exists() and active_pid(read(launch).get('pid')):
            print(json.dumps(dict(stage='already_running',**read(launch)),ensure_ascii=False));return 0
        command=[sys.executable,'-u',str(args.root/'scripts/02_02_run_v4_subset_comparison.py'),'--supervisor','--root',str(args.root),'--config',str(args.config)]
        with (d['logs']/'supervisor.log').open('a') as log:
            child=subprocess.Popen(command,cwd=args.root,env={**os.environ,'CUDA_VISIBLE_DEVICES':s['physical_gpu_uuid'],'PYTHONUNBUFFERED':'1'},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=child.pid,started_KST=now(),command=command,log=str(d['logs']/'workflow.log'),survives_disconnect=True,physical_gpu=0)
        save(launch,record);print(json.dumps(record,ensure_ascii=False,indent=2));return 0
    if args.supervisor:return supervisor(args.root,s,args.config)
    os.environ['CUDA_VISIBLE_DEVICES']=s['physical_gpu_uuid']
    try:return execute(args.root,s,args.config,preflight=args.preflight)
    except BaseException as e:
        save(d['report']/'failure.json',dict(complete=False,stage='failed',updated_KST=now(),pid=os.getpid(),error=repr(e)));raise
