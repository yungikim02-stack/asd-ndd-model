"""Paired four-arm v3 loss ablation using collaborator's fixed scVI expression.

Only E1 loss weights differ across arms. Patient input is the saved 3,000-gene
log1p CP10k scVI expression, with no second log transform and no latent fusion.
All scientific model/training imports resolve to this directory's private copy.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from .utils import atomic_npy, bind, destination, digest, identity, now, read, save, sha

ROOT = Path(__file__).resolve().parents[2]
ARMS = dict(full=(1., .1), no_attribute=(1., 0.),
            no_feature=(0., .1), relation_only=(0., 0.))


def dependencies(root):
    root = Path(root).resolve()
    for path in (root / 'vendor/v0/scripts', root / 'vendor/v0/src',
                 root / 'vendor/v1/src', root / 'vendor/v3/src'):
        sys.path.insert(0, str(path))
    import numpy as np
    import pandas as pd
    import torch
    import train_model as training
    import data_preparation as preparation
    from disease_prior.model import DiseasePriorClassifier
    from .model import LossAblationPrior
    # A copied model must remain usable if the original model source is edited.
    for name, module in list(sys.modules.items()):
        if (name in ('train_model', 'data_preparation') or
                name.startswith(('disease_prior', 'no_gnn_prior', 'all_brain_model',
                                 'biobert_graph_contrastive'))):
            location = getattr(module, '__file__', None)
            if location and not Path(location).resolve().is_relative_to(root):
                raise RuntimeError(f'Unexpected import outside private snapshot: {name}')
    return dict(np=np, pd=pd, torch=torch, training=training,
                preparation=preparation, Prior=LossAblationPrior,
                Classifier=DiseasePriorClassifier)


class Progress:
    def __init__(self, folder, total):
        self.folder, self.total = folder, total
        self.started = time.monotonic()
        self.completed = 0

    def __call__(self, stage, **details):
        value = dict(complete=False, stage=stage, updated_KST=now(), pid=os.getpid(),
                     completed_runs=self.completed, total_runs=self.total,
                     elapsed_seconds=round(time.monotonic() - self.started, 2))
        if 'elapsed_seconds' in details:
            details['stage_elapsed_seconds'] = details.pop('elapsed_seconds')
        value.update(details)
        save(self.folder / 'status.json', value)
        print(__import__('json').dumps(value, ensure_ascii=False), flush=True)


def prepare_knowledge(root, settings, data, deps):
    np, pd = deps['np'], deps['pd']
    source = Path(settings['graph_source'])
    manifest = read(source / 'encoded_manifest.json')
    if not manifest.get('complete') or manifest.get('patient_expression_read_for_knowledge') is not False:
        raise ValueError('External graph/text source lacks completed provenance')
    graph_genes = pd.read_csv(settings['graph_gene_table'], sep='\t').gene_id.astype(str).tolist()
    canonical = pd.read_csv(settings['canonical_gene_table'], sep='\t').gene_id.astype(str).tolist()
    genes = tuple(map(str, data['genes']))
    if len(genes) != 3000 or len(set(genes)) != 3000:
        raise ValueError('Exactly 3,000 unique original scVI genes are required')
    lookup, full_lookup = ({g: i for i, g in enumerate(v)} for v in (graph_genes, canonical))
    if set(genes) - lookup.keys() or set(genes) - full_lookup.keys():
        raise ValueError('No RNA gene may be silently dropped or zero filled')
    remap = np.full(len(graph_genes), -1, dtype=np.int64)
    remap[[lookup[g] for g in genes]] = np.arange(len(genes))
    inputs, source_record = {}, {}
    for name in ('gg_index', 'gg_weight', 'dg_index', 'dg_weight',
                 'legacy_features', 'relation_features'):
        path = source / (name + '.npy')
        if sha(path) != manifest['outputs_sha256'][path.name]:
            raise ValueError(f'External source changed: {path}')
        inputs[name] = np.load(path, allow_pickle=False)
        source_record[name] = identity(path)
    gg = inputs['gg_index']
    keep = (remap[gg[0]] >= 0) & (remap[gg[1]] >= 0)
    inputs['gg_index'], inputs['gg_weight'] = remap[gg[:, keep]], inputs['gg_weight'][keep]
    dg = inputs['dg_index']
    keep = remap[dg[1]] >= 0
    inputs['dg_index'] = np.stack((dg[0, keep], remap[dg[1, keep]]))
    inputs['dg_weight'] = inputs['dg_weight'][keep]
    full_features = np.load(settings['gene_features'], mmap_mode='r', allow_pickle=False)
    if full_features.shape != (len(canonical), 768):
        raise ValueError('Canonical fixed BioBERT feature dimensions changed')
    inputs['gene_features'] = np.array(full_features[[full_lookup[g] for g in genes]], copy=True)
    if inputs['legacy_features'].shape != (len(settings['class_labels']) - 1, 768):
        raise ValueError('Disease descriptions must be ASD/Dup15q in class order')
    # Independently verify the disease row order against the canonical assets.
    disease_table = pd.read_csv(settings['disease_nodes'], sep='\t')
    disease_positions = [int(disease_table.loc[disease_table.class_label.eq(c), 'class_index'].iloc[0]) - 1
                         for c in settings['class_labels'][1:]]
    originals = np.load(settings['disease_features'], allow_pickle=False)[disease_positions]
    if not np.array_equal(inputs['legacy_features'], originals):
        raise ValueError('Cached disease text rows are not the original v3 descriptions')
    if not inputs['gg_index'].shape[1] or not inputs['dg_index'].shape[1]:
        raise ValueError('Both retained relation sets must contain edges')
    folder = destination(root, 'assets/knowledge')
    for name, array in inputs.items():
        if not np.isfinite(array).all():
            raise ValueError(f'Nonfinite knowledge input: {name}')
        atomic_npy(folder / (name + '.npy'), array)
    source_record.update({name: identity(settings[name]) for name in
                         ('graph_gene_table', 'canonical_gene_table', 'gene_features',
                          'disease_nodes', 'disease_features')})
    record = dict(complete=True, source_files=source_record, genes=3000,
                  diseases=len(originals), GG_edges=inputs['gg_index'].shape[1],
                  DG_edges=inputs['dg_index'].shape[1],
                  DG_edges_by_class={label: int((inputs['dg_index'][0] == i).sum())
                                     for i, label in enumerate(settings['class_labels'][1:])},
                  inputs_sha256={name: sha(folder / (name + '.npy')) for name in inputs},
                  patient_expression_used_for_E1=False, patient_labels_used_for_E1=False,
                  BioBERT_frozen=True, message_passing_layers=0,
                  gene_order='exact original scVI genes.txt; graph restricted and reindexed')
    save(folder / 'knowledge_manifest.json', record)
    return inputs, record


def parameter_sha(model):
    result = hashlib.sha256()
    for name, parameter in model.named_parameters():
        result.update(name.encode())
        result.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def train_prior(folder, arm, seed, settings, inputs, deps, progress, device, protocol):
    np, torch, training = deps['np'], deps['torch'], deps['training']
    folder = folder / 'prior'
    folder.mkdir(parents=True, exist_ok=True)
    feature_weight, attribute_weight = ARMS[arm]
    binding = bind(folder / 'identity.json', dict(protocol=protocol, arm=arm, seed=seed,
                   feature_weight=feature_weight, attribute_weight=attribute_weight,
                   relation_weight=1., updates=settings['E1_updates']))
    marker = folder / 'prior_manifest.json'
    if marker.exists() and read(marker).get('complete'):
        saved = read(marker)
        if saved['binding'] != binding or any(sha(folder / n) != h for n, h in saved['files'].items()):
            raise ValueError('Completed prior changed')
        return np.load(folder / 'gene_embeddings.npy'), np.load(folder / 'disease_embeddings.npy')
    training.set_seed(seed)
    model = deps['Prior'](inputs['gene_features'], inputs['legacy_features'],
        inputs['gg_index'], inputs['gg_weight'], inputs['dg_index'], inputs['dg_weight'],
        inputs['relation_features'], hidden_dim=128, layers=2, dropout=.1).to(device)
    initial_parameters = parameter_sha(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['E1_learning_rate'], weight_decay=.01)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    first, history = 1, []
    last = folder / 'last_state.pt'
    if last.exists():
        state = torch.load(last, map_location=device)
        if state['binding'] != binding:
            raise ValueError('E1 resume protocol differs')
        model.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['generator'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        first, history = state['update'] + 1, state['history']
    started = time.monotonic()
    for update in range(first, settings['E1_updates'] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator, attribute_sample_size=256,
            relation_sample_size=128, temperature=.1, feature_weight=feature_weight,
            attribute_weight=attribute_weight, relation_weight=1.)
        if not torch.isfinite(losses['loss']) or losses['gg_valid_anchors'] < 1:
            raise ValueError('Invalid/nonfinite E1 relation supervision')
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        history.append(dict(update=update, **{k: float(v.detach()) if torch.is_tensor(v) else v
                                             for k, v in losses.items()}))
        if update % 100 == 0 or update == settings['E1_updates']:
            deps['pd'].DataFrame(history).to_csv(folder / 'training.tsv', sep='\t', index=False)
            training._save_checkpoint(last, dict(binding=binding, update=update,
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(), history=history))
            progress('E1_training', arm=arm, seed=seed, update=update,
                     target_updates=settings['E1_updates'], loss=history[-1]['loss'])
    # With only ASD/Dup15q and three retained Dup15q edges, some sampled DG
    # batches have no unobserved candidates. Preserve the original loss's zero
    # contribution for those batches, rather than changing the edge sampler.
    dg_supported = sum(row['dg_valid_anchors'] > 0 for row in history)
    if dg_supported == 0:
        raise ValueError('The entire E1 fit received no valid DG supervision')
    frozen = model.export_frozen_prior()
    gene = frozen.gene_embeddings.cpu().numpy()
    disease = frozen.disease_embeddings.cpu().numpy()
    atomic_npy(folder / 'gene_embeddings.npy', gene)
    atomic_npy(folder / 'disease_embeddings.npy', disease)
    training._save_checkpoint(folder / 'first_encoder.pt', dict(state_dict=model.cpu().state_dict(),
        architecture=model.architecture, arm=arm, seed=seed, binding=binding,
        input_preprocessing='fixed BioBERT text features; no patient data'))
    names = ('gene_embeddings.npy', 'disease_embeddings.npy', 'first_encoder.pt', 'training.tsv')
    save(marker, dict(complete=True, binding=binding, arm=arm, seed=seed,
        updates=settings['E1_updates'], initial_trainable_sha256=initial_parameters,
        elapsed_seconds=round(time.monotonic() - started, 3),
        feature_weight=feature_weight, attribute_weight=attribute_weight,
        relation_weight=1., files={n: sha(folder / n) for n in names},
        gg_updates_with_valid_anchors=sum(row['gg_valid_anchors'] > 0 for row in history),
        dg_updates_with_valid_anchors=dg_supported,
        dg_total_valid_anchors=sum(row['dg_valid_anchors'] for row in history),
        modules_preserved_across_arms=True, no_GNN=True, BioBERT_frozen=True))
    del model, optimizer, frozen
    torch.cuda.empty_cache()
    return gene, disease


def make_readouts(folder, data, gene, deps, device, protocol):
    np, torch = deps['np'], deps['torch']
    marker = folder / 'readout_manifest.json'
    binding = digest(dict(protocol=protocol, gene_sha256=hashlib.sha256(gene.tobytes()).hexdigest()))
    names = ('readouts.npy', 'train_mean.npy', 'train_std.npy')
    if marker.exists() and read(marker).get('complete'):
        previous = read(marker)
        if previous['binding'] != binding or any(sha(folder / n) != previous['files'][n] for n in names):
            raise ValueError('Readout cache changed')
    else:
        weights = data['weights']
        values = np.empty((len(weights), 128), dtype=np.float32)
        embedding = torch.as_tensor(gene, device=device)
        with torch.no_grad():
            for start in range(0, len(values), 2048):
                stop = min(start + 2048, len(values))
                chunk = torch.as_tensor(np.array(weights[start:stop], dtype=np.float32, copy=True), device=device)
                values[start:stop] = (chunk @ embedding).cpu().numpy()
        mean, std, scaler = deps['preparation'].fit_train_standardizer(values, data['metadata'])
        for name, value in zip(names, (values, mean, std)):
            atomic_npy(folder / name, value)
        save(marker, dict(complete=True, binding=binding, shape=list(values.shape),
            preprocessing='saved scVI log1p CP10k -> row-sum normalization -> weighted gene mean',
            second_log_transform=False, scVI_latent_used=False, scaler=scaler,
            files={n: sha(folder / n) for n in names}))
    return np.load(folder / 'readouts.npy', mmap_mode='r')


def sampling_trajectory(training, metadata, seed, updates):
    import numpy as np
    sampler = training.DonorBagSampler(np.arange(len(metadata), dtype=np.float32)[:, None],
        metadata, num_classes=3, seed=seed, cells_per_bag=32, classification_min_cells=3,
        contrastive_min_cells=20, donors_per_class=2)
    trace = hashlib.sha256()
    for _ in range(updates):
        for batch in (sampler.classification_batch(), sampler.contrastive_batch()):
            if batch is None:
                trace.update(b'none')
                continue
            trace.update(digest([batch['donor_ids'], batch['cell_types'], batch['contexts']]).encode())
            for key in ('readouts', 'cell_mask', 'labels'):
                trace.update(batch[key].numpy().tobytes())
    return dict(trajectory_sha256=trace.hexdigest(), final_state=sampler.state_dict(),
                manifest=sampler.manifest)


def run_grid(root, settings, data, inputs, deps, progress, protocol, device):
    np, torch, training = deps['np'], deps['torch'], deps['training']
    output = destination(root, settings['output'])
    train_settings = training.TrainingSettings(max_updates=settings['E2_updates'],
        validation_every=settings['validation_every'], patience=100,
        learning_rate=settings['E2_learning_rate'], contrastive_weight=.1, temperature=.1)
    progress('verifying_paired_cell_sampling')
    trajectories = {str(seed): sampling_trajectory(training, data['metadata'], seed,
                                                   settings['E2_updates']) for seed in settings['seeds']}
    save(output / 'paired_sampling_protocol.json', trajectories)
    runs = []
    for seed in settings['seeds']:
        for arm in settings['arms']:
            folder = output / arm / f'seed_{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            gene, disease = train_prior(folder, arm, seed, settings, inputs, deps,
                                         progress, device, protocol)
            cache = make_readouts(folder, data, gene, deps, device, protocol)
            binding = bind(folder / 'run_identity.json', dict(protocol=protocol, arm=arm,
                seed=seed, readouts=identity(folder / 'readouts.npy'),
                settings=vars(train_settings),
                sampling_trajectory=trajectories[str(seed)]['trajectory_sha256']))
            marker = folder / 'run_manifest.json'
            if marker.exists() and read(marker).get('complete'):
                result = read(marker)
                if result['binding'] != binding or any(sha(folder / n) != h for n, h in result['files'].items()):
                    raise ValueError('Completed E2 run changed')
            else:
                training.set_seed(seed)
                model = deps['Classifier'](gene, disease, np.load(folder / 'train_mean.npy'),
                    np.load(folder / 'train_std.npy'), num_classes=3, disease_dim=128,
                    projection_dim=64, dropout=.1, initial_temperature=.1).to(device)
                model.gene_ids = tuple(data['genes'])
                initial_parameters = parameter_sha(model)
                sampler = training.DonorBagSampler(cache, data['metadata'], num_classes=3,
                    seed=seed, cells_per_bag=32, classification_min_cells=3,
                    contrastive_min_cells=20, donors_per_class=2)
                started = time.monotonic()
                result = training.optimize_model(model, cache, data['metadata'], folder,
                    device=device, seed=seed, settings=train_settings, sampler=sampler,
                    progress=lambda row: progress('E2_training', arm=arm, seed=seed,
                        **{k: v for k, v in row.items() if k not in ('stage', 'seed', 'model_name')}))
                if result['updates_completed'] != settings['E2_updates']:
                    raise ValueError('E2 stopped before the fixed training budget')
                if digest(sampler.state_dict()) != digest(trajectories[str(seed)]['final_state']):
                    raise ValueError('E2 sampling deviated from the paired protocol')
                for name in ('best_model.pt', 'last_state.pt'):
                    checkpoint = torch.load(folder / name, map_location='cpu')
                    checkpoint.update(model_name='model_v3_edit', model_class='disease_prior.model.DiseasePriorClassifier',
                        architecture=model.architecture, arm=arm, seed=seed, binding=binding,
                        gene_ids=list(data['genes']), input_preprocessing='scVI corrected log1p CP10k -> normalized weighted mean; no second log; no latent fusion')
                    if name == 'best_model.pt':
                        restored = deps['Classifier'].from_checkpoint(checkpoint).to(device).eval()
                        model.eval()
                        with torch.no_grad():
                            probe = torch.as_tensor(np.array(cache[:32], copy=True), device=device)
                            if not torch.equal(model.forward_readout_cells(probe)['cell_embedding'],
                                               restored.forward_readout_cells(probe)['cell_embedding']):
                                raise ValueError('Selected checkpoint did not reload exactly')
                            if not torch.equal(model.forward_readout_bags(probe[None])['logits'],
                                               restored.forward_readout_bags(probe[None])['logits']):
                                raise ValueError('Selected checkpoint changed clinical logits')
                        del restored
                    training._save_checkpoint(folder / name, checkpoint)
                names = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                         'val_donor_predictions.tsv', 'test_donor_predictions.tsv',
                         'val_group_predictions.tsv', 'test_group_predictions.tsv']
                if seed == settings['primary_seed']:
                    path = folder / 'cell_embeddings.npy'
                    if path.exists():
                        existing = np.load(path, mmap_mode='r')
                        if existing.shape != (len(cache), 128):
                            raise ValueError('Incomplete cell embedding export')
                        # Recompute exports interrupted before their completion marker.
                        path.unlink()
                    training.export_cell_embeddings(model, cache, path, device=device)
                    names.append(path.name)
                result.update(complete=True, binding=binding, arm=arm, model_name='model_v3_edit',
                    E1_retrained=True, E2_prior_frozen=True, E2_initial_trainable_sha256=initial_parameters,
                    E2_elapsed_seconds=round(time.monotonic() - started, 3),
                    paired_sampling=True, cells=len(cache), genes=len(gene),
                    scVI_corrected_expression=True, scVI_latent_used=False,
                    files={n: sha(folder / n) for n in names})
                save(folder / 'evaluation.json', result)
                save(marker, result)
                del model, sampler
                torch.cuda.empty_cache()
            runs.append(dict(arm=arm, seed=seed, path=str(folder)))
            progress.completed = len(runs)
            save(output / 'training_runs.json', dict(complete=False, runs=runs,
                 expected_runs=len(settings['arms']) * len(settings['seeds']), protocol=protocol))
            progress('run_complete', arm=arm, seed=seed)
    # Check paired initializations before drawing comparisons.
    for seed in settings['seeds']:
        priors = [read(output / arm / f'seed_{seed}/prior/prior_manifest.json') for arm in settings['arms']]
        models = [read(output / arm / f'seed_{seed}/run_manifest.json') for arm in settings['arms']]
        if len({v['initial_trainable_sha256'] for v in priors}) != 1:
            raise ValueError('E1 initial parameters differ across arms')
        if len({v['E2_initial_trainable_sha256'] for v in models}) != 1:
            raise ValueError('E2 initial parameters differ across arms')
    save(output / 'training_runs.json', dict(complete=True, runs=runs,
        expected_runs=len(runs), protocol=protocol, completed_KST=now(),
        paired_initializations_verified=True, paired_sampling_verified=True))


def execute(root, settings, config_path, prepare_only=False):
    output = destination(root, settings['output'])
    report = destination(root, settings['report'])
    lock = (report / 'worker.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    progress = Progress(report, len(settings['arms']) * len(settings['seeds']))
    deps = dependencies(root)
    from .data import prepare_data
    data = prepare_data(root, settings, progress)
    data['metadata'].to_csv(output / 'metadata.tsv', sep='\t', index=False)
    inputs, knowledge = prepare_knowledge(root, settings, data, deps)
    scientific_files = [root / 'src/v3_edit' / n for n in ('model.py', 'data.py', 'workflow.py', 'utils.py')]
    scientific_files += sorted((root / 'vendor').rglob('*.py'))
    protocol = bind(output / 'protocol_identity.json', dict(settings=settings,
        code_sha256={str(p.relative_to(root)): sha(p) for p in scientific_files},
        data=data['source_record'], knowledge=knowledge))
    save(report / 'preflight.json', dict(complete=True, protocol=protocol, cells=len(data['metadata']),
        genes=len(data['genes']), knowledge=knowledge, code_imports_isolated=True,
        source_data_modified=False, scVI_latent_used=False, updated_KST=now()))
    if prepare_only:
        progress('preflight_complete')
        return
    progress('checking_GPU0')
    observed = subprocess.check_output(['nvidia-smi', '--id=0',
        '--query-gpu=uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
    if observed[0].strip() != settings['gpu_uuid'] or float(observed[1]) < 10000 or float(observed[2]) > 20:
        raise RuntimeError(f'GPU0 is unavailable for this run: {observed}')
    torch = deps['torch']
    if not torch.cuda.is_available() or os.environ.get('CUDA_VISIBLE_DEVICES') != settings['gpu_uuid']:
        raise RuntimeError('GPU UUID mask must select physical GPU0')
    torch.cuda.set_per_process_memory_fraction(.35, 0)
    save(output / 'gpu_runtime.json', dict(physical_gpu=0, uuid=settings['gpu_uuid'],
        initial_free_mib=float(observed[1]), existing_processes_modified=False))
    run_grid(root, settings, data, inputs, deps, progress, protocol, 'cuda:0')
    progress('writing_comparison_report')
    from .reporting import build_report
    build_report(root, settings)
    save(report / 'status.json', dict(complete=True, stage='complete', updated_KST=now(),
        completed_runs=progress.completed, total_runs=progress.total, report=str(report / 'report.md')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/loss_ablation_20261203.json')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    settings = read(args.config)
    if set(settings['arms']) != set(ARMS) or settings['class_labels'] != ['Control', 'ASD', 'Dup15q']:
        raise ValueError('Unexpected four-arm loss experiment configuration')
    report = destination(root, settings['report'])
    if args.status:
        print(__import__('json').dumps(read(report / 'status.json') if (report / 'status.json').exists()
              else dict(stage='not_started'), ensure_ascii=False, indent=2))
        return
    if args.detach:
        launch = report / 'launch.json'
        if launch.exists() and Path('/proc', str(read(launch)['pid'])).exists():
            raise RuntimeError('An experiment worker is already running')
        logs = destination(root, settings['logs'])
        command = [sys.executable, '-u', str(root / 'scripts/02_run_comparison.py'),
                   '--root', str(root), '--config', str(args.config.resolve())]
        with (logs / 'workflow.log').open('a') as handle:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': settings['gpu_uuid'],
                     'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                     'OPENBLAS_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1'})
        save(launch, dict(pid=child.pid, started_KST=now(), command=command,
             log=str(logs / 'workflow.log'), survives_disconnect=True))
        print(__import__('json').dumps(read(launch), ensure_ascii=False, indent=2))
        return
    os.environ['CUDA_VISIBLE_DEVICES'] = settings['gpu_uuid']
    try:
        execute(root, settings, args.config.resolve(), args.prepare_only)
    except BaseException as error:
        save(report / 'failure.json', dict(complete=False, stage='failed', updated_KST=now(),
                                         pid=os.getpid(), error=repr(error)))
        raise
