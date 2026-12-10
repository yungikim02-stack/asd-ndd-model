#!/usr/bin/env python3
"""Detached, resumable gene/disease-prior experiment on the complete v0 master.

The supervisor waits for a tested readiness marker, then runs every stage in a
separate process. Terminal/SSH disconnects do not own the server session. Inputs
and scientific code are bound before the first optimization step; retries must
match that binding. Original v0 data, weights and predictions are read only.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = 'disease_prior_20261201'
ARMS = ('disease_text', 'disease_gene', 'shuffled_disease_gene')


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def graph_array_sha(values):
    """Canonical C-order bytes, including a valid zero-edge typed graph."""
    # memoryview(...).cast('B') fails on arrays such as [2, 0]. These graph
    # arrays are small; tobytes also preserves the nonempty legacy digest.
    return hashlib.sha256(values.tobytes(order='C')).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def config(path, root=ROOT):
    value = read(path)
    fixed = {'same_all_master_cells': 20610023, 'same_all_master_genes': 78414,
        'same_canonical_undirected_edges': 183441, 'same_original_donor_split': True,
        'num_classes': 14, 'physical_gpu': 0, 'first_encoder_updates': 1000,
        'first_encoder_hidden_dim': 128, 'first_encoder_layers': 2,
        'disease_encoder_updates': 2580, 'validation_every': 258, 'stop_early': False,
        'external_disease_prior_only': True, 'E1_uses_patient_labels': False,
        'E1_uses_patient_expression': False, 'E2_prior_frozen': True}
    if any(value.get(key) != expected for key, expected in fixed.items()):
        raise ValueError('authorized full-data scope, independence or learning budget changed')
    if tuple(value.get('arms', ())) != ARMS or value.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('all three disease-prior arms and three fixed E2 seeds are required')
    for name in ['assets', 'output', 'report', 'logs']:
        path = resolve(root, value[name]).resolve()
        if not path.is_relative_to(Path(root).resolve()) or NAME not in path.parts:
            raise ValueError('experiment output must stay within the new v1 named folders')
    return value


def dependencies(settings):
    """Import audited existing math without copying or modifying v0 sources."""
    v0 = Path(settings['v0_root']).resolve()
    for path in [v0 / 'scripts', v0 / 'src', ROOT / 'src']:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import numpy as np
    import pandas as pd
    import torch
    import run_full_master_ablations as base
    import run_text_encoder_ablation as stream
    import train_model as training
    from disease_prior.model import DiseaseGenePriorPretrainer, DiseasePriorClassifier
    return np, pd, torch, base, stream, training, DiseaseGenePriorPretrainer, DiseasePriorClassifier


def bipartite_shuffle(edges, weights, diseases, genes, seed, swaps_per_edge=10):
    """Two-edge swaps preserve each disease/gene degree; never add duplicates.

    Confidence values stay attached to their disease-side edge slots, preserving
    each disease's confidence multiset as well as all unweighted node degrees.
    A gene's weighted degree is intentionally not claimed to be preserved.
    """
    import numpy as np
    edges = np.asarray(edges, dtype=np.int64).copy()
    weights = np.asarray(weights, dtype=np.float32).copy()
    if edges.ndim != 2 or edges.shape[0] != 2 or weights.shape != (edges.shape[1],):
        raise ValueError('bipartite edges/weights must have [2,E] and [E] shapes')
    if edges.shape[1] < 2:
        raise ValueError('at least two external disease-gene associations are required')
    if (edges < 0).any() or (edges[0] >= diseases).any() or (edges[1] >= genes).any():
        raise ValueError('disease/gene endpoints outside their declared namespaces')
    original = set(zip(edges[0].tolist(), edges[1].tolist()))
    if len(original) != edges.shape[1]:
        raise ValueError('duplicate external disease-gene associations must be merged before shuffling')
    present = set(original); rng = np.random.default_rng(seed)
    successful = 0; attempts = 0; target = int(swaps_per_edge * edges.shape[1])
    while successful < target and attempts < max(1000, 50 * target):
        i, j = rng.integers(edges.shape[1], size=2); attempts += 1
        a, x = int(edges[0, i]), int(edges[1, i])
        b, y = int(edges[0, j]), int(edges[1, j])
        if a == b or x == y or (a, y) in present or (b, x) in present:
            continue
        present.remove((a, x)); present.remove((b, y))
        present.add((a, y)); present.add((b, x))
        edges[1, i], edges[1, j] = y, x; successful += 1
    if successful == 0:
        raise ValueError('disease-gene degree sequence admits no successful swaps')
    if (not np.array_equal(np.bincount(edges[0], minlength=diseases),
                           np.bincount(np.fromiter((x[0] for x in original), dtype=np.int64), minlength=diseases))
            or not np.array_equal(np.bincount(edges[1], minlength=genes),
                           np.bincount(np.fromiter((x[1] for x in original), dtype=np.int64), minlength=genes))):
        raise RuntimeError('bipartite rewiring did not preserve every node degree')
    return edges, weights, {'seed': seed, 'edges': len(original), 'successful_swaps': successful,
        'attempts': attempts, 'requested_swaps': target, 'unchanged_pairs': len(original & present),
        'overlap_fraction': len(original & present) / len(original), 'disease_degrees_preserved': True,
        'gene_degrees_preserved': True, 'disease_confidence_multisets_preserved': True,
        'gene_weighted_degrees_preserved': False, 'duplicates': 0}


def build_identity(root, settings, config_path, base):
    v0 = Path(settings['v0_root'])
    identity, genes = base.execution_identity(v0, {**settings, 'original_config': str(v0 / 'configs/run_20261126.json')})
    assets = resolve(root, settings['assets'])
    asset_files = [settings[key] for key in ['disease_nodes_file', 'disease_gene_edges_file',
        'disease_features_file', 'relation_features_file']]
    identity.update(schema_version=1, config_sha256=sha(config_path),
        disease_prior_assets={name: base.file_identity(assets / name, hash_contents=True) for name in asset_files},
        gene_feature_source=base.file_identity(v0 / settings['gene_feature_source'], hash_contents=True),
        v1_code_sha256={str(path.relative_to(root)): sha(path) for path in [
            root / 'scripts/run_disease_prior.py', root / 'scripts/prepare_disease_assets.py',
            root / 'scripts/encode_disease_text.py', root / 'src/disease_prior/model.py',
            root / 'src/disease_prior/objectives.py']},
        prior_is_external=True, training_diagnosis_labels_never_used_by_E1=True)
    identity['v0_extra_dependencies_sha256'] = {
        'scripts/run_text_encoder_ablation.py': sha(v0 / 'scripts/run_text_encoder_ablation.py')}
    source_manifest = v0 / settings['gene_feature_source']
    source_manifest = source_manifest.with_name('harmonized_features_manifest.json')
    source_record = read(source_manifest)
    if (source_record.get('complete') is not True
            or source_record.get('features_sha256') != identity['gene_feature_source']['sha256']):
        raise ValueError('original gene features differ from their completed harmonization manifest')
    identity['original_gene_feature_manifest'] = base.file_identity(source_manifest, hash_contents=True)
    for name in ['manifest.json', 'text_features_manifest.json']:
        path = assets / name
        if not path.exists() or read(path).get('complete') is not True:
            raise ValueError(f'incomplete external/text asset manifest: {name}')
        identity['disease_prior_assets'][name] = base.file_identity(path, hash_contents=True)
    return identity, genes


def load_assets(root, settings, genes, np, pd, torch):
    v0 = Path(settings['v0_root']); assets = resolve(root, settings['assets'])
    text_manifest = read(assets / 'text_features_manifest.json')
    if (text_manifest.get('complete') is not True
            or text_manifest.get('binding', {}).get('disease_nodes_sha256') != sha(assets / settings['disease_nodes_file'])
            or text_manifest.get('binding', {}).get('patient_data_opened') is not False
            or text_manifest.get('row_L2_normalized') is not True):
        raise ValueError('encoded text assets must bind the exact external disease nodes without patient data')
    for filename, record in text_manifest.get('outputs', {}).items():
        if sha(assets / filename) != record.get('sha256'):
            raise ValueError(f'encoded disease/relation feature bytes changed: {filename}')
    if not {settings['disease_features_file'], settings['relation_features_file']} <= set(text_manifest.get('outputs', {})):
        raise ValueError('text feature manifest must bind both required feature arrays')
    nodes = pd.read_csv(assets / settings['disease_nodes_file'], sep='\t', keep_default_na=False)
    if not {'class_index', 'class_label'} <= set(nodes):
        raise ValueError('external disease node table requires exact clinical class indices and labels')
    nodes = nodes.sort_values('class_index')
    prepared = read(v0 / 'results/prepared_20261126/preparation_manifest.json')
    expected = {int(index): label for label, index in prepared['class_to_index'].items() if int(index) != 0}
    if dict(zip(nodes.class_index.astype(int), nodes.class_label)) != expected or len(nodes) != 13:
        raise ValueError('disease node order/labels must match original class indices1..13 exactly')
    gene_features = np.load(v0 / settings['gene_feature_source'], mmap_mode='r', allow_pickle=False)
    disease_features = np.load(assets / settings['disease_features_file'], allow_pickle=False)
    relation_features = np.load(assets / settings['relation_features_file'], allow_pickle=False)
    for label, values, shape in [('gene', gene_features, (len(genes), 768)),
            ('disease', disease_features, (13, 768)), ('relation', relation_features, (2, 768))]:
        if (values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all()
                or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=2e-6)):
            raise ValueError(f'{label} features must have original order, finite float32 and row L2 scale')
    checkpoint = torch.load(v0 / 'assets/full_master_prior_20261126/first_encoder/first_encoder.pt',
                            map_location='cpu', weights_only=True)
    if tuple(checkpoint['gene_ids']) != tuple(genes):
        raise ValueError('original gene graph order differs from complete canonical gene set')
    gg = checkpoint['state_dict']['edge_index'].cpu(); gg_weights = checkpoint['state_dict']['edge_weight'].cpu()
    if gg.shape != (2, 183441):
        raise ValueError('all original183441gene-gene edges must be retained')
    frame = pd.read_csv(assets / settings['disease_gene_edges_file'], sep='\t', keep_default_na=False)
    if not {'class_index', 'gene_id', 'weight'} <= set(frame):
        raise ValueError('external associations require class_index,gene_id,weight columns')
    lookup = {gene: i for i, gene in enumerate(genes)}
    if not frame.class_index.isin(expected).all() or not frame.gene_id.isin(lookup).all():
        raise ValueError('external association endpoints must exactly match mapped diseases and canonical gene IDs')
    if frame.duplicated(['class_index', 'gene_id']).any() or len(frame) < 2:
        raise ValueError('external disease-gene associations must be unique and nonempty')
    dg = np.stack((frame.class_index.to_numpy(dtype=np.int64) - 1,
                   frame.gene_id.map(lookup).to_numpy(dtype=np.int64)))
    weights = frame.weight.to_numpy(dtype=np.float32)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('external association evidence weights must be finite and positive')
    return gene_features, disease_features, relation_features, gg, gg_weights, dg, weights


def pretrain(name, folder, inputs, settings, binding, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    features, disease_features, relation_features, gg, gg_weights, dg, weights = inputs
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'prior_manifest.json'
    expected = {'execution_binding': binding, 'variant': name,
        'dg_edges_sha256': graph_array_sha(dg), 'dg_weights_sha256': graph_array_sha(weights)}
    stream.bind(folder / 'prior_identity.json', expected)
    if marker.exists() and read(marker).get('complete'):
        manifest = read(marker)
        if manifest.get('execution_binding') != binding:
            raise ValueError('completed prior belongs to another frozen protocol')
        for filename, digest in manifest['outputs_sha256'].items():
            if sha(folder / filename) != digest:
                raise ValueError('completed prior output changed')
        return np.load(folder / 'gene_embeddings.npy'), np.load(folder / 'disease_embeddings.npy')
    training.set_seed(settings['first_encoder_seed']); torch.set_num_threads(settings['torch_threads'])
    model = Prior(features, disease_features, gg, gg_weights, torch.as_tensor(dg),
        torch.as_tensor(weights), relation_features=relation_features,
        hidden_dim=128, layers=2, dropout=settings['first_encoder_dropout']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['first_encoder_learning_rate'], weight_decay=.01)
    generator = torch.Generator().manual_seed(settings['first_encoder_seed'])
    history = []; start = 1; last = folder / 'prior_last_state.pt'
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state.get('identity') != expected:
            raise ValueError('E1 resume does not match frozen inputs/code')
        model.load_state_dict(state['state_dict']); optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['generator'].cpu()); torch.set_rng_state(state['torch_rng'].cpu())
        if torch.device(device).type == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        history = state['history']; start = state['update'] + 1
    for update in range(start, settings['first_encoder_updates'] + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator,
            attribute_sample_size=settings['first_encoder_attribute_sample_size'],
            relation_sample_size=settings['first_encoder_relation_sample_size'],
            temperature=settings['first_encoder_temperature'],
            feature_weight=settings['first_encoder_feature_weight'],
            attribute_weight=settings['first_encoder_attribute_weight'],
            relation_weight=settings['first_encoder_relation_weight'])
        if not torch.isfinite(losses['loss']):
            raise RuntimeError('nonfinite gene/disease prior loss')
        if losses['attribute_valid_anchors'] <= 0 or losses['gg_valid_anchors'] <= 0:
            raise RuntimeError('E1 must perform actual attribute and gene-gene contrastive learning')
        if dg.shape[1] and losses['dg_valid_anchors'] <= 0:
            raise RuntimeError('nonempty disease-gene prior must perform actual disease-gene contrastive learning')
        losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
        record = {'update': update, **{k: float(v.detach()) if isinstance(v, torch.Tensor) else v
            for k, v in losses.items() if (isinstance(v, torch.Tensor) and v.ndim == 0)
            or isinstance(v, (int, float))}}
        history.append(record)
        if update % 25 == 0 or update == settings['first_encoder_updates']:
            progress('E1_training', variant=name, update=update, target_updates=settings['first_encoder_updates'], **{k: v for k, v in record.items() if k != 'update'})
        if update % settings['first_encoder_checkpoint_every'] == 0 or update == settings['first_encoder_updates']:
            stream.durable_torch(last, {'identity': expected, 'update': update, 'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'generator': generator.get_state(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()
                if torch.device(device).type == 'cuda' else [], 'history': history})
            pd.DataFrame(history).to_csv(folder / 'prior_training.tsv', sep='\t', index=False)
    model.eval()
    prior = model.export_frozen_prior()
    genes = prior.gene_embeddings.cpu().numpy(); diseases = prior.disease_embeddings.cpu().numpy()
    if (genes.shape != (len(features), 128) or diseases.shape != (len(disease_features), 128)
            or not np.isfinite(genes).all() or not np.isfinite(diseases).all()):
        raise ValueError('E1 export must contain every input gene and disease vector')
    stream.atomic_npy(folder / 'gene_embeddings.npy', genes)
    stream.atomic_npy(folder / 'disease_embeddings.npy', diseases)
    stream.durable_torch(folder / 'first_encoder.pt', {'state_dict': model.cpu().state_dict(),
        'variant': name, 'execution_binding': binding, 'updates': settings['first_encoder_updates']})
    outputs = ['gene_embeddings.npy', 'disease_embeddings.npy', 'first_encoder.pt', 'prior_training.tsv']
    save(marker, {'complete': True, **expected, 'updates': settings['first_encoder_updates'],
        'genes': len(genes), 'diseases': len(diseases),
        'patient_diagnoses_used': False, 'patient_expression_used': False,
        'outputs_sha256': {filename: sha(folder / filename) for filename in outputs}})
    del model, optimizer, prior
    if torch.device(device).type == 'cuda': torch.cuda.empty_cache()
    return genes, diseases


def train_all(root, settings, identity, binding, genes, priors, view, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    output = resolve(root, settings['output']); completed = []
    for arm in ARMS:
        folder = output / arm; gene_vectors, disease_vectors = priors[arm]
        readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
        if readouts.shape != (20610023, 128):
            raise ValueError('all cells must remain in each arm readout in original order')
        train_settings = training.TrainingSettings(max_updates=2580, validation_every=258, patience=11,
            learning_rate=settings['disease_learning_rate'], contrastive_weight=settings['contrastive_weight'],
            temperature=settings['temperature'])
        for seed in settings['seeds']:
            destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
            run_identity = {'schema_version': 1, 'protocol_execution_identity_sha256': binding,
                'variant': arm, 'seed': seed, 'canonical_gene_order_sha256': identity['canonical_gene_order_sha256'],
                'prior_array_sha256': base.array_sha(gene_vectors),
                'disease_prior_array_sha256': base.array_sha(disease_vectors),
                'readout_identity': base.file_identity(folder / 'readouts.npy'),
                'scaler_files': {key: base.file_identity(folder / key, hash_contents=True)
                                  for key in ['train_mean.npy', 'train_std.npy']},
                'original_metadata_identity': identity['prepared_assets']['metadata.tsv.gz'],
                'training_settings': vars(train_settings), 'cells': len(readouts), 'genes': len(genes)}
            stream.bind(destination / 'run_identity.json', run_identity)
            export = seed == settings['primary_seed']
            previous = base.cached_run_valid(destination / 'run_manifest.json', run_identity, genes,
                embedding_shape=(len(readouts), 128) if export else None)
            if previous:
                completed.append(previous); continue
            training.set_seed(seed); torch.set_num_threads(settings['torch_threads'])
            model = Classifier(gene_vectors, disease_vectors, np.load(folder / 'train_mean.npy'),
                np.load(folder / 'train_std.npy'), num_classes=14).to(device)
            base.assign_gene_ids(model, genes)
            sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
                cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
            result = training.optimize_model(model, readouts, view, destination, device=device,
                seed=seed, settings=train_settings, sampler=sampler,
                progress=lambda value: progress('E2_training', variant=arm,
                    source_stage=value.get('stage'), **{key: val for key, val in value.items() if key != 'stage'}))
            if result['updates_completed'] != 2580:
                raise ValueError('all nine E2 fits must complete exactly2580updates')
            # The reused v0 optimizer writes a literal v0 label. Correct only
            # these NEW files' metadata; every learned tensor remains intact.
            for checkpoint_name in ['best_model.pt', 'last_state.pt']:
                checkpoint_path = destination / checkpoint_name
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                checkpoint['model_name'] = 'v1_disease_prior'
                checkpoint['model_class'] = 'disease_prior.model.DiseasePriorClassifier'
                checkpoint['execution_binding'] = binding
                if checkpoint_name == 'best_model.pt':
                    restored = Classifier.from_checkpoint(checkpoint).to(device).eval()
                    model.eval()
                    with torch.no_grad():
                        probe = torch.from_numpy(np.array(readouts[:4], dtype=np.float32, copy=True)).to(device)
                        original_h = model.forward_readout_cells(probe)['cell_embedding']
                        restored_h = restored.forward_readout_cells(probe)['cell_embedding']
                        if (not torch.equal(original_h, restored_h)
                                or not torch.equal(model.diagnosis_decoder(original_h), restored.diagnosis_decoder(restored_h))):
                            raise ValueError('v1 checkpoint does not roundtrip exact all-class predictions')
                    del restored
                stream.durable_torch(checkpoint_path, checkpoint)
                del checkpoint
            result.update(complete=True, model_name='v1_disease_prior', variant=arm,
                execution_identity_sha256=base.digest_json(run_identity),
                execution_binding=binding, canonical_gene_order_sha256=identity['canonical_gene_order_sha256'],
                all_master_cells_in_readout=len(readouts), same_original_donor_split=True,
                source_data_modified=False, new_confirmatory_test_cohort=False,
                E1_gene_and_disease_prior_frozen=True, true_diagnosis_is_not_forward_input=True)
            tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                'test_donor_predictions.tsv', 'test_group_predictions.tsv',
                'val_donor_predictions.tsv', 'val_group_predictions.tsv']
            if export:
                path = destination / 'cell_embeddings.npy'
                if path.exists(): base.check_npy(path, (len(readouts), 128))
                else:
                    training.export_cell_embeddings(model, readouts, path, device=device,
                        progress=lambda value: progress('primary_embedding_export', variant=arm, seed=seed,
                            **{key: val for key, val in value.items() if key != 'stage'}))
                result['all_cell_embeddings'] = str(path); tracked.append('cell_embeddings.npy')
            result['output_files'] = {name: base.file_identity(destination / name, hash_contents=name != 'cell_embeddings.npy')
                                      for name in tracked}
            save(destination / 'evaluation.json', result); save(destination / 'run_manifest.json', result)
            completed.append(result); del model, sampler
            torch.cuda.empty_cache()
    if len(completed) != 9:
        raise RuntimeError('incomplete three-arm three-seed grid')
    save(output / 'training_manifest.json', {'complete': True, 'arms': list(ARMS),
        'seeds': settings['seeds'], 'runs_completed': 9, 'execution_binding': binding,
        'all_master_cells': 20610023, 'all_master_genes': 78414, 'completed_KST': now()})


def worker(root, config_path):
    root = Path(root).resolve(); settings = config(config_path, root)
    output = resolve(root, settings['output']); output.mkdir(parents=True, exist_ok=True)
    reports = resolve(root, settings['report']); reports.mkdir(parents=True, exist_ok=True)
    state = {'complete': False, 'status': 'running', 'pid': os.getpid(), 'started_KST': now()}
    def progress(stage, **detail):
        state.update(stage=stage, detail=detail, updated_KST=now()); save(reports / 'status.json', state)
        print(json.dumps({'stage': stage, **detail, 'time_KST': now()}, ensure_ascii=False), flush=True)
    lock = (reports / 'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        deps = dependencies(settings); np, pd, torch, base, stream, training, Prior, Classifier = deps
        progress('validating_protocol')
        identity, genes = build_identity(root, settings, config_path, base)
        binding = stream.bind(output / 'protocol_identity.json', identity)
        save(reports / 'design.json', settings)
        v0 = Path(settings['v0_root']); original_config = read(v0 / 'configs/run_20261126.json')
        from data_preparation import require_final_master
        _, merge = require_final_master(original_config['master_h5ad'], original_config['master_manifest'])
        if list(merge['shape']) != [20610023, 78414]:
            raise ValueError('canonical full master shape changed')
        inputs = load_assets(root, settings, genes, np, pd, torch)
        features, diseases, relations, gg, gg_weights, real_dg, real_weights = inputs
        shuffled, shuffled_weights, audit = bipartite_shuffle(real_dg, real_weights, 13, len(genes),
            settings['shuffle_seed'], settings['shuffle_swaps_per_edge'])
        save(output / 'disease_gene_shuffle_audit.json', audit)
        stream.atomic_npy(output / 'real_disease_gene_edges.npy', real_dg)
        stream.atomic_npy(output / 'shuffled_disease_gene_edges.npy', shuffled)
        legacy = v0 / 'results/text_encoder_controls_20261130/biobert'
        reference = output / settings['baseline_reference']
        if reference.is_symlink():
            if reference.resolve() != legacy.resolve(): raise ValueError('legacy baseline symlink changed')
        elif reference.exists(): raise ValueError('legacy baseline location must be a read-only reference symlink')
        else: reference.symlink_to(legacy, target_is_directory=True)
        save(output / 'legacy_reference.json', {'path': str(legacy), 'symlink': str(reference),
            'role': 'previous row-L2 BioBERT v0 reference; different classifier head and E1 objective',
            'identical_head_causal_control': False, 'original_outputs_modified': False,
            'run_manifests_sha256': {str(seed): sha(legacy / f'seed_{seed}/run_manifest.json') for seed in settings['seeds']}})
        with stream.physical_gpu0(progress) as device:
            priors = {}
            for arm in ARMS:
                edges, weights = (real_dg, real_weights) if arm == 'disease_gene' else (
                    (shuffled, shuffled_weights) if arm == 'shuffled_disease_gene' else
                    (np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)))
                priors[arm] = pretrain(arm, output / arm,
                    (features, diseases, relations, gg, gg_weights, edges, weights), settings, binding, device, progress, deps)
            del inputs, features, diseases, relations
            view = base.read_metadata(v0 / 'results/prepared_20261126/metadata.tsv.gz', 20610023, progress)
            weights = base.train_weights(view, 20610023)
            stream.joint_readouts(original_config['master_h5ad'], {arm: pair[0] for arm, pair in priors.items()},
                output, weights, merge, device, progress, execution_binding=binding, canonical_genes=genes,
                max_rows=settings['readout_max_rows'], max_nnz=settings['readout_max_nnz'],
                checkpoint_seconds=settings['readout_checkpoint_seconds'])
            del weights
            save(output / 'preparation_manifest.json', {'complete': True, 'execution_binding': binding,
                'cells': 20610023, 'genes': 78414, 'arms': list(ARMS), 'source_data_modified': False,
                'raw_count_passes': 1, 'same_original_donor_split': True})
            train_all(root, settings, identity, binding, genes, priors, view, device, progress, deps)
        progress('reporting')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', **{name: '2' for name in
            ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']}}
        subprocess.run([sys.executable, '-u', str(root / settings['report_script']), '--root', str(root)],
            cwd=root, env=env, check=True)
        current = base.file_identity(original_config['master_h5ad'])
        if {key: current[key] for key in ['bytes', 'mtime_ns', 'inode']} != identity['original_master_identity']:
            raise ValueError('original master changed during v1 experiment')
        state.update(complete=True, status='complete', completed_KST=now()); progress('complete')
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error)); progress('failed'); raise
    finally:
        lock.close()


def supervise(root, config_path):
    root = Path(root).resolve(); settings = config(config_path, root)
    report = resolve(root, settings['report']); report.mkdir(parents=True, exist_ok=True)
    logs = resolve(root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = report / 'supervisor_status.json'; ready_path = report / 'ready_to_run.json'
    attempt = 0
    def emit(stage, **facts):
        record = {'stage': stage, 'pid': os.getpid(), 'updated_KST': now(), 'attempt': attempt,
            'complete': stage == 'complete', 'session_detached': True, **facts}
        save(status_path, record); print(json.dumps(record, ensure_ascii=False), flush=True)
    try:
        while not ready_path.exists() or read(ready_path).get('complete') is not True:
            emit('waiting_for_tested_code_and_external_assets', readiness_marker=str(ready_path))
            time.sleep(30)
        ready = read(ready_path)
        if ready.get('tests_passed') is not True:
            raise ValueError('readiness marker must confirm meaningful implementation tests passed')
        if ready.get('config_sha256') not in (None, sha(config_path)):
            raise ValueError('readiness config hash changed')
        while True:
            attempt += 1; log = logs / f'worker_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root),
                '--config', str(Path(config_path).resolve()), '--worker']
            with log.open('ab', buffering=0) as stream:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    close_fds=True, cwd=root, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0',
                        'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': str(settings['torch_threads']),
                        'MKL_NUM_THREADS': str(settings['torch_threads'])})
                emit('worker_running', child_pid=child.pid, log=str(log))
                code = child.wait()
            if code == 0 and (report / 'status.json').exists() and read(report / 'status.json').get('complete'):
                emit('complete', log=str(log)); return
            emit('retry_wait', exit_code=code, log=str(log), retry_in_seconds=min(300, 30 * attempt))
            time.sleep(min(300, 30 * attempt))
    except BaseException as error:
        emit('supervisor_failed', error=repr(error)); raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args(argv)
    if args.detach:
        settings = config(args.config, args.root)
        logs = resolve(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        log = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()),
            '--config', str(args.config.resolve())]
        with log.open('ab', buffering=0) as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                cwd=args.root, start_new_session=True, close_fds=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        record = {'pid': child.pid, 'session_detached': True, 'log': str(log), 'launched_KST': now(),
            'status': str(resolve(args.root, settings['report']) / 'supervisor_status.json'), 'command': command}
        save(logs / 'launch.json', record); print(json.dumps(record, ensure_ascii=False), flush=True)
    elif args.worker: worker(args.root, args.config)
    else: supervise(args.root, args.config)


if __name__ == '__main__':
    main()
