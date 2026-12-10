#!/usr/bin/env python3
"""Resume the full-master frozen BioBERT/LangCell/Word2Vec comparison on GPU0.

Run with the project's .envs/gnn interpreter. --detach starts a new session with
redirected standard streams, so closing SSH does not stop the worker. All writes
are confined to the new experiment folders. No original model is retrained or
reused as the harmonized BioBERT arm: every arm receives fresh E1 and E2 fits.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import gpu0_lease
import run_full_master_ablations as base
import train_model as training
from all_brain_model import AllBrainDiseaseModel
from biobert_graph_contrastive.model import GenePriorPretrainer
from biobert_graph_contrastive.priors import load_feature_cache
from data_preparation import require_final_master, sparse_expression_readout

ARMS = ('biobert', 'langcell', 'word2vec')


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def durable_json(path, value):
    """Atomic metadata with data and parent-directory fsync before returning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_npy(path, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def bind(path, identity):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError(f'input/code identity mismatch: {path}')
    durable_json(path, identity)
    return base.digest_json(identity)


def load_config(path, root=ROOT):
    settings = json.loads(Path(path).read_text())
    required = {'same_all_master_genes': 78414, 'same_all_master_cells': 20610023,
                'same_canonical_undirected_edges': 183441, 'physical_gpu': 0,
                'common_text_dim': 768, 'first_encoder_seed': 20261126,
                'first_encoder_updates': 1000, 'first_encoder_hidden_dim': 128,
                'first_encoder_layers': 2, 'disease_encoder_updates': 2580,
                'validation_every': 258, 'stop_early': False,
                'frozen_text_encoders': True, 'same_original_donor_split': True,
                'biobert_is_fresh_harmonized_baseline': True}
    for key, expected in required.items():
        if settings.get(key) != expected:
            raise ValueError(f'fixed scientific protocol changed: {key}')
    if tuple(settings.get('arms', ())) != ARMS or settings.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('exactly the three authorized encoders and fixed three E2 seeds are required')
    for field in ('assets', 'output', 'report', 'logs'):
        value = resolve(root, settings[field]).resolve()
        if 'text_encoder_ablation_20261130' not in value.parts:
            raise ValueError('experiment writes must stay in the new named experiment folders')
    return settings


def execution_identity(root, settings, config_path):
    # Reuse the original audited full-master identity, including cached cell
    # indices/checksums, node order, exact original split, and code dependencies.
    original, genes = base.execution_identity(root, settings)
    original['text_encoder_protocol_sha256'] = base.sha(config_path)
    original['schema_version'] = 3
    names = ['scripts/run_text_encoder_ablation.py',
             'scripts/text_encoder_ablation_report.py',
             'src/text_encoder_ablation/langcell_features.py',
             'src/text_encoder_ablation/word2vec_features.py']
    original['text_encoder_code_sha256'] = {name: base.sha(root / name) for name in names if (root / name).exists()}
    return original, genes


def harmonize_features(features, *, native_dim, common_dim=768):
    """One scale and one E1 input capacity, without any fitted projection."""
    values = np.array(features, dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[1] not in (native_dim, common_dim) or not np.isfinite(values).all():
        raise ValueError('native text feature dimensions or finite values invalid')
    if values.shape[1] == common_dim and native_dim < common_dim and np.any(values[:, native_dim:] != 0):
        raise ValueError('native text embeddings must be zero-padded, never projected to fill extra dimensions')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError('every gene requires a finite nonzero feature; record missing-text fallback in encoder provenance')
    values /= norms
    if values.shape[1] < common_dim:
        values = np.pad(values, ((0, 0), (0, common_dim - values.shape[1])))
    return np.ascontiguousarray(values, dtype=np.float32)


def validate_encoder_sources(provenance):
    """Fast completed-feature paths retain the native encoder asset binding."""
    for filename, record in provenance.get('assets', {}).items():
        path = Path(filename)
        if not path.is_file() or path.stat().st_size != record['bytes'] or base.sha(path) != record['sha256']:
            raise ValueError('frozen text encoder source asset bytes changed')
    if 'checkpoint_path' in provenance and 'checkpoint' in provenance:
        checkpoint = Path(provenance['checkpoint_path'])
        if not checkpoint.is_file() or base.sha(checkpoint) != provenance['checkpoint']['sha256']:
            raise ValueError('frozen Word2Vec checkpoint source bytes changed')


def prepare_features(name, root, settings, genes, execution_binding, device, progress):
    source = resolve(root, settings['source_prior'])
    assets = resolve(root, settings['assets'])
    folder = assets / name
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'harmonized_features_manifest.json'
    destination = folder / 'harmonized_features.npy'
    if marker.exists():
        manifest = json.loads(marker.read_text())
        if manifest.get('complete') is True:
            if manifest.get('execution_binding') != execution_binding or base.sha(destination) != manifest['features_sha256']:
                raise ValueError('completed harmonized feature cache identity/checksum mismatch')
            provenance_path = folder / 'encoder_provenance.json'
            if base.sha(provenance_path) != manifest['encoder_provenance_sha256']:
                raise ValueError('completed text encoder provenance bytes changed')
            validate_encoder_sources(json.loads(provenance_path.read_text()))
            result = np.load(destination, mmap_mode='r', allow_pickle=False)
            if result.shape != (len(genes), 768) or not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=2e-6):
                raise ValueError('completed feature cache does not have full-gene unit rows')
            return result
    nodes_path = source / 'nodes.tsv'
    nodes = pd.read_csv(nodes_path, sep='\t', keep_default_na=False)
    if tuple(nodes.gene_id) != tuple(genes):
        raise ValueError('encoder text must use exact original canonical nodes.tsv order')
    progress('frozen_text_features', variant=name, genes=len(genes))
    if name == 'biobert':
        actual_genes, native, provenance = load_feature_cache(source / 'biobert_gene_features.npz')
        if tuple(actual_genes) != tuple(genes):
            raise ValueError('BioBERT cached gene IDs differ from original nodes')
        provenance = {'original_feature_provenance': provenance,
                      'pooling': 'original attention-mask mean pooling; frozen cached BioBERT',
                      'new_L2_normalization_requires_fresh_E1_and_E2': True}
    elif name == 'word2vec':
        from text_encoder_ablation.word2vec_features import prepare_word2vec_features
        options = settings[name]
        # Asset preparation can run concurrently on CPU. The feature module
        # holds its own cache flock and revalidates a completed cache on entry.
        # A completed download is atomically renamed to this final pathname.
        checkpoint = resolve(root, options['model_path'])
        while not checkpoint.is_file():
            progress('waiting_word2vec_checkpoint', checkpoint=str(checkpoint))
            time.sleep(15)
        actual_genes, native, provenance = prepare_word2vec_features(nodes_path, folder / 'native_cache',
            checkpoint, expected_gene_count=len(genes),
            checkpoint_sha256=options.get('checkpoint_sha256'), checkpoint_md5=options.get('checkpoint_md5'),
            progress=lambda *args, **kwargs: progress('word2vec_encoding', detail=list(args), **kwargs))
        if tuple(actual_genes) != tuple(genes):
            raise ValueError('Word2Vec output order mismatch')
    elif name == 'langcell':
        from text_encoder_ablation.langcell_features import encode_langcell_features
        options = settings[name]
        native, provenance = encode_langcell_features(list(genes), nodes.description.tolist(),
            folder / 'gene_features.npz', device=device, batch_size=options['batch_size'],
            max_length=options['max_length'], common_dim=768,
            checkpoint_dir=resolve(root, options['checkpoint_dir']),
            tokenizer_dir=resolve(root, options['tokenizer_dir']),
            official_utils_path=resolve(root, options['official_utils_path']), nodes_tsv=nodes_path,
            expected_gene_count=len(genes), progress=lambda *args, **kwargs: progress('langcell_encoding', detail=list(args), **kwargs), resume=True)
    else:
        raise ValueError(name)
    result = harmonize_features(native, native_dim=settings[name]['native_dim'])
    if len(result) != len(genes):
        raise ValueError('text encoder omitted canonical genes')
    atomic_npy(destination, result)
    # Agent metadata are JSON-safe; keep the original complete pooling, OOV and
    # checkpoint provenance alongside common protocol controls.
    durable_json(folder / 'encoder_provenance.json', provenance)
    durable_json(marker, {'complete': True, 'variant': name, 'execution_binding': execution_binding,
        'genes': len(genes), 'native_dim': settings[name]['native_dim'], 'common_dim': 768,
        'nodes_tsv_sha256': base.sha(nodes_path), 'canonical_gene_order_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest(),
        'row_L2_normalization': True, 'dimension_mapping': 'zero padding only',
        'features_sha256': base.sha(destination), 'encoder_provenance_sha256': base.sha(folder / 'encoder_provenance.json')})
    return result


def prepare_prior(name, features, genes, edges, edge_weights, folder, settings, execution_binding, device, progress):
    """Exactly 1000 E1 updates, with optimizer and all consumed RNG resumable."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    identity = {'execution_binding': execution_binding, 'variant': name,
                'features_array_sha256': base.array_sha(features), 'edges_sha256': base.array_sha(edges.numpy()),
                'weights_sha256': base.array_sha(edge_weights.numpy()),
                'genes_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest(),
                'settings': {k: v for k, v in settings.items() if k.startswith('first_encoder_')}}
    binding = bind(folder / 'prior_identity.json', identity)
    marker = folder / 'prior_manifest.json'
    if marker.exists() and json.loads(marker.read_text()).get('complete'):
        manifest = json.loads(marker.read_text())
        if manifest.get('prior_identity_sha256') != binding:
            raise ValueError('completed E1 identity mismatch')
        for filename, digest in manifest['outputs_sha256'].items():
            if base.sha(folder / filename) != digest:
                raise ValueError('completed E1 output bytes changed')
        values = np.load(folder / 'gene_embeddings.npy', allow_pickle=False)
        if values.shape != (len(genes), 128) or not np.isfinite(values).all():
            raise ValueError('completed E1 embedding shape/values invalid')
        return values
    training.set_seed(settings['first_encoder_seed'])
    torch.set_num_threads(settings.get('torch_threads', 4))
    model = GenePriorPretrainer(features, edges, edge_weights, hidden_dim=128,
        layers=settings['first_encoder_layers'], dropout=settings['first_encoder_dropout']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['first_encoder_learning_rate'])
    generator = torch.Generator().manual_seed(settings['first_encoder_seed'])
    checkpoint_path = folder / 'e1_last_state.pt'
    history = []; start = 1
    if checkpoint_path.exists():
        last = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if last.get('prior_identity_sha256') != binding or tuple(last.get('gene_ids', ())) != tuple(genes):
            raise ValueError('resumed E1 belongs to a different input/protocol')
        model.load_state_dict(last['model_state_dict']); optimizer.load_state_dict(last['optimizer'])
        generator.set_state(last['relation_generator'].cpu()); torch.set_rng_state(last['torch_rng'].cpu())
        if torch.device(device).type == 'cuda':
            torch.cuda.set_rng_state_all([value.cpu() for value in last['cuda_rng']])
        history = last['history']; start = last['update'] + 1
        if len(history) != last['update'] or not 0 <= last['update'] <= settings['first_encoder_updates']:
            raise ValueError('resumed E1 update/history invalid')
    model.train()
    for update in range(start, settings['first_encoder_updates'] + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(mask_fraction=settings['first_encoder_mask_fraction'],
            negative_ratio=settings['first_encoder_negative_ratio'], relation_weight=settings['first_encoder_relation_weight'],
            description_weight=settings['first_encoder_description_weight'], generator=generator)
        if not torch.isfinite(losses['loss']):
            raise RuntimeError('nonfinite E1 loss')
        losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
        history.append({'update': update, **{k: float(losses[k].detach()) for k in ('loss', 'relation_loss', 'description_loss')}})
        if update % settings['first_encoder_checkpoint_every'] == 0 or update == settings['first_encoder_updates']:
            durable_torch(checkpoint_path, {'prior_identity_sha256': binding, 'gene_ids': tuple(genes),
                'update': update, 'model_state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'relation_generator': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else [], 'history': history})
            durable_json(folder / 'e1_status.json', {'stage': 'E1_pretraining', 'variant': name, 'update': update,
                'target_updates': settings['first_encoder_updates'], 'prior_identity_sha256': binding})
            progress('E1_pretraining', variant=name, **history[-1], target_updates=settings['first_encoder_updates'])
    model.eval()
    with torch.no_grad():
        values = model.encoder(model.text_features, model.edge_index, model.edge_weight).cpu().numpy()
    if values.shape != (len(genes), 128) or not np.isfinite(values).all():
        raise ValueError('new E1 failed to preserve all canonical genes')
    atomic_npy(folder / 'gene_embeddings.npy', values)
    pd.DataFrame(history).to_csv(folder / 'training.tsv', sep='\t', index=False)
    durable_torch(folder / 'first_encoder.pt', {'model_state_dict': model.cpu().state_dict(),
        'gene_ids': tuple(genes), 'updates': settings['first_encoder_updates'], 'variant': name,
        'prior_identity_sha256': binding, 'text_encoder_frozen': True, 'diagnosis_used': False})
    tracked = ('gene_embeddings.npy', 'training.tsv', 'first_encoder.pt')
    durable_json(marker, {'complete': True, 'variant': name, 'updates': settings['first_encoder_updates'],
        'prior_identity_sha256': binding, 'execution_binding': execution_binding,
        'genes': len(genes), 'canonical_edges': edges.shape[1], 'diagnosis_used': False,
        'outputs_sha256': {key: base.sha(folder / key) for key in tracked}})
    del model, optimizer
    if torch.device(device).type == 'cuda':
        torch.cuda.empty_cache()
    return values


def segment_sha(array, start, stop, *, chunk_rows=32768):
    digest = hashlib.sha256()
    for left in range(start, stop, chunk_rows):
        value = np.ascontiguousarray(array[left:min(stop, left + chunk_rows)])
        digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def verify_readout_prefix(arrays, spans, start):
    """A shape-correct partial NPY is never evidence of computed rows."""
    cursor = 0
    for span in spans:
        if span['start'] != cursor or not cursor < span['stop'] <= start or set(span['sha256']) != set(arrays):
            raise ValueError('readout committed span ledger is malformed')
        for name, array in arrays.items():
            if segment_sha(array, cursor, span['stop']) != span['sha256'][name]:
                raise ValueError('readout committed prefix checksum mismatch; refusing partial array')
        cursor = span['stop']
    if cursor != start:
        raise ValueError('readout resume prefix has no complete checksum ledger')


def joint_readouts(master, priors, output, weights, merge, device, progress, *, execution_binding,
                   canonical_genes, max_rows=8192, max_nnz=8000000, checkpoint_seconds=20):
    """Original readout math, three priors, one pass, durable verified recovery."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    names = list(priors); n, g = merge['shape']
    if not names or any(value.shape != (g, 128) or not np.isfinite(value).all() for value in priors.values()):
        raise ValueError('readout priors must have finite full-master 128-dimensional rows')
    if len(canonical_genes) != g or len(set(canonical_genes)) != g:
        raise ValueError('canonical gene order invalid')
    if len(weights) != n or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise ValueError('train-only weights must have nonnegative unit mass')
    identity = base.joint_readout_identity(master, priors, weights, merge,
        execution_binding=execution_binding, canonical_genes=canonical_genes)
    identity['recovery'] = 'fsynced data then atomic SHA256 span ledger'
    binding = bind(output / 'joint_readout_identity.json', identity)
    marker = output / 'readouts_manifest.json'
    if marker.exists() and json.loads(marker.read_text()).get('complete'):
        manifest = json.loads(marker.read_text())
        if manifest.get('joint_readout_identity_sha256') != binding or set(manifest.get('output_files', {})) != set(names):
            raise ValueError('completed readout identity mismatch')
        for name, records in manifest['output_files'].items():
            base.check_npy(output / name / 'readouts.npy', (n, 128))
            for filename, record in records.items():
                if base.file_identity(output / name / filename, hash_contents='sha256' in record) != record:
                    raise ValueError('completed readout/scaler bytes or identity changed')
        return manifest
    checkpoint_path = output / 'readouts_progress.json'
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {}
    start = checkpoint.get('processed_cells', 0)
    if not isinstance(start, int) or not 0 <= start <= n:
        raise ValueError('invalid committed readout row count')
    if checkpoint and (checkpoint.get('joint_readout_identity_sha256') != binding or checkpoint.get('variants') != names):
        raise ValueError('readout resume input/prior/code identity mismatch')
    arrays = {}; paths = {}; states = {name: None for name in names}
    if checkpoint and set(checkpoint.get('moments', {})) != set(names):
        raise ValueError('readout resume moment names invalid')
    for name in names:
        folder = output / name; folder.mkdir(parents=True, exist_ok=True)
        partial = folder / 'readouts.npy.partial'; final = folder / 'readouts.npy'
        path = final if final.exists() else partial
        if start and not path.exists():
            raise ValueError('committed readout array missing')
        if path.exists():
            base.check_npy(path, (n, 128))
        arrays[name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+', dtype=np.float32, shape=(n, 128))
        paths[name] = path
        value = checkpoint.get('moments', {}).get(name)
        if value:
            if (not np.isclose(value['mass'], float(weights[:start].sum()), atol=1e-8)
                    or np.shape(value['mean']) != (128,) or np.shape(value['m2']) != (128,)
                    or not np.isfinite(value['mean']).all() or not np.isfinite(value['m2']).all()
                    or np.any(np.asarray(value['m2']) < 0)):
                raise ValueError('readout resume train-only moments invalid')
            states[name] = (value['mass'], np.array(value['mean']), np.array(value['m2']))
        elif weights[:start].sum() > 0:
            raise ValueError('committed training rows have no train moments')
    spans = checkpoint.get('committed_spans', [])
    verify_readout_prefix(arrays, spans, start)
    progress('verified_readout_resume', processed_cells=start, verified_spans=len(spans))
    embeddings = torch.as_tensor(np.concatenate([priors[name] for name in names], axis=1), device=device)
    observed_nnz = checkpoint.get('observed_nnz', 0); observed_sum = checkpoint.get('observed_count_sum', 0)
    committed_start = start; last_save = time.monotonic()
    with h5py.File(master, 'r') as handle:
        node = handle['X']
        if list(node.attrs['shape']) != [n, g] or int(node['indptr'][start]) != observed_nnz:
            raise ValueError('raw-count shape/prefix NNZ mismatch')
        while start < n:
            stop = min(n, start + max_rows)
            pointers = np.asarray(node['indptr'][start:stop + 1], dtype=np.int64)
            fit = int(np.searchsorted(pointers - pointers[0], max_nnz, side='right') - 1)
            if fit < 1:
                raise ValueError('one cell exceeds the bounded NNZ budget')
            stop = start + fit; pointers = pointers[:fit + 1]
            left, right = int(pointers[0]), int(pointers[-1])
            counts = sparse.csr_matrix((np.asarray(node['data'][left:right]),
                np.asarray(node['indices'][left:right], dtype=np.int64), pointers - left), shape=(fit, g))
            values, totals = sparse_expression_readout(counts, embeddings, device=device)
            for index, name in enumerate(names):
                local = values[:, index * 128:(index + 1) * 128]
                arrays[name][start:stop] = local
                states[name] = base.weighted_moments_update(states[name], local, weights[start:stop])
            observed_nnz += counts.nnz; observed_sum += int(totals.sum()); start = stop
            if time.monotonic() - last_save >= checkpoint_seconds or start == n:
                for name, array in arrays.items():
                    array.flush()
                    with paths[name].open('rb') as stream:
                        os.fsync(stream.fileno())
                spans.append({'start': committed_start, 'stop': start,
                    'sha256': {name: segment_sha(value, committed_start, start) for name, value in arrays.items()}})
                durable_json(checkpoint_path, {'processed_cells': start, 'variants': names,
                    'joint_readout_identity_sha256': binding, 'observed_nnz': observed_nnz,
                    'observed_count_sum': observed_sum, 'committed_spans': spans,
                    'moments': {name: {'mass': value[0], 'mean': value[1].tolist(), 'm2': value[2].tolist()}
                                if value else None for name, value in states.items()}})
                progress('joint_full_cell_readouts', processed_cells=start, total_cells=n, observed_nnz=observed_nnz)
                committed_start = start; last_save = time.monotonic()
    if observed_nnz != merge['nnz'] or observed_sum != merge['raw_count_sum']:
        raise ValueError('full-master raw-count accounting mismatch')
    for name in names:
        mass, mean, m2 = states[name]
        if not np.isclose(mass, 1, atol=1e-8):
            raise ValueError('train-only scaler mass invalid')
        folder = output / name
        atomic_npy(folder / 'train_mean.npy', mean.astype(np.float32))
        atomic_npy(folder / 'train_std.npy', np.maximum(np.sqrt(np.maximum(0, m2 / mass)), .001).astype(np.float32))
        durable_json(folder / 'standardization.json', {'fitted_split': 'train', 'validation_or_test_fitted': False,
            'weight_sum': mass, 'method': 'original donor/type/region weighted float64 stable moment merge', 'std_floor': .001})
        del arrays[name]
        if paths[name].name.endswith('.partial'):
            paths[name].replace(folder / 'readouts.npy')
    records = {name: {filename: base.file_identity(output / name / filename, hash_contents=filename != 'readouts.npy')
        for filename in ('readouts.npy', 'train_mean.npy', 'train_std.npy', 'standardization.json')} for name in names}
    manifest = {'complete': True, 'cells': n, 'genes': g, 'variants': names, 'all_cells_encoded': True,
        'observed_nnz': observed_nnz, 'observed_count_sum': observed_sum, 'raw_count_passes': 1,
        'joint_readout_identity_sha256': binding, 'output_files': records,
        'committed_span_checksums': str(checkpoint_path)}
    durable_json(marker, manifest)
    return manifest


@contextmanager
def physical_gpu0(progress):
    from run_workflow import gpu0_available
    lease = None
    try:
        while lease is None:
            lease = gpu0_lease.try_acquire('v0_text_encoder_ablation_20261130')
            if lease:
                available, detail = gpu0_available()
                if not available:
                    lease.release(); lease = None
            else:
                detail = {'reason': 'shared_physical_GPU0_lease_held'}
            if lease is None:
                progress('waiting_for_GPU0', gpu_wait=detail)
                time.sleep(30)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        training.require_gpu0('cuda:0')
        yield 'cuda:0'
    finally:
        if lease:
            lease.release()


def train_arms(root, settings, identity, genes, execution_binding, priors, view, device, progress):
    output = resolve(root, settings['output']); completed = []
    for name in ARMS:
        folder = output / name
        readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
        if readouts.shape != (settings['same_all_master_cells'], 128):
            raise ValueError('E2 must retain all original master cells')
        # Eleven validations are needed to stop with patience=11, but exactly
        # ten validations exist here: early stopping is therefore disabled.
        train_settings = training.TrainingSettings(max_updates=2580, validation_every=258,
            patience=11, learning_rate=settings['disease_learning_rate'],
            contrastive_weight=settings['contrastive_weight'], temperature=settings['temperature'])
        for seed in settings['seeds']:
            destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
            run_identity = {'schema_version': 3, 'protocol_execution_identity_sha256': execution_binding,
                'variant': name, 'seed': seed, 'canonical_gene_order_sha256': identity['canonical_gene_order_sha256'],
                'prior_array_sha256': base.array_sha(priors[name]),
                'readout_identity': base.file_identity(folder / 'readouts.npy'),
                'scaler_files': {key: base.file_identity(folder / key, hash_contents=True) for key in ('train_mean.npy', 'train_std.npy')},
                'original_metadata_identity': identity['prepared_assets']['metadata.tsv.gz'],
                'training_settings': vars(train_settings), 'cells': len(readouts), 'genes': len(genes)}
            if not (destination / 'run_identity.json').exists() and any((destination / key).exists() for key in ('last_state.pt', 'best_model.pt', 'run_manifest.json')):
                raise ValueError('unbound E2 checkpoints cannot be silently adopted')
            bind(destination / 'run_identity.json', run_identity)
            previous = base.cached_run_valid(destination / 'run_manifest.json', run_identity, genes,
                embedding_shape=(len(readouts), 128) if seed == settings['primary_seed'] and settings['export_primary_seed_embeddings_all_cells'] else None)
            if previous:
                completed.append(previous); continue
            training.set_seed(seed)
            torch.set_num_threads(settings.get('torch_threads', 4))
            model = AllBrainDiseaseModel(priors[name], np.load(folder / 'train_mean.npy'),
                np.load(folder / 'train_std.npy'), num_classes=14).to(device)
            base.assign_gene_ids(model, genes)
            sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
                cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
            progress('E2_training', variant=name, seed=seed, update=0, target_updates=2580)
            result = training.optimize_model(model, readouts, view, destination, device=device,
                seed=seed, settings=train_settings, sampler=sampler,
                progress=lambda value: progress('E2_training', variant=name,
                    source_stage=value.get('stage'), **{key: value for key, value in value.items() if key != 'stage'}))
            if result['updates_completed'] != 2580:
                raise ValueError('all nine E2 fits require exactly 2580 updates')
            result.update(complete=True, variant=name, execution_identity_sha256=base.digest_json(run_identity),
                canonical_gene_order_sha256=identity['canonical_gene_order_sha256'], same_original_donor_split=True,
                all_master_cells_in_readout=len(readouts), source_count_file_modified=False,
                text_encoder_frozen=True, new_confirmatory_test_cohort=False)
            tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv']
            if seed == settings['primary_seed'] and settings['export_primary_seed_embeddings_all_cells']:
                path = destination / 'cell_embeddings.npy'
                if path.exists():
                    base.check_npy(path, (len(readouts), 128))
                else:
                    training.export_cell_embeddings(model, readouts, path, device=device,
                        progress=lambda value: progress('primary_embedding_export', variant=name, seed=seed,
                            **{key: value for key, value in value.items() if key != 'stage'}))
                result['all_cell_embeddings'] = str(path); tracked.append('cell_embeddings.npy')
            result['output_files'] = {key: base.file_identity(destination / key, hash_contents=key != 'cell_embeddings.npy') for key in tracked}
            durable_json(destination / 'evaluation.json', result)
            durable_json(destination / 'run_manifest.json', result)
            completed.append(result)
            del model, sampler
            if torch.device(device).type == 'cuda':
                torch.cuda.empty_cache()
    durable_json(output / 'training_manifest.json', {'complete': True, 'arms': list(ARMS), 'seeds': settings['seeds'],
        'runs_completed': len(completed), 'execution_binding': execution_binding,
        'new_confirmatory_test_cohort': False, 'completed_KST': base.now()})
    return completed


def run(config_path, *, root=ROOT, stage='all', features_only=False):
    root = Path(root).resolve(); config_path = Path(config_path).resolve()
    settings = load_config(config_path, root)
    report = resolve(root, settings['report']); report.mkdir(parents=True, exist_ok=True)
    output = resolve(root, settings['output']); output.mkdir(parents=True, exist_ok=True)
    state = {'status': 'starting', 'complete': False, 'pid': os.getpid(), 'started_KST': base.now(),
             'physical_gpu': 0, 'requested_stage': stage, 'features_only': features_only}
    def progress(current, **fields):
        # Keep stage-specific values in one field so a later stage never
        # inherits a stale loss, seed or counter from a previous stage.
        state.update(stage=current, detail=fields, updated_KST=base.now())
        durable_json(report / 'status.json', state)
        print(json.dumps({'stage': current, **fields, 'time_KST': base.now()}, ensure_ascii=False), flush=True)
    lock = (report / 'workflow.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('text encoder workflow already owns its execution lock')
    try:
        progress('validating_original_identity')
        identity, genes = execution_identity(root, settings, config_path)
        execution_binding = bind(output / 'protocol_identity.json', identity)
        durable_json(report / 'design.json', settings)
        config = json.loads(resolve(root, settings['original_config']).read_text())
        _, merge = require_final_master(config['master_h5ad'], config['master_manifest'])
        if list(merge['shape']) != [settings['same_all_master_cells'], settings['same_all_master_genes']]:
            raise ValueError('exact all-cell/all-gene final master is required')
        source = resolve(root, settings['source_prior'])
        graph = torch.load(source / 'first_encoder/first_encoder.pt', map_location='cpu', weights_only=True)
        if tuple(graph['gene_ids']) != tuple(genes):
            raise ValueError('graph checkpoint gene order differs from nodes')
        edges = graph['state_dict']['edge_index'].cpu(); edge_weights = graph['state_dict']['edge_weight'].cpu()
        if edges.shape != (2, settings['same_canonical_undirected_edges']):
            raise ValueError('all arms must retain the original 183441 graph edges')
        del graph
        state['status'] = 'running'
        if stage != 'report':
            with physical_gpu0(progress) as device:
                if stage in ('prepare', 'all'):
                    if features_only:
                        for name in ARMS:
                            features = prepare_features(name, root, settings, genes, execution_binding, device, progress)
                            del features
                        state.update(status='complete', complete=True, completed_KST=base.now())
                        progress('features_complete'); return state
                    priors = {}
                    for name in ARMS:
                        features = prepare_features(name, root, settings, genes, execution_binding, device, progress)
                        priors[name] = prepare_prior(name, features, genes, edges, edge_weights, output / name,
                            settings, execution_binding, device, progress)
                        del features
                else:
                    priors = {}
                    for name in ARMS:
                        folder = output / name; manifest = json.loads((folder / 'prior_manifest.json').read_text())
                        if manifest.get('complete') is not True or manifest.get('execution_binding') != execution_binding:
                            raise ValueError('train requires completed E1 preparation for every arm')
                        feature_marker = resolve(root, settings['assets']) / name / 'harmonized_features_manifest.json'
                        if not feature_marker.exists() or json.loads(feature_marker.read_text()).get('complete') is not True:
                            raise ValueError('train requires completed frozen text features for every arm')
                        features = prepare_features(name, root, settings, genes, execution_binding, device, progress)
                        priors[name] = prepare_prior(name, features, genes, edges, edge_weights, folder,
                            settings, execution_binding, device, progress)
                        del features
                prepared = resolve(root, settings['original_prepared'])
                view = base.read_metadata(prepared / 'metadata.tsv.gz', merge['shape'][0], progress)
                weights = base.train_weights(view, merge['shape'][0])
                joint_readouts(config['master_h5ad'], priors, output, weights, merge, device, progress,
                    execution_binding=execution_binding, canonical_genes=genes,
                    max_rows=settings['readout_max_rows'], max_nnz=settings['readout_max_nnz'],
                    checkpoint_seconds=settings['readout_checkpoint_seconds'])
                del weights
                durable_json(output / 'preparation_manifest.json', {'complete': True, 'execution_binding': execution_binding,
                    'cells': merge['shape'][0], 'genes': len(genes), 'arms': list(ARMS), 'source_data_modified': False})
                if stage in ('train', 'all'):
                    train_arms(root, settings, identity, genes, execution_binding, priors, view, device, progress)
                del view
        if stage in ('report', 'all'):
            from text_encoder_ablation_report import render
            progress('reporting')
            render(root, settings, execution_binding)
        current = base.file_identity(config['master_h5ad'])
        if {key: current[key] for key in ('bytes', 'mtime_ns', 'inode')} != identity['original_master_identity']:
            raise ValueError('original master changed during the experiment')
        state.update(status='complete', complete=True, completed_KST=base.now())
        progress('complete')
        return state
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error))
        progress('failed')
        raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/text_encoder_ablation_20261130.json')
    parser.add_argument('--stage', choices=('prepare', 'train', 'report', 'all'), default='all')
    parser.add_argument('--features-only', action='store_true', help='prepare frozen text caches without E1/readout/E2')
    parser.add_argument('--detach', action='store_true', help='spawn a new session and return its PID/log paths')
    args = parser.parse_args(argv)
    if args.features_only and args.stage not in ('prepare', 'all'):
        parser.error('--features-only requires prepare or all')
    if args.detach:
        settings = load_config(args.config, args.root)
        logs = resolve(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        path = logs / f'{args.stage}_{stamp}_{os.getpid()}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()),
                   '--config', str(args.config.resolve()), '--stage', args.stage]
        if args.features_only:
            command.append('--features-only')
        with path.open('ab', buffering=0) as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, cwd=args.root,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONUNBUFFERED': '1',
                     'OMP_NUM_THREADS': str(settings.get('torch_threads', 4)), 'MKL_NUM_THREADS': str(settings.get('torch_threads', 4))})
        record = {'pid': child.pid, 'session_detached': True, 'command': command,
                  'log': str(path), 'status': str(resolve(args.root, settings['report']) / 'status.json'), 'launched_KST': base.now()}
        durable_json(logs / 'launch.json', record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        return record
    return run(args.config, root=args.root, stage=args.stage, features_only=args.features_only)


if __name__ == '__main__':
    main()
