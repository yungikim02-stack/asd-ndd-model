#!/usr/bin/env python3
"""GPU0 module controls on the unchanged full-master genes/cells/donor split."""
from __future__ import annotations
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import gpu0_lease
import train_model as training
from all_brain_model import AllBrainDiseaseModel
from data_preparation import require_final_master, sparse_expression_readout
from biobert_graph_contrastive.model import GenePriorPretrainer
from biobert_graph_contrastive.priors import load_feature_cache, encode_descriptions
from scipy.stats import binomtest


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    training.write_json(Path(path), value)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


def file_identity(path, *, hash_contents=False):
    path = Path(path).resolve(); stat = path.stat()
    result = {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}
    if hash_contents:
        result['sha256'] = sha(path)
    return result


def check_npy(path, shape, *, dtype=np.float32):
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    if values.shape != tuple(shape) or values.dtype != np.dtype(dtype):
        raise ValueError(f'cached NPY shape/dtype mismatch: {path}')
    expected = int(np.prod(values.shape)) * values.dtype.itemsize + values.offset
    if Path(path).stat().st_size != expected:
        raise ValueError(f'cached NPY byte length mismatch: {path}')
    del values


def bind_identity(path, expected):
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != expected:
        raise ValueError(f'resume input/code identity mismatch: {path}')
    save(path, expected)
    return digest_json(expected)


def execution_identity(root, settings):
    """Bind scientific sources and implementation before any expensive stage.

    Large original readout/metadata files use the completed preparation's SHA
    plus immutable file stat; they are not needlessly rehashed on every resume.
    Gene assets and small scaler/split files are independently hashed here.
    """
    root = Path(root); source = root / 'assets/full_master_prior_20261126'
    prepared = root / 'results/prepared_20261126'
    prep = json.loads((prepared / 'preparation_manifest.json').read_text())
    prior = json.loads((source / 'prior_manifest.json').read_text())
    feature = json.loads((source / 'biobert_gene_features.json').read_text())
    genes = feature['gene_ids']
    gene_sha = hashlib.sha256('\n'.join(genes).encode()).hexdigest()
    nodes = pd.read_csv(source / 'nodes.tsv', sep='\t', usecols=['gene_id'], keep_default_na=False)
    if (len(genes) != settings['same_all_master_genes'] or len(set(genes)) != len(genes)
            or nodes.gene_id.tolist() != genes or prior['gene_order_sha256_newline'] != gene_sha
            or prep['gene_order_sha256'] != gene_sha):
        raise ValueError('source/canonical/prepared gene order mismatch')
    master_identity = file_identity(json.loads(Path(settings['original_config']).read_text())['master_h5ad'])
    original_master = {key: master_identity[key] for key in ['bytes', 'mtime_ns', 'inode']}
    if prep.get('master_file_identity') != original_master:
        raise ValueError('canonical master changed since original readout preparation')
    source_assets = {}
    for name in ['first_encoder/first_encoder.pt', 'first_encoder/gene_embeddings.npy',
                 'frozen_gene_prior.npz', 'biobert_gene_features.npz', 'biobert_gene_features.json', 'nodes.tsv']:
        source_assets[name] = file_identity(source / name, hash_contents=True)
        expected_sha = prior.get('outputs_sha256', {}).get(name)
        if expected_sha and source_assets[name]['sha256'] != expected_sha:
            raise ValueError(f'original prior asset differs from completed source manifest: {name}')
    biobert_folder = Path(prior['BioBERT_source']['manifest_path']).parent
    for record in prior['BioBERT_source']['files']:
        path = biobert_folder / record['file']
        source_assets[f'official_BioBERT/{record["file"]}'] = file_identity(path, hash_contents=True)
        if source_assets[f'official_BioBERT/{record["file"]}']['sha256'] != record['sha256']:
            raise ValueError('official frozen BioBERT asset changed')
    prepared_assets = {}
    for name in ['metadata.tsv.gz', 'readouts.npy', 'train_mean.npy', 'train_std.npy', 'donor_splits.tsv', 'splits.json', 'class_support.json']:
        prepared_assets[name] = file_identity(prepared / name, hash_contents=name not in ['metadata.tsv.gz', 'readouts.npy'])
        expected = prep.get('files', {}).get(name, {}).get('sha256')
        if expected:
            prepared_assets[name]['completed_manifest_sha256'] = expected
            if 'sha256' in prepared_assets[name] and prepared_assets[name]['sha256'] != expected:
                raise ValueError(f'original prepared asset changed: {name}')
    code_names = ['scripts/run_full_master_ablations.py', 'scripts/train_model.py', 'scripts/data_preparation.py',
                  'src/all_brain_model/model.py', *[f'src/biobert_graph_contrastive/{name}.py'
                  for name in ['model', 'graph', 'priors', 'objectives']]]
    identity = {'protocol_sha256': sha(root / 'configs/additional_validation_20261130.json'),
                'original_config_sha256': sha(settings['original_config']),
                'original_preparation_manifest_sha256': sha(prepared / 'preparation_manifest.json'),
                'original_prior_manifest_sha256': sha(source / 'prior_manifest.json'),
                'original_master_identity': original_master, 'schema_version': 2,
                'canonical_gene_order_sha256': gene_sha, 'canonical_gene_count': len(genes),
                'source_assets': source_assets, 'prepared_assets': prepared_assets,
                'code_sha256': {name: sha(root / name) for name in code_names}}
    return identity, tuple(genes)


def migrate_audited_priors(root, output, report, expected, genes):
    """Only the four explicitly stopped/audited pre-readout priors may migrate.

    Tensor files are never rewritten. The original execution code hash remains
    attached to these historical priors; the new hash controls future stages.
    """
    identity_path = output / 'protocol_identity.json'
    if not identity_path.exists():
        save(identity_path, expected); return
    previous = json.loads(identity_path.read_text())
    if previous == expected:
        return
    if previous.get('schema_version') is not None:
        raise ValueError('ablation protocol/code/input identity changed since execution')
    if any(previous.get(key) != expected.get(key) for key in previous):
        raise ValueError('legacy protocol identity does not match audited current sources')
    event_path = report / 'restart_hardening_20261130.json'
    if not event_path.exists():
        raise ValueError('unbound legacy outputs require an explicit audited migration event')
    event = json.loads(event_path.read_text())
    old_code = '0e9a1fdac94038d0fc284cb410719e16cccc43836b4ed4a919bb3a3bde06ca53'
    allowed = {'id_only_text', 'no_text_random_features', 'shuffled_text', 'no_graph'}
    if (event.get('previous_code_sha256') != old_code or event.get('scientific_design_changed') is not False
            or event.get('raw_data_modified') is not False
            or event['last_status']['protocol_sha256'] != expected['protocol_sha256']
            or {entry['prior']['variant'] for entry in event['completed_priors_preserved']} != allowed):
        raise ValueError('migration event is outside the specifically audited four-prior scope')
    if (output / 'readouts_progress.json').exists() or (output / 'readouts_manifest.json').exists() or list(output.glob('*/seed_*')):
        raise ValueError('legacy migration is only authorized before readouts and disease training')
    event_sha = sha(event_path); binding = digest_json(expected); migrated = []
    validated = []
    for entry in event['completed_priors_preserved']:
        path = Path(entry['path']).resolve(); name = entry['prior']['variant']
        if path != (output / name / 'prior_manifest.json').resolve():
            raise ValueError('migration prior path mismatch')
        current = json.loads(path.read_text())
        already = current.get('provenance_migration', {}).get('event_sha256') == event_sha
        if not already and (sha(path) != entry['manifest_sha256'] or current != entry['prior']):
            raise ValueError('audited legacy prior marker changed')
        if already and current.get('execution_identity_sha256') != binding:
            raise ValueError('partial migration belongs to a different implementation/input binding')
        if sha(path.parent / 'gene_embeddings.npy') != entry['prior']['gene_embeddings_sha256']:
            raise ValueError('audited legacy prior tensor changed')
        checkpoint = torch.load(path.parent / 'first_encoder.pt', map_location='cpu', weights_only=True)
        if tuple(checkpoint['gene_ids']) != tuple(genes) or checkpoint['variant'] != name or checkpoint['updates'] != 1000:
            raise ValueError('audited legacy checkpoint gene order/variant/update mismatch')
        cached = np.load(path.parent / 'gene_embeddings.npy', mmap_mode='r', allow_pickle=False)
        if cached.shape != (len(genes), 128) or not np.isfinite(cached).all():
            raise ValueError('audited legacy gene embeddings have invalid shape/values')
        tensors = {str(p.resolve()): sha(p) for p in path.parent.iterdir() if p.suffix in ['.pt', '.npy']}
        validated.append((path, current, tensors)); del checkpoint, cached
    save(report / 'protocol_identity_before_hardening.json', previous)
    for path, current, tensors in validated:
        current.update(execution_identity_sha256=binding, canonical_gene_order_sha256=expected['canonical_gene_order_sha256'],
                       first_encoder_sha256=sha(path.parent / 'first_encoder.pt'),
                       training_history_sha256=sha(path.parent / 'training.tsv'),
                       provenance_migration={'event_sha256': event_sha, 'generated_with_script_sha256': old_code,
                                             'scientific_process_changed': False, 'tensor_files_rewritten': False})
        save(path, current)
        if any(sha(Path(p)) != digest for p, digest in tensors.items()):
            raise ValueError('tensor bytes changed during provenance-only migration')
        migrated.append({'prior': str(path), 'tensor_sha256_before_and_after': tensors, 'marker_sha256_after': sha(path)})
    save(identity_path, expected)
    save(report / 'restart_identity_migration.json', {'complete': True, 'event_sha256': event_sha,
         'execution_identity_sha256': binding, 'legacy_identity': previous, 'new_identity_sha256': digest_json(expected),
         'priors': migrated, 'scientific_settings_changed': False, 'tensor_files_rewritten': False, 'completed_KST': now()})


def assign_gene_ids(model, genes):
    genes = tuple(map(str, genes))
    if len(genes) != len(model.prior.gene_embeddings) or len(set(genes)) != len(genes):
        raise ValueError('disease checkpoint requires exact unique canonical gene IDs')
    model.gene_ids = genes


def cached_run_valid(manifest_path, expected, genes, *, embedding_shape=None):
    path = Path(manifest_path)
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get('complete') is not True:
        return None
    if result.get('execution_identity_sha256') != digest_json(expected):
        raise ValueError('completed disease run belongs to another input/code identity')
    if (result.get('seed') != expected['seed'] or result.get('variant') != expected['variant']
            or result.get('settings') != expected['training_settings']
            or result.get('updates_completed') != expected['training_settings']['max_updates']):
        raise ValueError('completed disease run seed/variant/settings/actual updates mismatch')
    for filename, record in result.get('output_files', {}).items():
        actual = file_identity(path.parent / filename, hash_contents='sha256' in record)
        if actual != record:
            raise ValueError(f'completed disease output changed: {filename}')
    required = {'best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json', 'test_donor_predictions.tsv', 'test_group_predictions.tsv'}
    if not required <= set(result.get('output_files', {})):
        raise ValueError('completed disease run lacks verified checkpoint/output identities')
    checkpoint = torch.load(path.parent / 'best_model.pt', map_location='cpu', weights_only=False)
    if tuple(checkpoint.get('gene_ids') or ()) != tuple(genes):
        raise ValueError('completed checkpoint canonical gene IDs mismatch')
    if checkpoint.get('seed') != expected['seed'] or checkpoint.get('update') != result['best_update']:
        raise ValueError('completed selected checkpoint seed/update mismatch')
    if array_sha(checkpoint['state_dict']['prior.gene_embeddings'].numpy()) != expected['prior_array_sha256']:
        raise ValueError('completed selected checkpoint frozen prior mismatch')
    for field, filename in [('train_mean', 'train_mean.npy'), ('train_std', 'train_std.npy')]:
        saved = np.load(expected['scaler_files'][filename]['path'], allow_pickle=False)
        if not np.array_equal(checkpoint['state_dict'][field].numpy(), saved):
            raise ValueError('completed selected checkpoint scaler mismatch')
    evaluation = path.parent / 'evaluation.json'
    if not evaluation.exists() or json.loads(evaluation.read_text()) != result:
        raise ValueError('completed evaluation/manifest disagree')
    if embedding_shape is not None:
        check_npy(path.parent / 'cell_embeddings.npy', embedding_shape)
        if 'cell_embeddings.npy' not in result['output_files']:
            raise ValueError('primary run lacks a bound full-cell embedding export')
    return result


def no_fixed_point_permutation(n, seed):
    if n < 2:
        raise ValueError('derangement requires at least two nodes')
    order = np.random.default_rng(seed).permutation(n)
    result = np.empty(n, dtype=np.int64)
    result[order] = np.roll(order, 1)
    assert np.array_equal(np.sort(result), np.arange(n)) and np.all(result != np.arange(n))
    return result


def rewired_graph(edges, weights, n, seed):
    import networkx as nx
    array = np.asarray(edges.cpu(), dtype=np.int64)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(array.T.tolist())
    original_degrees = np.array([d for _, d in graph.degree()], dtype=np.int64)
    original = {tuple(sorted(v)) for v in array.T.tolist()}
    swaps = 10 * len(original)
    nx.double_edge_swap(graph, nswap=swaps, max_tries=max(1000, swaps * 20), seed=seed)
    assert np.array_equal(original_degrees, np.array([d for _, d in graph.degree()]))
    changed = sorted(tuple(sorted(v)) for v in graph.edges())
    assert len(changed) == len(original) and not any(a == b for a, b in changed)
    output = torch.as_tensor(np.asarray(changed).T, dtype=torch.long)
    new_weights = weights[torch.as_tensor(np.random.default_rng(seed).permutation(len(weights)))].clone()
    return output, new_weights, {'degree_preserved': True, 'edges': len(changed),
        'successful_swaps': swaps, 'original_edge_overlap': len(original.intersection(changed)),
        'weight_multiset_preserved': True, 'weighted_degree_preserved': False}


def weighted_moments_update(state, values, weights):
    """Merge stable weighted moments; zero-weight held-out rows do not contribute."""
    keep = weights > 0
    if not keep.any():
        return state
    x = np.asarray(values[keep], dtype=np.float64)
    w = np.asarray(weights[keep], dtype=np.float64)
    mass = float(w.sum())
    mean = np.sum(w[:, None] * x, axis=0) / mass
    m2 = np.sum(w[:, None] * (x - mean)**2, axis=0)
    if state is None:
        return mass, mean, m2
    old_mass, old_mean, old_m2 = state
    total = old_mass + mass
    delta = mean - old_mean
    return total, old_mean + delta * mass / total, old_m2 + m2 + delta**2 * old_mass * mass / total


def read_metadata(path, n, progress):
    fields = ['master_row', 'donor_id', 'class_index', 'broad_cell_type', 'coarse_region',
              'model_split', 'supervised_eligible', 'supcon_eligible', 'dataset']
    blocks = []
    expected = 0
    for frame in pd.read_csv(path, sep='\t', usecols=fields, chunksize=200000, keep_default_na=False):
        if not np.array_equal(frame.master_row.to_numpy(), np.arange(expected, expected + len(frame))):
            raise ValueError('metadata master-row order changed')
        expected += len(frame)
        use = training.bool_column(frame.supervised_eligible, 'supervised_eligible')
        selected = frame.loc[use].copy()
        selected['supcon_eligible'] = training.bool_column(selected.supcon_eligible, 'supcon_eligible')
        for name in ['donor_id', 'broad_cell_type', 'coarse_region', 'model_split', 'dataset']:
            selected[name] = selected[name].astype('category')
        blocks.append(selected)
        if expected % 1000000 < 200000:
            progress('reading_metadata', processed_cells=expected, total_cells=n)
    if expected != n:
        raise ValueError('metadata does not cover every master cell')
    view = pd.concat(blocks, ignore_index=True)
    del blocks
    for name in ['donor_id', 'broad_cell_type', 'coarse_region', 'model_split', 'dataset']:
        view[name] = view[name].astype('category')
    if view.groupby('donor_id', observed=True).model_split.nunique().gt(1).any():
        raise ValueError('donor split overlap')
    return view


def train_weights(view, n):
    train = view.loc[view.model_split.eq('train'), ['master_row', 'donor_id', 'broad_cell_type', 'coarse_region']].copy()
    keys = ['donor_id', 'broad_cell_type', 'coarse_region']
    sizes = train.groupby(keys, observed=True).donor_id.transform('size').to_numpy(dtype=float)
    group_counts = train.drop_duplicates(keys).groupby('donor_id', observed=True).size()
    weights = np.zeros(n, dtype=np.float64)
    weights[train.master_row.to_numpy()] = 1 / (len(group_counts) * train.donor_id.map(group_counts).to_numpy(dtype=float) * sizes)
    if not np.isclose(weights.sum(), 1, atol=1e-8):
        raise ValueError('train weights do not have unit mass')
    return weights


def prepare_prior(name, source, folder, device, progress, *, execution_binding=None, canonical_genes=None):
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'prior_manifest.json'
    if marker.exists() and json.loads(marker.read_text()).get('complete'):
        previous = json.loads(marker.read_text())
        if execution_binding is not None and previous.get('execution_identity_sha256') != execution_binding:
            raise ValueError('completed prior input/code identity mismatch')
        result = np.load(folder / 'gene_embeddings.npy', allow_pickle=False)
        if sha(folder / 'gene_embeddings.npy') != previous['gene_embeddings_sha256']:
            raise ValueError('completed ablation prior changed')
        if execution_binding is not None:
            if (sha(folder / 'first_encoder.pt') != previous.get('first_encoder_sha256')
                    or sha(folder / 'training.tsv') != previous.get('training_history_sha256')):
                raise ValueError('completed prior checkpoint/history changed')
            if canonical_genes is None or result.shape != (len(canonical_genes), 128) or not np.isfinite(result).all():
                raise ValueError('completed prior dimensions/values differ from canonical gene order')
        return result
    genes, original, _ = load_feature_cache(source / 'biobert_gene_features.npz')
    if canonical_genes is not None and tuple(genes) != tuple(canonical_genes):
        raise ValueError('feature-cache genes differ from canonical master order')
    checkpoint = torch.load(source / 'first_encoder/first_encoder.pt', map_location='cpu', weights_only=True)
    if tuple(checkpoint['gene_ids']) != tuple(genes):
        raise ValueError('original graph checkpoint/feature gene order mismatch')
    edge = checkpoint['state_dict']['edge_index'].cpu()
    weights = checkpoint['state_dict']['edge_weight'].cpu()
    text = original
    changes = {'name': name, 'seed': 20261126}
    if name == 'id_only_text':
        feature_file = folder / 'id_only_features.npy'
        if feature_file.exists():
            binding_file = folder / 'id_only_feature_identity.json'
            if execution_binding is not None and (not binding_file.exists() or json.loads(binding_file.read_text()).get('execution_binding') != execution_binding):
                raise ValueError('partial ID-only text cache input/code identity mismatch')
            if execution_binding is not None and sha(feature_file) != json.loads(binding_file.read_text()).get('features_sha256'):
                raise ValueError('partial ID-only text cache bytes changed')
            text = np.load(feature_file, allow_pickle=False)
        else:
            nodes = pd.read_csv(source / 'nodes.tsv', sep='\t', keep_default_na=False)
            descriptions = [f'Gene ID {g}' + (f' Gene Symbol {s}' if s else '') + ' [functional description unavailable]'
                            for g, s in zip(nodes.gene_id, nodes.symbol)]
            location = ROOT / 'archive/initial_prototype_20261126/assets/biobert_base_cased_v1_2'
            text, provenance = encode_descriptions(genes, descriptions, location, batch_size=16,
                max_length=256, device=device, local_files_only=True, do_lower_case=False,
                progress=lambda done, total: progress('id_only_BioBERT', encoded_genes=done, total_genes=total)
                    if done % 256 == 0 or done == total else None)
            np.save(feature_file, text, allow_pickle=False)
            save(folder / 'id_only_feature_provenance.json', provenance)
            save(folder / 'id_only_feature_identity.json', {'execution_binding': execution_binding,
                 'gene_order_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest(), 'features_sha256': sha(feature_file)})
    elif name == 'no_text_random_features':
        text = np.random.default_rng(20261126).normal(size=original.shape).astype(np.float32)
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        text *= np.median(np.linalg.norm(original, axis=1))
    elif name == 'shuffled_text':
        permutation = no_fixed_point_permutation(len(genes), 20261126)
        np.save(folder / 'feature_permutation.npy', permutation, allow_pickle=False)
        text = original[permutation]
        changes['fixed_point_count'] = 0
    elif name == 'no_graph':
        edge = torch.empty((2, 0), dtype=torch.long)
        weights = torch.empty(0, dtype=torch.float32)
        changes.update(biological_edges=0, relation_loss_enabled=False, computational_self_loops=True)
    elif name == 'rewired_graph':
        edge, weights, audit = rewired_graph(edge, weights, len(genes), 20261126)
        save(folder / 'rewiring_audit.json', audit)
        changes.update(audit)
    else:
        raise ValueError(name)
    training.set_seed(20261126)
    model = GenePriorPretrainer(text, edge, weights, hidden_dim=128, layers=2, dropout=.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(20261126)
    history = []
    for update in range(1, 1001):
        optimizer.zero_grad(set_to_none=True)
        if name == 'no_graph':
            h = model.encoder(model.text_features, model.edge_index, model.edge_weight)
            description = (1-F.cosine_similarity(model.description_decoder(h), model.text_features, dim=1)).mean()
            losses = {'loss': description, 'description_loss': description, 'relation_loss': description * 0}
        else:
            losses = model.pretraining_loss(generator=rng)
        if not torch.isfinite(losses['loss']):
            raise RuntimeError('nonfinite ablation first-encoder loss')
        losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        record = {'update': update, **{k: float(losses[k].detach()) for k in ['loss', 'relation_loss', 'description_loss']}}
        history.append(record)
        if update % 25 == 0:
            progress('E1_pretraining', variant=name, update=update, target_updates=1000, **{k: record[k] for k in ['loss', 'relation_loss', 'description_loss']})
    model.eval()
    with torch.no_grad():
        result = model.encoder(model.text_features, model.edge_index, model.edge_weight).cpu().numpy()
    if result.shape != (len(genes), 128) or not np.isfinite(result).all():
        raise ValueError('first-encoder export must preserve finite full-gene embeddings')
    np.save(folder / 'gene_embeddings.npy', result, allow_pickle=False)
    pd.DataFrame(history).to_csv(folder / 'training.tsv', sep='\t', index=False)
    torch.save({'model_state_dict': model.cpu().state_dict(), 'variant': name, 'updates': 1000,
                'gene_ids': genes, 'changes': changes}, folder / 'first_encoder.pt')
    save(marker, {'complete': True, 'variant': name, 'updates': 1000, 'genes': len(genes),
                  'gene_order_preserved': True, 'diagnosis_used': False, 'changes': changes,
                  'gene_embeddings_sha256': sha(folder / 'gene_embeddings.npy'),
                  'first_encoder_sha256': sha(folder / 'first_encoder.pt'), 'training_history_sha256': sha(folder / 'training.tsv'),
                  'execution_identity_sha256': execution_binding,
                  'canonical_gene_order_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest()})
    del model, optimizer, text, original, checkpoint
    torch.cuda.empty_cache()
    return result


def joint_readout_identity(master, priors, weights, merge, *, execution_binding=None, canonical_genes=None):
    return {'schema_version': 2, 'execution_binding': execution_binding,
        'master_file_identity': file_identity(master), 'shape': list(merge['shape']), 'variants': list(priors),
        'expected_nnz': merge['nnz'], 'expected_raw_count_sum': merge['raw_count_sum'],
        'prior_array_sha256': {name: array_sha(value) for name, value in priors.items()}, 'training_weights_sha256': array_sha(weights),
        'canonical_gene_order_sha256': hashlib.sha256('\n'.join(canonical_genes).encode()).hexdigest() if canonical_genes is not None else None}


def joint_readouts(master, priors, output, weights, merge, device, progress, *, execution_binding=None, canonical_genes=None):
    """One bounded count pass; checkpoints are flushed before resume markers."""
    names = list(priors)
    n, g = merge['shape']
    if any(np.asarray(value).shape != (g, 128) or not np.isfinite(value).all() for value in priors.values()):
        raise ValueError('joint readouts need finite full-gene prior matrices in canonical order')
    if canonical_genes is not None and (len(canonical_genes) != g or len(set(canonical_genes)) != g):
        raise ValueError('joint readout canonical gene IDs mismatch')
    if len(weights) != n or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-8):
        raise ValueError('joint readout scaling weights must be nonnegative full-master training weights')
    readout_identity = joint_readout_identity(master, priors, weights, merge,
        execution_binding=execution_binding, canonical_genes=canonical_genes)
    binding = bind_identity(output / 'joint_readout_identity.json', readout_identity)
    complete = output / 'readouts_manifest.json'
    if complete.exists() and json.loads(complete.read_text()).get('complete'):
        previous = json.loads(complete.read_text())
        if previous.get('joint_readout_identity_sha256') != binding:
            raise ValueError('completed readout input/prior/code identity mismatch')
        if set(previous.get('output_files', {})) != set(names):
            raise ValueError('completed readout output identity is missing')
        for name in names:
            for filename, record in previous['output_files'][name].items():
                if file_identity(output / name / filename, hash_contents='sha256' in record) != record:
                    raise ValueError('completed readout/scaler file changed')
            check_npy(output / name / 'readouts.npy', (n, 128))
        return
    checkpoint_path = output / 'readouts_progress.json'
    checkpoint = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {}
    start = checkpoint.get('processed_cells', 0)
    states = {name: None for name in names}
    if checkpoint:
        if checkpoint.get('variants') != names or checkpoint.get('joint_readout_identity_sha256') != binding:
            raise ValueError('resume variants/prior/input/code identity differ')
        if not isinstance(start, int) or not 0 <= start <= n or set(checkpoint.get('moments', {})) != set(names):
            raise ValueError('resume checkpoint row count/moment keys invalid')
        for name, value in checkpoint['moments'].items():
            states[name] = (value['mass'], np.array(value['mean']), np.array(value['m2'])) if value else None
            if value and (not np.isclose(value['mass'], float(weights[:start].sum()), atol=1e-8)
                          or np.asarray(value['mean']).shape != (128,) or np.asarray(value['m2']).shape != (128,)
                          or not np.isfinite(value['mean']).all() or not np.isfinite(value['m2']).all()):
                raise ValueError('resume train-only moment state invalid')
    arrays = {}
    for name in names:
        folder = output / name
        folder.mkdir(exist_ok=True)
        partial = folder / 'readouts.npy.partial'
        final = folder / 'readouts.npy'
        path = final if final.exists() else partial
        if path.exists():
            check_npy(path, (n, 128))
        elif start:
            raise ValueError('resume checkpoint exists but its readout array is missing')
        arrays[name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                                               dtype=np.float32, shape=(n, 128))
    embeddings = torch.as_tensor(np.concatenate([priors[name] for name in names], axis=1), device=device)
    observed_nnz = checkpoint.get('observed_nnz', 0)
    observed_sum = checkpoint.get('observed_count_sum', 0)
    last_save = time.monotonic()
    from scipy import sparse
    with h5py.File(master, 'r') as handle:
        node = handle['X']
        if list(node.attrs['shape']) != [n, g] or int(node['indptr'][start]) != observed_nnz:
            raise ValueError('master CSR shape/resume prefix NNZ mismatch')
        while start < n:
            stop = min(n, start + 8192)
            pointers = np.asarray(node['indptr'][start:stop+1], dtype=np.int64)
            fit = int(np.searchsorted(pointers-pointers[0], 8000000, side='right')-1)
            if fit < 1:
                raise ValueError('one cell exceeds the bounded nnz budget')
            stop = start + fit
            pointers = pointers[:fit+1]
            first, last = int(pointers[0]), int(pointers[-1])
            counts = sparse.csr_matrix((np.asarray(node['data'][first:last]),
                np.asarray(node['indices'][first:last], dtype=np.int64), pointers-first), shape=(fit, g))
            values, totals = sparse_expression_readout(counts, embeddings, device=device)
            for i, name in enumerate(names):
                local = values[:, i*128:(i+1)*128]
                arrays[name][start:stop] = local
                states[name] = weighted_moments_update(states[name], local, weights[start:stop])
            observed_nnz += counts.nnz
            observed_sum += int(totals.sum())
            start = stop
            if time.monotonic()-last_save > 20 or start == n:
                for value in arrays.values():
                    value.flush()
                save(checkpoint_path, {'processed_cells': start, 'variants': names,
                    'joint_readout_identity_sha256': binding,
                    'observed_nnz': observed_nnz, 'observed_count_sum': observed_sum,
                    'moments': {name: {'mass': value[0], 'mean': value[1].tolist(), 'm2': value[2].tolist()}
                                if value else None for name, value in states.items()}})
                progress('joint_full_cell_readouts', processed_cells=start, total_cells=n,
                         variants=names, observed_nnz=observed_nnz)
                last_save = time.monotonic()
    if observed_nnz != merge['nnz'] or observed_sum != merge['raw_count_sum']:
        raise ValueError('full raw-count accounting mismatch')
    for name in names:
        mass, mean, m2 = states[name]
        if not np.isclose(mass, 1, atol=1e-8):
            raise ValueError('training scale includes wrong cell weights')
        std = np.maximum(np.sqrt(np.maximum(0, m2 / mass)), .001)
        folder = output / name
        np.save(folder / 'train_mean.npy', mean.astype(np.float32), allow_pickle=False)
        np.save(folder / 'train_std.npy', std.astype(np.float32), allow_pickle=False)
        save(folder / 'standardization.json', {'fitted_split': 'train', 'validation_or_test_fitted': False,
            'weight_sum': mass, 'method': 'float64 weighted stable block-moment merge', 'std_floor': .001})
        del arrays[name]
        partial = folder / 'readouts.npy.partial'
        if partial.exists():
            partial.replace(folder / 'readouts.npy')
    output_files = {name: {filename: file_identity(output / name / filename, hash_contents=filename != 'readouts.npy')
                          for filename in ['readouts.npy', 'train_mean.npy', 'train_std.npy', 'standardization.json']} for name in names}
    save(complete, {'complete': True, 'cells': n, 'genes': g, 'variants': names,
                    'observed_nnz': observed_nnz, 'observed_count_sum': observed_sum, 'all_cells_encoded': True,
                    'joint_readout_identity_sha256': binding, 'output_files': output_files})


def bh(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = np.minimum(1, q)
    return result


def run(root=ROOT):
    root = Path(root).resolve()
    protocol = root / 'configs/additional_validation_20261130.json'
    settings = json.loads(protocol.read_text())
    config = json.loads(Path(settings['original_config']).read_text())
    output = root / 'results/additional_validation_20261130/ablations'
    report = root / 'reports/additional_validation_20261130/ablations'
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    lock = (report / 'workflow.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity, canonical_genes = execution_identity(root, settings)
    original_master_identity = identity['original_master_identity']
    migrate_audited_priors(root, output, report, identity, canonical_genes)
    execution_binding = digest_json(identity)
    save(report / 'design.json', settings)
    state = {'status': 'starting', 'complete': False, 'pid': os.getpid(), 'started_KST': now(),
             'physical_gpu': 0, 'same_original_split': True, 'protocol_sha256': identity['protocol_sha256']}
    def progress(stage, **fields):
        state.update(stage=stage, updated_KST=now(), **fields)
        save(report / 'status.json', state)
        print(json.dumps({'stage': stage, **fields, 'time_KST': now()}, ensure_ascii=False), flush=True)
    lease = None
    try:
        _, merge = require_final_master(config['master_h5ad'], config['master_manifest'])
        for key, want in [('same_all_master_cells', merge['shape'][0]), ('same_all_master_genes', merge['shape'][1])]:
            if settings[key] != want:
                raise ValueError('the ablation scope differs from the entire final master')
        from run_workflow import gpu0_available
        while lease is None:
            lease = gpu0_lease.try_acquire('v0_additional_validation_ablations')
            if lease:
                available, _ = gpu0_available()
                if not available:
                    lease.release()
                    lease = None
            if lease is None:
                progress('waiting_for_GPU0')
                time.sleep(30)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        training.require_gpu0('cuda:0')
        torch.set_num_threads(2)
        state['status'] = 'running'
        source = root / 'assets/full_master_prior_20261126'
        original_prepared = root / 'results/prepared_20261126'
        variants = [v['name'] for v in settings['ablation_variants']]
        priors = {name: prepare_prior(name, source, output / name, 'cuda:0', progress,
                    execution_binding=execution_binding, canonical_genes=canonical_genes)
                  for name in variants if name != 'ce_only'}
        view = read_metadata(original_prepared / 'metadata.tsv.gz', merge['shape'][0], progress)
        weights = train_weights(view, merge['shape'][0])
        joint_readouts(config['master_h5ad'], priors, output, weights, merge, 'cuda:0', progress,
                       execution_binding=execution_binding, canonical_genes=canonical_genes)
        del weights
        baseline_prior = np.load(source / 'first_encoder/gene_embeddings.npy', allow_pickle=False)
        completed = []
        for name in variants:
            folder = output / name
            folder.mkdir(exist_ok=True)
            base = original_prepared if name == 'ce_only' else folder
            readouts = np.load(base / 'readouts.npy', mmap_mode='r', allow_pickle=False)
            gene_vectors = baseline_prior if name == 'ce_only' else priors[name]
            for seed in settings['seeds']:
                destination = folder / f'seed_{seed}'
                manifest = destination / 'run_manifest.json'
                train_settings = training.TrainingSettings(max_updates=2580, validation_every=258,
                    patience=11, learning_rate=.0001, contrastive_weight=0 if name == 'ce_only' else .1, temperature=.1)
                run_identity = {'schema_version': 2, 'protocol_execution_identity_sha256': execution_binding,
                    'variant': name, 'seed': seed, 'canonical_gene_order_sha256': identity['canonical_gene_order_sha256'],
                    'prior_array_sha256': array_sha(gene_vectors), 'readout_identity': file_identity(base / 'readouts.npy'),
                    'scaler_files': {key: file_identity(base / key, hash_contents=True) for key in ['train_mean.npy', 'train_std.npy']},
                    'original_metadata_identity': identity['prepared_assets']['metadata.tsv.gz'],
                    'training_settings': vars(train_settings), 'cells': len(readouts), 'genes': len(canonical_genes)}
                if not (destination / 'run_identity.json').exists() and any((destination / key).exists()
                        for key in ['last_state.pt', 'best_model.pt', 'run_manifest.json']):
                    raise ValueError('unbound legacy disease checkpoints cannot be silently adopted')
                bind_identity(destination / 'run_identity.json', run_identity)
                previous = cached_run_valid(manifest, run_identity, canonical_genes,
                    embedding_shape=(len(readouts), 128) if seed == settings['primary_seed'] else None)
                if previous is not None:
                    completed.append(previous)
                    continue
                training.set_seed(seed)
                model = AllBrainDiseaseModel(gene_vectors, np.load(base / 'train_mean.npy'),
                    np.load(base / 'train_std.npy'), num_classes=14).to('cuda:0')
                assign_gene_ids(model, canonical_genes)
                if name == 'ce_only':
                    model.projection_head.requires_grad_(False)
                sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
                    cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
                progress('E2_training', variant=name, seed=seed, update=0, target_updates=2580)
                result = training.optimize_model(model, readouts, view, destination, device='cuda:0',
                    seed=seed, settings=train_settings, sampler=sampler,
                    progress=lambda value: progress('E2_training', variant=name,
                        source_stage=value.get('stage'), **{k:v for k,v in value.items() if k != 'stage'}))
                if result['updates_completed'] != 2580:
                    raise ValueError('each ablation must perform exactly 2580 disease updates')
                result.update(complete=True, variant=name, protocol_sha256=identity['protocol_sha256'],
                    execution_identity_sha256=digest_json(run_identity), canonical_gene_order_sha256=identity['canonical_gene_order_sha256'],
                    same_original_donor_split=True, all_master_cells_in_readout=len(readouts),
                    source_count_file_modified=False, updates_receiving_contrastive_gradients=0 if name == 'ce_only' else 2580)
                if name == 'ce_only':
                    result.update(contrastive_learning_performed=False, projection_frozen=True,
                        contrastive_batches_computed_only_for_paired_rng=True)
                if seed == settings['primary_seed']:
                    embedding_path = destination / 'cell_embeddings.npy'
                    if embedding_path.exists():
                        check_npy(embedding_path, (len(readouts), model.disease_dim))
                    else:
                        training.export_cell_embeddings(model, readouts, embedding_path, device='cuda:0',
                            progress=lambda value: progress('primary_embedding_export', variant=name, seed=seed,
                                **{k:v for k,v in value.items() if k != 'stage'}))
                    result['all_cell_embeddings'] = str(embedding_path)
                tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                           'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv']
                if seed == settings['primary_seed']:
                    tracked.append('cell_embeddings.npy')
                result['output_files'] = {key: file_identity(destination / key, hash_contents=key != 'cell_embeddings.npy') for key in tracked}
                save(destination / 'evaluation.json', result)
                save(manifest, result)
                completed.append(result)
                del model, sampler
                torch.cuda.empty_cache()
        baseline_folder = root / f"results/disease_20261126/seed_{settings['primary_seed']}"
        baseline = pd.read_csv(baseline_folder / 'test_donor_predictions.tsv', sep='\t')
        probabilities = [f'probability_{i}' for i in range(14)]
        baseline = baseline.set_index('donor_id')
        baseline_correct = baseline[probabilities].to_numpy().argmax(1) == baseline.class_index.to_numpy()
        rows = []
        tests = []
        pairwise_rows = []
        from sklearn.metrics import roc_auc_score
        for result in completed:
            metric = result['splits']['test']
            rows.append({'variant': result['variant'], 'seed': result['seed'], 'updates': result['updates_completed'],
                'selected_update': result['best_update'], 'balanced_accuracy': metric['balanced_accuracy'],
                'macro_f1': metric['macro_f1'], 'macro_OVR_AUROC': metric['auroc_ovr_macro'],
                'control_recall': metric['confusion_matrix'][0][0] / sum(metric['confusion_matrix'][0])})
            table = pd.read_csv(output / result['variant'] / f"seed_{result['seed']}" / 'test_donor_predictions.tsv', sep='\t')
            for label in range(1, 14):
                chosen = table.loc[table.class_index.isin([0, label])]
                raw = chosen[f'probability_{label}'].to_numpy()
                conditional = raw / np.maximum(raw + chosen.probability_0.to_numpy(), 1e-12)
                truth = chosen.class_index.to_numpy() == label
                pairwise_rows.append({'variant': result['variant'], 'seed': result['seed'],
                    'disease_class_index': label, 'controls': int((~truth).sum()), 'disease_groups': int(truth.sum()),
                    'AUROC_conditional': roc_auc_score(truth, conditional), 'AUROC_raw_disease_score': roc_auc_score(truth, raw)})
            if result['seed'] == settings['primary_seed']:
                predicted = pd.read_csv(output / result['variant'] / f"seed_{result['seed']}" / 'test_donor_predictions.tsv', sep='\t').set_index('donor_id').reindex(baseline.index)
                correct = predicted[probabilities].to_numpy().argmax(1) == baseline.class_index.to_numpy()
                b = int((baseline_correct & ~correct).sum())
                c = int((~baseline_correct & correct).sum())
                tests.append({'variant': result['variant'], 'baseline_only_correct': b, 'ablation_only_correct': c,
                    'p': binomtest(min(b, c), b+c, .5).pvalue if b+c else 1., 'n_groups': len(baseline)})
        for record, q in zip(tests, bh([v['p'] for v in tests])):
            record['q_BH_six_variants'] = float(q)
        pd.DataFrame(rows).to_csv(report / 'ablation_metrics.tsv', sep='\t', index=False)
        pd.DataFrame(tests).to_csv(report / 'paired_correctness_tests.tsv', sep='\t', index=False)
        pd.DataFrame(pairwise_rows).to_csv(report / 'disease_vs_control_auc.tsv', sep='\t', index=False)
        final_stat = Path(config['master_h5ad']).stat()
        if original_master_identity != {'bytes': final_stat.st_size, 'mtime_ns': final_stat.st_mtime_ns, 'inode': final_stat.st_ino}:
            raise ValueError('original master changed during the controlled experiment')
        save(report / 'manifest.json', {'complete': True, 'variants': variants, 'seeds': settings['seeds'],
            'execution_identity_sha256': execution_binding, 'report': str(root / 'reports/full_master_20261126/report.md'),
            'runs_completed': len(completed), 'completed_KST': now(), 'metric_table': str(report / 'ablation_metrics.tsv'),
            'paired_tests': str(report / 'paired_correctness_tests.tsv'), 'protocol_sha256': identity['protocol_sha256'],
            'original_test_previously_inspected': True, 'new_confirmatory_test_cohort': False})
        state.update(status='complete', complete=True, completed_KST=now(), runs_completed=len(completed))
        progress('complete')
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error))
        progress('failed')
        raise
    finally:
        if lease:
            lease.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    run(parser.parse_args().root)
