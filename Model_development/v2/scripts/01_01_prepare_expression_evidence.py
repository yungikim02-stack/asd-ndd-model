#!/usr/bin/env python3
"""Durable all-gene expression evidence for frozen disease-query attention.

This is a fixed knowledge-guided pooling stage, not trainable attention over raw
gene tokens. Each disease summary is exactly a fixed-query attention readout
whose logits are cosine(prior disease, prior gene)/temperature + log(logCP10K).
All canonical genes remain; zero counts contribute zero weight. Patient labels
never enter pooling. Caller-supplied train-only weights fit the standardizer.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import h5py
import numpy as np
from scipy import sparse
import torch


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(values):
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(values.tobytes(order='C'))
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_identity(path, *, hash_contents=False):
    path = Path(path).resolve(); value = path.stat()
    record = {'path': str(path), 'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns, 'inode': value.st_ino}
    if hash_contents:
        record['sha256'] = sha_file(path)
    return record


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path); _sync_directory(path.parent)


def atomic_npy(path, values):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path); _sync_directory(path.parent)


def _features(values, name):
    value = np.asarray(values, dtype=np.float32)
    if value.ndim != 2 or min(value.shape) < 1 or not np.isfinite(value).all():
        raise ValueError(f'{name} must be finite [nodes, token_dim]')
    if np.any(np.linalg.norm(value.astype(np.float64), axis=1) == 0):
        raise ValueError(f'{name} cannot contain zero vectors')
    return value


def build_evidence_projection(gene_vectors, disease_vectors, *, temperature=.1):
    """Return [global H, disease-weighted H blocks, normalizing denominators]."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('attention temperature must be finite and positive')
    genes = _features(gene_vectors, 'gene_vectors')
    diseases = _features(disease_vectors, 'disease_vectors')
    if genes.shape[1] != diseases.shape[1]:
        raise ValueError('gene and disease vector widths must agree')
    gene_norm = genes.astype(np.float64)
    gene_norm /= np.linalg.norm(gene_norm, axis=1, keepdims=True)
    disease_norm = diseases.astype(np.float64)
    disease_norm /= np.linalg.norm(disease_norm, axis=1, keepdims=True)
    scores = disease_norm @ gene_norm.T / temperature
    alpha = np.exp(scores - scores.max(axis=1, keepdims=True)).astype(np.float32)
    if not np.isfinite(alpha).all() or np.any(alpha <= 0):
        raise ValueError('temperature causes fixed-query weights to underflow; do not silently drop genes')
    tokens, dimension = len(diseases) + 1, genes.shape[1]
    result = np.empty((len(genes), tokens * (dimension + 1)), dtype=np.float32)
    result[:, :dimension] = genes
    for index in range(len(diseases)):
        result[:, (index + 1) * dimension:(index + 2) * dimension] = genes * alpha[index, :, None]
    denominator_start = tokens * dimension
    result[:, denominator_start] = 1
    result[:, denominator_start + 1:] = alpha.T
    return result, {'tokens': tokens, 'token_dim': dimension,
        'projection_dim': result.shape[1], 'output_dim': tokens * dimension,
        'token_order': ['global'] + [f'disease_class_{index + 1}' for index in range(len(diseases))],
        'temperature': temperature, 'fixed_query_weights_sha256': array_sha(alpha),
        'alpha_min': float(alpha.min()), 'alpha_max': float(alpha.max()),
        'trainable_gene_attention': False, 'all_genes_retained': True}


def evidence_readout_block(counts, projection, *, tokens, token_dim, device='cpu'):
    """Sparse logCP10K times the fixed projection, then per-token normalization."""
    matrix = sparse.csr_matrix(counts, copy=True)
    matrix.sum_duplicates(); matrix.eliminate_zeros()
    values = matrix.data
    if values.size and (not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.rint(values))):
        raise ValueError('expression evidence requires nonnegative finite integer raw counts')
    totals = np.asarray(matrix.sum(axis=1, dtype=np.float64)).ravel()
    if not np.isfinite(totals).all() or np.any(totals <= 0):
        raise ValueError('every cell needs positive full-gene RNA counts')
    expected_width = tokens * (token_dim + 1)
    if tuple(projection.shape) != (matrix.shape[1], expected_width):
        raise ValueError('fixed projection must match all canonical genes and declared token layout')
    lengths = np.diff(matrix.indptr).astype(np.int64)
    if torch.device(device).type == 'cpu':
        features = projection.detach().cpu().numpy() if isinstance(projection, torch.Tensor) else np.asarray(projection)
        weights = np.log1p(matrix.data.astype(np.float32) * np.repeat(np.float32(10000.) / totals.astype(np.float32), lengths))
        logged = sparse.csr_matrix((weights, matrix.indices, matrix.indptr), shape=matrix.shape)
        weighted = np.asarray(logged @ features, dtype=np.float32)
        numerator = weighted[:, :tokens * token_dim].reshape(-1, tokens, token_dim)
        denominator = weighted[:, tokens * token_dim:]
        if np.any(denominator <= 0) or not np.isfinite(denominator).all():
            raise ValueError('nonpositive or nonfinite attention normalizer')
        output = (numerator / denominator[:, :, None]).reshape(-1, tokens * token_dim)
    else:
        features = torch.as_tensor(projection, dtype=torch.float32, device=device)
        with torch.no_grad():
            row_lengths = torch.as_tensor(lengths, device=device)
            scales = torch.as_tensor(10000. / totals, dtype=torch.float32, device=device)
            data = torch.as_tensor(matrix.data.astype(np.float32), device=device)
            logged = torch.log1p(data * torch.repeat_interleave(scales, row_lengths))
            csr = torch.sparse_csr_tensor(
                torch.as_tensor(matrix.indptr.astype(np.int64), device=device),
                torch.as_tensor(matrix.indices.astype(np.int64), device=device),
                logged, size=matrix.shape, device=device)
            weighted = torch.sparse.mm(csr, features)
            numerator = weighted[:, :tokens * token_dim].reshape(-1, tokens, token_dim)
            denominator = weighted[:, tokens * token_dim:]
            if not torch.isfinite(denominator).all() or (denominator <= 0).any():
                raise ValueError('nonpositive or nonfinite attention normalizer')
            output = (numerator / denominator.unsqueeze(-1)).reshape(-1, tokens * token_dim).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError('nonfinite normalized expression evidence')
    return np.asarray(output, dtype=np.float32), totals


def weighted_moments_update(state, values, weights):
    """Float64 stable moment merge; held-out rows have exactly zero weight."""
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


def segment_sha(array, start, stop, *, chunk_rows=4096):
    digest = hashlib.sha256()
    for left in range(start, stop, chunk_rows):
        value = np.ascontiguousarray(array[left:min(stop, left + chunk_rows)])
        digest.update(value.tobytes(order='C'))
    return digest.hexdigest()


def _check_npy(path, shape):
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.shape != tuple(shape) or array.dtype != np.float32:
        raise ValueError('evidence cache NPY shape or dtype changed')
    if Path(path).stat().st_size != array.offset + int(np.prod(shape)) * 4:
        raise ValueError('evidence cache NPY byte length changed')


def _read_gene_ids(handle):
    if 'var' not in handle:
        raise ValueError('master needs its canonical var axis')
    group = handle['var']
    key = group.attrs.get('_index', '_index')
    if isinstance(key, bytes):
        key = key.decode()
    node = group[key]
    if not isinstance(node, h5py.Dataset):
        raise ValueError('canonical master gene index must be an explicit dataset')
    return [x.decode() if isinstance(x, bytes) else str(x) for x in node[:]]


def _prepare_evidence_cache(master, gene_vectors, disease_vectors, output, train_weights,
        merge, device, progress, *, execution_binding, canonical_genes, temperature=.1,
        max_rows=4096, max_nnz=8_000_000, checkpoint_seconds=30, metadata_identity=None):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    master = Path(master).resolve()
    if max_rows < 1 or not 1 <= max_nnz <= 8_000_000 or not math.isfinite(checkpoint_seconds) or checkpoint_seconds < 0:
        raise ValueError('positive bounded row/NNZ budgets and nonnegative checkpoint interval required')
    n, g = map(int, merge['shape'])
    canonical_genes = tuple(map(str, canonical_genes))
    if len(canonical_genes) != g or len(set(canonical_genes)) != g:
        raise ValueError('complete canonical gene list must be unique and ordered')
    genes = _features(gene_vectors, 'gene_vectors'); diseases = _features(disease_vectors, 'disease_vectors')
    if len(genes) != g or genes.shape[1] != diseases.shape[1]:
        raise ValueError('E1 vectors must retain every canonical gene and common dimension')
    weights = np.asarray(train_weights, dtype=np.float64)
    if weights.shape != (n,) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-8):
        raise ValueError('train-only weights must be finite nonnegative unit mass over all rows')
    source_identity = file_identity(master)
    tokens, dimension = len(diseases) + 1, genes.shape[1]
    width = tokens * dimension
    identity = {'schema_version': 1, 'execution_binding': execution_binding,
        'master_file_identity': source_identity, 'shape': [n, g], 'tokens': tokens,
        'token_dim': dimension, 'readout_dim': width, 'temperature': temperature,
        'gene_vectors_sha256': array_sha(genes), 'disease_vectors_sha256': array_sha(diseases),
        'training_weights_sha256': array_sha(weights),
        'canonical_gene_order_sha256': hashlib.sha256('\n'.join(canonical_genes).encode()).hexdigest(),
        'canonical_cell_order_sha256': merge.get('cell_order_sha256'),
        'metadata_identity': metadata_identity, 'code_sha256': sha_file(__file__),
        'expected_nnz': int(merge['nnz']), 'expected_raw_count_sum': int(merge['raw_count_sum']),
        'normalization': 'full-gene logCP10K; fixed knowledge cosine attention plus log-expression weighting',
        'no_patient_labels_in_pooling': True, 'train_weights_only_affect_scaler': True}
    identity_path = output / 'evidence_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('evidence cache input/code identity changed')
    durable_json(identity_path, identity)
    binding = digest_json(identity)
    marker = output / 'readouts_manifest.json'
    if marker.exists() and json.loads(marker.read_text()).get('complete'):
        manifest = json.loads(marker.read_text())
        if manifest.get('evidence_identity_sha256') != binding:
            raise ValueError('completed evidence cache belongs to another binding')
        _check_npy(output / 'readouts.npy', (n, width))
        for name, record in manifest['output_files'].items():
            if file_identity(output / name, hash_contents='sha256' in record) != record:
                raise ValueError('completed evidence output changed')
        return manifest
    with h5py.File(master, 'r') as handle:
        if tuple(handle['X'].attrs['shape']) != (n, g) or _read_gene_ids(handle) != list(canonical_genes):
            raise ValueError('master count/gene axis differs from complete canonical gene order')
    progress_path = output / 'readouts_progress.json'
    checkpoint = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    start = checkpoint.get('processed_cells', 0)
    if not isinstance(start, int) or not 0 <= start <= n:
        raise ValueError('invalid committed evidence row count')
    if checkpoint and checkpoint.get('evidence_identity_sha256') != binding:
        raise ValueError('evidence resume binding changed')
    partial, final = output / 'readouts.npy.partial', output / 'readouts.npy'
    path = final if final.exists() else partial
    if start and not path.exists():
        raise ValueError('committed evidence NPY is missing')
    if path.exists():
        _check_npy(path, (n, width))
    array = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+', dtype=np.float32, shape=(n, width))
    spans, cursor = checkpoint.get('committed_spans', []), 0
    for span in spans:
        if span['start'] != cursor or not cursor < span['stop'] <= start or segment_sha(array, cursor, span['stop']) != span['sha256']:
            raise ValueError('committed evidence prefix checksum/ledger mismatch')
        cursor = span['stop']
    if cursor != start:
        raise ValueError('committed evidence prefix is not completely covered by its ledger')
    moment = checkpoint.get('moments')
    state = None
    if moment is not None:
        mass, mean, m2 = moment['mass'], np.asarray(moment['mean']), np.asarray(moment['m2'])
        if (not np.isclose(mass, weights[:start].sum(), atol=1e-8)
                or mean.shape != (width,) or m2.shape != (width,)
                or not np.isfinite(mean).all() or not np.isfinite(m2).all() or np.any(m2 < 0)):
            raise ValueError('invalid committed train-only evidence moments')
        state = mass, mean, m2
    elif weights[:start].sum() > 0:
        raise ValueError('committed train rows have no saved scaler moments')
    projection, projection_info = build_evidence_projection(genes, diseases, temperature=temperature)
    durable_json(output / 'pooling_definition.json', projection_info)
    projected = torch.as_tensor(projection, dtype=torch.float32, device=device) if torch.device(device).type != 'cpu' else projection
    observed_nnz, observed_sum = int(checkpoint.get('observed_nnz', 0)), int(checkpoint.get('observed_count_sum', 0))
    committed_start, last_save = start, time.monotonic()
    progress('verified_evidence_resume', processed_cells=start, total_cells=n, verified_spans=len(spans))
    try:
        with h5py.File(master, 'r') as handle:
            node = handle['X']
            if node.attrs.get('encoding-type') != 'csr_matrix' or int(node['indptr'][start]) != observed_nnz:
                raise ValueError('raw-count CSR encoding/prefix NNZ differs from checkpoint')
            while start < n:
                stop = min(n, start + max_rows)
                pointers = np.asarray(node['indptr'][start:stop + 1], dtype=np.int64)
                fit = int(np.searchsorted(pointers - pointers[0], max_nnz, side='right') - 1)
                if fit < 1:
                    raise ValueError('one cell exceeds the bounded evidence NNZ budget')
                stop = start + fit; pointers = pointers[:fit + 1]
                left, right = int(pointers[0]), int(pointers[-1])
                counts = sparse.csr_matrix((np.asarray(node['data'][left:right]),
                    np.asarray(node['indices'][left:right], dtype=np.int64), pointers - left), shape=(fit, g))
                values, totals = evidence_readout_block(counts, projected,
                    tokens=tokens, token_dim=dimension, device=device)
                array[start:stop] = values
                state = weighted_moments_update(state, values, weights[start:stop])
                observed_nnz += int(right - left); observed_sum += int(totals.sum())
                start = stop
                if time.monotonic() - last_save >= checkpoint_seconds or start == n:
                    array.flush()
                    with path.open('rb') as stream:
                        os.fsync(stream.fileno())
                    spans.append({'start': committed_start, 'stop': start,
                                  'sha256': segment_sha(array, committed_start, start)})
                    durable_json(progress_path, {'processed_cells': start,
                        'evidence_identity_sha256': binding, 'observed_nnz': observed_nnz,
                        'observed_count_sum': observed_sum, 'committed_spans': spans,
                        'moments': None if state is None else {'mass': state[0], 'mean': state[1].tolist(), 'm2': state[2].tolist()}})
                    progress('full_cell_expression_evidence', processed_cells=start,
                        total_cells=n, observed_nnz=observed_nnz, tokens=tokens, readout_dim=width)
                    committed_start, last_save = start, time.monotonic()
        if observed_nnz != int(merge['nnz']) or observed_sum != int(merge['raw_count_sum']):
            raise ValueError('complete evidence pass differs from original NNZ/raw-count sum')
        if file_identity(master) != source_identity:
            raise ValueError('master changed while constructing evidence')
        if state is None or not np.isclose(state[0], 1, atol=1e-8):
            raise ValueError('complete train-only scaler has incorrect mass')
        mass, mean, m2 = state
        std = np.maximum(np.sqrt(np.maximum(0, m2 / mass)), .001)
        atomic_npy(output / 'train_mean.npy', mean.astype(np.float32))
        atomic_npy(output / 'train_std.npy', std.astype(np.float32))
        durable_json(output / 'standardization.json', {'fitted_split': 'train',
            'validation_or_test_fitted': False, 'weight_sum': mass,
            'method': 'donor/type/region-balanced float64 stable weighted moments',
            'std_floor': .001, 'readout_dim': width, 'clamped_dimensions': int(np.sum(std == .001))})
    finally:
        del array
    if path == partial:
        partial.replace(final); _sync_directory(output)
    manifest = {'complete': True, 'cells': n, 'genes': g, 'diseases': len(diseases),
        'tokens': tokens, 'token_dim': dimension, 'readout_dim': width,
        'all_cells_encoded': True, 'all_genes_retained': True,
        'observed_nnz': observed_nnz, 'observed_count_sum': observed_sum, 'raw_count_passes': 1,
        'execution_binding': execution_binding, 'evidence_identity_sha256': binding,
        'fixed_knowledge_guided_pooling_not_trainable_gene_attention': True,
        'no_patient_labels_in_pooling': True, 'train_weights_only_affect_scaler': True,
        'output_files': {name: file_identity(output / name, hash_contents=name != 'readouts.npy')
            for name in ('readouts.npy', 'train_mean.npy', 'train_std.npy', 'standardization.json', 'pooling_definition.json')},
        'committed_span_checksums': str(progress_path)}
    durable_json(marker, manifest)
    progress('expression_evidence_complete', processed_cells=n, total_cells=n,
             tokens=tokens, readout_dim=width)
    return manifest


def prepare_evidence_cache(master, gene_vectors, disease_vectors, output, train_weights,
        merge, device, progress, *, execution_binding, canonical_genes, temperature=.1,
        max_rows=4096, max_nnz=8_000_000, checkpoint_seconds=30, metadata_identity=None):
    """One full count pass; locked, fsynced prefix checkpoints allow exact resume."""
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    with (output / 'evidence_cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _prepare_evidence_cache(master, gene_vectors, disease_vectors, output,
            train_weights, merge, device, progress, execution_binding=execution_binding,
            canonical_genes=canonical_genes, temperature=temperature, max_rows=max_rows,
            max_nnz=max_nnz, checkpoint_seconds=checkpoint_seconds, metadata_identity=metadata_identity)
