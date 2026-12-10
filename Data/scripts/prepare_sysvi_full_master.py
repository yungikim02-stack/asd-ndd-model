#!/usr/bin/env python3
"""Bounded-memory preparation of every cell in the finalized brain master.

No diagnosis, donor, cell type or region is used for model fitting/gene selection.
All-library measured features are required before selecting source-balanced HVGs.
Raw counts are read-only; normalized input and PCA are separate new artifacts.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    p = Path(path).resolve()
    stat = p.stat()
    return {'path': str(p), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def read(path):
    return json.loads(Path(path).read_text())


def bind(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Existing preparation belongs to different inputs/settings: {path}')
    else:
        save(path, value)


def save_or_verify_array(path, values):
    import numpy as np
    path = Path(path)
    if path.exists():
        existing = np.load(path, mmap_mode='r', allow_pickle=False)
        if existing.dtype != values.dtype or not np.array_equal(existing, values):
            raise ValueError(f'Frozen shared row/feature array changed: {path}')
    else:
        np.save(path, values)


def categorical(group):
    import numpy as np
    categories = group['categories'].asstr()[:].tolist()
    codes = np.asarray(group['codes'], dtype=np.int32)
    if (codes < 0).any() or (codes >= len(categories)).any():
        raise ValueError('The technical dataset indicator must be complete for every cell')
    return categories, codes


def csr_rows(handle, start, stop, n_vars):
    import numpy as np
    from scipy import sparse
    pointers = np.asarray(handle['X/indptr'][start:stop + 1], dtype=np.int64)
    first, last = int(pointers[0]), int(pointers[-1])
    values = np.asarray(handle['X/data'][first:last])
    columns = np.asarray(handle['X/indices'][first:last], dtype=np.int64)
    if (values < 0).any() or not np.isfinite(values).all():
        raise ValueError('Source contains invalid raw counts')
    return sparse.csr_matrix((values, columns, pointers - first), shape=(stop - start, n_vars))


def bounded_spans(indptr, start, *, max_rows=1024, max_nnz=5_000_000):
    import numpy as np
    n = len(indptr) - 1
    while start < n:
        limit = min(n, start + max_rows)
        values = np.asarray(indptr[start:limit + 1], dtype=np.int64)
        fit = int(np.searchsorted(values - values[0], max_nnz, side='right')) - 1
        if fit < 1:
            raise ValueError('A source cell exceeds the configured sparse read bound')
        stop = start + fit
        yield start, stop
        start = stop


def normalize_common(counts, common_indices, selected_common_positions=None):
    """CP10K denominator uses the same measured feature set in every library."""
    import numpy as np
    common = counts[:, common_indices].astype(np.float32).tocsr()
    totals = np.asarray(common.sum(axis=1, dtype=np.float64)).ravel()
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError('A cell has no positive counts in the shared measured feature set')
    values = common if selected_common_positions is None else common[:, selected_common_positions].tocsr()
    values = values.multiply((10000. / totals).astype(np.float32)[:, None]).tocsr()
    values.data = np.log1p(values.data)
    return values.toarray().astype(np.float32, copy=False), totals


def representative_rows(codes, blocks, config):
    """Use contiguous, randomly positioned windows across source libraries."""
    import numpy as np
    rng = np.random.default_rng(config['seed'])
    discovery, validation, initial = [], [], []
    windows = config['discovery_windows_per_dataset']
    window_rows = config['discovery_window_rows']
    categories = config['categories']
    for code, category in enumerate(categories):
        rows = np.flatnonzero(codes == code)
        n_val = min(config['validation_max_per_dataset'], max(1, int(len(rows) * config['validation_fraction'])))
        val = np.sort(rng.choice(rows, size=n_val, replace=False))
        validation.extend(val.tolist())
        local = blocks.loc[blocks.dataset.eq(category)]
        if local.empty or int(local.cells.sum()) != len(rows):
            raise ValueError(f'Source block coverage does not match dataset codes: {category}')
        candidates = []
        # Select source blocks proportional to their cell count, independent of labels.
        chosen = rng.choice(len(local), size=windows, replace=True,
                            p=local.cells.to_numpy(dtype=float) / len(rows))
        for j in chosen:
            block = local.iloc[j]
            lower, upper = int(block.start_row_inclusive), int(block.stop_row_exclusive)
            width = min(window_rows, upper - lower)
            start = int(rng.integers(lower, upper - width + 1))
            candidates.extend(range(start, start + width))
        selected = np.setdiff1d(np.unique(candidates), val, assume_unique=True)
        if len(selected) < 10:
            selected = np.setdiff1d(rows, val, assume_unique=True)[:max(10, window_rows)]
        if not len(selected):
            raise ValueError(f'No training cells left in dataset {category}')
        discovery.extend(selected.tolist())
        initial.extend(rng.choice(selected, size=min(10, len(selected)), replace=False).tolist())
    discovery = np.unique(discovery).astype(np.int64)
    validation = np.unique(validation).astype(np.int64)
    initial = np.unique(initial).astype(np.int64)
    if np.intersect1d(discovery, validation).size or np.intersect1d(initial, validation).size:
        raise ValueError('Reference/gene-selection rows overlap internal validation')
    return discovery, validation, initial


def discovery_groups(rows, max_rows):
    """Group adjacent selected source rows; never read a wide fancy-index span."""
    start = 0
    while start < len(rows):
        stop = start + 1
        while stop < len(rows) and stop - start < max_rows and rows[stop] == rows[stop - 1] + 1:
            stop += 1
        yield start, stop, int(rows[start]), int(rows[stop - 1]) + 1
        start = stop


def prepare(config, progress):
    import h5py
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    out, report = Path(config['output']), Path(config['report'])
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    source, metadata = Path(config['source_data']), Path(config['source_metadata'])
    common_path = report / 'shard_common_measured_genes.tsv'
    audit_path = report / 'shard_feature_axis_audit.json'
    if not common_path.exists() or not audit_path.exists() or not read(audit_path).get('complete'):
        raise ValueError('All-library measured-feature audit must finish before preparation')
    source_id, metadata_id = identity(source), identity(metadata)
    settings = config['preparation']
    previous_shared = out / 'preparation_identity.json'
    if previous_shared.exists() and (out / 'discovery_common_log1p.npy').exists():
        earlier = read(previous_shared)
        if (earlier['source'] != source_id or earlier['metadata'] != metadata_id
                or earlier['settings'] != settings or earlier['common_genes_sha256'] != sha(common_path)):
            raise ValueError('The completed shared discovery cannot be reused with different source rows/features')
    protocol = {'source': source_id, 'metadata': metadata_id, 'settings': settings,
                'expected_shape': config['expected_shape'], 'batch_key': config['batch_key'],
                'common_genes_sha256': sha(common_path), 'audit_sha256': sha(audit_path),
                'script_sha256': sha(__file__), 'gene_versions': config['gene_versions'],
                'disease_sources': {key: identity(config['disease_gene_sources'][key])
                                    for key in ['edges', 'nodes']}}
    bind(out / 'paired_preparation_identity.json', protocol)
    manifest_path = out / 'preparation_manifest.json'
    if manifest_path.exists() and read(manifest_path).get('complete'):
        manifest = read(manifest_path)
        for arm in config['gene_versions']:
            ready = read(out / arm / 'preparation_manifest.json')
            for name, record in ready['files'].items():
                if identity(out / arm / name) != record:
                    raise ValueError(f'Prepared input changed: {arm}/{name}')
        return manifest
    with h5py.File(source, 'r') as handle:
        shape = tuple(map(int, handle['X'].attrs['shape']))
        if shape != tuple(config['expected_shape']):
            raise ValueError(f'Unexpected master shape: {shape}')
        categories, codes = categorical(handle['obs/dataset'])
        if len(categories) != config['expected_batches'] or len(codes) != shape[0]:
            raise ValueError('Expected exactly 75 source datasets and all master cells')
        source_genes = handle['var'][handle['var'].attrs['_index']].asstr()[:]
        common_frame = pd.read_csv(common_path, sep='\t')
        # The audited file may be gene IDs alone or IDs with original-axis positions.
        common_ids = common_frame['gene_id'].astype(str).tolist()
        lookup = {gene: i for i, gene in enumerate(source_genes)}
        common_indices = np.array([lookup[gene] for gene in common_ids], dtype=np.int64)
        if len(common_indices) < settings['n_model_genes'] or len(set(common_ids)) != len(common_ids):
            raise ValueError('The all-library measured feature set is invalid/too small')
        order = np.argsort(common_indices)
        common_indices = common_indices[order]
        common_ids = [common_ids[i] for i in order]
        save_or_verify_array(out / 'common_gene_indices.npy', common_indices)
        save_or_verify_array(out / 'batch_codes.npy', codes)
        category_path = out / 'batch_categories.json'
        if category_path.exists() and read(category_path) != categories:
            raise ValueError('Frozen batch category order changed')
        if not category_path.exists():
            save(category_path, categories)
        blocks = pd.read_csv(report / 'metadata_dataset_blocks.tsv', sep='\t')
        discovery, validation, initial = representative_rows(codes, blocks, {**settings, 'categories': categories})
        for name, values in [('discovery_rows.npy', discovery), ('validation_rows.npy', validation), ('init_rows.npy', initial)]:
            save_or_verify_array(out / name, values)
        sample_path = out / 'discovery_common_log1p.npy'
        checkpoint = out / 'discovery_checkpoint.json'
        completed = read(checkpoint)['completed_rows'] if checkpoint.exists() else 0
        sample = np.lib.format.open_memmap(sample_path, mode='r+' if sample_path.exists() else 'w+',
                                         dtype=np.float32, shape=(len(discovery), len(common_indices)))
        if sample.shape != (len(discovery), len(common_indices)) or sample.dtype != np.float32:
            raise ValueError('Shared discovery dimensions/order do not match the current feature protocol')
        progress('selecting_shared_features', cells=len(discovery), common_genes=len(common_indices),
                 completed_rows=completed, all_master_cells_retained=shape[0])
        for begin, end, first, last in discovery_groups(discovery, settings['chunk_rows']):
            if end <= completed:
                continue
            values = csr_rows(handle, first, last, shape[1])
            normalized, _ = normalize_common(values, common_indices)
            sample[begin:end] = normalized
            sample.flush()
            save(checkpoint, {'completed_rows': end, 'total_rows': len(discovery)})
            if end == len(discovery) or end % 10000 < settings['chunk_rows']:
                progress('selecting_shared_features', completed_rows=end, total_rows=len(discovery),
                         common_genes=len(common_indices))
        selected_by_arm, pcas, gene_manifests = {}, {}, {}
        for arm, arm_settings in config['gene_versions'].items():
            folder = out / arm
            folder.mkdir(parents=True, exist_ok=True)
            gene_manifest_path = folder / 'gene_selection_manifest.json'
            if gene_manifest_path.exists() and read(gene_manifest_path).get('complete'):
                gene_manifest = read(gene_manifest_path)
                if sha(folder / 'genes.tsv') != gene_manifest['genes_sha256']:
                    raise ValueError(f'Selected model genes changed: {arm}')
                if sha(folder / 'pca_model.joblib') != gene_manifest['pca_sha256']:
                    raise ValueError(f'Frozen PCA model changed: {arm}')
                selected = np.load(folder / 'selected_common_positions.npy')
                if not np.array_equal(selected, pd.read_csv(folder / 'genes.tsv', sep='\t').common_gene_index):
                    raise ValueError(f'Frozen model feature positions changed: {arm}')
                pca = joblib.load(folder / 'pca_model.joblib')
            else:
                from sklearn.decomposition import PCA
                selection = arm_settings['selection']
                if selection == 'hvg':
                    import anndata as ad
                    import scanpy as sc
                    progress('selecting_highly_variable_genes', version=arm, source_balanced_cells=len(sample))
                    observations = pd.DataFrame({'dataset': pd.Categorical.from_codes(codes[discovery], categories)})
                    data = ad.AnnData(X=sample, obs=observations, var=pd.DataFrame(index=common_ids))
                    with threadpool_limits(limits=settings['threads']):
                        sc.pp.highly_variable_genes(data, flavor='seurat', n_top_genes=settings['n_model_genes'],
                                                   batch_key='dataset', inplace=True, subset=False)
                    selected = np.flatnonzero(data.var.highly_variable.to_numpy())
                    genes = data.var.iloc[selected].copy()
                    genes.index.name = 'gene_id'
                    genes = genes.reset_index()
                    del data
                    method = 'scanpy seurat batch-aware HVG; source-balanced unlabeled discovery cells'
                elif selection == 'external_disease_genes':
                    module = importlib.util.spec_from_file_location('sysvi_disease_selection',
                        Path(__file__).with_name('select_sysvi_disease_genes.py'))
                    selector = importlib.util.module_from_spec(module)
                    module.loader.exec_module(selector)
                    sources = config['disease_gene_sources']
                    selector.select_disease_genes(common_path, sources['edges'], sources['nodes'], report,
                                                  n_genes=settings['n_model_genes'])
                    genes = pd.read_csv(report / 'disease_genes.tsv', sep='\t')
                    position = {gene: i for i, gene in enumerate(common_ids)}
                    selected = np.array(sorted(position[gene] for gene in genes.gene_id), dtype=np.int64)
                    genes = genes.set_index('gene_id').loc[[common_ids[i] for i in selected]].reset_index()
                    method = 'external human-genetics disease association scores; disease-balanced round-robin, no patient RNA/DEG/test labels'
                else:
                    raise ValueError(f'Unknown gene selection: {selection}')
                if len(selected) != settings['n_model_genes'] or len(set(selected)) != len(selected):
                    raise ValueError(f'Expected exactly 3000 distinct measured model genes: {arm}')
                genes['source_gene_index'] = common_indices[selected]
                genes['common_gene_index'] = selected
                genes.to_csv(folder / 'genes.tsv', sep='\t', index=False)
                np.save(folder / 'selected_common_positions.npy', selected)
                reference = np.asarray(sample[:, selected], dtype=np.float32, order='C')
                pca = PCA(n_components=settings['pca_components'], svd_solver='randomized', random_state=settings['seed'])
                progress('fitting_before_PCA', version=arm, reference_cells=len(reference), genes=len(selected))
                with threadpool_limits(limits=settings['threads']):
                    pca.fit(reference)
                joblib.dump(pca, folder / 'pca_model.joblib')
                del reference
                gene_manifest = {'complete': True, 'version': arm, 'method': method,
                    'gene_selection_uses_patient_expression': selection == 'hvg',
                    'gene_selection_uses_external_disease_knowledge': selection == 'external_disease_genes',
                    'individual_patient_diagnoses_or_test_scores_used_for_gene_selection': False,
                    'n_common_measured_genes': len(common_ids), 'n_selected_genes': len(selected),
                    'PCA_reference_cells': len(discovery), 'discovery_design': 'same 75-source balanced random library windows; no individual diagnostic labels',
                    'discovery_rows_sha256': sha(out / 'discovery_rows.npy'),
                    'excluded_validation_cells': True,
                    'genes_sha256': sha(folder / 'genes.tsv'), 'pca_sha256': sha(folder / 'pca_model.joblib'),
                    'pca_fit': 'same source-balanced unlabeled discovery cells; not an independent held-out integration',
                    'pca_explained_variance_ratio': pca.explained_variance_ratio_.astype(float).tolist(),
                    'normalization': 'log1p(10000 * selected_gene_count / sum(all_library_common_measured_gene_counts))'}
                save(gene_manifest_path, gene_manifest)
            selected_by_arm[arm], pcas[arm], gene_manifests[arm] = selected, pca, gene_manifest
        overlap = set(selected_by_arm['hvg3000']) & set(selected_by_arm['disease3000'])
        save(report / 'gene_selection_comparison.json', {'complete': True, 'versions': list(config['gene_versions']),
            'genes_per_version': 3000, 'overlap': len(overlap), 'unique_per_version': 3000 - len(overlap),
            'common_gene_pool': len(common_ids), 'same_normalization_denominator': True,
            'same_cell_order': True, 'same_validation_rows': True, 'same_discovery_PCA_reference': True,
            'gene_tables': {arm: {'path': str(out / arm / 'genes.tsv'), 'sha256': sha(out / arm / 'genes.tsv')}
                            for arm in config['gene_versions']}})
        del sample
        # Prepare the same immutable cell panel before comparisons; this only reads metadata.
        module_path = Path(__file__).with_name('prepare_sysvi_full_metadata.py')
        spec = importlib.util.spec_from_file_location('full_sysvi_panel', module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.prepare_panel(metadata, out, max_cells=settings['evaluation_panel_cells'],
                             seed=settings['seed'], progress=progress)
        cache_checkpoint = out / 'paired_input_checkpoint.json'
        cache_state = read(cache_checkpoint) if cache_checkpoint.exists() else {}
        start = cache_state.get('processed_cells', 0)
        arrays = {}
        for arm in config['gene_versions']:
            arrays[arm] = {}
            for name, dimensions in [('model_input.npy', (shape[0], settings['n_model_genes'])),
                                     ('pca_embeddings.npy', (shape[0], settings['pca_components']))]:
                final, partial = out / arm / name, out / arm / (name + '.partial')
                path = final if final.exists() else partial
                if start and not path.exists():
                    raise ValueError('A resumed preparation has lost its normalized/PCA array')
                arrays[arm][name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                                                            dtype=np.float32, shape=dimensions)
                if arrays[arm][name].shape != dimensions or arrays[arm][name].dtype != np.float32:
                    raise ValueError(f'Frozen input dimensions changed: {arm}/{name}')
        t0, initial_start = time.monotonic(), start
        progress('preparing_all_cells', processed_cells=start, total_cells=shape[0], genes_per_version=3000,
                 versions=list(config['gene_versions']))
        last_report = time.monotonic()
        with threadpool_limits(limits=settings['threads']):
            for first, stop in bounded_spans(handle['X/indptr'], start,
                    max_rows=settings['chunk_rows'], max_nnz=settings['max_chunk_nnz']):
                values = csr_rows(handle, first, stop, shape[1])
                shared_normalized, _ = normalize_common(values, common_indices)
                for arm in config['gene_versions']:
                    normalized = np.asarray(shared_normalized[:, selected_by_arm[arm]], dtype=np.float32, order='C')
                    baseline = pcas[arm].transform(normalized).astype(np.float32, copy=False)
                    if not np.isfinite(normalized).all() or not np.isfinite(baseline).all():
                        raise ValueError('A prepared model/PCA chunk is not finite')
                    arrays[arm]['model_input.npy'][first:stop] = normalized
                    arrays[arm]['pca_embeddings.npy'][first:stop] = baseline
                current = time.monotonic()
                if current - last_report > 10 or stop == shape[0]:
                    for arm_arrays in arrays.values():
                        for array in arm_arrays.values():
                            array.flush()
                    elapsed = current - t0
                    rate = (stop - initial_start) / max(elapsed, .001)
                    cache_state = {'processed_cells': stop, 'total_cells': shape[0],
                                   'cells_per_second_this_attempt': rate,
                                   'remaining_seconds_estimate': (shape[0] - stop) / max(rate, .001)}
                    save(cache_checkpoint, cache_state)
                    progress('preparing_all_cells', **cache_state)
                    last_report = current
        for arm in list(arrays):
            for name in list(arrays[arm]):
                arrays[arm][name].flush()
                del arrays[arm][name]
                partial = out / arm / (name + '.partial')
                if partial.exists():
                    partial.replace(out / arm / name)
        panel_rows = np.load(out / 'panel_rows.npy')
        if source_id != identity(source) or metadata_id != identity(metadata):
            raise ValueError('The original count master or frozen donor metadata changed during preparation')
        files = ['model_input.npy', 'pca_embeddings.npy', 'batch_codes.npy', 'batch_categories.json',
                 'genes.tsv', 'common_gene_indices.npy', 'selected_common_positions.npy',
                 'init_rows.npy', 'validation_rows.npy', 'discovery_rows.npy', 'pca_model.joblib',
                 'panel_rows.npy', 'panel_metadata.tsv', 'pca_panel.npy']
        version_results = {}
        for arm in config['gene_versions']:
            folder = out / arm
            full_before = np.load(folder / 'pca_embeddings.npy', mmap_mode='r')
            np.save(folder / 'pca_panel.npy', np.asarray(full_before[panel_rows], dtype=np.float32))
            for name in ['batch_codes.npy', 'batch_categories.json', 'common_gene_indices.npy', 'init_rows.npy',
                         'validation_rows.npy', 'discovery_rows.npy', 'panel_rows.npy', 'panel_metadata.tsv']:
                shutil.copy2(out / name, folder / name)
            version_results[arm] = {'complete': True, 'version': arm, 'shape': list(shape),
                'model_shape': [shape[0], 3000], 'all_master_cells_retained': True,
                'n_batches': len(categories), 'original_counts_modified': False, 'source_identity': source_id,
                'gene_selection': gene_manifests[arm], 'files': {name: identity(folder / name) for name in files}}
            save(folder / 'preparation_manifest.json', version_results[arm])
        result = {'complete': True, 'shape': list(shape), 'model_shape_per_version': [shape[0], 3000],
            'all_master_cells_retained': True, 'n_batches': len(categories),
            'original_counts_modified': False, 'source_identity': source_id,
            'training_scope': 'all master cells except fixed unlabeled validation rows; validation cells retained in output',
            'transductive': True, 'diagnosis_or_celltype_inputs_to_SysVI': False,
            'versions': {arm: {'manifest': str(out / arm / 'preparation_manifest.json'),
                               'sha256': sha(out / arm / 'preparation_manifest.json')} for arm in config['gene_versions']}}
        save(manifest_path, result)
        progress('preparation_complete', cells=shape[0], model_genes_per_version=3000,
                 versions=list(config['gene_versions']), batches=len(categories))
        return result
