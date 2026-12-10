"""Audit historical SCVI corrected expression and prepare this experiment only.

The historical matrix is already log1p-CP10K.  Its entries are used directly as
nonnegative readout weights; this module never repeats log1p, CP10K, or SCVI.
All source files are opened read-only.  New files stay under model_v3_edit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem

from .utils import bind, digest, identity, read, save, sha


def _emit(progress, stage, **facts):
    if progress is not None:
        progress(stage, **facts)


def normalize_corrected_expression(values):
    """Row-normalize saved log expression directly, without a second log."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError('corrected expression must be a nonempty-width 2D matrix')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('corrected expression must be finite and nonnegative')
    totals = values.sum(axis=1, dtype=np.float64)
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError('every corrected-expression row must have positive finite mass')
    result = np.asarray(values / totals[:, None], dtype=np.float32)
    if not np.allclose(result.sum(1, dtype=np.float64), 1., rtol=0, atol=2e-6):
        raise ValueError('normalized expression rows lost unit mass')
    return result


def build_metadata(obs, split, excluded_donors, class_labels):
    """Preserve source rows/folds and remove only the declared mixed donors."""
    required = ['donor', 'diagnosis', 'dataset', 'cell_type', 'region']
    if any(column not in obs for column in required):
        raise ValueError(f'source obs requires {required}')
    if not obs.index.is_unique or obs[required].isna().any().any():
        raise ValueError('source cell IDs must be unique and required metadata nonmissing')
    if not {'donor', 'split'} <= set(split) or split.donor.duplicated().any():
        raise ValueError('source split requires one unique row per donor')
    original = obs.copy()
    for column in required:
        original[column] = original[column].astype(str)
        if original[column].str.strip().eq('').any():
            raise ValueError(f'empty source metadata: {column}')
    excluded = set(map(str, excluded_donors))
    observed_donors = set(original.donor)
    if not excluded <= observed_donors:
        raise ValueError('a predeclared excluded donor is absent from the source')
    mixed = set(original.groupby('donor', observed=True).diagnosis.nunique().loc[lambda x: x > 1].index)
    if mixed != excluded:
        raise ValueError(f'mixed donors differ from exact predeclared exclusions: {sorted(mixed)}')
    split_map = split.set_index('donor')['split'].astype(str).to_dict()
    if set(split_map) != observed_donors or not set(split_map.values()) <= {'train', 'val', 'test'}:
        raise ValueError('split donors/fold names differ from the source cohort')
    keep = ~original.donor.isin(excluded).to_numpy()
    retained = original.loc[keep]
    if len(set(class_labels)) != len(class_labels) or len(class_labels) < 2:
        raise ValueError('class_labels must be unique ordered class names')
    classes = {label: i for i, label in enumerate(class_labels)}
    if set(retained.diagnosis) != set(classes):
        raise ValueError('retained source diagnoses differ from configured classes')
    view = pd.DataFrame({
        'master_row': np.arange(int(keep.sum()), dtype=np.int64),
        'source_row': np.flatnonzero(keep).astype(np.int64),
        'cell_id': retained.index.astype(str).to_numpy(),
        'donor_id': retained.donor.to_numpy(),
        'dataset': retained.dataset.to_numpy(),
        'broad_cell_type': retained.cell_type.to_numpy(),
        'coarse_region': retained.region.to_numpy(),
        'model_split': retained.donor.map(split_map).to_numpy(),
        'class_index': retained.diagnosis.map(classes).to_numpy(dtype=np.int64),
        'diagnosis': retained.diagnosis.to_numpy(),
        'cell_diagnosis_original': retained.diagnosis.to_numpy(),
        'supervised_eligible': np.ones(int(keep.sum()), dtype=bool),
        'supcon_eligible': (~retained.cell_type.isin(['Unknown', 'NA', 'nan'])
                            & ~retained.region.isin(['Unknown', 'NA', 'nan'])).to_numpy(),
    })
    if view.groupby('donor_id', observed=True).class_index.nunique().gt(1).any():
        raise ValueError('a retained donor has inconsistent clinical labels')
    return view, keep


def validate_reference_metadata(view, reference):
    """Fail on permutations: source_row and actual cell ID both must match."""
    fields = ['source_row', 'cell_id', 'donor_id', 'dataset', 'broad_cell_type',
              'coarse_region', 'model_split', 'class_index', 'diagnosis']
    if len(reference) != len(view) or any(column not in reference for column in fields):
        raise ValueError('reference metadata rows/columns differ')
    mismatches = {}
    for column in fields:
        left = view[column].astype(str).to_numpy()
        right = reference[column].astype(str).to_numpy()
        count = int((left != right).sum())
        mismatches[column] = count
        if count:
            raise ValueError(f'reference metadata row alignment differs: {column}, {count} rows')
    return mismatches


def _historical_alignment(obs, split, obs_path, config_path):
    encoded = pd.read_csv(obs_path, sep='\t')
    config = read(config_path)
    names = config.get('names', {})
    if len(encoded) != len(obs):
        raise ValueError('historical encoded obs row count differs from source h5ad')
    result = {}
    for column in ['cell_type', 'donor', 'diagnosis', 'dataset']:
        if column not in names or column not in encoded:
            raise ValueError(f'historical obs/config lacks category names: {column}')
        codes = encoded[column].to_numpy()
        labels = np.asarray(names[column], dtype=str)
        if not np.array_equal(codes, codes.astype(np.int64)) or (codes < 0).any() or (codes >= len(labels)).any():
            raise ValueError(f'invalid historical category codes: {column}')
        decoded = labels[codes.astype(np.int64)]
        count = int((decoded != obs[column].astype(str).to_numpy()).sum())
        result[column] = count
        if count:
            raise ValueError(f'historical SCVI row metadata differs: {column}, {count} rows')
    fold_map = {'test': 0, 'val': 1, 'train': 2}
    donor_split = split.set_index('donor')['split'].to_dict()
    expected = obs.donor.astype(str).map(donor_split).map(fold_map).to_numpy()
    if 'fold' not in encoded or not np.array_equal(encoded.fold.to_numpy(), expected):
        raise ValueError('historical SCVI row folds differ from original donor split')
    result['fold'] = 0
    return result


def _cell_hash(obs):
    return hashlib.sha256(('\n'.join(obs.index.astype(str)) + '\n').encode()).hexdigest()


def _scvi_checkpoint_record(path, genes):
    """Read the already trusted historical SCVI checkpoint on CPU, never fit."""
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    observed = np.asarray(checkpoint['var_names']).astype(str).tolist()
    if observed != list(genes):
        raise ValueError('SCVI checkpoint var_names order differs from genes.txt')
    registry = checkpoint.get('attr_dict', {}).get('registry_', {})
    if registry.get('model_name') != 'SCVI':
        raise ValueError('historical checkpoint is not SCVI; do not substitute SysVI')
    return {'file': identity(path), 'var_names_count': len(observed),
            'var_names_exactly_equal_genes_txt': True,
            'model_name': registry['model_name'], 'scvi_version': registry.get('scvi_version')}


def _paths(settings):
    required = ['corrected_expr', 'scvi_genes', 'source_h5ad', 'source_split',
                'scvi_metadata', 'historical_obs', 'historical_config', 'canonical_gene_table']
    paths = {key: Path(settings[key]).resolve() for key in required}
    for key in ['reference_metadata', 'source_integration_script']:
        if settings.get(key):
            paths[key] = Path(settings[key]).resolve()
    paths['scvi_checkpoint'] = Path(settings.get('scvi_checkpoint',
        paths['corrected_expr'].parent / 'model/model.pt')).resolve()
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'{key}: {path}')
    return paths


def prepare_data(root, settings, progress=None):
    """Return audited metadata, gene tuple, mmap weights and source evidence."""
    root = Path(root).resolve()
    if root.name != 'model_v3_edit':
        raise ValueError('new data artifacts must stay in the dedicated model_v3_edit directory')
    destination = root / 'assets/prepared'
    destination.mkdir(parents=True, exist_ok=True)
    paths = _paths(settings)
    _emit(progress, 'auditing_scvi_input_headers')
    before = {key: identity(path, contents=False) for key, path in paths.items()}
    genes = tuple(x.strip() for x in paths['scvi_genes'].read_text().splitlines() if x.strip())
    if len(genes) != int(settings.get('expected_gene_count', 3000)) or len(set(genes)) != len(genes):
        raise ValueError('SCVI gene list must contain exactly3000 unique ordered genes')
    with h5py.File(paths['source_h5ad'], 'r') as handle:
        obs = read_elem(handle['obs'])
        var = read_elem(handle['var'])
        shape = tuple(int(x) for x in handle['X'].attrs['shape'])
    if len(obs) != int(settings.get('expected_source_cells', 73340)) or shape != (len(obs), len(var)):
        raise ValueError('original RNA h5ad source shape changed')
    expr = np.load(paths['corrected_expr'], mmap_mode='r', allow_pickle=False)
    if expr.shape != (len(obs), len(genes)) or expr.dtype != np.float32:
        raise ValueError('historical corrected_expr shape/dtype differs from source cell/gene order')
    split = pd.read_csv(paths['source_split'], sep='\t', dtype=str, keep_default_na=False)
    excluded = settings.get('excluded_donors', ['D_EXAMPLE001', 'D_EXAMPLE002', 'D_EXAMPLE003'])
    labels = settings.get('class_labels', ['Control', 'ASD', 'Dup15q'])
    view, keep = build_metadata(obs, split, excluded, labels)
    historical = _historical_alignment(obs, split, paths['historical_obs'], paths['historical_config'])
    reference = None
    if 'reference_metadata' in paths:
        reference = validate_reference_metadata(view, pd.read_csv(paths['reference_metadata'], sep='\t', keep_default_na=False))
    canonical = pd.read_csv(paths['canonical_gene_table'], sep='\t', usecols=['gene_id'], keep_default_na=False)
    if canonical.gene_id.duplicated().any() or not var.index.is_unique:
        raise ValueError('canonical/raw gene IDs are not unique')
    canonical_lookup = {str(g): i for i, g in enumerate(canonical.gene_id)}
    raw_lookup = {str(g): i for i, g in enumerate(var.index)}
    if not set(genes) <= set(canonical_lookup) or not set(genes) <= set(raw_lookup):
        raise ValueError('a SCVI gene cannot be exactly mapped to raw and canonical stable IDs')
    canonical_positions = np.asarray([canonical_lookup[g] for g in genes], dtype=np.int64)
    raw_positions = np.asarray([raw_lookup[g] for g in genes], dtype=np.int64)
    metadata = read(paths['scvi_metadata'])
    if metadata.get('method') != 'scvi' or metadata.get('n_latent') != 30:
        raise ValueError('historical integration metadata must identify SCVI, not SysVI')
    checkpoint_record = _scvi_checkpoint_record(paths['scvi_checkpoint'], genes)
    _emit(progress, 'hashing_scvi_corrected_expression', source=str(paths['corrected_expr']))
    source_files = {}
    for key, path in paths.items():
        _emit(progress, 'hashing_scvi_source_file', source_key=key,
              source=str(path), bytes=before[key]['bytes'])
        source_files[key] = identity(path, contents=(key != 'source_h5ad'))
    source_record = {
        'integration_method': 'SCVI', 'source_files': source_files,
        'source_RNA_shape': list(shape), 'corrected_expression_shape': list(expr.shape),
        'corrected_expression_dtype': str(expr.dtype), 'scvi_metadata': metadata,
        'SCVI_checkpoint_gene_order_proof': checkpoint_record,
        'source_cell_ids_sha256': _cell_hash(obs),
        'ordered_scvi_genes_sha256': hashlib.sha256(('\n'.join(genes) + '\n').encode()).hexdigest(),
        'source_rows': len(obs), 'source_donors': int(obs.donor.nunique()),
        'retained_rows': len(view), 'retained_donors': int(view.donor_id.nunique()),
        'excluded_donors': list(excluded), 'excluded_cells': int((~keep).sum()),
        'original_split_counts': {str(k): int(v) for k, v in split['split'].value_counts().items()},
        'retained_split_counts': {str(k): int(v) for k, v in view.drop_duplicates('donor_id').model_split.value_counts().items()},
        'retained_cell_split_counts': {str(k): int(v) for k, v in view.model_split.value_counts().items()},
        'retained_class_counts': {str(k): int(v) for k, v in view.diagnosis.value_counts().items()},
        'historical_encoded_obs_mismatches': historical,
        'reference_v4_metadata_mismatches': reference,
        'row_order_policy': 'SCVI integration reads source h5ad without row reordering; historical five-category metadata and original folds agree in every row. Retained source_row is preserved.',
        'row_order_limitation': 'corrected_expr.npy has no independent cell-ID sidecar. Metadata matching cannot independently exclude a permutation within otherwise identical donor/type/diagnosis/dataset/fold strata. The exact generating code and checkpoint gene order are independently recorded.',
        'gene_column_order_proof': 'integration script reads model/v0/inputs/genes.txt, applies a[:,GENES], calls SCVI normalized expression and saves the returned column order. Saved SCVI checkpoint var_names exactly equal that list.',
        'normalization': 'Use saved log1p-CP10K values DIRECTLY: W=corrected_expr/corrected_expr.sum(axis=1). No second log1p, no repeat CP10K and no latent fusion.',
        'upstream_fit_scope': 'Historical SCVI was configured on all96-donor AnnData before downstream donor evaluation; no donor-heldout SCVI refit. Transductive upstream integration.',
        'scVI_latent_used': False, 'SysVI_used': False,
        'preexisting_SysVI_cache_reusable': False,
        'cache_reuse_reason': 'SysVI/RNA full-gene readouts use different input features and normalization. Only verified metadata/splits and external gene text/graph sources may be reused; corrected-expression readouts and train standardizers must be new.',
        'implementation_sha256': sha(__file__),
    }
    for key, path in paths.items():
        if identity(path, contents=False) != before[key]:
            raise ValueError(f'source changed during audit: {key}')
    binding = {'schema_version': 1, 'source_record': source_record, 'class_labels': list(labels)}
    binding_hash = digest(binding)
    manifest_path = destination / 'data_manifest.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest.get('complete') is not True or manifest.get('binding_sha256') != binding_hash:
            raise ValueError('prepared cache belongs to different source data/code; do not overwrite it')
        for name, evidence in manifest['outputs'].items():
            if identity(destination / name) != evidence:
                raise ValueError(f'prepared data artifact changed: {name}')
        weights = np.load(destination / 'expression_weights.npy', mmap_mode='r', allow_pickle=False)
        if weights.shape != (len(view), len(genes)) or weights.dtype != np.float32:
            raise ValueError('prepared expression weight shape/dtype changed')
        _emit(progress, 'scvi_data_cache_verified', retained_cells=len(view), genes=len(genes))
    else:
        bind(destination / 'data_identity.json', binding)
        temporary = destination / 'expression_weights.npy.partial'
        weights = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(view), len(genes)))
        output_row = 0
        chunk = int(settings.get('data_chunk_rows', 2048))
        if chunk < 1:
            raise ValueError('data_chunk_rows must be positive')
        for start in range(0, len(obs), chunk):
            stop = min(len(obs), start + chunk)
            # Validate even excluded rows so the source file is audited in full.
            normalized = normalize_corrected_expression(np.asarray(expr[start:stop]))
            retained = normalized[keep[start:stop]]
            weights[output_row:output_row + len(retained)] = retained
            output_row += len(retained)
            if start == 0 or stop == len(obs) or start // chunk % 8 == 0:
                _emit(progress, 'preparing_scvi_expression_weights', source_rows=stop,
                      total_source_rows=len(obs), retained_written=output_row)
        if output_row != len(view):
            raise ValueError('retained expression row count differs from audited metadata')
        weights.flush()
        del weights
        temporary.replace(destination / 'expression_weights.npy')
        view.to_csv(destination / 'metadata.tsv', sep='\t', index=False)
        pd.DataFrame({'gene_id': genes, 'scvi_column': np.arange(len(genes)),
                      'source_h5ad_column': raw_positions, 'canonical_gene_row': canonical_positions}).to_csv(
                          destination / 'genes.tsv', sep='\t', index=False)
        if any(identity(path, contents=False) != before[key] for key, path in paths.items()):
            raise ValueError('a source file changed while preparing expression weights')
        manifest = {'complete': True, 'binding_sha256': binding_hash,
                    'source_record': source_record, 'weights_shape': [len(view), len(genes)],
                    'weights_dtype': 'float32', 'class_labels': list(labels),
                    'outputs': {name: identity(destination / name) for name in
                                ['expression_weights.npy', 'metadata.tsv', 'genes.tsv']}}
        save(manifest_path, manifest)
        weights = np.load(destination / 'expression_weights.npy', mmap_mode='r', allow_pickle=False)
    save(root / 'docs/scvi_data_audit.json', {'status': 'verified', **source_record,
                                           'prepared_manifest': str(manifest_path),
                                           'prepared_binding_sha256': binding_hash})
    return {'metadata': view, 'genes': genes, 'weights': weights, 'source_record': source_record,
            'gene_positions': canonical_positions, 'gene_h5ad_positions': raw_positions,
            'prepared_dir': str(destination), 'manifest': manifest}
