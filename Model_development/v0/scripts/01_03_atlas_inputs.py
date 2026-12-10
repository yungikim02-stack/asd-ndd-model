#!/usr/bin/env python3
"""Original public RNA -> HJL-QC captures -> v0 task inputs.

Targets are explicitly configured; clinical diagnoses are never inferred from
KO/time/treatment. Source files are immutable. All expression reads are sparse
and bounded, and every supplied feature survives as a canonical gene or an
explicit unresolved feature. Cached results require matching scientific inputs.
"""
from __future__ import annotations

import argparse
import bz2
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata._io.specs import write_elem

HERE = Path(__file__).resolve().parents[1]
DATA_SCRIPTS = HERE.parents[1] / 'Data/scripts'
sys.path.insert(0, str(DATA_SCRIPTS))
from common_qc import QCConfig, run_common_qc
from gene_harmonization import load_reference_maps, harmonize_counts
from source_readers import (read_10x_h5, read_mtx_directory, read_h5ad_rows,
                            validate_count_values)
from prepare_non_geo_sources import convert_column_sorted_mtx
from merge_shards import _iter_csr_row_chunks

UNKNOWN = 'Unknown'
SOURCE_DIRS = {
    'notaras': 'notaras2022_scz_organoids_GSE184878',
    'nrxn1': 'sebastian2023_nrxn1_scz_organoids_GSE228315',
    'ndd': 'wang2025_ndd_organoid_atlas',
    'jerber': 'jerber2021_neuronal_differentiation',
    'ko': 'duan2026_neuronal_KO_GSE312445',
}
NDD_LABELS = {'Healthy': 'Healthy', 'Epilepsy': 'Epilepsy',
              'Microcephaly': 'Microcephaly', 'Polymicrogyria': 'Polymicrogyria',
              'Mental_Retardation': 'Intellectual_disability'}
MARKERS = {
    'Neuron': ['RBFOX3', 'SNAP25', 'SYT1', 'STMN2', 'TUBB3'],
    'Neural_progenitor': ['SOX2', 'PAX6', 'NES', 'HES1', 'HES5'],
    'Astroglia': ['GFAP', 'AQP4', 'SLC1A3', 'ALDH1L1'],
    'Oligodendroglial_lineage': ['OLIG1', 'OLIG2', 'SOX10', 'PDGFRA', 'CSPG4', 'MBP', 'MOG'],
}
MARKER_POLICY = {'name': 'approved_broad_RNA_markers_v1', 'markers': MARKERS,
                 'minimum_detected_marker_genes': 2, 'minimum_marker_UMI': 3,
                 'subtype_GABA': ['GAD1', 'GAD2'],
                 'subtype_Glut': ['SLC17A6', 'SLC17A7'],
                 'subtype_minimum_UMI': 2,
                 'uncertain_or_conflicting': UNKNOWN,
                 'provenance': 'fixed RNA marker strata, not author annotations or validated cell-type predictions'}


def _jsonable(value):
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    return value


def _dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name + '.', suffix='.tmp', delete=False) as f:
        json.dump(_jsonable(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno()); tmp = f.name
    os.replace(tmp, path)


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
    return h.hexdigest()


def order_sha(values):
    return hashlib.sha256('\n'.join(map(str, values)).encode()).hexdigest()


def _identity(path):
    s = Path(path).stat()
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns, 'inode': s.st_ino}


def _read_table(path, **kwargs):
    return pd.read_csv(path, sep=',' if '.csv' in Path(path).suffixes else '\t',
                       dtype=str, keep_default_na=False, **kwargs)


def _kind(config):
    key = str(config.get('key', '')).lower()
    if key in SOURCE_DIRS: return key
    text = str(config.get('id', '')) + ' ' + str(config.get('source_root', ''))
    for name, directory in SOURCE_DIRS.items():
        if directory in text: return name
    raise ValueError('unknown atlas dataset key/source_root')


def _strings(values):
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]


def _jerber_gene_frame(root, day=11):
    table = _read_table(root / 'metadata' / f'day{day}.raw_var.tsv.gz')
    index = table['index'].astype(str)
    columns = [c for c in table if c.startswith('gene_ids-')]
    if not columns:
        if day == 11: raise ValueError('Jerber day11 lacks the verified ENSG crosswalk')
        reference = _read_table(root / 'metadata/day11.raw_var.tsv.gz')
        if not index.equals(reference['index'].astype(str)) or not index.is_unique:
            raise ValueError('Jerber gene axes differ; cross-day ENSG transfer is unsafe')
        original = _jerber_gene_frame(root, 11)
        return original.copy()
    candidates = table[columns].replace('', None)
    first = candidates.bfill(axis=1).iloc[:, 0]
    agrees = candidates.eq(first, axis=0) | candidates.isna()
    if first.isna().any() or not agrees.all(axis=1).all():
        raise ValueError('Jerber per-sample gene IDs are absent/conflicting')
    return pd.DataFrame({'gene_symbol': index.to_numpy()},
                        index=pd.Index(first.astype(str), name='source_gene_id'))


@lru_cache(maxsize=16)
def _raw_gene_frame_cached(kind, root_text):
    root = Path(root_text)
    if kind == 'notaras':
        table = _read_table(root / 'metadata/gene_id_to_symbol_from_GSM7118654.tsv')
        frame = pd.DataFrame({'gene_symbol': table.gene_symbol.to_numpy()},
                             index=pd.Index(table.gene_id, name='source_gene_id'))
        summary = root / 'metadata/source_validation_summary.json'
        if summary.exists():
            expected = json.loads(summary.read_text()).get('files', [{}])[0].get('feature_axis_sha256')
            if expected and order_sha(frame.index) != expected:
                raise ValueError('Notaras gene crosswalk does not match the source feature axis')
        return frame
    if kind == 'nrxn1':
        files = sorted((root / 'source').glob('*.h5'))
        if not files: raise FileNotFoundError('NRXN1 source H5 files not found')
        with h5py.File(files[0], 'r') as f:
            node = f['matrix/features']; ids = _strings(node['id'][:]); symbols = _strings(node['name'][:])
            types = _strings(node['feature_type'][:]) if 'feature_type' in node else ['Gene Expression'] * len(ids)
        frame = pd.DataFrame({'gene_symbol': symbols, 'feature_type': types},
                             index=pd.Index(ids, name='source_gene_id'))
        return frame.loc[frame.feature_type.eq('Gene Expression')].loc[lambda x: ~x.index.duplicated()].copy()
    if kind == 'ndd':
        table = pd.read_csv(root / 'source/counts_features.tsv.gz', sep='\t', header=None,
                            dtype=str, keep_default_na=False)
        return pd.DataFrame({'gene_symbol': table.iloc[:, 1].to_numpy()},
                            index=pd.Index(table.iloc[:, 0], name='source_gene_id'))
    if kind == 'jerber': return _jerber_gene_frame(root, 11)
    if kind == 'ko':
        with tarfile.open(root / 'source/GSE312445_RAW.tar', 'r:') as archive:
            members = sorted((m for m in archive.getmembers() if m.isfile() and m.name.endswith('_features.tsv.gz')), key=lambda m: m.name)
            if not members: raise ValueError('KO source lacks features')
            with archive.extractfile(members[0]) as binary, gzip.open(binary, 'rt') as f:
                table = pd.read_csv(f, sep='\t', header=None, dtype=str, keep_default_na=False)
        frame = pd.DataFrame({'gene_symbol': table.iloc[:, 1].to_numpy(),
                              'feature_type': table.iloc[:, 2].to_numpy()},
                             index=pd.Index(table.iloc[:, 0], name='source_gene_id'))
        return frame.loc[frame.feature_type.eq('Gene Expression')].copy()
    raise AssertionError(kind)


@lru_cache(maxsize=8)
def _reference(parent_text):
    parent = Path(parent_text); frames = []
    for kind in ['notaras', 'nrxn1', 'ko', 'jerber']:
        root = parent / SOURCE_DIRS[kind]
        if root.is_dir(): frames.append(_raw_gene_frame_cached(kind, str(root)))
    return load_reference_maps(feature_frames=frames)


@lru_cache(maxsize=16)
def _axes(kind, root_text):
    raw = _raw_gene_frame_cached(kind, root_text).copy()
    reference = _reference(str(Path(root_text).parent))
    _, var, mapping = harmonize_counts(sparse.csr_matrix((0, len(raw)), dtype=np.int64),
                                       raw, kind, reference)
    codes, unique = pd.factorize(mapping.canonical_gene_id, sort=False)
    if list(unique) != list(var.index): raise AssertionError('canonical gene ordering mismatch')
    projection = sparse.csr_matrix((np.ones(len(raw), dtype=np.int64),
                  (np.arange(len(raw)), codes)), shape=(len(raw), len(var)))
    return raw, var, mapping, projection


def inspect_gene_universe(dataset_config):
    """Return all canonical genes, with ``symbol/id_mapping_status/mito``.

    This reads source feature annotations only; no RNA values or labels select
    features. The same canonical axis is used during QC and the final H5AD.
    """
    kind = _kind(dataset_config); root = str(Path(dataset_config['source_root']).resolve())
    return _axes(kind, root)[1].copy()


def _globals(config):
    return config.get('globals', config)


def _file_record(path):
    path = Path(path); result = {'path': str(path.resolve()), **_identity(path)}
    receipt_path = path.with_name(path.name + '.receipt.json')
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('status') != 'complete' or receipt.get('file_identity') != _identity(path):
            raise ValueError(f'downloaded source differs from verified receipt: {path}')
        result['sha256'] = receipt['sha256']
    else:
        result['sha256'] = _sha_file(path)
    return result


def _scientific_signature(dataset, config, var):
    root = Path(dataset['source_root']); kind = _kind(dataset)
    paths = sorted(p for p in (root / 'source').iterdir() if p.is_file()
                   and not p.name.endswith(('.json', '.lock', '.partial'))
                   and '.partial.' not in p.name)
    names = {
        'notaras': ['library_clinical_mapping.tsv', 'gene_id_to_symbol_from_GSM7118654.tsv'],
        'nrxn1': ['library_clinical_mapping.tsv'],
        'ndd': [],
        'ko': ['GSE312445_cell_metadata.csv.gz', 'GSE312445_sample_design.tsv'],
        'jerber': [f'day{day}.{axis}.tsv.gz' for day in [11, 30, 52] for axis in ['obs', 'raw_var']],
    }[kind]
    paths.extend(root / 'metadata' / name for name in names)
    policy = QCConfig(**_globals(config).get('qc', {}))
    if asdict(policy) != asdict(QCConfig()):
        raise ValueError('this experiment requires the explicitly authorized unchanged HJL QC policy')
    payload = {'dataset': {k: dataset.get(k) for k in ['id', 'key', 'task', 'class_names',
                    'primary_time_point', 'marker_fallback_authorized', 'target_authorized']},
               'QC': asdict(policy), 'marker_policy': MARKER_POLICY,
               'sources': [_file_record(p) for p in paths],
               'gene_order_sha256': order_sha(var.index),
               'gene_annotations_sha256': hashlib.sha256(var.to_csv(sep='\t').encode()).hexdigest(),
               'implementation_sha256': _sha_file(__file__),
               'common_QC_sha256': _sha_file(DATA_SCRIPTS / 'common_qc.py'),
               'gene_harmonization_sha256': _sha_file(DATA_SCRIPTS / 'gene_harmonization.py')}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return digest, payload, policy


def broad_marker_labels(counts, var):
    """Fixed per-cell broad strata, independent of target/split/other cells."""
    names = var.symbol.astype(str).to_numpy(); stats = {}; gates = {}
    for label, panel in MARKERS.items():
        columns = np.flatnonzero(np.isin(names, panel))
        subset = counts[:, columns]
        umi = np.asarray(subset.sum(axis=1)).ravel()
        detected = np.asarray((subset > 0).sum(axis=1)).ravel()
        stats[label + '_marker_UMI'] = umi
        gates[label] = (umi >= 3) & (detected >= 2)
    def total(panel):
        cols = np.flatnonzero(np.isin(names, panel))
        return np.asarray(counts[:, cols].sum(axis=1)).ravel()
    gaba = total(['GAD1', 'GAD2']); glut = total(['SLC17A6', 'SLC17A7'])
    specific_gaba = (gaba >= 2) & (glut == 0)
    specific_glut = (glut >= 2) & (gaba == 0)
    gates['Neuron'] |= specific_gaba | specific_glut
    n_gates = np.sum(np.stack(list(gates.values())), axis=0)
    result = np.full(counts.shape[0], UNKNOWN, dtype=object)
    for label, gate in gates.items(): result[gate & (n_gates == 1)] = label
    result[(result == 'Neuron') & specific_gaba] = 'GABA_neuron'
    result[(result == 'Neuron') & specific_glut] = 'Glut_neuron'
    result[(gaba >= 2) & (glut >= 2)] = UNKNOWN
    stats.update(cell_type=result, cell_type_source='marker_derived_broad_v1',
                 GAD1_GAD2_UMI=gaba, SLC17A6_SLC17A7_UMI=glut)
    return pd.DataFrame(stats)


def _base_obs(dataset, library, barcodes, identity, kind, target, cell_type,
              type_source, time_point, treatment='', pool=None, **extras):
    count = len(barcodes)
    def values(x):
        if np.isscalar(x) or x is None: return np.repeat('' if x is None else x, count)
        array = np.asarray(x)
        if len(array) != count: raise ValueError('metadata length does not match source barcodes')
        return array
    identity = values(identity).astype(str); label = values(target).astype(str)
    observed_type = values(cell_type).astype(str); timing = values(time_point).astype(str)
    classes = set(dataset['class_names'])
    eligible = np.isin(label, list(classes)) & (identity != '')
    source = values(type_source).astype(str)
    if _kind(dataset) == 'jerber': eligible &= timing == 'D52'
    donor = identity.copy()
    if kind in {'rna_sample_unverified_donor', 'engineered_hESC_background'}: donor[:] = ''
    cell_ids = [f"{dataset['id']}::{library}::{barcode}" for barcode in barcodes]
    data = dict(cell_id=cell_ids, dataset_id=dataset['id'], library_id=str(library),
        identity_id=identity, identity_kind=kind, donor_id=donor,
        split_group_id=values(pool).astype(str) if pool is not None else identity,
        target_label=label, cell_type=observed_type, cell_type_source=source,
        time_point=timing, treatment=values(treatment),
        unit_id=[f'{person}::{name}' for person, name in zip(identity, label)],
        context_id=[f'{typ}|{when}' for typ, when in zip(observed_type, timing)],
        supervision_eligible=eligible,
        contrastive_eligible=eligible & ~np.isin(np.char.lower(observed_type), ['', 'unknown', 'unassigned', 'nan']),
        source_cell_id=list(map(str, barcodes)))
    for key, value in extras.items():
        if key in data: raise ValueError(f'original metadata collides with canonical {key}')
        data[key] = values(value)
    if 'cell_type_original' not in data: data['cell_type_original'] = np.repeat('', count)
    result = pd.DataFrame(data)
    if result.cell_id.duplicated().any(): raise ValueError('duplicate namespaced source cell IDs')
    result.index = pd.Index(result.cell_id, name='cell_index')
    return result


def _map_counts(matrix, axes):
    raw, var, mapping, projection = axes
    matrix = sparse.csr_matrix(matrix)
    if matrix.shape[1] != len(raw): raise ValueError('source expression/feature axis mismatch')
    values = validate_count_values(matrix.data)
    matrix = sparse.csr_matrix((values, matrix.indices.copy(), matrix.indptr.copy()), shape=matrix.shape)
    before = int(values.sum(dtype=np.int64))
    identity_projection = projection.shape[0] == projection.shape[1] and np.array_equal(projection.indices, np.arange(projection.shape[0]))
    result = matrix if identity_projection else (matrix @ projection).tocsr()
    result.sum_duplicates(); result.eliminate_zeros()
    validate_count_values(result.data)
    if before != int(result.data.sum(dtype=np.int64)):
        raise RuntimeError('canonical gene aggregation changed raw count mass')
    return result


def _frame(frame):
    frame = frame.copy()
    for column in frame:
        if frame[column].dtype == object or isinstance(frame[column].dtype, pd.StringDtype):
            nonmissing = frame[column].dropna()
            if not nonmissing.map(lambda x: isinstance(x, str)).all():
                raise TypeError(f'nonscalar object metadata {column}')
            frame[column] = pd.Categorical(frame[column])
    return frame


class _CountWriter:
    def __init__(self, output, obs, var, provenance):
        self.output = Path(output); self.partial = self.output.with_name(self.output.name + '.partial')
        if self.output.exists() or self.partial.exists(): raise FileExistsError('count output/partial already exists')
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if not obs.index.is_unique or not var.index.is_unique: raise ValueError('duplicate count axes')
        self.obs, self.var, self.provenance = obs, var, provenance
        self.handle = h5py.File(self.partial, 'w')
        self.handle.attrs.update({'encoding-type': 'anndata', 'encoding-version': '0.1.0'})
        node = self.handle.create_group('X')
        node.attrs.update({'encoding-type': 'csr_matrix', 'encoding-version': '0.1.0',
                          'shape': np.asarray([len(obs), len(var)], dtype=np.int64)})
        kwargs = dict(maxshape=(None,), compression='gzip', compression_opts=1, shuffle=True)
        self.data = node.create_dataset('data', (0,), chunks=(262144,), dtype=np.int32, **kwargs)
        self.indices = node.create_dataset('indices', (0,), chunks=(262144,), dtype=np.int32, **kwargs)
        self.indptr = node.create_dataset('indptr', (1,), chunks=(65536,), dtype=np.int64, **kwargs)
        self.indptr[0] = 0; self.rows = self.nnz = self.count_sum = 0

    def append(self, block):
        block = sparse.csr_matrix(block); values = validate_count_values(block.data)
        block = sparse.csr_matrix((values, block.indices.copy(), block.indptr.copy()), shape=block.shape)
        block.sum_duplicates(); block.sort_indices(); block.eliminate_zeros()
        validate_count_values(block.data)
        if block.shape[1] != len(self.var) or self.rows + block.shape[0] > len(self.obs):
            raise ValueError('count writer shape mismatch')
        if block.data.size and block.data.max() > np.iinfo(np.int32).max:
            raise OverflowError('individual count exceeds int32')
        end = self.nnz + block.nnz
        self.data.resize((end,)); self.indices.resize((end,))
        self.data[self.nnz:end] = block.data.astype(np.int32)
        self.indices[self.nnz:end] = block.indices.astype(np.int32)
        self.indptr.resize((self.rows + block.shape[0] + 1,))
        # Promote before addition: local SciPy pointers can remain int32 even
        # when the merged matrix crosses 2**31 stored entries.
        self.indptr[self.rows + 1:self.rows + block.shape[0] + 1] = (
            np.asarray(block.indptr[1:], dtype=np.int64) + np.int64(self.nnz))
        self.rows += block.shape[0]; self.nnz = end
        self.count_sum += int(block.data.sum(dtype=np.int64))

    def finish(self):
        if self.rows != len(self.obs): raise ValueError('count writer did not preserve every selected row')
        pointers = np.asarray(self.indptr[:], dtype=np.int64)
        if (len(pointers) != self.rows + 1 or pointers[0] != 0 or
                pointers[-1] != self.nnz or np.any(np.diff(pointers) < 0) or
                len(self.data) != self.nnz or len(self.indices) != self.nnz):
            raise RuntimeError('prepared CSR pointers are invalid or exceed the stored entries')
        write_elem(self.handle, 'obs', _frame(self.obs)); write_elem(self.handle, 'var', _frame(self.var))
        for name in ['layers', 'obsm', 'varm', 'obsp', 'varp']: write_elem(self.handle, name, {})
        write_elem(self.handle, 'uns', {'atlas_preparation': {
            'counts_location': 'X', 'normalization': 'none', 'QC_applied': True,
            'raw_count_sum': str(self.count_sum), 'signature': str(self.provenance)}})
        self.handle.flush(); self.handle.close(); self.handle = None
        import anndata as ad
        check = ad.read_h5ad(self.partial, backed='r')
        try:
            if check.shape != (len(self.obs), len(self.var)) or check.X.dtype != np.dtype('int32'):
                raise RuntimeError('prepared H5AD backed-read check failed')
            if list(check.obs_names) != list(self.obs.index) or list(check.var_names) != list(self.var.index):
                raise RuntimeError('prepared H5AD axes changed on serialization')
        finally: check.file.close()
        os.replace(self.partial, self.output)
        return {'output': str(self.output.resolve()), 'shape': [len(self.obs), len(self.var)],
                'nnz': self.nnz, 'raw_count_sum': str(self.count_sum)}

    def close(self):
        if self.handle is not None: self.handle.close(); self.handle = None


def _archive_interrupted(directory, names):
    directory = Path(directory); present = [directory / name for name in names if (directory / name).exists()]
    if not present: return
    saved = directory / 'interrupted' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    saved.mkdir(parents=True, exist_ok=False)
    for path in present: shutil.move(str(path), str(saved / path.name))


def _cache_report(path, signature):
    path = Path(path)
    if not path.exists(): return None
    report = json.loads(path.read_text())
    if not report.get('complete') or report.get('preparation_signature') != signature: return None
    for key, identity_key in [('output', 'output_identity'), ('metadata_path', 'metadata_identity')]:
        value = Path(report[key])
        if not value.is_file() or _identity(value) != report.get(identity_key): return None
    return report


def _prepare_capture(dataset, config, signature, policy, axes, library, matrix, obs, output, progress):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'capture_manifest.json'; cached = _cache_report(report_path, signature)
    if cached:
        if progress: progress({'stage': 'capture_cached', 'library_id': library, 'QC_pass_cells': cached['shape'][0]})
        return cached
    _archive_interrupted(output, ['counts.h5ad', 'counts.h5ad.partial', 'cell_metadata.tsv.gz',
                                  'all_cell_qc.tsv.gz', 'capture_manifest.json'])
    counts = _map_counts(matrix, axes); var = axes[1]
    if counts.shape[0] != len(obs): raise ValueError('capture source cell metadata is misaligned')
    if _kind(dataset) in {'notaras', 'nrxn1'}:
        if not dataset.get('marker_fallback_authorized'): raise ValueError('RNA marker strata are not authorized')
        annotation = broad_marker_labels(counts, var)
        for column in annotation: obs[column] = annotation[column].to_numpy()
        obs['context_id'] = obs.cell_type.astype(str) + '|' + obs.time_point.astype(str)
        obs['contrastive_eligible'] = obs.supervision_eligible.to_numpy() & obs.cell_type.ne(UNKNOWN).to_numpy()
    if progress: progress({'stage': 'capture_QC', 'library_id': library, 'input_cells': len(obs), 'input_nnz': int(counts.nnz)})
    result = run_common_qc(counts, var.mito.to_numpy(dtype=bool), library_id=library, config=policy)
    all_obs = obs.copy()
    for column in result.cells:
        all_obs[column if column.startswith('qc_') else 'qc_' + column] = result.cells[column].to_numpy()
    all_obs.to_csv(output / 'all_cell_qc.tsv.gz', sep='\t', index=False)
    if result.summary['status'] == 'excluded_scrublet_failure':
        _dump(output / 'capture_error.json', result.summary)
        raise RuntimeError(f"Scrublet failed for {library}: {result.summary['scrublet_error']}")
    selected = all_obs.loc[result.keep].copy()
    writer = _CountWriter(output / 'counts.h5ad', selected, var, signature)
    try:
        block_rows = int(_globals(config).get('chunk_rows', 1024)); nnz_limit = int(_globals(config).get('max_chunk_nnz', 5_000_000))
        kept_counts = counts[result.keep].tocsr()
        for start, stop in _iter_csr_row_chunks(kept_counts.indptr, len(selected), max_rows=block_rows, max_nnz=nnz_limit):
            writer.append(kept_counts[start:stop])
        written = writer.finish()
    finally: writer.close()
    metadata_path = output / 'cell_metadata.tsv.gz'; selected.to_csv(metadata_path, sep='\t', index=False)
    report = {'complete': True, 'library_id': library, 'preparation_signature': signature,
              'QC_summary': result.summary, 'metadata_path': str(metadata_path.resolve()),
              'output_identity': _identity(written['output']), 'metadata_identity': _identity(metadata_path), **written}
    _dump(report_path, report)
    if progress: progress({'stage': 'capture_complete', 'library_id': library, 'QC_pass_cells': len(selected), 'status': result.summary['status']})
    return report


def _cached_capture(prepared, library, signature):
    return _cache_report(Path(prepared) / 'captures' / library / 'capture_manifest.json', signature)


def _csv_counts(path, raw_var, max_nnz=100_000_000):
    matrices = []; ids = []; stored = 0
    with bz2.open(path, 'rt', newline='') as f:
        rows = csv.reader(f); header = next(rows); barcodes = header[1:]
        if not barcodes or len(set(barcodes)) != len(barcodes): raise ValueError('ambiguous CSV barcodes')
        batch = []
        for row in rows:
            if len(row) != len(barcodes) + 1: raise ValueError('CSV expression row width mismatch')
            values = validate_count_values(np.asarray(row[1:], dtype=np.float64)); nonzero = np.flatnonzero(values)
            stored += len(nonzero)
            if stored > max_nnz: raise ValueError('capture CSV exceeds bounded sparse NNZ limit')
            batch.append(sparse.csr_matrix((values[nonzero], nonzero, [0, len(nonzero)]), shape=(1, len(barcodes))))
            ids.append(row[0])
            if len(batch) == 128: matrices.append(sparse.vstack(batch, format='csr')); batch = []
        if batch: matrices.append(sparse.vstack(batch, format='csr'))
    if ids != list(raw_var.index): raise ValueError('CSV gene axis differs from verified gene dictionary')
    return sparse.vstack(matrices, format='csr').T.tocsr(), list(map(str, barcodes))


def _clinical_captures(dataset, config, signature, policy, axes, prepared, progress):
    root = Path(dataset['source_root']); kind = _kind(dataset)
    table = _read_table(root / 'metadata/library_clinical_mapping.tsv')
    reports = []
    for row in table.to_dict('records'):
        library = row['GSM']; cached = _cached_capture(prepared, library, signature)
        if cached: reports.append(cached); continue
        files = sorted((root / 'source').glob(library + ('_*.csv.bz2' if kind == 'notaras' else '_*.h5')))
        if len(files) != 1: raise ValueError(f'exactly one source count file required for {library}')
        if kind == 'notaras':
            matrix, barcodes = _csv_counts(files[0], axes[0])
        else:
            matrix, source_obs, source_var = read_10x_h5(files[0])
            if list(source_var.index) != list(axes[0].index): raise ValueError('NRXN1 capture gene axes differ')
            barcodes = source_obs.index.astype(str).tolist()
        clinical = row['diagnosis'] in {'Control', 'SCZ'}
        obs = _base_obs(dataset, library, barcodes, row['donor_id'],
                'human_donor' if clinical else 'engineered_hESC_background',
                row['diagnosis'] if clinical else UNKNOWN, UNKNOWN, 'pending_marker_annotation',
                row['culture_time'], diagnosis_original=row['diagnosis'],
                material=row['material'], sex=row.get('sex', ''), sample_label=row.get('sample_label', ''))
        reports.append(_prepare_capture(dataset, config, signature, policy, axes, library, matrix, obs,
                                        Path(prepared) / 'captures' / library, progress))
    return reports


@contextmanager
def _safe_tar_capture(root, library, gsm, staging):
    """Materialize exactly one regular MTX triplet, never archive paths."""
    with tempfile.TemporaryDirectory(prefix=f'ko_{library}_', dir=staging) as directory:
        directory = Path(directory)
        with tarfile.open(root / 'source/GSE312445_RAW.tar', 'r:') as archive:
            for suffix, output in [('matrix.mtx.gz', 'matrix.mtx.gz'), ('features.tsv.gz', 'features.tsv.gz'), ('barcodes.tsv.gz', 'barcodes.tsv.gz')]:
                candidates = [m for m in archive.getmembers() if Path(m.name).name.startswith(gsm + '_') and m.name.endswith('_' + suffix)]
                if len(candidates) != 1 or not candidates[0].isfile(): raise ValueError('unsafe/ambiguous KO archive member')
                member = candidates[0]; path = PurePosixPath(member.name)
                if path.is_absolute() or '..' in path.parts: raise ValueError('unsafe KO archive path')
                with archive.extractfile(member) as source, (directory / output).open('xb') as destination:
                    shutil.copyfileobj(source, destination, 4 << 20)
        yield directory


def _ko_captures(dataset, config, signature, policy, axes, prepared, staging, progress):
    root = Path(dataset['source_root']); meta = _read_table(root / 'metadata/GSE312445_cell_metadata.csv.gz')
    design = _read_table(root / 'metadata/GSE312445_sample_design.tsv'); reports = []
    for row in design.to_dict('records'):
        library = row['GSM']; cached = _cached_capture(prepared, library, signature)
        if cached: reports.append(cached); continue
        supplied = meta.loc[meta.Sample_ID.eq(row['Sample_ID'])].copy()
        if supplied.barcode.duplicated().any(): raise ValueError('KO barcode metadata duplicates')
        with _safe_tar_capture(root, row['library'], library, staging) as directory:
            matrix, source_obs, source_var = read_mtx_directory(directory)
        if list(source_var.index) != list(axes[0].index): raise ValueError('KO capture gene axes differ')
        barcodes = source_obs.index.astype(str).tolist(); supplied = supplied.set_index('barcode')
        if set(barcodes) != set(supplied.index): raise ValueError('KO cell metadata does not exactly match matrix')
        supplied = supplied.loc[barcodes]
        if not supplied.time_point.eq(str(row['time_point_hours'])).all(): raise ValueError('KO time metadata mismatch')
        target = 'WT' if row['perturbation_target'] == 'none' else row['perturbation_target'] + '_KO'
        obs = _base_obs(dataset, library, barcodes, supplied.cell_line, 'iPSC_line', target,
                supplied.celltype, 'author_annotation', str(row['time_point_hours']) + 'h', row['treatment'],
                source_sample_id=row['Sample_ID'], original_library=row['library'],
                clinical_diagnosis=UNKNOWN, cell_type_original=supplied.celltype,
                perturbation_target=row['perturbation_target'], source_genotype=row['genotype'])
        reports.append(_prepare_capture(dataset, config, signature, policy, axes, library, matrix, obs,
                                        Path(prepared) / 'captures' / library, progress))
    return reports


def _rows_from_h5(path, matrix_key, rows, config):
    """Load one capture sparsely, while every physical read obeys NNZ limits."""
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) and (np.diff(rows) <= 0).any(): raise ValueError('capture source rows must be increasing and unique')
    settings = _globals(config); max_rows = min(int(settings.get('chunk_rows', 1024)), 8192)
    max_nnz = int(settings.get('max_chunk_nnz', 5_000_000))
    with h5py.File(path, 'r') as f:
        node = f[matrix_key]; shape = tuple(map(int, node.attrs['shape']))
        if not len(rows): return sparse.csr_matrix((0, shape[1]), dtype=np.int64)
        if rows.min() < 0 or rows.max() >= shape[0]: raise ValueError('capture row outside raw matrix')
        if shape[0] <= 1_000_000:
            # These sources have at most 523,094 rows: <=8MB of CSR metadata,
            # avoiding repeated expensive HDF5 fancy selections per capture.
            pointers = np.asarray(node['indptr'][:], dtype=np.int64)
            if len(pointers) != shape[0] + 1 or pointers[0] != 0 or pointers[-1] != len(node['data']):
                raise ValueError('invalid raw CSR pointer accounting')
            lengths = pointers[rows + 1] - pointers[rows]
        else:
            lengths = np.asarray(node['indptr'][rows + 1], dtype=np.int64) - np.asarray(node['indptr'][rows], dtype=np.int64)
    selected_pointer = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    if int(selected_pointer[-1]) > int(settings.get('max_library_nnz', 100_000_000)):
        raise ValueError('one physical capture exceeds bounded in-memory QC NNZ limit')
    chunks = []
    for a, b in _iter_csr_row_chunks(selected_pointer, len(rows), max_rows=max_rows, max_nnz=max_nnz):
        chunks.append(read_h5ad_rows(path, matrix_key, rows[a:b], max_rows=max_rows, max_read_nnz=max_nnz))
    return sparse.vstack(chunks, format='csr')


def _ndd_captures(dataset, config, signature, policy, axes, prepared, staging, progress):
    root = Path(dataset['source_root']); meta = _read_table(root / 'source/meta.tsv')
    with gzip.open(root / 'source/counts_barcodes.tsv.gz', 'rt') as f:
        barcodes = [line.rstrip('\r\n').split('\t')[0] for line in f]
    if meta.Cell.duplicated().any() or len(set(barcodes)) != len(barcodes): raise ValueError('NDD duplicate source cells')
    indexed = meta.set_index('Cell', drop=False)
    if set(indexed.index) != set(barcodes): raise ValueError('NDD metadata/barcode sets differ')
    aligned = indexed.loc[barcodes].reset_index(drop=True)
    raw_path = Path(staging) / 'ndd_original_axes.h5ad'
    raw_report = Path(staging) / 'ndd_original_axes.json'
    reusable = False
    if raw_report.exists() and raw_path.exists():
        previous = json.loads(raw_report.read_text())
        reusable = previous.get('preparation_signature') == signature and previous.get('output_identity') == _identity(raw_path)
    if not reusable:
        _archive_interrupted(staging, [raw_path.name, raw_path.name + '.partial', raw_report.name])
        obs = pd.DataFrame(index=pd.Index(barcodes, name='source_cell_index'))
        def conversion_progress(event):
            if progress: progress({'dataset_id': dataset['id'], 'stage': 'converting_full_MTX', **event})
        converted = convert_column_sorted_mtx(root / 'source/counts_matrix.mtx.gz', obs, axes[0], raw_path,
                        transform='identity', chunk_entries=250_000, progress=conversion_progress)
        _dump(raw_report, {**converted, 'preparation_signature': signature, 'output_identity': _identity(raw_path)})
    reports = []
    for library, subset in aligned.groupby('orig.ident', sort=False):
        library = str(library); cached = _cached_capture(prepared, library, signature)
        if cached: reports.append(cached); continue
        positions = subset.index.to_numpy(dtype=np.int64)
        matrix = _rows_from_h5(raw_path, 'X', positions, config)
        originals = subset.pathDx.astype(str)
        if not originals.isin(NDD_LABELS).all(): raise ValueError('unrecognized NDD source diagnosis')
        obs = _base_obs(dataset, library, subset.Cell.astype(str), subset['orig.ident'],
                'rna_sample_unverified_donor', originals.map(NDD_LABELS), subset.annotated_cell_type,
                'author_annotation', 'DIV52', clinical_diagnosis_original=originals,
                sex=subset.sex, batch=subset.batch, cell_type_original=subset.annotated_cell_type,
                source_orig_ident=subset['orig.ident'], source_brain_region=subset.annotated_region)
        reports.append(_prepare_capture(dataset, config, signature, policy, axes, library, matrix, obs,
                                        Path(prepared) / 'captures' / library, progress))
    return reports


def _h5_index(node):
    if isinstance(node, h5py.Dataset):
        if node.dtype.names:
            key = 'index' if 'index' in node.dtype.names else node.dtype.names[0]
            return _strings(node.fields(key)[:])
        return _strings(node[:])
    key = node.attrs.get('_index', '_index')
    if isinstance(key, bytes): key = key.decode()
    if key not in node and 'index' in node: key = 'index'
    if key not in node: raise ValueError('HDF5 annotation lacks its source index')
    return _strings(node[key][:])


def validate_jerber_raw(handle, *, progress=None, source='', chunk_nnz=1_000_000):
    """Validate *all* raw values, not AnnData.raw naming or a sampled prefix."""
    if 'raw/X' not in handle: raise ValueError('Jerber source lacks explicit raw/X; no normalized-X fallback')
    node = handle['raw/X']; encoding = node.attrs.get('encoding-type', '')
    if isinstance(encoding, bytes): encoding = encoding.decode()
    if encoding != 'csr_matrix': raise ValueError('Jerber raw/X must be CSR for bounded capture reads')
    shape = tuple(map(int, node.attrs['shape']))
    if len(shape) != 2 or not {'data', 'indices', 'indptr'} <= set(node): raise ValueError('incomplete Jerber raw CSR')
    n = len(node['data']); pointer = np.asarray(node['indptr'][:], dtype=np.int64)
    if len(node['indices']) != n or len(pointer) != shape[0] + 1 or pointer[0] != 0 or pointer[-1] != n or (np.diff(pointer) < 0).any():
        raise ValueError('invalid Jerber raw CSR pointers')
    total = 0; max_count = 0; last = 0.
    for start in range(0, n, chunk_nnz):
        stop = min(n, start + chunk_nnz)
        try: values = validate_count_values(node['data'][start:stop])
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'Jerber {source} raw/X is not verified raw integer RNA counts; no inverse normalization or rounding: {exc}') from exc
        indices = np.asarray(node['indices'][start:stop])
        if indices.dtype.kind not in 'iu' or (indices < 0).any() or (indices >= shape[1]).any():
            raise ValueError('invalid Jerber raw gene indices')
        if len(values): max_count = max(max_count, int(values.max()))
        if max_count > np.iinfo(np.int32).max: raise OverflowError('Jerber count exceeds int32')
        total += int(values.sum(dtype=np.int64))
        if progress and (time.monotonic() - last >= 10 or stop == n):
            progress({'stage': 'validating_Jerber_raw_integer_counts', 'source': source,
                      'validated_nnz': stop, 'total_nnz': n})
            last = time.monotonic()
    return {'complete': True, 'shape': list(shape), 'nnz': n,
            'raw_count_sum': str(total), 'maximum_count': max_count,
            'matrix_key': 'raw/X', 'validation': 'all finite, nonnegative, exact integer values; all sparse indices/pointers'}


@contextmanager
def _jerber_h5(root, day, staging, progress=None):
    path = root / 'source' / f'day{day}.h5.zip'
    with zipfile.ZipFile(path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir() and m.filename.endswith('.h5')]
        if len(members) != 1: raise ValueError('one HDF5 member required in Jerber archive')
        member = members[0]; pure = PurePosixPath(member.filename)
        mode = member.external_attr >> 16
        if pure.is_absolute() or '..' in pure.parts or '\\' in member.filename or stat.S_ISLNK(mode):
            raise ValueError('unsafe Jerber ZIP member path/type')
        if shutil.disk_usage(staging).free < member.file_size + (2 << 30):
            raise OSError('insufficient local staging space for one Jerber HDF5 file')
        with tempfile.TemporaryDirectory(prefix=f'jerber_day{day}_', dir=staging) as directory:
            output = Path(directory) / f'day{day}.h5'; copied = 0; last = 0.
            with archive.open(member) as source, output.open('xb') as destination:
                for block in iter(lambda: source.read(4 << 20), b''):
                    destination.write(block); copied += len(block)
                    if progress and time.monotonic() - last >= 10:
                        progress({'stage': 'extracting_Jerber_one_H5', 'day': day,
                                  'copied_bytes': copied, 'total_bytes': member.file_size})
                        last = time.monotonic()
            if copied != member.file_size: raise ValueError('Jerber extracted size mismatch')
            yield output


def _jerber_captures(dataset, config, signature, policy, axes, prepared, staging, progress):
    root = Path(dataset['source_root']); reports = []
    for day in [11, 30, 52]:
        supplied = _read_table(root / 'metadata' / f'day{day}.obs.tsv.gz')
        if supplied['index'].duplicated().any(): raise ValueError('duplicate Jerber source obs index')
        if not supplied.time_point.eq(f'D{day}').all(): raise ValueError('Jerber source day mismatch')
        groups = list(supplied.groupby('sample_id', sort=False))
        caches = {str(library): _cached_capture(prepared, str(library), signature) for library, _ in groups}
        if all(caches.values()): reports.extend(caches[str(library)] for library, _ in groups); continue
        raw_frame = _jerber_gene_frame(root, day)
        if not raw_frame.equals(axes[0]): raise ValueError('Jerber day gene axes/crosswalk differ')
        with _jerber_h5(root, day, staging, progress) as path, h5py.File(path, 'r') as handle:
            source_barcode_order = _h5_index(handle['obs'])
            if source_barcode_order != supplied['index'].tolist(): raise ValueError('Jerber obs export order differs from actual HDF5')
            raw_check = validate_jerber_raw(handle, source=f'day{day}', progress=progress)
            if raw_check['shape'] != [len(supplied), len(axes[0])]: raise ValueError('Jerber raw count axes do not match metadata')
            _dump(Path(prepared) / f'day{day}_raw_integer_validation.json', raw_check)
            for library, subset in groups:
                library = str(library)
                if caches[library]: reports.append(caches[library]); continue
                if subset.pool_id.nunique() != 1: raise ValueError('one physical Jerber sample has conflicting pool IDs')
                matrix = _rows_from_h5(path, 'raw/X', subset.index.to_numpy(dtype=np.int64), config)
                target = subset.treatment.astype(str).to_numpy() if day == 52 else UNKNOWN
                obs = _base_obs(dataset, library, subset['index'], subset.donor_id, 'iPSC_line', target,
                        subset.celltype, 'author_annotation', f'D{day}', subset.treatment,
                        pool=subset.pool_id, pool_id=subset.pool_id, cell_type_original=subset.celltype,
                        clinical_diagnosis=UNKNOWN, original_sample_id=subset.sample_id,
                        original_cluster_id=subset.cluster_id)
                reports.append(_prepare_capture(dataset, config, signature, policy, axes, library, matrix, obs,
                                                Path(prepared) / 'captures' / library, progress))
    return reports


def _finalize_dataset(dataset, config, signature, payload, axes, captures, prepared, progress):
    selected = []
    for capture in captures:
        table = _read_table(capture['metadata_path'])
        for column in ['supervision_eligible', 'contrastive_eligible']:
            table[column] = table[column].map({'True': True, 'False': False, 'true': True, 'false': False})
            if table[column].isna().any(): raise ValueError('ambiguous eligibility boolean in capture metadata')
        for column in table:
            if column.startswith('qc_'):
                values = table[column]
                if values.isin(['True', 'False', 'true', 'false']).all():
                    table[column] = values.map({'True': True, 'False': False, 'true': True, 'false': False})
                elif column != 'qc_fail':
                    converted = pd.to_numeric(values.replace('', np.nan), errors='coerce')
                    if (converted.notna() | values.eq('')).all(): table[column] = converted
        selected.append(table)
    obs = pd.concat(selected, ignore_index=True)
    if not len(obs): raise ValueError('no cells pass the authorized HJL capture QC')
    if obs.cell_id.duplicated().any(): raise ValueError('duplicate source cells across captures')
    obs.index = pd.Index(obs.cell_id, name='cell_index')
    prepared = Path(prepared)
    _archive_interrupted(prepared, ['counts.h5ad', 'counts.h5ad.partial', 'cell_metadata.tsv.gz',
                                    'genes.tsv', 'gene_mapping.tsv.gz', 'dataset_manifest.json'])
    output = prepared / 'counts.h5ad'; writer = _CountWriter(output, obs, axes[1], signature)
    limits = _globals(config); row_limit = min(int(limits.get('chunk_rows', 1024)), 8192)
    nnz_limit = int(limits.get('max_chunk_nnz', 5_000_000)); written_rows = 0; last = 0.
    try:
        for capture in captures:
            path = Path(capture['output'])
            with h5py.File(path, 'r') as source:
                if _strings(source['var'][source['var'].attrs['_index']][:]) != list(axes[1].index):
                    raise ValueError('QC capture canonical gene order differs from declared universe')
                for start, stop in _iter_csr_row_chunks(source['X/indptr'], capture['shape'][0], max_rows=row_limit, max_nnz=nnz_limit):
                    writer.append(read_h5ad_rows(path, 'X', np.arange(start, stop), max_rows=row_limit, max_read_nnz=nnz_limit))
                    written_rows += stop - start
                    if progress and time.monotonic() - last >= 10:
                        progress({'stage': 'merging_QC_captures', 'written_cells': written_rows, 'total_cells': len(obs)})
                        last = time.monotonic()
        saved = writer.finish()
    finally: writer.close()
    metadata = prepared / 'cell_metadata.tsv.gz'; obs.to_csv(metadata, sep='\t', index=False)
    genes = prepared / 'genes.tsv'; axes[1].to_csv(genes, sep='\t', index=True)
    gene_mapping = prepared / 'gene_mapping.tsv.gz'; axes[2].to_csv(gene_mapping, sep='\t', index=False)
    eligible = obs.loc[obs.supervision_eligible]
    report = {**saved, 'schema_version': 1, 'complete': True, 'dataset_id': dataset['id'],
        'key': _kind(dataset), 'task': dataset['task'], 'class_names': dataset['class_names'],
        'preparation_signature': signature, 'scientific_input_record': payload,
        'counts_location': 'X', 'normalization': 'none', 'QC': asdict(QCConfig()),
        'metadata_path': str(metadata.resolve()), 'var_path': str(genes.resolve()),
        'gene_mapping_path': str(gene_mapping.resolve()),
        'gene_order_sha256': order_sha(axes[1].index), 'gene_order_sha': order_sha(axes[1].index),
        'cell_order_sha256': order_sha(obs.cell_id), 'output_identity': _identity(output),
        'metadata_identity': _identity(metadata), 'raw_source_feature_count': len(axes[0]),
        'canonical_feature_count': len(axes[1]), 'original_genes_dropped': 0,
        'source_input_cells': sum(c['QC_summary']['input_cells'] for c in captures),
        'QC_pass_cells': len(obs), 'capture_count': len(captures), 'captures': captures,
        'class_counts_supervised': eligible.target_label.value_counts().to_dict(),
        'supervision_eligible_cells': len(eligible),
        'training_target_support_complete': set(dataset['class_names']).issubset(set(eligible.target_label)),
        'identity_count': int(obs.identity_id.nunique()),
        'supervised_identity_count': int(eligible.identity_id.nunique()),
        'unit_count': int(eligible.unit_id.nunique()),
        'completed_UTC': datetime.now(timezone.utc).isoformat(),
        'cell_type_policy': MARKER_POLICY if _kind(dataset) in {'notaras', 'nrxn1'} else 'original author cell types',
        'source_diagnosis_not_inferred': True}
    _dump(prepared / 'dataset_manifest.json', report)
    return report


def prepare_dataset(dataset_config, global_config, progress=None):
    """Prepare a complete dataset or raise, with resumable per-capture QC.

    This CPU-only routine never starts model training. Classification labels
    require the user's explicit task authorization. All QC failures and raw
    count violations remain visible; failed Scrublet cannot become a singlet.
    """
    dataset = dict(dataset_config); kind = _kind(dataset)
    if not dataset.get('target_authorized', global_config.get('target_authorized', False)):
        raise ValueError('dataset task target has not been explicitly authorized')
    if not dataset.get('class_names') or len(set(dataset['class_names'])) != len(dataset['class_names']):
        raise ValueError('explicit unique task classes required')
    prepared = Path(dataset['prepared_data_dir']); prepared.mkdir(parents=True, exist_ok=True)
    staging = Path(_globals(global_config).get('staging_root', HERE.parents[1] / 'Data/staging/five_atlases_20261129')) / kind
    staging.mkdir(parents=True, exist_ok=True)
    with (prepared / 'preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        axes = _axes(kind, str(Path(dataset['source_root']).resolve()))
        signature, payload, policy = _scientific_signature(dataset, global_config, axes[1])
        existing = _cache_report(prepared / 'dataset_manifest.json', signature)
        if existing:
            if progress: progress({'stage': 'dataset_cached', 'dataset_id': dataset['id'], 'shape': existing['shape']})
            return existing
        def emit(event):
            event = {'dataset_id': dataset['id'], **event, 'updated_UTC': datetime.now(timezone.utc).isoformat()}
            _dump(prepared / 'preparation_status.json', event)
            if progress: progress(event)
        emit({'stage': 'preparing', 'complete': False, 'preparation_signature': signature})
        try:
            if kind in {'notaras', 'nrxn1'}:
                captures = _clinical_captures(dataset, global_config, signature, policy, axes, prepared, emit)
            elif kind == 'ko':
                captures = _ko_captures(dataset, global_config, signature, policy, axes, prepared, staging, emit)
            elif kind == 'ndd':
                captures = _ndd_captures(dataset, global_config, signature, policy, axes, prepared, staging, emit)
            elif kind == 'jerber':
                captures = _jerber_captures(dataset, global_config, signature, policy, axes, prepared, staging, emit)
            else: raise AssertionError(kind)
            report = _finalize_dataset(dataset, global_config, signature, payload, axes, captures, prepared, emit)
            emit({'stage': 'complete', 'complete': True, 'manifest': str(prepared / 'dataset_manifest.json'), 'shape': report['shape']})
            return report
        except BaseException as error:
            emit({'stage': 'failed', 'complete': False, 'error': f'{type(error).__name__}: {error}'})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--inspect-genes', action='store_true')
    args = parser.parse_args(argv); config = json.loads(args.config.read_text())
    matches = [d for d in config['datasets'] if args.dataset in {d['id'], d.get('key')}]
    if len(matches) != 1: parser.error('dataset key/id must select one configured dataset')
    if args.inspect_genes:
        var = inspect_gene_universe(matches[0]); print(json.dumps({'genes': len(var), 'gene_order_sha256': order_sha(var.index)})); return
    report = prepare_dataset(matches[0], config,
                progress=lambda event: print(json.dumps(event, ensure_ascii=False), flush=True))
    print(json.dumps({'complete': report['complete'], 'output': report['output'], 'shape': report['shape']}))


if __name__ == '__main__': main()

