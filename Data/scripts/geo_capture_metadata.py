"""Audited GEO capture/annotation joins for GSE281069 and GSE259298.

GSE281069 has one separately generated 10x GEM library per ProcessNumber.
Chip and sequencing-pool IDs group independent libraries and are not capture
IDs. The author's documented extraction swap (raw processes 23 and 24) must be
applied before joining the corrected Seurat annotations by DNA barcode.

GSE259298 does not expose original Parse well assignments per cell; donor
SampleID and CellBender's numeric barcode index cannot recover that identity.
"""
from functools import lru_cache
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = Path('/inputs/collaborator-rna/data/raw/geo')
HD_METADATA = RAW / 'GSE281069/GSE281069_seurat_metadata.csv.gz'
HD_AUTHOR_COMMIT = '08679deb66072dbed42d4a7032462cbfaa04af79'
HD_METHODS = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11492505/'
HD_SWAP_SOURCE = f'https://github.com/Anna-Williams/ANC_supplementary_repo/blob/{HD_AUTHOR_COMMIT}/10.1_swap_23_24.Rmd'
CORRECTED_PROCESS = {23: 24, 24: 23}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''): value.update(block)
    return value.hexdigest()


def raw_process_number(library):
    if library.get('source_id') != 'GSE281069': raise ValueError('not a GSE281069 library')
    gsm = str(library.get('GSM', ''))
    if not re.fullmatch(r'GSM[0-9]+', gsm) or str(library.get('library_id')) != gsm:
        raise ValueError('physical capture must match one verified GEO sample matrix')
    matches = re.findall(r'_HD_([0-9]+)_', str(library.get('matrix_name', '')))
    if len(matches) != 1: raise ValueError('GSE281069 filename lacks one unambiguous original ProcessNumber')
    return int(matches[0])


@lru_cache(maxsize=2)
def _metadata_table(path, size_bytes, mtime_ns):
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {'Barcode', 'ProcessNumber', 'X10X_chip', 'donor_id', 'donor_status', 'Tissue'}
    if not required <= set(table): raise ValueError(f'author metadata lacks {sorted(required - set(table))}')
    table = table.copy()
    table['_dna_barcode'] = table.Barcode.str.extract(r':([ACGT]{16})x$', expand=False)
    if table._dna_barcode.isna().any(): raise ValueError('unknown author DNA barcode format')
    table['_corrected_process'] = pd.to_numeric(table.ProcessNumber, errors='raise').astype(np.int64)
    if table.groupby('_corrected_process', observed=True).X10X_chip.nunique().gt(1).any():
        raise ValueError('one ProcessNumber maps to more than one chip')
    for name in ['donor_id', 'donor_status', 'Tissue']:
        if table.groupby('_corrected_process', observed=True)[name].nunique().gt(1).any():
            raise ValueError(f'one corrected ProcessNumber has conflicting {name}')
    if table.duplicated(['_corrected_process', '_dna_barcode']).any():
        raise ValueError('author metadata duplicates a cell within one capture')
    return table, sha256(path)


def load_author_metadata(path=HD_METADATA):
    path = Path(path).resolve(); stat = path.stat()
    return _metadata_table(str(path), stat.st_size, stat.st_mtime_ns)


def attach_gse281069_metadata(library, raw_obs, *, metadata_path=HD_METADATA):
    """Retain all count rows; attach corrected donor data and available annotation.

    Original called-cell matrices contain cells absent from the final Seurat
    object. Those cells retain known library-level donor/diagnosis/region and an
    empty cell-type annotation; absence from a prior QC object is not a new QC
    filter. Barcode matching occurs only inside the verified physical library.
    """
    original_process = raw_process_number(library)
    corrected = CORRECTED_PROCESS.get(original_process, original_process)
    table, checksum = load_author_metadata(metadata_path)
    unit = table.loc[table._corrected_process.eq(corrected)].copy()
    if unit.empty: raise ValueError(f'no author metadata for corrected process {corrected}')
    raw_ids = pd.Index(raw_obs.index.astype(str))
    dna = raw_ids.str.extract(r'^([ACGT]{16})-1$', expand=False)
    if dna.isna().any() or dna.duplicated().any():
        raise ValueError('expected unique original 10x DNA-1 barcodes in one physical capture')
    unit = unit.set_index('_dna_barcode', drop=False)
    aligned = unit.reindex(dna).copy()
    matched = aligned['_corrected_process'].notna().to_numpy()
    aligned.index = raw_obs.index
    # These fields describe the experimentally verified library, not a guessed
    # cell state. Functional/cell-type annotations are never filled this way.
    constant_fields = ['ProcessNumber', 'X10X_chip', 'donor_id', 'donor_status', 'Tissue',
        'sex', 'age', 'PMI', 'RIN_val', 'pH', 'cause_death', 'CAG_rep_al1', 'CAG_rep_al2']
    for name in constant_fields:
        if name not in unit: continue
        values = unit[name].loc[unit[name].astype(str).str.strip().ne('')].unique()
        if len(values) == 1: aligned.loc[~matched, name] = values[0]
        elif name in {'ProcessNumber', 'X10X_chip', 'donor_id', 'donor_status', 'Tissue'}:
            raise ValueError(f'capture-level {name} is missing or ambiguous')
    for name in aligned:
        if aligned[name].dtype == object: aligned[name] = aligned[name].fillna('')
    for name in raw_obs:
        if name not in aligned: aligned[name] = raw_obs[name].to_numpy()
    aligned['author_annotation_available'] = matched
    aligned['author_original_process_number'] = original_process
    aligned['author_corrected_process_number'] = corrected
    aligned['author_physical_capture_id'] = str(library['GSM'])
    aligned['author_capture_resolution'] = 'separately_loaded_10x_GEM_per_sample_verified_methods'
    aligned['author_extraction_swap_23_24_applied'] = original_process in CORRECTED_PROCESS
    # Preserve a clinical-review note. The source cohort labels this donor Ctrl,
    # while the author's later no-schizophrenia sensitivity code excludes it.
    aligned['source_clinical_annotation_review_required'] = aligned.donor_id.eq('EBBSD031/14')
    aligned['clinical_metadata_review_required'] = aligned.source_clinical_annotation_review_required
    aligned['source_clinical_review_note'] = np.where(aligned.source_clinical_annotation_review_required,
        'author Ctrl; excluded by author no-schizophrenia sensitivity analysis; do not infer healthy clinical control', '')
    aligned.attrs['capture_join_audit'] = {'source_id': 'GSE281069', 'GSM': library['GSM'],
        'original_process': original_process, 'corrected_annotation_process': corrected,
        'raw_count_cells': len(raw_obs), 'matched_author_annotation_cells': int(matched.sum()),
        'unannotated_count_cells_retained': int((~matched).sum()), 'metadata_path': str(Path(metadata_path).resolve()),
        'metadata_sha256': checksum, 'capture_method_source': HD_METHODS,
        'swap_author_source': HD_SWAP_SOURCE if original_process in CORRECTED_PROCESS else None,
        'chip_is_not_a_capture': True, 'sequencing_pool_is_not_a_capture': True,
        'diagnoses_used_for_cell_QC': False}
    return aligned


def override_geo_capture_metadata(sid, raw_obs, study, library):
    """Optional strict capture override for the owner's standardize_obs adapter.

    Return unprefixed capture values and resolution arrays in original row order,
    or None for unrelated studies. No count matrix or QC module is touched.
    """
    if sid == 'GSE259298':
        return {'capture_id': np.full(len(raw_obs), '', dtype=object),
            'library_resolution': np.full(len(raw_obs), 'Parse_pooled_original_well_unrecoverable', dtype=object)}
    if sid != 'GSE281069': return None
    raw_process_number(library)
    required = {'author_physical_capture_id', 'author_capture_resolution'}
    if not required <= set(raw_obs): raise ValueError('attach audited GSE281069 metadata before capture standardization')
    values = raw_obs.author_physical_capture_id.astype(str).to_numpy()
    if not np.all(values == library['GSM']): raise ValueError('metadata physical capture does not match original GEO matrix')
    return {'capture_id': values, 'library_resolution': raw_obs.author_capture_resolution.astype(str).to_numpy()}


def enrich_geo_obs(result, raw_obs, library, study):
    """Preserve physical-capture and clinical-review provenance after standardization."""
    if library.get('source_id') != 'GSE281069': return result
    if len(result) != len(raw_obs) or not np.array_equal(result.source_cell_id.astype(str), raw_obs.index.astype(str)):
        raise ValueError('standardized metadata changed original count row order')
    override = override_geo_capture_metadata('GSE281069', raw_obs, study, library)
    result = result.copy()
    result['library_id'] = ['GSE281069::' + value for value in override['capture_id']]
    result['library_resolution'] = override['library_resolution']
    for name in ['author_annotation_available', 'author_original_process_number',
            'author_corrected_process_number', 'author_extraction_swap_23_24_applied',
            'source_clinical_annotation_review_required', 'clinical_metadata_review_required', 'source_clinical_review_note']:
        result[name] = raw_obs[name].to_numpy()
    result['clinical_label_source'] = 'author_corrected_Seurat_metadata_exact_capture_DNA_join'
    result['capture_methods_source'] = HD_METHODS
    result['annotation_source_commit'] = HD_AUTHOR_COMMIT
    result['source_raw_GEO_sample_title'] = ' | '.join(library.get('clinical_metadata', {}).get('title', []))
    result['diagnosis_author_corrected_label'] = raw_obs.donor_status.to_numpy()
    result['source_author_correction'] = np.where(raw_obs.author_extraction_swap_23_24_applied.to_numpy(),
        HD_SWAP_SOURCE, '')
    return result


def gse259298_reference_policy(metadata_path, sample_list_path):
    """Evidence-backed disposition; do not substitute donor for missing wells."""
    table = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    if not {'barcode', 'orig_barcode', 'SampleID', 'Case'} <= set(table):
        raise ValueError('unrecognized GSE259298 snRNA metadata')
    with gzip.open(sample_list_path, 'rt') as stream: lines = [line.strip().split() for line in stream if line.strip()]
    assignments = {row[0]: row[1] for row in lines}
    if set(table.SampleID) != set(assignments): raise ValueError('sample-list does not exactly cover author samples')
    numeric = table.orig_barcode.str.fullmatch(r'[0-9]+')
    if not numeric.all(): raise ValueError('new original barcode information exists; reassess capture restoration')
    return {'source_id': 'GSE259298', 'disposition': 'reference_only', 'cells': len(table),
        'reason': 'cell-level original Parse well unavailable after pooled-well processing and CellBender numeric reindexing',
        'author_donor_samples': int(table.SampleID.nunique()), 'original_well_pairs': assignments,
        'numeric_orig_barcode_cells': int(numeric.sum()),
        'metadata_sha256': sha256(metadata_path), 'sample_list_sha256': sha256(sample_list_path),
        'sample_ID_is_not_substituted_for_capture': True, 'approximate_QC_per_donor_run': False,
        'raw_counts_readable_but_physical_capture_unresolved': True,
        'GEO_source': 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE259298',
        'author_code_source': 'https://github.com/swaruplabUCI/scMultiomics_identifies_shared_and_distinct_pathways_in_PiDandAD/blob/cd2a353ddace6fc256981dc51a2015b6766da628/snRNA/snRNA_clustering.ipynb'}


def _matrix_market_shape(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as stream:
        header = stream.readline().strip().lower()
        if header != '%%matrixmarket matrix coordinate integer general':
            raise ValueError('expected the original integer RNA MatrixMarket source')
        line = stream.readline()
        while line.startswith('%') or not line.strip(): line = stream.readline()
        genes, cells, nnz = map(int, line.split())
    return {'genes': genes, 'cells': cells, 'nnz': nnz}


def source_reference_disposition(library, study, *, reference_root=None):
    """Preserve GSE259298's exact native RNA files and fully account its cells.

    Only known physical-capture failure triggers this policy. Unsupported readers
    are not a reason to exclude other studies. Counts are copied byte-for-byte;
    no expression values, approximate donor-level QC or Scrublet are evaluated.
    """
    if library.get('source_id') != 'GSE259298': return None
    from geo_sources import materialize_resource
    source = Path(study.get('source_folder', RAW / 'GSE259298'))
    metadata = source / 'GSE259298_snRNA_cell_meta.csv.gz'
    sample_list = source / 'GSE259298_snRNA_sample-list.txt.gz'
    proof = gse259298_reference_policy(metadata, sample_list)
    resources = library.get('resources', {})
    if not {'matrix', 'features', 'barcodes'} <= set(resources):
        raise ValueError('must preserve RNA matrix and both exact feature/cell axes')
    files = [Path(materialize_resource(resources[key])).resolve() for key in ['matrix', 'features', 'barcodes']]
    files += [metadata.resolve(), sample_list.resolve()]
    dimensions = _matrix_market_shape(files[0])
    if dimensions['cells'] != proof['cells']:
        raise ValueError('GSE259298 metadata row count differs from original matrix cell axis')
    target = Path(reference_root) if reference_root is not None else ROOT / 'reference/GSE259298'
    target.mkdir(parents=True, exist_ok=True)
    lock = (target / 'preserve.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        manifest_path = target / 'reference_manifest.json'
        records = []
        for original in files:
            stat = original.stat(); checksum = sha256(original); destination = target / 'original' / original.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                temporary = destination.with_name(destination.name + '.partial')
                if temporary.exists(): temporary.unlink()  # under exclusive lock; own incomplete copy only
                with original.open('rb') as src, temporary.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 4 << 20)
                if temporary.stat().st_size != stat.st_size or sha256(temporary) != checksum:
                    raise RuntimeError('native reference copy differs from the original')
                temporary.replace(destination)
            if destination.stat().st_size != stat.st_size or sha256(destination) != checksum:
                raise ValueError('preserved reference file has changed; refusing completion')
            after = original.stat()
            if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                raise RuntimeError('original source changed during reference preservation')
            records.append({'source': str(original), 'preserved_path': str(destination.resolve()),
                'size_bytes': stat.st_size, 'sha256': checksum, 'native_byte_copy_verified': True})
        manifest = {'schema_version': 1, 'complete': True, 'source_id': 'GSE259298',
            'asset_id': library['library_id'], 'disposition': 'reference_only',
            'source_input_rows': dimensions['cells'], 'source_matrix_shape': dimensions,
            'capture_failure_evidence': proof, 'files': records,
            'original_sources_modified': False, 'expression_values_read': False,
            'common_QC_or_doublet_calling_run': False,
            'reentry_requirement': 'recover per-cell original Parse well/combinatorial capture identities or reprocess public raw reads first'}
        temporary = manifest_path.with_name(manifest_path.name + '.partial')
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        os.replace(temporary, manifest_path)
        return {'status': 'excluded_source_scope', 'source_id': 'GSE259298',
            'asset_id': library['library_id'], 'reason': proof['reason'],
            'source_input_rows': dimensions['cells'], 'reference_manifest': str(manifest_path.resolve()),
            'source_exclusion_complete': True, 'source_disposition': 'reference_only',
            'native_source_preservation_complete': True}
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
