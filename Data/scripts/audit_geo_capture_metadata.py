"""Audit actual GSE281069 barcode joins; preserve unresolved GSE259298 natively.

Reads HDF5 dimensions and barcodes only, never expression values. Originals and
the shared GEO source manifest remain unchanged. Run without a visible GPU.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd

from geo_capture_metadata import (ROOT, attach_gse281069_metadata, raw_process_number,
    source_reference_disposition, load_author_metadata, HD_METHODS, HD_SWAP_SOURCE,
    HD_AUTHOR_COMMIT, sha256)
from geo_sources import materialize_resource


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    manifest = json.loads((ROOT / 'manifests/geo_sources_20261126.json').read_text())
    studies = {study['accession']: study for study in manifest['studies']}
    source = studies['GSE259298']
    if len(source['libraries']) != 1: raise ValueError('expected exactly one combined snRNA asset')
    reference = source_reference_disposition(source['libraries'][0], source)
    write_json(ROOT / 'reports/GSE259298_reference_disposition_20261126.json', reference)
    print(json.dumps(reference), flush=True)
    study = studies['GSE281069']; records = []; preserved_partials = []
    metadata, metadata_sha = load_author_metadata()
    for library in study['libraries']:
        resource = library['resources']['matrix']
        # A previous interrupted metadata inspection can leave an extraction
        # partial. Preserve it rather than overwrite it. The main GEO worker is
        # still on earlier accessions when this standalone audit is launched.
        target = Path(resource['staging_path'])
        partial = target.with_suffix(target.suffix + '.partial')
        if partial.exists() and not target.exists():
            destination = partial.with_name(partial.name + '.interrupted_audit.' + str(time.time_ns()))
            partial.rename(destination); preserved_partials.append(str(destination))
        path = materialize_resource(resource)
        with h5py.File(path, 'r') as handle:
            node = handle['matrix']; identifiers = node['barcodes'][:].astype(str)
            dimensions = list(map(int, node['shape'][:]))
        raw = pd.DataFrame(index=pd.Index(identifiers, name='source_cell_id'))
        joined = attach_gse281069_metadata(library, raw)
        proof = joined.attrs['capture_join_audit']
        corrected = int(joined.author_corrected_process_number.iloc[0])
        metadata_cells = int(metadata._corrected_process.eq(corrected).sum())
        proof.update(matrix_name=library['matrix_name'], matrix_shape=dimensions,
            source_metadata_cells=metadata_cells,
            source_metadata_cells_not_in_original_called_matrix=metadata_cells - proof['matched_author_annotation_cells'],
            donor_ids=sorted(joined.donor_id.unique().tolist()),
            author_clinical_labels=sorted(joined.donor_status.unique().tolist()),
            author_regions=sorted(joined.Tissue.unique().tolist()),
            clinical_review_required_cells=int(joined.clinical_metadata_review_required.sum()))
        records.append(proof)
        print(json.dumps({'GSM': library['GSM'], 'original_process': raw_process_number(library),
            'cells': len(joined), 'matched_annotations': proof['matched_author_annotation_cells']}), flush=True)
    result = {'schema_version': 1, 'complete': True, 'audit_scope': 'capture and metadata only; common QC not run',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'source_id': 'GSE281069',
        'physical_captures': len(records), 'original_called_matrix_cells': sum(r['raw_count_cells'] for r in records),
        'author_Seurat_metadata_cells': len(metadata), 'metadata_sha256': metadata_sha,
        'matched_author_annotation_cells': sum(r['matched_author_annotation_cells'] for r in records),
        'unannotated_original_count_cells_retained': sum(r['unannotated_count_cells_retained'] for r in records),
        'metadata_cells_absent_from_original_called_matrices': sum(r['source_metadata_cells_not_in_original_called_matrix'] for r in records),
        'captures_with_author_extraction_swap': [r for r in records if r['original_process'] in (23, 24)],
        'clinical_review_required_donor': 'EBBSD031/14',
        'clinical_review_reason': 'author Ctrl label conflicts with later author no-schizophrenia exclusion; preserved but not presumed healthy Control',
        'physical_capture_rule': 'one independently loaded sample/GEM per ProcessNumber; 7 chips and sequencing pools are grouping variables',
        'primary_methods': HD_METHODS, 'author_swap_code': HD_SWAP_SOURCE, 'author_commit': HD_AUTHOR_COMMIT,
        'author_clinical_review_code': f'https://github.com/Anna-Williams/ANC_supplementary_repo/blob/{HD_AUTHOR_COMMIT}/repeat_with_no_schizophrenia/01_recompute_subclusterings.Rmd',
        'original_sources_modified': False, 'expression_values_read': False, 'GPU_used': False,
        'interrupted_staging_files_preserved': preserved_partials, 'captures': records}
    write_json(ROOT / 'metadata/GSE281069_capture_join_audit_20261126.json', result)
    write_json(ROOT / 'reports/geo_capture_audit_status_20261126.json', {
        'complete': True, 'GSE259298': reference,
        'GSE281069': {key: value for key, value in result.items() if key != 'captures'}})


if __name__ == '__main__': main()
