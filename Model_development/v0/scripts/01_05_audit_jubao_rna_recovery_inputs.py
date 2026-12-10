#!/usr/bin/env python3
"""Audit public RNA recovery inputs; never download, demultiplex, or train.

Filename-derived capture associations are candidates, not verified physical
identities. In particular, preserve conflicting batch024 experiment aliases,
the021/022 alias, and duplicated GEX attachments under an ATAC-labelled RUN.
This public-input inventory does not inspect credentials or controlled files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

FILE_CAPTURE = re.compile(r'Duan_(\d+)_(\d+)-([016])_GEX_')
EXPERIMENT_POOL = re.compile(r'Library_(\d+)_([016])(?:_GEX)?$')
READ = re.compile(r'_(R[12]|I[12])_\d+\.fastq\.gz$')
BATCH_ALIASES = {'Duan_021': 'Duan_022'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(atlas_root):
    root = Path(atlas_root).resolve()
    paths = {'SRA_XML': root / 'metadata/sra_PRJNA1194194.xml',
             'capture_manifest': root / 'manifests/capture_inputs.json',
             'clinical_table': root / 'metadata/author_donor_clinical_preprint_20250217.tsv'}
    contents = {key: path.read_bytes() for key, path in paths.items()}
    source = json.loads(contents['capture_manifest'])
    captures = source.get('libraries', [])
    ids = [row['library_id'] for row in captures]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('capture manifest must have nonempty unique library IDs')
    index = {}
    members = set()
    for row in captures:
        key = (row['batch'], str(row['pool_id']).split('::pool')[-1], str(row['condition'])[:-1])
        if key in index:
            raise ValueError('duplicate physical batch/pool/time capture')
        index[key] = row['library_id']
        members.update(map(str, row.get('donor_members', [])))
    clinical = {}
    for row in csv.DictReader(contents['clinical_table'].decode().splitlines(), delimiter='\t'):
        donor, diagnosis = row['donor_id'], row['diagnosis']
        if donor in clinical and clinical[donor] != diagnosis:
            raise ValueError('conflicting clinical diagnoses for one donor')
        clinical[donor] = diagnosis
    records = []
    files = {}
    for package in ET.fromstring(contents['SRA_XML']).findall('.//EXPERIMENT_PACKAGE'):
        experiment = package.find('EXPERIMENT')
        if experiment is None:
            raise ValueError('SRA package lacks EXPERIMENT')
        exp_alias = experiment.get('alias', '')
        pool = EXPERIMENT_POOL.search(exp_alias)
        for run in package.findall('.//RUN'):
            selected, candidate_ids, conflicts, batch_aliases = [], set(), set(), set()
            for node in run.findall('.//SRAFile'):
                item = node.attrib
                name = item.get('filename', '')
                if item.get('supertype') != 'Original' or not name.endswith('.fastq.gz') or '_GEX_' not in name:
                    continue
                match = FILE_CAPTURE.search(name)
                if not match:
                    continue
                raw_batch, number, hours = match.groups()
                raw_batch = 'Duan_' + raw_batch
                canonical_batch = BATCH_ALIASES.get(raw_batch, raw_batch)
                key = (canonical_batch, str(int(number)), hours)
                capture = index.get(key)
                if not capture:
                    continue  # raw-only batches outside the frozen60-capture scope
                candidate_ids.add(capture)
                if raw_batch != canonical_batch:
                    batch_aliases.add(f'{raw_batch}->{canonical_batch}')
                if pool and (str(int(pool.group(1))), pool.group(2)) != (str(int(number)), hours):
                    conflicts.add('experiment_pool_or_time_disagrees_with_filename')
                read = READ.search(name)
                md5 = item.get('md5', '')
                size = int(item.get('size', 0))
                if not re.fullmatch(r'[0-9a-fA-F]{32}', md5) or size <= 0 or not read:
                    raise ValueError('original RNA FASTQ requires validMD5, size and read role')
                identity = (name, size, md5.lower())
                record = files.setdefault(identity, {'filename': name, 'bytes': size, 'md5': md5.lower(),
                    'read_role': read.group(1), 'candidate_capture_id': capture, 'source_runs': [], 'source_urls': []})
                if record['candidate_capture_id'] != capture:
                    raise ValueError('one original FASTQ maps to multiple capture candidates')
                if run.get('accession') not in record['source_runs']:
                    record['source_runs'].append(run.get('accession'))
                if item.get('url') and item['url'] not in record['source_urls']:
                    record['source_urls'].append(item['url'])
                selected.append(name)
            if not selected:
                continue
            run_alias = run.get('alias', '')
            if '_ATAC_' in run_alias:
                conflicts.add('RNA_files_attached_to_ATAC_labelled_run')
            if len(candidate_ids) != 1:
                conflicts.add('one_run_has_multiple_candidate_captures')
            records.append({'experiment': experiment.get('accession'), 'experiment_alias': exp_alias,
                'run': run.get('accession'), 'run_alias': run_alias,
                'candidate_capture_ids': sorted(candidate_ids), 'GEX_original_filenames': sorted(selected),
                'batch_aliases': sorted(batch_aliases), 'conflicts': sorted(conflicts),
                'physical_RNA_to_count_capture_verified': False})
    if not records:
        raise ValueError('no in-scope original RNA FASTQ metadata found')
    unique_files = sorted(files.values(), key=lambda row: (row['candidate_capture_id'], row['filename']))
    duplicate_files = [row for row in unique_files if len(row['source_runs']) > 1]
    # Never deduplicate merely by filename or URL: altered content must block.
    signatures = defaultdict(set)
    for row in unique_files:
        signatures[row['filename']].add((row['bytes'], row['md5']))
    if any(len(value) != 1 for value in signatures.values()):
        raise ValueError('same RNA filename has conflicting checksum or size')
    matched = {identifier for row in records for identifier in row['candidate_capture_ids']}
    read_pairs = defaultdict(Counter)
    for row in unique_files:
        if row['read_role'] in {'R1', 'R2'}:
            prefix = re.sub(r'_R[12]_', '_READ_', row['filename'])
            read_pairs[(row['candidate_capture_id'], prefix)][row['read_role']] += 1
    unpaired = [{'candidate_capture_id': key[0], 'filename_pair': key[1], 'roles': dict(value)}
                for key, value in sorted(read_pairs.items()) if value != {'R1': 1, 'R2': 1}]
    blockers = ['authorized_person_level_genotype_reference_not_validated',
                'donor_to_genotype_sample_crosswalk_not_validated',
                'RNA_to_processed_count_capture_identity_not_verified',
                'reconstructed_annotation_policy_not_connected_to_author_only_training_gate']
    if matched != set(ids):
        blockers.append('original_RNA_candidate_capture_coverage_incomplete')
    if unpaired:
        blockers.append('unpaired_RNA_R1_R2_metadata')
    return {'schema_version': 1, 'audit_kind': 'public_local_input_inventory_only',
        'created_UTC': datetime.now(timezone.utc).isoformat(), 'atlas_root': str(root),
        'sources': {key: {'path': str(paths[key]), 'bytes': len(data), 'sha256': sha(data)}
                    for key, data in contents.items()},
        'scope': {'expected_physical_captures': len(ids), 'candidate_capture_coverage': len(matched),
            'missing_candidate_captures': sorted(set(ids) - matched), 'candidate_GEX_runs': len(records),
            'unique_original_GEX_files': len(unique_files), 'unique_original_R1_R2_files':
            sum(row['read_role'] in {'R1','R2'} for row in unique_files),
            'unique_original_GEX_bytes': sum(row['bytes'] for row in unique_files),
            'unique_original_R1_R2_bytes': sum(row['bytes'] for row in unique_files if row['read_role'] in {'R1','R2'}),
            'exact_duplicate_GEX_file_attachments': len(duplicate_files),
            'experiment_filename_conflict_runs': sum('experiment_pool_or_time_disagrees_with_filename' in row['conflicts'] for row in records),
            'batch_alias_candidate_runs': sum(bool(row['batch_aliases']) for row in records)},
        'donor_membership_only': {'distinct_ids': len(members),
            'clinical_counts': dict(Counter(clinical.get(donor, 'Unknown') for donor in sorted(members))),
            'unmatched_ids': sorted(members - set(clinical)), 'per_cell_assignment_included': False},
        'RNA_run_candidates': records, 'unique_original_GEX_files': unique_files,
        'exact_duplicate_file_attachments': duplicate_files, 'unpaired_R1_R2': unpaired,
        'identity_policy': 'All filename/batch reconciliations are candidates. Actual RNA barcode/count evidence is required; metadata conflicts remain visible.',
        'deduplication_policy': 'Identical original filename, byte count andMD5 only; preserve every sourceRUN/URL. Mixed-assayRUN is not an extra RNAcapture.',
        'recovery_execution': {'status': 'blocked', 'blockers': blockers,
            'access_approval_checked': False, 'controlled_files_or_credentials_inspected': False,
            'actual_donor_assignments_created': 0, 'cell_type_annotation_created': False,
            'model_training_launched': False, 'ATAC_input_allowed': False,
            'site_only_SNP_catalog_is_person_reference': False}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    report = audit(args.atlas_root)
    output = args.output.resolve()
    if str(output) in {item['path'] for item in report['sources'].values()}:
        raise ValueError('output must not replace an input source')
    output.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                                         prefix=output.name+'.', suffix='.partial', delete=False) as stream:
            name = stream.name
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(name, output)
    finally:
        if name and Path(name).exists():
            Path(name).unlink()
    print(json.dumps({'report': str(output), 'scope': report['scope'],
                      'recovery_execution': report['recovery_execution']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
