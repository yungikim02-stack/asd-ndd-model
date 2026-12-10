"""Preserve GSE222494 separately when actual capture assignment is unresolved.

The provided donor-like orig.ident column merges 30 barcode-suffix groups into
24 groups, while GEO lists27 samples and archived code reads24 objects. No
unverified orig.ident or suffix partition is used for common QC or Scrublet.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil


ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'metadata/GSE222494_capture_identity_audit_20261126.json'


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()


def source_reference_disposition(library,study,*,reference_root=None,audit_path=AUDIT):
    """Return complete exclusion accounting only after native-copy verification."""
    if library.get('source_id')!='GSE222494':return None
    audit_path=Path(audit_path).resolve();audit=json.loads(audit_path.read_text())
    decision=audit.get('decision_recommendation',{})
    if audit.get('source_id')!='GSE222494' or decision.get('disposition')!='reference_only_capture_identity_unresolved':
        raise ValueError('a source-specific strict capture audit is required')
    rows=int(audit['source_cells'])
    if rows<1 or decision.get('cells_in_main')!=0 or decision.get('reference_cells')!=rows:
        raise ValueError('reference source row accounting is incomplete')
    if audit.get('CSV_header_and_metadata_exact_order_match')is not True:
        raise ValueError('native CSV header and metadata must have verified row correspondence')
    from geo_sources import materialize_resource
    original_count=Path(materialize_resource(library['resources']['matrix'])).resolve()
    source_records=audit['source_files']
    if original_count not in {Path(item['path']).resolve()for item in source_records}:
        raise ValueError('capture audit belongs to another native count matrix')
    if not any(Path(item['path']).name=='GSE222494_BrainFRONTAL_metadata.csv.gz'for item in source_records):
        raise ValueError('native cell metadata must be preserved with the counts')
    files=[(Path(item['path']).resolve(),item['sha256'],'original')for item in source_records]
    code=audit['author_code'];archive=Path(code['archive_path']).resolve()
    files.extend([(archive,code['archive_sha256'],'evidence'),(audit_path,sha256(audit_path),'evidence')])
    target=Path(reference_root).resolve()if reference_root is not None else ROOT/'reference/GSE222494'
    target.mkdir(parents=True,exist_ok=True)
    with (target/'preserve.lock').open('a+b')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=[]
        for source,expected,subdir in files:
            stat=source.stat()
            if sha256(source)!=expected:raise ValueError('original source differs from the capture audit')
            destination=target/subdir/source.name;destination.parent.mkdir(exist_ok=True)
            if not destination.exists():
                temporary=destination.with_name(destination.name+'.partial')
                if temporary.exists():temporary.unlink()  # exclusive lock: own incomplete copy
                with source.open('rb')as input_stream,temporary.open('xb')as output_stream:
                    shutil.copyfileobj(input_stream,output_stream,4<<20)
                if temporary.stat().st_size!=stat.st_size or sha256(temporary)!=expected:
                    raise RuntimeError('reference native byte-copy verification failed')
                temporary.replace(destination)
            if destination.stat().st_size!=stat.st_size or sha256(destination)!=expected:
                raise ValueError('preserved reference source changed; refusing completion')
            after=source.stat()
            if (stat.st_size,stat.st_mtime_ns,stat.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):
                raise RuntimeError('source changed during reference preservation')
            records.append({'source':str(source),'preserved_path':str(destination),'size_bytes':stat.st_size,
                'sha256':expected,'native_byte_copy_verified':True})
        manifest={'schema_version':1,'complete':True,'source_id':'GSE222494','asset_id':library['library_id'],
            'disposition':'reference_only','source_input_rows':rows,'capture_failure_evidence':audit,
            'files':records,'original_sources_modified':False,'expression_values_read':False,
            'common_QC_or_doublet_calling_run':False,'reentry_requirement':decision['condition_for_main_promotion']}
        manifest_path=target/'reference_manifest.json';temporary=manifest_path.with_name(manifest_path.name+'.partial')
        temporary.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');os.replace(temporary,manifest_path)
        return {'status':'excluded_source_scope','source_id':'GSE222494','asset_id':library['library_id'],
            'reason':decision['reason'],'source_input_rows':rows,'reference_manifest':str(manifest_path),
            'source_exclusion_complete':True,'source_disposition':'reference_only',
            'native_source_preservation_complete':True}
