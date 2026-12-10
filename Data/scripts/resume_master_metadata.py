#!/usr/bin/env python3
"""Recover only audited post-merge metadata; never rebuild or alter X."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import h5py
import numpy as np

HERE=Path(__file__).resolve().parents[1]
FLAGS=['donor_id_available','donor_diagnosis_heterogeneous','single_diagnosis_donor_eligible']
PROTECTED=['donor_id','diagnosis','diagnosis_original','label_known','clinical_metadata_review_required']


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
    return digest.hexdigest()


def save(path,value):
    temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def critical_metadata_hashes(handle):
    """Hash coded source metadata, without reading the expression arrays."""
    result={}
    for column in PROTECTED:
        digest=hashlib.sha256();node=handle['obs'][column]
        def visit(obj):
            digest.update(str(obj.dtype).encode());digest.update(str(obj.shape).encode())
            for start in range(0,len(obj),65536):
                values=obj[start:start+65536]
                if h5py.check_string_dtype(obj.dtype) is not None:
                    for value in values:
                        raw=value if isinstance(value,bytes) else str(value).encode()
                        digest.update(len(raw).to_bytes(8,'little'));digest.update(raw)
                else:digest.update(np.asarray(values).tobytes())
        if isinstance(node,h5py.Dataset):visit(node)
        else:
            for name in sorted(node):digest.update(name.encode());visit(node[name])
        result[column]=digest.hexdigest()
    return result


def x_structure(handle):
    group=handle['X']
    return dict(shape=list(map(int,group.attrs['shape'])),
                datasets={name:dict(shape=list(group[name].shape),dtype=str(group[name].dtype),
                         storage_bytes=group[name].id.get_storage_size(),
                         object_address=h5py.h5o.get_info(group[name].id).addr)
                          for name in ['data','indices','indptr']})


def resume(root=HERE):
    from finalize_integration import add_master_donor_flags,verify_backed_fancy_indexing,check_status_gate
    from anndata._io.specs import write_elem
    root=Path(root).resolve();report=root/'reports/postmerge_nullable_bool_recovery_20261129';report.mkdir(exist_ok=True)
    lock=(root/'reports/integration_supervisor_20261126.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    current=root/'reports/integration_manifest.json';state=json.loads(current.read_text())
    if state.get('complete') is True:return state
    if 'unsupported bounded obs encoding for label_known' not in state.get('error',''):
        raise ValueError('This recovery is restricted to the diagnosed nullable-label metadata failure')
    independent=json.loads((report/'independent_matrix_audit.json').read_text())
    if independent.get('passed') is not True:raise ValueError('independent matrix audit has not passed')
    output=Path(state['output']);audit=state['metadata_audit'];directory=root/'metadata'/output.stem
    merge_path=directory/(output.stem+'.merge_manifest.json');merge=json.loads(merge_path.read_text())
    stat=output.stat()
    current_identity=dict(size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino)
    if (Path(independent.get('master','')).resolve()!=output.resolve()
            or independent.get('master_stat_after_read_only_audit')!=current_identity
            or independent.get('master_HDF5_closed') is not True
            or independent.get('merge_manifest_sha256')!=sha(merge_path)):
        raise ValueError('master or merge manifest changed since the independent audit')
    if merge.get('complete') is not True or Path(merge['output']).resolve()!=output.resolve():
        raise ValueError('a complete matching count merger sidecar is required')
    if merge['shape'][0]!=audit['cells'] or merge.get('normalization')!='none' or merge.get('counts_location')!='X':
        raise ValueError('count/audit/raw-count contract mismatch')
    gate=check_status_gate(root)
    if not gate['passed']:raise ValueError('source job completion gate is no longer satisfied')
    record=dict(status='validating_existing_count_master',started_KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                source_originals_modified=False,counts_rewritten=False,QC_changed=False,
                output=str(output),independent_audit_sha256=sha(report/'independent_matrix_audit.json'),
                source_merge_manifest_sha256=sha(merge_path),reader_code_sha256=sha(Path(__file__).with_name('finalize_integration.py')))
    save(report/'recovery_status.json',record);print(record['status'],flush=True)
    with h5py.File(output,'r') as handle:
        before=x_structure(handle);protected=critical_metadata_hashes(handle)
        if before['shape']!=merge['shape'] or before['datasets']['data']['shape']!=[merge['nnz']]:
            raise ValueError('master X structure differs from completed merge')
        if int(handle['X/indptr'][-1])!=merge['nnz']:raise ValueError('CSR tail mismatch')
    fancy=verify_backed_fancy_indexing(output)
    backup=report/'unpublished_failed_donor_flags.h5'
    if backup.exists():raise FileExistsError('an earlier metadata recovery backup already exists')
    with h5py.File(output,'a') as handle,h5py.File(backup,'x') as saved:
        obs=handle['obs'];order=[v.decode() if isinstance(v,bytes) else str(v) for v in obs.attrs['column-order']]
        if set(order)&set(FLAGS) or 'computed_donor_flag_definitions' in handle['uns/integration']:
            raise ValueError('donor flags were already published; refusing to replace them')
        if not set(FLAGS)<=set(obs):raise ValueError('unexpected failed flag state')
        for name in FLAGS:
            handle.copy(obs[name],saved,name=name)
            for start in range(0,merge['shape'][0],65536):
                if not np.array_equal(obs[name][start:start+65536],saved[name][start:start+65536]):
                    raise ValueError('failed flag backup mismatch')
        saved.flush()
        for name in FLAGS:del obs[name]
    record.update(status='writing_audited_donor_flags',protected_source_obs_sha256=protected,
                  before_X_structure=before,failed_flag_backup=str(backup),failed_flag_backup_sha256=sha(backup))
    save(report/'recovery_status.json',record);print(record['status'],flush=True)
    # Explicitly incomplete until every post-merge check below succeeds.
    state.update(status='postmerge_metadata_recovery',complete=False,count_merge_complete=True,merge=merge,
                 metadata_recovery_status=str(report/'recovery_status.json'))
    save(current,state)
    donor_flags=add_master_donor_flags(output,audit)
    with h5py.File(output,'r') as handle:
        if x_structure(handle)!=before or critical_metadata_hashes(handle)!=protected:
            raise ValueError('source count structure or original diagnosis/donor fields changed')
        order=[v.decode() if isinstance(v,bytes) else str(v) for v in handle['obs'].attrs['column-order']]
        if any(order.count(name)!=1 for name in FLAGS):raise ValueError('computed flags are not published exactly once')
    fancy=verify_backed_fancy_indexing(output)
    with h5py.File(output,'a') as handle:
        write_elem(handle['uns/integration'],'master_metadata_audit_sidecar',str((directory/'master_metadata_audit.json').resolve()))
        write_elem(handle['uns/integration'],'completion_manifest_sidecar',str(current.resolve()))
    state.pop('error',None)
    state.update(status='complete',complete=True,count_merge_complete=True,merge=merge,
                 completed_UTC=datetime.now(timezone.utc).isoformat(),source_count=len(audit['datasets']),
                 library_count=audit['libraries'],master_file_bytes=output.stat().st_size,
                 backed_fancy_index_check=fancy,master_donor_flags=donor_flags)
    record.update(status='complete',completed_KST=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                  original_metadata_hashes_unchanged=True,X_structure_unchanged=True,donor_flags=donor_flags)
    save(report/'recovery_status.json',record)
    save(current,state)
    supervisor=root/'reports/integration_supervisor_status_20261126.json'
    previous=json.loads(supervisor.read_text())
    previous.pop('last_error',None);previous.pop('last_error_traceback',None)
    previous.update(status='complete',stage='finalized_after_postmerge_metadata_recovery',
                    master_manifest=str(current),metadata_recovery=str(report/'recovery_status.json'))
    save(supervisor,previous);print('complete',flush=True)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=HERE)
    args=parser.parse_args();resume(args.root)
