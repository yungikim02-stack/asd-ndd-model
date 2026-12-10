#!/usr/bin/env python3
"""Snapshot already-skipped MTX assets and optionally launch a disjoint retry.

The production worker keeps running. Passed shared shards are never rescored;
unresolved non-MTX readers are documented rather than retried with the wrong API.
"""
from __future__ import annotations
import argparse
import copy
import dataclasses
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


def prepare_retry_manifest(manifest,production,shared_root,config):
    from qc_h5ad_sources import safe_key
    pending={(x.get('source_id'),x.get('asset_id'))for x in production.get('pending_or_excluded',[])
        if x.get('status')=='pending_source_reader' or
        (x.get('status')=='blocked_processing_error' and 'file signature not found' in x.get('error',''))}
    selected=[];skipped=[];deferred=[];found=set()
    for study in manifest['studies']:
        chosen=[]
        for lib in study['libraries']:
            key=(lib['source_id'],lib['library_id'])
            if key not in pending:continue
            found.add(key)
            if lib['format']not in ('10x_mtx','mtx_with_table_axes','nested_10x_tar_gz','10x_h5','h5ad_gzip','dense_gene_by_cell_csv'):
                deferred.append({'source_id':key[0],'asset_id':key[1],'reason':'not_an_MTX_reader_limit; needs another adapter'});continue
            if lib.get('GSM'):
                unit=lib['source_id']+'::'+lib['GSM'];summary=Path(shared_root)/safe_key(unit)/'summary.json'
                if summary.exists():
                    prior=json.loads(summary.read_text())
                    if prior.get('status')=='passed':
                        valid=bool(prior.get('source_stats'))and prior.get('criteria')==dataclasses.asdict(config)
                        for value in prior.get('source_stats',{}).values():
                            path=Path(value['path'])
                            valid=valid and path.is_file()and path.stat().st_size==value.get('bytes')and path.stat().st_mtime_ns==value.get('mtime_ns')
                        if valid and prior.get('output_shard')and Path(prior['output_shard']).is_file():
                            skipped.append({'source_id':key[0],'asset_id':key[1],'reason':'already_passed_matching_QC_in_shared_shards','summary':str(summary),'kept_cells':prior['kept_cells']});continue
                        deferred.append({'source_id':key[0],'asset_id':key[1],'reason':'passed_artifact_identity_or_criteria_mismatch; no silent overwrite'});continue
            chosen.append(copy.deepcopy(lib))
        if chosen:
            selected.append({**{k:copy.deepcopy(v)for k,v in study.items()if k!='libraries'},'libraries':chosen})
    for sid,asset in sorted(pending-found):deferred.append({'source_id':sid,'asset_id':asset,'reason':'pending_record_missing_from_source_manifest'})
    result={**{k:copy.deepcopy(v)for k,v in manifest.items()if k!='studies'},'studies':selected,
        'study_count':len(selected),'original_study_count':len(manifest['studies']),
        'retry_selection':'snapshot of production pending_source_reader MTX assets; successful shared shards excluded',
        'production_pid_at_snapshot':production.get('pid')}
    evidence={'selected_matrix_assets':sum(len(s['libraries'])for s in selected),
        'pending_reader_records_at_snapshot':len(pending),'already_passed_skipped':skipped,
        'deferred_other_reader_or_artifact_cases':deferred,'production_current_asset_at_snapshot':production.get('current_asset'),
        'production_job_not_interrupted':True,'QC_thresholds_changed':False,'passed_libraries_rescored':False}
    return result,evidence


def main():
    from common_qc import QCConfig
    from qc_h5ad_sources import write_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/geo_sources_20261126.json')
    p.add_argument('--production-status',type=Path,default=ROOT/'reports/geo_all_qc_status_20261126.json')
    p.add_argument('--tag',default='20261126');p.add_argument('--launch',action='store_true')
    args=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.tag):raise ValueError('Unsafe retry tag')
    output=ROOT/'manifests'/f'geo_retry_sources_{args.tag}.json'
    queue=ROOT/'reports'/f'geo_retry_queue_{args.tag}.json'
    if output.exists()or queue.exists():raise FileExistsError('Retry snapshot already exists; use a new explicit tag')
    snapshot_bytes=args.production_status.read_bytes();production=json.loads(snapshot_bytes)
    manifest=json.loads(args.manifest.read_text())
    retry,evidence=prepare_retry_manifest(manifest,production,ROOT/'processed/libraries',QCConfig())
    write_json(output,retry)
    snapshot=ROOT/'reports'/f'geo_retry_production_snapshot_{args.tag}.json';snapshot.write_bytes(snapshot_bytes)
    evidence.update(tag=args.tag,source_manifest=str(args.manifest),source_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        production_status_snapshot=str(snapshot),production_status_snapshot_sha256=hashlib.sha256(snapshot_bytes).hexdigest(),
        retry_manifest=str(output),created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if args.launch and evidence['selected_matrix_assets']:
        status=ROOT/'reports'/f'geo_retry_qc_status_{args.tag}.json';log=ROOT/'logs'/f'geo_retry_qc_{args.tag}.log'
        cmd=[sys.executable,'-u',str(ROOT/'scripts/qc_geo_sources.py'),'--manifest',str(output),
            '--include-combined','--max-nnz','100000000','--status',str(status)]
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        with log.open('x')as stream:child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        evidence.update(status='retry_running',pid=child.pid,command=cmd,log=str(log),retry_status=str(status),detached=True,threads=2,GPU_used=False)
    else:evidence['status']='retry_prepared'if evidence['selected_matrix_assets']else'no_current_pending_MTX_assets'
    write_json(queue,evidence);print(json.dumps(evidence,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
