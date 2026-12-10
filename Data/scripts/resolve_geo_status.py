"""Reconcile complete asset attempts without clearing another asset's failure."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def read_json(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_assets(manifest,source_ids=None,library_ids=None):
    return [(s['accession'],lib['library_id']) for s in manifest['studies']
        if not source_ids or s['accession'] in source_ids for lib in s['libraries']
        if lib.get('status')!='blocked' and (not library_ids or lib['library_id'] in library_ids)]


def attempt_records(status,manifest,*,source_ids=None,library_ids=None):
    selected=selected_assets(manifest,source_ids,library_ids)
    if int(status.get('planned_matrix_assets',-1))!=len(selected):
        raise ValueError('attempt manifest scope differs from recorded planned assets')
    n=int(status.get('completed_matrix_assets',0))
    if not 0<=n<=len(selected):raise ValueError('invalid attempted asset count')
    problems={};exclusions={}
    for record in status.get('pending_or_excluded',[]):
        key=(record.get('source_id'),record.get('asset_id'))
        if str(record.get('status','')).startswith(('pending','blocked')):problems.setdefault(key,[]).append(record)
        elif str(record.get('status','')).startswith('excluded'):exclusions.setdefault(key,[]).append(record)
    completed={key:{'records':problems.get(key,[]),'attempt_started_UTC':status.get('started_UTC',''),
        'resolved':not problems.get(key),'scope_exclusions':exclusions.get(key,[])} for key in selected[:n]}
    return completed,selected[n:]


def _filters(command,name):
    if name not in command:return None
    index=command.index(name)+1;end=index
    while end<len(command) and not str(command[end]).startswith('--'):end+=1
    return command[index:end]


def reconcile(root=ROOT,*,write=True):
    root=Path(root);original_manifest=root/'manifests/geo_sources_20261126.json'
    manifest=read_json(original_manifest);expected=selected_assets(manifest)
    definitions=[{'status_path':str(root/'reports/geo_all_qc_status_20261126.json'),'manifest':str(original_manifest),'main':True}]
    for path in sorted((root/'reports').glob('geo_retry_queue_*.json')):
        record=read_json(path)
        if record.get('retry_status'):definitions.append({'status_path':record['retry_status'],'manifest':record['retry_manifest']})
    for path in sorted((root/'reports').glob('geo_*_qc_launch_20261126.json')):
        record=read_json(path)
        if not record.get('status_path') or not record.get('command'):continue
        definitions.append({'status_path':record['status_path'],'manifest':record.get('manifest',str(original_manifest)),
            'source_ids':_filters(record['command'],'--source-ids'),'library_ids':_filters(record['command'],'--library-ids')})
    latest={};proofs=[{'path':str(original_manifest),'sha256':sha(original_manifest)}];jobs=[];unresolved=[];main_complete=False;seen=set()
    for path in sorted((root/'reports').glob('geo_retry_queue_*.json')):
        queue=read_json(path)
        for record in queue.get('already_passed_skipped',[]):
            proof=Path(record['summary'])
            if not proof.is_file():continue
            summary=read_json(proof)
            if summary.get('status')!='passed' or not Path(summary.get('output_shard','')).is_file():continue
            key=(record['source_id'],record['asset_id'])
            latest[key]={'resolved':True,'records':[],'attempt_started_UTC':queue.get('created_UTC',''),
                'status_path':str(proof),'resolution':'existing matching full-capture QC verified by retry queue'}
            proofs.extend([{'path':str(path),'sha256':sha(path)},{'path':str(proof),'sha256':sha(proof)}])
    for definition in definitions:
        status_path=Path(definition['status_path'])
        if str(status_path) in seen:continue
        seen.add(str(status_path))
        if not status_path.exists():continue
        state=read_json(status_path);source_manifest=Path(definition['manifest'])
        records,waiting=attempt_records(state,read_json(source_manifest),source_ids=definition.get('source_ids'),library_ids=definition.get('library_ids'))
        proofs.extend([{'path':str(status_path),'sha256':sha(status_path)},{'path':str(source_manifest),'sha256':sha(source_manifest)}])
        jobs.append({'status_path':str(status_path),'status':state.get('status'),'completed_assets':len(records),'waiting_assets':len(waiting),'pid':state.get('pid')})
        if definition.get('main'):main_complete=len(records)==len(expected) and state.get('status') in {'complete_selected_scope','finished_with_unresolved_sources'}
        for key,record in records.items():
            candidate={**record,'status_path':str(status_path)}
            if key not in latest or record['attempt_started_UTC']>latest[key]['attempt_started_UTC']:latest[key]=candidate
    resolved=[];attempt_exclusions=[]
    for key in expected:
        record=latest.get(key)
        if record and record['resolved']:
            resolved.append({'source_id':key[0],'asset_id':key[1],'status_path':record['status_path']})
            attempt_exclusions.extend(record.get('scope_exclusions',[]))
        elif record:unresolved.extend(record['records'])
        else:unresolved.append({'source_id':key[0],'asset_id':key[1],'status':'pending_asset_not_attempted'})
    # Snapshot only current on-disk summaries: obsolete batch-as-capture shards
    # were explicitly preserved outside processed/, never reintroduced by logs.
    results=[];libraries=set()
    for path in sorted((root/'processed/libraries').glob('*/summary.json')):
        summary=read_json(path)
        if not any(str(s).startswith('GSE') for s in summary.get('source_rows',{})):continue
        library=summary.get('library_id')
        if library in libraries:raise ValueError('duplicate current GEO capture summaries')
        libraries.add(library);results.append(summary)
    active=[job for job in jobs if job['status'] in {'running','initializing'}]
    # A code reload may keep a completed original prefix and launch an exact,
    # manifest-pinned remaining suffix. Completion requires their full union,
    # not just the shorter successor manifest or one successful study.
    main_complete=len(latest.keys()&set(expected))==len(expected) and not active
    status='running' if not main_complete or active else 'finished_with_unresolved_sources' if unresolved else 'complete_selected_scope'
    exclusions=[{'source_id':s['accession'],'asset_id':lib['library_id'],'status':'excluded_source_scope','reasons':lib['blocked_reasons']}
        for s in manifest['studies'] for lib in s['libraries'] if lib.get('status')=='blocked']
    unique={record['path']:record for record in proofs}
    result={'schema_version':1,'status':status,'updated_UTC':datetime.now(timezone.utc).isoformat(),
        'planned_matrix_assets':len(expected),'completed_matrix_assets':len(latest.keys()&set(expected)),
        'resolved_matrix_assets':len(resolved),'completed_libraries':len(results),
        'input_cells':sum(int(r.get('input_cells',0)) for r in results),'kept_cells':sum(int(r.get('kept_cells',0)) for r in results),
        'pending_or_excluded':exclusions+attempt_exclusions+unresolved,'results':results,'resolved_assets':resolved,
        'attempt_jobs':jobs,'input_proofs':list(unique.values()),'resolution_unit':'exact (source_id,asset_id); latest completed attempt',
        'main_production_scope_complete':main_complete,'old_pending_records_are_not_current_failures':True}
    if write:
        output=root/'reports/geo_resolved_qc_status_20261126.json';temporary=output.with_suffix('.partial.json')
        temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temporary.replace(output)
    return result


if __name__=='__main__':
    state=reconcile();print(json.dumps({k:v for k,v in state.items() if not isinstance(v,(list,dict))},ensure_ascii=False,indent=2))
