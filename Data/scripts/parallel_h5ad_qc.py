#!/usr/bin/env python3
"""Prepare immutable library jobs, then run existing QC in two spawned processes.

Preparation reads one source metadata cache at a time and writes capture-only
Parquet fragments. Workers receive paths, never full-cohort DataFrames. The
production scorer and process_library implementation remain unchanged.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import argparse
import dataclasses
import fcntl
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import threading
import time
import traceback

HERE=Path(__file__).resolve().parents[1]
_WORKER={}
_VARS=OrderedDict()
_THREAD_LIMITER=None


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n')
    os.replace(temp,path)


def _stat(path):
    stat=Path(path).stat()
    return {'bytes':int(stat.st_size),'mtime_ns':int(stat.st_mtime_ns)}


def _key(value):return hashlib.sha256(str(value).encode()).hexdigest()[:20]


def _threads():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                 'NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]='2'


def _criteria(config):
    return {name:value.item() if hasattr(value,'item') else value
        for name,value in dataclasses.asdict(config).items()}


def _verify_plan(plan):
    if not plan.get('prepared_complete'):raise ValueError('library job plan is incomplete')
    signature=plan['signature']
    if _sha(signature['manifest_path'])!=signature['manifest_sha256']:
        raise ValueError('source manifest changed after library job preparation')
    if _sha(signature['reference_path'])!=signature['reference_sha256']:
        raise ValueError('frozen gene reference changed after library job preparation')
    for path,digest in signature.get('QC_code_sha256',{}).items():
        if _sha(path)!=digest:raise ValueError('QC implementation changed after library job preparation')
    for source in plan['sources'].values():
        if _stat(source['spec']['path'])!=source['source_stat']:
            raise ValueError('raw count source changed after library job preparation')
    return plan


def prepare_plan(manifest_path=None, jobs_root=None, output_root=None, *, root=HERE,
                 reference_path=None, config=None, metadata_loader=None):
    """Create capture jobs without reading counts or modifying the QC status file."""
    _threads()
    import pyarrow
    pyarrow.set_cpu_count(2);pyarrow.set_io_thread_count(2)
    import numpy as np
    from common_qc import QCConfig
    from qc_h5ad_sources import load_cached_source_metadata
    root=Path(root)
    manifest_path=Path(manifest_path or root/'manifests/h5ad_sources_20261126.json').resolve()
    jobs_root=Path(jobs_root or root/'staging/h5ad_qc_jobs').resolve()
    output_root=Path(output_root or root/'processed/libraries').resolve()
    reference_path=Path(reference_path or root/'metadata/frozen_gene_reference_20261126.json').resolve()
    if not reference_path.is_file():raise ValueError('prepare the immutable gene reference before library jobs')
    config=QCConfig() if config is None else config
    criteria=_criteria(config)
    signature={'manifest_path':str(manifest_path),'manifest_sha256':_sha(manifest_path),
        'reference_path':str(reference_path),'reference_sha256':_sha(reference_path),
        'criteria':criteria,'output_root':str(output_root),
        'QC_code_sha256':{str(HERE/'scripts'/name):_sha(HERE/'scripts'/name) for name in
            ['common_qc.py','qc_h5ad_sources.py','gene_harmonization.py','source_readers.py']}}
    plan_path=jobs_root/'jobplan.json'
    if plan_path.exists():
        saved=json.loads(plan_path.read_text())
        if saved.get('signature')!=signature:raise ValueError('existing library plan has different sources/reference/QC settings')
        _verify_plan(saved)
        for job in saved['jobs']:
            for member in job['members']:
                if not Path(member['obs_path']).is_file():raise ValueError('capture metadata fragment is missing')
        return plan_path
    jobs_root.mkdir(parents=True,exist_ok=True)
    plan_status=root/'reports/h5ad_parallel_plan_status_20261126.json'
    manifest=json.loads(manifest_path.read_text());specs=manifest.get('sources',[]) if isinstance(manifest,dict) else manifest
    plan={'schema_version':1,'prepared_complete':False,'created_UTC':datetime.now(timezone.utc).isoformat(),
        'signature':signature,'root':str(root.resolve()),'jobs_root':str(jobs_root),'sources':{},
        'jobs':[],'blocked_sources':[],'criteria':criteria,'source_metadata_rows':0,
        'counts_read_during_preparation':False,'whole_cohort_DataFrames_sent_to_workers':False,
        'process_start_method':'spawn','default_workers':2,'threads_per_worker':2}
    units={};started=time.monotonic();loader=metadata_loader or load_cached_source_metadata
    _json(plan_status,{'status':'preparing_capture_jobs','pid':os.getpid(),'completed_sources':0,'planned_sources':len(specs)})
    for source_number,spec in enumerate(specs,1):
        sid=str(spec.get('source_id',spec.get('id')))
        if sid in plan['sources']:raise ValueError('source manifest contains duplicate source IDs')
        if str(spec.get('status','')).startswith(('excluded','blocked')) or spec.get('capture_identity_verified') is False:
            plan['blocked_sources'].append({'source_id':sid,'reason':spec.get('status') or 'capture_identity_unverified'})
            continue
        try:
            obs,var=loader(spec)
            aliases={'study_id':'study','donor_mapping_status':'donor_link_status','cell_type_original':'cell_type'}
            for target,source in aliases.items():
                if target not in obs:obs[target]=obs[source] if source in obs else ''
            if 'label_known' not in obs:
                obs['label_known']=~obs.get('diagnosis_missing',obs.diagnosis_original.fillna('').eq(''))
            available=obs.library_id.notna() & obs.library_id.astype(str).ne('')
            if 'capture_identity_verified' in obs:available &= obs.capture_identity_verified.fillna(False).astype(bool)
            if (~available).any():plan['blocked_sources'].append({'source_id':sid,'reason':'capture_library_unresolved','cells':int((~available).sum())})
            var_path=jobs_root/'vars'/f'{_key(sid)}.parquet';var_path.parent.mkdir(exist_ok=True)
            temp=var_path.with_suffix('.partial.parquet');var.to_parquet(temp,index=True);os.replace(temp,var_path)
            proof=root/'staging/source_metadata'/_key(sid)/'manifest.json'
            source_record={'spec':spec,'source_stat':_stat(spec['path']),'var_path':str(var_path),
                'var_sha256':_sha(var_path),'metadata_rows':len(obs),
                'original_cache_proof':str(proof) if proof.exists() else None,
                'original_cache_proof_sha256':_sha(proof) if proof.exists() else None}
            plan['sources'][sid]=source_record;plan['source_metadata_rows']+=len(obs)
            eligible=np.flatnonzero(available.to_numpy())
            groups=obs.iloc[eligible].groupby('library_id',sort=False,observed=True).indices
            for library,local_rows in groups.items():
                library=str(library);positions=eligible[local_rows]
                selected=obs.iloc[positions].copy().reset_index(drop=True)
                directory=jobs_root/'members'/_key(library);directory.mkdir(parents=True,exist_ok=True)
                obs_path=directory/f'{_key(sid)}.parquet'
                temporary=obs_path.with_suffix('.partial.parquet');selected.to_parquet(temporary,index=False);os.replace(temporary,obs_path)
                job=units.setdefault(library,{'job_id':_key(library),'library_id':library,'members':[],
                    'output':str(output_root/_key(library)),'input_rows':0})
                job['members'].append({'source_id':sid,'obs_path':str(obs_path),
                    'obs_sha256':_sha(obs_path),'rows':len(selected)})
                job['input_rows']+=len(selected)
                del selected
            del obs,var,groups;gc.collect()
            _json(plan_status,{'status':'preparing_capture_jobs','pid':os.getpid(),'current_source':sid,
                'completed_sources':source_number,'planned_sources':len(specs),
                'planned_libraries_so_far':len(units),'source_metadata_rows':plan['source_metadata_rows'],
                'elapsed_seconds':time.monotonic()-started})
        except Exception as error:
            plan['blocked_sources'].append({'source_id':sid,'reason':'source_metadata_processing_error',
                'error':f'{type(error).__name__}: {error}'})
            _json(jobs_root/'metadata_errors'/f'{_key(sid)}.json',{'source_id':sid,'traceback':traceback.format_exc()})
    plan['jobs']=list(units.values());plan['planned_libraries']=len(units)
    plan['planned_input_rows']=sum(job['input_rows'] for job in plan['jobs'])
    plan['prepared_complete']=True;plan['elapsed_seconds']=time.monotonic()-started
    _json(plan_path,plan)
    _json(plan_status,{'status':'capture_jobs_prepared','prepared_complete':True,'plan_path':str(plan_path),
        'planned_libraries':len(units),'planned_input_rows':plan['planned_input_rows'],
        'blocked_sources':plan['blocked_sources'],'counts_read':False,'elapsed_seconds':plan['elapsed_seconds']})
    return plan_path


def _initialize_worker(plan_path,test_scores,read_mirrors_path=None):
    global _WORKER,_VARS,_THREAD_LIMITER
    _threads()
    import pyarrow
    pyarrow.set_cpu_count(2);pyarrow.set_io_thread_count(2)
    from threadpoolctl import threadpool_limits
    from common_qc import QCConfig
    from gene_harmonization import GeneReference
    _THREAD_LIMITER=threadpool_limits(limits=2)
    plan=json.loads(Path(plan_path).read_text());signature=plan['signature']
    if _sha(signature['reference_path'])!=signature['reference_sha256']:raise ValueError('worker frozen reference digest changed')
    data=json.loads(Path(signature['reference_path']).read_text())
    reference=GeneReference({k:tuple(v) for k,v in data['symbol_to_ids'].items()},
        {k:tuple(v) for k,v in data['id_to_symbols'].items()},frozenset(data['mitochondrial_ids']),tuple(data['sources']))
    _WORKER={'sources':plan['sources'],'reference':reference,'config':QCConfig(**plan['criteria']),
        'test_scores':test_scores};_VARS=OrderedDict()
    if read_mirrors_path is not None:
        from source_read_mirrors import install_read_mirrors
        expected={str(Path(source['spec']['path']).resolve()):source['source_stat']
            for source in plan['sources'].values()}
        _WORKER['read_mirrors']=install_read_mirrors(read_mirrors_path,
            expected_sources=expected,verify_bytes=True)


def _process_job(job):
    import numpy as np
    import pandas as pd
    from qc_h5ad_sources import process_library
    from source_read_mirrors import read_audit,read_audit_since
    started=time.monotonic();output=Path(job['output']);cache={};members=[];library_lock=None
    reads_before=read_audit()
    try:
        output.mkdir(parents=True,exist_ok=True)
        library_lock=(output/'parallel_worker.lock').open('a')
        fcntl.flock(library_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for member in job['members']:
            sid=member['source_id'];source=_WORKER['sources'][sid]
            if _stat(source['spec']['path'])!=source['source_stat']:raise ValueError('raw source changed since preparation')
            if _sha(member['obs_path'])!=member['obs_sha256']:raise ValueError('capture metadata fragment digest changed')
            obs=pd.read_parquet(member['obs_path'])
            if len(obs)!=member['rows']:raise ValueError('capture metadata row count changed')
            if sid not in _VARS:
                if _sha(source['var_path'])!=source['var_sha256']:raise ValueError('source feature cache digest changed')
                _VARS[sid]=pd.read_parquet(source['var_path'])
                while len(_VARS)>32:_VARS.popitem(last=False)
            _VARS.move_to_end(sid)
            cache[sid]=(source['spec'],obs,_VARS[sid]);members.append((sid,np.arange(len(obs),dtype=np.int64)))
        scorer=None
        if _WORKER['test_scores'] is not None:
            if not os.environ.get('PYTEST_CURRENT_TEST'):raise ValueError('synthetic scorer forbidden outside regression tests')
            test_value=_WORKER['test_scores'][job['library_id']]
            expected=np.asarray(test_value['scores'] if isinstance(test_value,dict) else test_value,dtype=float)
            def scorer(matrix,**kwargs):
                if isinstance(test_value,dict) and test_value.get('barrier_dir'):
                    directory=Path(test_value['barrier_dir']);directory.mkdir(parents=True,exist_ok=True)
                    (directory/str(os.getpid())).write_text('test worker reached scorer\n')
                    deadline=time.monotonic()+10.
                    while len(list(directory.iterdir()))<int(test_value.get('barrier_workers',2)):
                        if time.monotonic()>deadline:raise RuntimeError('test workers did not execute concurrently')
                        time.sleep(.02)
                if len(expected)!=matrix.shape[0]:raise ValueError('test score fixture has wrong length')
                return expected.copy()
        reused=(output/'summary.json').exists()
        result=process_library(job['library_id'],members,cache,_WORKER['reference'],output,
            _WORKER['config'],scorer=scorer)
        return {**result,'worker_pid':os.getpid(),'worker_elapsed_seconds':time.monotonic()-started,
            'reused_completed_library':reused,'physical_count_reads':read_audit_since(reads_before)}
    except Exception as error:
        result={'library_id':job['library_id'],'status':'blocked_processing_error',
            'error':f'{type(error).__name__}: {error}','worker_pid':os.getpid(),
            'worker_elapsed_seconds':time.monotonic()-started}
        _json(output/'processing_error.json',{**result,'traceback':traceback.format_exc()})
        return result
    finally:
        if library_lock is not None:
            fcntl.flock(library_lock,fcntl.LOCK_UN);library_lock.close()


def _pid_alive(pid):
    try:
        pid=int(pid)
        if pid<=0:return False
        os.kill(pid,0)
    except (ProcessLookupError,ValueError,TypeError):return False
    except PermissionError:return True
    # kill(pid, 0) also succeeds for exited children waiting to be reaped.
    # Such processes cannot write QC outputs or own an active coordinator.
    try:
        state=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
    except FileNotFoundError:return False
    except (OSError,IndexError):return True
    return state not in {'Z','X','x'}


def run_plan(plan_path, *, workers=2,status_path=None,test_scores_by_library=None,read_mirrors_path=None):
    """Run prepared jobs only; test score injection is never a production CLI option."""
    if workers not in (1,2):raise ValueError('approved worker count is one or two')
    if test_scores_by_library is not None and not os.environ.get('PYTEST_CURRENT_TEST'):
        raise ValueError('synthetic scorer injection is restricted to regression tests')
    plan_path=Path(plan_path).resolve();plan=_verify_plan(json.loads(plan_path.read_text()))
    root=Path(plan['root']);status_path=Path(status_path or root/'reports/h5ad_qc_status_20261126.json')
    if status_path.exists():
        previous=json.loads(status_path.read_text())
        if previous.get('status')!='complete' and any(_pid_alive(pid) for pid in previous.get('worker_pids',[])):
            raise RuntimeError('previous H5AD worker processes are still alive; inspect them before resuming')
        if previous.get('status')!='complete':
            if previous.get('pid')!=os.getpid() and _pid_alive(previous.get('pid')):
                raise RuntimeError('an existing H5AD QC coordinator is still active; do not run concurrent writers')
    lock_path=root/'reports/h5ad_parallel_coordinator.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _threads();started=time.monotonic()
    state={'status':'running','pid':os.getpid(),'started_UTC':datetime.now(timezone.utc).isoformat(),
        'execution':'parallel_capture_jobs','process_start_method':'spawn','workers':workers,'threads_per_worker':2,
        'GPU_used':False,'jobplan':str(plan_path),'jobplan_sha256':_sha(plan_path),
        'criteria':plan['criteria'],'planned_libraries':len(plan['jobs']),'completed_libraries':0,
        'input_cells':0,'kept_cells':0,'failed_libraries':0,'blocked_sources':plan['blocked_sources'],
        'results':[],'worker_pids':[],'test_only_scorer':test_scores_by_library is not None}
    if read_mirrors_path is not None:
        from source_read_mirrors import load_manifest
        expected={str(Path(source['spec']['path']).resolve()):source['source_stat']
            for source in plan['sources'].values()}
        _,entries=load_manifest(read_mirrors_path,expected_sources=expected,verify_bytes=False)
        state['read_mirrors']={'manifest':str(Path(read_mirrors_path).resolve()),
            'manifest_sha256':_sha(read_mirrors_path),
            'physical_sources':{key:value['physical_path'] for key,value in entries.items()},
            'canonical_provenance_and_QC_unchanged':True}
    _json(status_path,state)
    previous_term=None
    if threading.current_thread() is threading.main_thread():
        previous_term=signal.getsignal(signal.SIGTERM)
        def terminate(signum,frame):raise KeyboardInterrupt('QC coordinator received SIGTERM')
        signal.signal(signal.SIGTERM,terminate)
    executor=None;pending={};fatal=False;iterator=iter(plan['jobs'])
    try:
        executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize_worker,initargs=(str(plan_path),test_scores_by_library,
                str(read_mirrors_path) if read_mirrors_path is not None else None))
        def submit_more():
            while len(pending)<2*workers:
                try:job=next(iterator)
                except StopIteration:return
                pending[executor.submit(_process_job,job)]=job
        submit_more()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                job=pending.pop(future)
                try:result=future.result()
                except Exception as error:
                    result={'library_id':job['library_id'],'status':'blocked_worker_failure','error':f'{type(error).__name__}: {error}'}
                    fatal=True
                state['results'].append(result);state['completed_libraries']+=1
                state['input_cells']+=int(result.get('input_cells',0));state['kept_cells']+=int(result.get('kept_cells',0))
                state['failed_libraries']+=int(result.get('status')!='passed')
                if result.get('worker_pid') and result['worker_pid'] not in state['worker_pids']:state['worker_pids'].append(result['worker_pid'])
                state.update(last_library=result,elapsed_seconds=time.monotonic()-started)
                _json(status_path,state)
                print(json.dumps({'library':job['library_id'],'status':result.get('status'),
                    'completed':state['completed_libraries'],'planned':state['planned_libraries'],'kept_cells':state['kept_cells']}),flush=True)
            if fatal:break
            submit_more()
        executor.shutdown(wait=True,cancel_futures=fatal);executor=None
        unresolved=plan['blocked_sources'] or any(str(item.get('status','')).startswith('blocked') or
            'scrublet_failure' in str(item.get('status','')) for item in state['results'])
        state['status']='failed' if fatal else 'finished_with_unresolved_sources' if unresolved else 'complete'
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            error=f'{type(error).__name__}: {error}')
        state['elapsed_seconds']=time.monotonic()-started;_json(status_path,state)
        if executor is not None:executor.shutdown(wait=True,cancel_futures=True)
        state['elapsed_seconds']=time.monotonic()-started;_json(status_path,state)
        raise
    finally:
        for future in pending:future.cancel()
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
        if previous_term is not None:signal.signal(signal.SIGTERM,previous_term)
    state.update(elapsed_seconds=time.monotonic()-started,
        pending_libraries=state['planned_libraries']-state['completed_libraries'])
    _json(status_path,state)
    import pandas as pd
    pd.DataFrame(state['results']).to_csv(status_path.with_suffix('.libraries.tsv'),sep='\t',index=False)
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only',action='store_true');mode.add_argument('--run',action='store_true')
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--manifest',type=Path);parser.add_argument('--jobs-root',type=Path)
    parser.add_argument('--output-root',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--plan',type=Path);parser.add_argument('--status',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--read-mirrors',type=Path,
        help='verified byte-identical physical read cache; canonical inputs and QC are unchanged')
    args=parser.parse_args(argv)
    if args.prepare_only:
        plan=prepare_plan(args.manifest,args.jobs_root,args.output_root,root=args.root,reference_path=args.reference)
        print(json.dumps({'status':'prepared_only','plan':str(plan),'QC_started':False}));return 0
    plan_path=args.plan or (args.jobs_root or args.root/'staging/h5ad_qc_jobs')/'jobplan.json'
    state=run_plan(plan_path,workers=args.workers,status_path=args.status,read_mirrors_path=args.read_mirrors)
    print(json.dumps({'status':state['status'],'completed_libraries':state['completed_libraries']}))
    return 0 if state['status']=='complete' else 2


if __name__=='__main__':raise SystemExit(main())
