#!/usr/bin/env python3
"""Detached, completion-gated coordinator for the approved all-brain integration.

Workers retain the fixed QC criteria. Unsupported sources remain blockers; only
documented source/capture exclusions are admissible. No GPU is used here.
"""
from pathlib import Path
from datetime import datetime,timedelta,timezone
import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
KST=timezone(timedelta(hours=9))


def load(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {} if default is None else default


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n');temporary.replace(path)


def alive(pid):
    try:
        state=Path(f'/proc/{int(pid)}/stat').read_text().split(') ',1)[1].split()[0]
        return state!='Z'
    except (OSError,ValueError,TypeError,IndexError):return False


def detached(command,log):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2',NUMEXPR_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    Path(log).parent.mkdir(parents=True,exist_ok=True)
    with Path(log).open('a') as output:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    return child.pid


def mathys_recovery_progress():
    """Describe the scoped retry without treating it as canonical completion."""
    path=ROOT/'reports/mathys_path_recovery_20261129/recovery_status.json'
    recovery=load(path)
    if not recovery:return None
    status=recovery.get('status','unknown')
    if status=='running' and not alive(recovery.get('pid')):status='stopped'
    retry_path=Path(recovery.get('retry_status') or path.parent/'retry_qc_status.json')
    retry=load(retry_path)
    try:
        current=(recovery.get('pid') is not None and retry.get('pid')==recovery['pid'] and
            bool(recovery.get('retry_plan_sha256')) and retry.get('jobplan_sha256')==recovery['retry_plan_sha256'] and
            datetime.fromisoformat(retry['started_UTC'])>=datetime.fromisoformat(recovery['started_UTC']))
    except (KeyError,TypeError,ValueError):current=False
    planned=recovery.get('retry_libraries')
    completed=int(retry.get('completed_libraries',0)) if current and status not in {'prepared','preparing'} else 0
    if status=='complete':
        if recovery.get('canonical_status_changed') is True:completed=planned
        else:status='publication_unverified'
    return {'status_file':str(path),'status':status,'reported_status':recovery.get('status'),
        'retry_status_file':str(retry_path),'planned_libraries':planned,'completed_libraries':completed,
        'preserved_libraries':recovery.get('preserved_libraries'),'pid':recovery.get('pid'),
        'current_run_progress_verified':bool(current),'canonical_status_changed':recovery.get('canonical_status_changed') is True,
        'error':recovery.get('error'),'does_not_override_integration_completion_gate':True}


def update_eta(states,history):
    now=datetime.now(KST);path=ROOT/'reports/ETA_20261126.json';old=load(path)
    h=states.get('h5ad',{});g=states.get('geo',{});n=states.get('non_geo',{})
    supervision=load(ROOT/'reports/integration_supervisor_status_20261126.json')
    merge=load(ROOT/'reports/integration_manifest.json')
    blockers=[]
    for name,state in [('h5ad',h),('geo',g),('non_geo',n)]:
        failures=[record for record in state.get('results',[]) if str(record.get('status','')).startswith(('blocked','failed')) or 'scrublet_failure' in str(record.get('status',''))]
        unresolved=[record for record in state.get('pending_or_excluded',[]) if str(record.get('status','')).startswith(('blocked','pending')) and record.get('status')!='pending_asset_not_attempted']
        if state.get('status') in {'failed','interrupted','finished_with_unresolved_sources'} or failures or unresolved or state.get('blocked_sources') or state.get('unresolved_entries',0):
            blockers.append({'job':name,'reason':'unresolved_input_or_processing_error','job_status':state.get('status'),
                'failed_libraries':len(failures),'unresolved_assets':len(unresolved),
                'errors':sorted({str(record.get('error')) for record in failures+unresolved if record.get('error')})})
        if state.get('status') in {'running','initializing'} and state.get('pid') and not alive(state['pid']):
            blockers.append({'job':name,'reason':'worker_stopped','pid':state['pid']})
        for job in state.get('attempt_jobs',[]):
            if job.get('status') in {'running','initializing'} and not alive(job.get('pid')):
                blockers.append({'job':name,'reason':'asset_worker_stopped','pid':job.get('pid'),'status_path':job.get('status_path')})
    if merge.get('status') in {'blocked','failed'} or supervision.get('finalization_blockers'):
        blockers.append({'job':'integration','reason':'merge_validation_blocked','status':merge.get('status')})
    complete=states.get('integration_complete') is True or merge.get('complete') is True
    all_attempted=bool(h.get('planned_libraries') and g.get('planned_matrix_assets')) and \
        int(h.get('completed_libraries',0))>=int(h['planned_libraries']) and \
        int(g.get('completed_matrix_assets',0))>=int(g['planned_matrix_assets']) and n.get('status')=='complete'
    model_reports=ROOT.parent/'Model_development/v0/reports'
    workflow=load(model_reports/'workflow_status.json')
    model_held=str(workflow.get('status','')).startswith(('held','paused','cancelled'))
    auto_model=workflow.get('status')=='waiting_for_data' and alive(workflow.get('pid')) and not model_held
    # A rolling slope is safer than extrapolating cached captures from startup.
    h_hours=None;g_hours=None
    newly_scored=max(0,int(h.get('completed_libraries',0))-55)
    if newly_scored>10 and h.get('elapsed_seconds'):
        h_hours=(int(h.get('planned_libraries',0))-int(h.get('completed_libraries',0)))*float(h['elapsed_seconds'])/3600/newly_scored
    if int(g.get('completed_matrix_assets',0))>10 and g.get('elapsed_seconds'):
        g_hours=(int(g.get('planned_matrix_assets',0))-int(g.get('completed_matrix_assets',0)))*float(g['elapsed_seconds'])/3600/int(g['completed_matrix_assets'])
    if len(history)>1:
        first=next((row for row in history if row['time']>=history[-1]['time']-1800),history[0])
        dt=(history[-1]['time']-first['time'])/3600
        for key,planned,completed_count in [('h5ad',int(h.get('planned_libraries',0)),int(h.get('completed_libraries',0))),('geo',int(g.get('planned_matrix_assets',0)),int(g.get('completed_matrix_assets',0)))]:
            gain=completed_count-int(first.get(key,0))
            hours=(planned-completed_count)*dt/gain if dt>=.1 and gain>0 else None
            if hours is not None:
                if key=='h5ad':h_hours=hours
                else:g_hours=hours
    estimate=max([value for value in [h_hours,g_hours,8.0] if value is not None])
    low=max(4.0,estimate*.7+1);high=max(12.0,estimate*1.8+4)
    integration_eta=None if blockers or all_attempted or complete else [(now+timedelta(hours=x)).isoformat() for x in [low,high]]
    model_range=[4,10] if auto_model else None
    model_eta=[(now+timedelta(hours=low+4)).isoformat(),(now+timedelta(hours=high+10)).isoformat()] if auto_model and integration_eta else None
    atlas_path=model_reports/'jubao_diagnosis_20261127/workflow_status.json';atlas=load(atlas_path);atlas_eta=atlas.get('ETA',{})
    separate_atlas={'workflow_status_file':str(atlas_path),'status':atlas.get('status'),
        'completed_archives':atlas_eta.get('completed_archives'),'planned_archives':atlas_eta.get('planned_archives'),
        'downloaded_bytes':atlas_eta.get('downloaded_bytes'),'training_ETA':atlas_eta.get('training_ETA'),
        'blockers':atlas.get('readiness',{}).get('blockers',[]),'scope_is_distinct_from_expanded_integration':True} if atlas else None
    recovery=mathys_recovery_progress()
    report_status='integration_complete' if complete else 'blocked' if blockers else 'awaiting_merge_verification' if all_attempted else 'data_QC_running_revised_from_progress'
    value={**old,'updated_at_KST':now.isoformat(),'status':report_status,'report_scope':'expanded_brain_integration_20261126',
        'integration_remaining_hours_range':[0,0] if complete else [round(low,1),round(high,1)] if integration_eta else None,'model_after_integration_hours_range':model_range,
        'integration_ETA_KST_range':integration_eta,'first_model_evaluation_ETA_KST_range':model_eta,
        'ETA_unavailable_reason':'unresolved input or validation blockers' if blockers else 'all source attempts finished; final merge duration has not been measured' if all_attempted and not complete else None,
        'integration_blockers':blockers,'model_workflow_status':workflow.get('status'),'model_automatic_continuation_enabled':auto_model,
        'model_ETA_unavailable_reason':workflow.get('hold_reason') if model_held else 'no active expanded-cohort model continuation' if not auto_model else 'integration ETA unavailable' if not model_eta else None,
        'separate_atlas_workflow':separate_atlas,'mathys_path_recovery':recovery,
        'basis':{**old.get('basis',{}),'H5AD_completed_libraries':h.get('completed_libraries'),
            'H5AD_planned_libraries':h.get('planned_libraries'),'GEO_completed_assets':g.get('completed_matrix_assets'),
            'GEO_planned_assets':g.get('planned_matrix_assets'),'non_GEO_completed_libraries':n.get('completed_libraries'),
            'rolling_H5AD_remaining_hours':h_hours,'rolling_GEO_remaining_hours':g_hours,
            'uncertainty':'Sparse conversion, capture resolution, remaining GEO formats and streaming final merge may extend the range. No partial source is called complete.'}}
    save(path,value)
    datefmt=lambda x:datetime.fromisoformat(x).strftime('%Y-%m-%d %H:%M KST')
    text=f"# 전체 뇌질환 통합 데이터 처리 현황\n\n갱신: {now.strftime('%Y-%m-%d %H:%M KST')}\n\n"
    text+=f"- 통합 완료 예상: **{datefmt(integration_eta[0])} ~ {datefmt(integration_eta[1])}**\n" if integration_eta else '- 통합 완료 예상: **완료**\n' if complete else '- 통합 완료 예상: **산출 보류** — 입력 오류·최종 검증이 해결되기 전에는 완료 시각을 예측하지 않는다.\n'
    text+=f"- 기존 전체 코호트 v0 첫 평가 예상: **{datefmt(model_eta[0])} ~ {datefmt(model_eta[1])}**\n" if model_eta else '- 기존 전체 코호트 v0 첫 평가 예상: **미정**\n'
    if model_held:text+='- 기존 전체 코호트 모델 실행: **atlas 선정으로 보류**. 자동 학습 시작 예정은 없다.\n'
    text+=f"- H5AD: {h.get('completed_libraries',0):,}/{h.get('planned_libraries',0):,} capture, GEO: {g.get('completed_matrix_assets',0):,}/{g.get('planned_matrix_assets',0):,} 행렬 확인.\n"
    if recovery:
        label={'preparing':'입력 검증 중','prepared':'준비 완료·미실행','running':'진행 중','stopped':'중단됨',
            'complete':'검증·게시 완료','failed':'실패','publication_unverified':'게시 검증 대기'}.get(recovery['status'],recovery['status'])
        text+=f"\nMathys 경로 복구 재처리: **{label}**"
        if recovery['planned_libraries'] is not None:
            text+=f" — {recovery['completed_libraries']:,}/{recovery['planned_libraries']:,} capture"
        if recovery['status']=='running' and not recovery['current_run_progress_verified']:
            text+='; 이번 실행의 QC 진행 기록을 기다린다'
        text+='. '
        text+='재처리 결과를 기존 H5AD 상태에 검증·게시했다. ' if recovery['status']=='complete' else '전체 재처리 검증·게시 전까지 기존 H5AD 오류 기록은 유지한다. '
        text+='이 진행량을 최종 통합 완료로 취급하지 않는다.\n'
        text+=f"재처리 상태: `{recovery['status_file']}`\n\n"
    for blocker in blockers:
        text+=f"- 차단 항목: `{blocker['job']}` / `{blocker['reason']}`"
        if blocker.get('failed_libraries'):text+=f" — 처리 오류 {blocker['failed_libraries']}개 capture"
        text+='\n'
        for error in blocker.get('errors',[]):text+=f"  - `{error}`\n"
    if auto_model:text+='\n기존 전체 코호트의 활성 대기 작업은 통합 완료 검증 후 GPU 0에서 이어진다.\n'
    if separate_atlas:
        downloaded=separate_atlas['downloaded_bytes'];downloaded=f'{downloaded:,}' if isinstance(downloaded,int) else '미확인'
        text+=f"\n별도 Jubao atlas 작업: 다운로드 {separate_atlas['completed_archives']}/{separate_atlas['planned_archives']}개, {downloaded} bytes. 상태는 `{separate_atlas['status']}`이며 학습 ETA는 별도 workflow에서 확인한다. 이 atlas 상태를 전체 뇌질환 통합 완료로 계산하지 않는다.\n"
    text+='\n'
    text+=f"모델 위치: `{value.get('model_output','/workspace/asd-ndd-model/Model_development/v0')}`\n\n"
    text+=f"추적 상태: `{ROOT/'reports/integration_supervisor_status_20261126.json'}`\n\n최종 완료 기록: `{ROOT/'reports/integration_manifest.json'}`\n"
    (ROOT/'reports/ETA_20261126.md').write_text(text)
    return value


def non_geo_upgrade(state,supervision):
    """Reload new strict Hwang policy after an immutable conversion completes."""
    if supervision.get('non_geo_upgrade_complete'):return
    from run_non_geo_pipeline import default_policy
    policy_path=ROOT/'manifests/non_geo_origin_policy_20261126.json';policy=load(policy_path)
    defaults=default_policy()
    for key,value in defaults.items():policy.setdefault(key,value)
    save(policy_path,policy)
    pid=int(state.get('pid',0) or 0)
    if pid!=224633:
        supervision['non_geo_upgrade_complete']=True;return
    converted=ROOT/'staging/non_geo_converted/als_m1_zenodo.h5ad'
    # Actual converted path comes from the expanded, source-stable manifest.
    for entry in load(ROOT/'manifests/h5ad_non_geo_converted_20261126.json').get('entries',[]):
        if entry.get('source_id')==state.get('active_entry'):converted=Path(entry['path'])
    safe=(converted.is_file() and state.get('stage')=='QC') or state.get('active_entry')=='hwang2025_snrna'
    if alive(pid) and not safe:return
    if alive(pid):
        command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
        if str(ROOT/'scripts/run_non_geo_pipeline.py') not in command:raise RuntimeError('refusing to signal a non-owned process')
        supervision['non_geo_upgrade_old_pid']=pid;supervision['non_geo_upgrade_reason']='Completed source conversion; reload strict Hwang reference-only code. Capture QC summaries are reused unchanged.'
        save(ROOT/'reports/integration_supervisor_status_20261126.json',supervision)
        os.kill(pid,signal.SIGTERM)
        for _ in range(50):
            if not alive(pid):break
            time.sleep(.2)
        if alive(pid):raise RuntimeError('owned non-GEO process did not stop; no competing restart')
    command=[sys.executable,'-u',str(ROOT/'scripts/run_non_geo_pipeline.py')]
    new_pid=detached(command,ROOT/'logs/non_geo_pipeline_20261126_policy_resume.log')
    supervision.update(non_geo_upgrade_complete=True,non_geo_resumed_pid=new_pid)
    save(ROOT/'reports/non_geo_policy_resume_launch_20261126.json',{'pid':new_pid,'command':command,'detached':True,'original_sources_modified':False})


def maybe_retry(geo,supervision):
    if any(job.get('status') in {'running','initializing'} and 'geo_retry' in job['status_path'] for job in geo.get('attempt_jobs',[])):return
    running=[row for row in geo.get('pending_or_excluded',[]) if row.get('status')=='pending_source_reader' or
        row.get('status')=='blocked_processing_error' and 'file signature not found' in row.get('error','')]
    if not running:return
    fingerprint=hashlib.sha256(json.dumps(sorted((r['source_id'],r['asset_id']) for r in running)).encode()).hexdigest()[:12]
    if fingerprint in supervision.setdefault('retry_fingerprints',[]):return
    tag='20261126_auto_'+fingerprint
    command=[sys.executable,str(ROOT/'scripts/qc_geo_retry_queue.py'),'--production-status',str(ROOT/'reports/geo_resolved_qc_status_20261126.json'),'--tag',tag,'--launch']
    result=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=60)
    supervision['retry_fingerprints'].append(fingerprint)
    supervision['last_retry_queue']={'tag':tag,'returncode':result.returncode,'stdout':result.stdout[-8000:],'stderr':result.stderr[-2000:]}


def supervise(*,poll_seconds=30,max_cycles=None):
    from resolve_geo_status import reconcile
    status_path=ROOT/'reports/integration_supervisor_status_20261126.json'
    lock=(ROOT/'reports/integration_supervisor_20261126.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    supervision=load(status_path);supervision.update(status='running',pid=os.getpid(),started_UTC=datetime.now(timezone.utc).isoformat(),GPU_used=False)
    history=[];cycle=0
    while True:
        cycle+=1;supervision['heartbeat_UTC']=datetime.now(timezone.utc).isoformat();supervision['cycle']=cycle
        try:
            master=load(ROOT/'reports/integration_manifest.json')
            if master.get('complete'):
                supervision.update(status='complete',master_manifest=str(ROOT/'reports/integration_manifest.json'));save(status_path,supervision);break
            geo=reconcile(ROOT);h5ad=load(ROOT/'reports/h5ad_qc_status_20261126.json');non_geo=load(ROOT/'reports/non_geo_qc_status_20261126.json')
            states={'h5ad':h5ad,'geo':geo,'non_geo':non_geo}
            history.append({'time':time.time(),'h5ad':h5ad.get('completed_libraries',0),'geo':geo.get('completed_matrix_assets',0)})
            history=[row for row in history if row['time']>time.time()-7200]
            update_eta(states,history)
            non_geo_upgrade(non_geo,supervision);maybe_retry(geo,supervision)
            supervision['workers']={name:{k:value.get(k) for k in ['status','pid','completed_libraries','planned_libraries','completed_matrix_assets','planned_matrix_assets','kept_cells']} for name,value in states.items()}
            supervision['unexpected_stopped_workers']=[{'worker':name,'pid':value.get('pid'),'status':value.get('status')} for name,value in states.items() if name!='geo' and value.get('status')=='running' and not alive(value.get('pid'))]
            from finalize_integration import check_status_gate,finalize
            gate=check_status_gate(ROOT)
            supervision['completion_gate']={'passed':gate['passed'],'blockers':gate['blockers'][:100],'total_blockers':len(gate['blockers'])}
            if gate['passed']:
                supervision['stage']='finalizing';save(status_path,supervision)
                result=finalize(ROOT)
                supervision['last_finalization']={k:result.get(k) for k in ['status','complete','output','error']}
                if result.get('complete'):
                    supervision.update(status='complete',stage='finalized');save(status_path,supervision);break
                supervision['finalization_blockers']=result.get('blockers',[])[:100]
            supervision.pop('last_error',None)
        except Exception as error:
            supervision['last_error']=f'{type(error).__name__}: {error}';supervision['last_error_traceback']=traceback.format_exc()
        save(status_path,supervision)
        if max_cycles is not None and cycle>=max_cycles:break
        time.sleep(poll_seconds)
    return supervision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--poll-seconds',type=int,default=30);parser.add_argument('--max-cycles',type=int)
    args=parser.parse_args();supervise(poll_seconds=args.poll_seconds,max_cycles=args.max_cycles)
