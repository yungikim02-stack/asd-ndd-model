#!/usr/bin/env python3
"""Freeze, detach or resume v2 training followed by diagnosis comparison."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RUN = 'v2_transformer_dg_multipositive_raw_s0'
REPORT = ROOT / 'reports' / RUN
CONFIG = ROOT / 'configs/v2_transformer_raw.json'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
os.environ.update(CUDA_VISIBLE_DEVICES='GPU-00000000-0000-4000-8000-000000000002', OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE')
sys.path.insert(0, str(ROOT))
from analysis.scientific_plan import freeze_scientific_plan, verify_scientific_plan, write, read


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def alive(pid):
    try:
        return Path(f'/proc/{int(pid)}/stat').read_text().split(') ',1)[1].split()[0] != 'Z'
    except (OSError, ValueError, IndexError):
        return False


def status(stage, **facts):
    write(REPORT / 'pipeline_status.json', {'stage': stage, 'pid': os.getpid(), 'updated_KST': now(), **facts})


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / 'pipeline.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_scientific_plan()
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': 'GPU-00000000-0000-4000-8000-000000000002',
            'OMP_DYNAMIC': 'FALSE', 'MKL_DYNAMIC': 'FALSE', 'PYTHONUNBUFFERED': '1',
            **{key:'4' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}
        if os.nice(0) < 19:
            os.nice(19 - os.nice(0))
        configuration = read(CONFIG)
        output = ROOT / configuration['output']
        stages = [('training', [str(ROOT/'scripts/02_train.py'), '--config', str(CONFIG)]),
                  ('validation_checkpoint_search', [str(ROOT/'scripts/04_evaluate.py'), '--run-all'])]
        try:
            for stage, arguments in stages:
                verify_scientific_plan()
                if stage == 'training' and (output/'metrics.json').exists() and read(output/'metrics.json').get('training_complete'):
                    continue
                status(stage, complete=False)
                with (REPORT/f'{stage}.log').open('ab') as log:
                    worker = subprocess.Popen([sys.executable, '-u', *arguments], cwd=ROOT, env=environment,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    status(stage, complete=False, worker_pid=worker.pid)
                    code = worker.wait()
                if code:
                    raise RuntimeError(f'{stage} worker{worker.pid} exited{code}')
            evaluation = REPORT / 'evaluation'
            complete = read(evaluation/'test_comparison.json')
            if not complete.get('complete'):
                raise RuntimeError('Evaluation test comparison did not finish')
            verify_scientific_plan()
            selected = read(evaluation/'selection.json')['selected_epoch']
            metrics = read(output/'metrics.json')
            metrics.update(evaluation_complete=True, diagnosis_selected_epoch=selected,
                diagnosis_checkpoint=str(ROOT/'results'/RUN/'evaluation/best_diagnosis.pt'),
                clinical_test_comparison=str(evaluation/'test_comparison.json'), comparison_report=str(evaluation/'report.md'))
            write(output/'metrics.json', metrics)
            status('complete', complete=True, selected_epoch=selected, report=str(evaluation/'report.md'), evaluation_complete=True)
        except BaseException as error:
            status('failed', complete=False, error=repr(error))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group()
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--detach',action='store_true')
    action.add_argument('--status',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        print(json.dumps(freeze_scientific_plan(),ensure_ascii=False,indent=2));return
    if args.status:
        value=read(REPORT/'pipeline_status.json') if (REPORT/'pipeline_status.json').exists() else {'stage':'not_started'}
        value['process_running']=alive(value.get('pid',0))
        print(json.dumps(value,ensure_ascii=False,indent=2));return
    verify_scientific_plan()
    if args.detach:
        launch=REPORT/'pipeline_launch.json'
        if launch.exists() and alive(read(launch)['pid']):
            raise RuntimeError('The v2 pipeline is already running')
        with (REPORT/'pipeline.log').open('ab') as log:
            worker=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve())],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        value={'pid':worker.pid,'started_KST':now(),'script':str(Path(__file__).resolve()),
            'scientific_plan_identity_sha256':read(REPORT/'scientific_plan.json')['identity_sha256'],
            'survives_disconnect':True}
        write(launch,value);print(json.dumps(value,indent=2));return
    run()

if __name__=='__main__':
    main()
