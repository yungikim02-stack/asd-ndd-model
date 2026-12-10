#!/usr/bin/env python3
"""Run validation selection, the available v0 reference, and frozen final test."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/diagnostic_checkpoint_reevaluation_gpu1_20261204'
LAUNCHER = ROOT / 'scripts/09_reevaluate_diagnosis_gpu.py'


def status(stage, **facts):
    path = REPORT / 'pipeline_status.json'
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps({'stage': stage, 'pid': os.getpid(),
        'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),
        **facts}, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': 'GPU-00000000-0000-4000-8000-000000000002', 'OMP_DYNAMIC': 'FALSE',
        'MKL_DYNAMIC': 'FALSE', 'PYTHONUNBUFFERED': '1',
        **{name: '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}}
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    stages = [
        ('validation_checkpoint_search', ['--all']),
        ('available_v0_epoch8_reference', ['--epoch', '8', '--arm', 'v0']),
        ('test_after_frozen_validation_selection', ['--test']),
        ('writing_final_report', ['--report']),
    ]
    try:
        for stage, arguments in stages:
            status(stage, complete=False)
            with (REPORT / f'{stage}.log').open('ab') as log:
                process = subprocess.Popen([sys.executable, '-u', str(LAUNCHER), *arguments],
                    cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                status(stage, complete=False, worker_pid=process.pid)
                code = process.wait()
                if code:
                    raise RuntimeError(f'{stage} worker {process.pid} exited {code}')
        selection = json.loads((REPORT / 'selection.json').read_text())
        status('complete', complete=True, selected_epoch=selection['selected_epoch'],
            report=str(REPORT / 'report.md'))
    except BaseException as error:
        status('failed', complete=False, error=repr(error))
        raise


if __name__ == '__main__':
    main()
