#!/usr/bin/env python3
"""Detached component tracking and final report publication; never starts duplicates."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import os
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
AREAS = {'representation': '표현 보존·분포 거리·shift 재현성',
         'ablations': '텍스트·그래프·SupCon 대조실험',
         'biology': 'C3·C4·donor pseudobulk·pathway',
         'external': '외부 SCZ atlas의 고정 모델 평가'}


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def save(path, obj):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def refresh(root=ROOT):
    parent = root / 'reports/additional_validation_20261130'
    parent.mkdir(parents=True, exist_ok=True)
    config = root / 'configs/additional_validation_20261130.json'
    components = {}
    for name in AREAS:
        folder = parent / name
        state = read(folder / 'status.json')
        manifest = read(folder / 'manifest.json')
        if name=='ablations' and manifest.get('complete') is True and not (folder/'component_section.json').exists():
            with (folder/'publication.log').open('a') as log:
                rendered=subprocess.run([str(root.parents[1]/'.envs/gnn/bin/python'),
                    str(root/'scripts/report_full_master_ablations.py')],stdout=log,stderr=subprocess.STDOUT)
            if rendered.returncode:
                state=dict(state,status='failed',stage='report_publication',error='inspect publication.log')
                manifest={}
            else:
                manifest=read(folder/'manifest.json')
        launch = read(folder / 'launch.json')
        pid = state.get('pid', launch.get('pid'))
        alive = bool(pid and Path(f'/proc/{pid}').exists())
        if manifest.get('complete') is True:
            status = 'complete'
        elif state.get('status')=='maintenance':
            status = 'maintenance'
        elif state.get('status') == 'failed' or state.get('stage') == 'failed':
            status = 'needs_attention'
        elif launch and not alive:
            status = 'needs_attention'
        else:
            status = 'running' if alive else 'preparing'
        components[name] = {'status': status, 'pid': pid, 'process_alive': alive,
            'stage': state.get('stage'), 'detail': state, 'manifest': str(folder / 'manifest.json'),
            'report': str(root/'reports/full_master_20261126/report.md')}
    n = sum(c['status'] == 'complete' for c in components.values())
    status = 'complete' if n == 4 else ('needs_attention' if any(c['status'] == 'needs_attention' for c in components.values()) else 'running')
    result = {'status': status, 'complete': n == 4, 'updated_KST': now(), 'completed_components': n,
              'components': components, 'tracker_pid': os.getpid(),
              'protocol': str(config), 'protocol_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
              'physical_gpu': 0, 'original_full_master_workflow_unchanged': True}
    save(parent / 'workflow_status.json', result)
    from publish_validation_in_existing_report import publish
    publish(root, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    parent = ROOT / 'reports/additional_validation_20261130'
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / 'tracker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            value = refresh()
            if args.once or value['complete']:
                print(json.dumps(value, ensure_ascii=False), flush=True)
                break
            time.sleep(30)
