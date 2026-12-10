#!/usr/bin/env python3
"""Read-only view of the four additional-validation workers."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
AREAS = ['representation', 'ablations', 'biology', 'external']


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def snapshot():
    parent = ROOT / 'reports/additional_validation_20261130'
    lines = [datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST')]
    for name in AREAS:
        folder = parent / name
        state = read(folder / 'status.json')
        manifest = read(folder / 'manifest.json')
        complete = manifest.get('complete') is True
        status = 'complete' if complete else state.get('status', state.get('stage', 'preparing'))
        fields = ['stage', 'variant', 'seed', 'update', 'target_updates', 'processed_cells',
                  'total_cells', 'encoded_genes', 'total_genes', 'dataset', 'comparison', 'error']
        detail = ' | '.join(f'{k}={state[k]}' for k in fields if k in state)
        pid = state.get('pid')
        alive = bool(pid and Path(f'/proc/{pid}').exists())
        lines.append(f'{name}: {status} | PID={pid or "-"} | process={"active" if alive else "none"}')
        if detail:
            lines.append('  ' + detail)
    overall = read(parent / 'workflow_status.json')
    if overall:
        lines.append(f"전체: {overall.get('status')} | {overall.get('completed_components', 0)}/4 완료")
    lines += [f'보고서: {ROOT / "reports/full_master_20261126/report.md"}', 'Ctrl+C는 확인 화면만 종료합니다. 작업은 별도 프로세스입니다.']
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    try:
        while True:
            if sys.stdout.isatty() and not args.once:
                print('\033[2J\033[H', end='')
            print(snapshot(), flush=True)
            if args.once:
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
