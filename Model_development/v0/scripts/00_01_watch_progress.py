#!/usr/bin/env python3
"""Read-only terminal viewer for the existing whole-master v0 workflow."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def last_event(path):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 65536))
            lines = stream.read().decode(errors='replace').splitlines()
    except OSError:
        return {}
    for line in reversed(lines):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
    return {}


def process_info(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
        ticks = os.sysconf('SC_CLK_TCK')
        uptime = float(Path('/proc/uptime').read_text().split()[0])
        age = max(.001, uptime - int(fields[19]) / ticks)
        cpu_seconds = (int(fields[11]) + int(fields[12])) / ticks
        return {'pid': int(pid), 'state': fields[0], 'age': age,
                'cpu_seconds': cpu_seconds,
                'rss_mib': int(fields[21]) * os.sysconf('SC_PAGE_SIZE') / 2**20}
    except (OSError, ValueError, TypeError, IndexError):
        return None


def snapshot(previous=None):
    now = time.monotonic()
    state = read_json(ROOT / 'reports/workflow_status.json')
    stage = state.get('stage', 'starting')
    completed = state.get('complete') is True and state.get('status') == 'complete'
    labels = {'gene_prior': '유전자 prior 준비·학습', 'cell_readouts': '전체 세포 표현 준비·생성',
              'disease_training': '진단 분류·대조학습', 'result_report': '결과 보고서'}
    lines = [datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M:%S KST'),
             f"상태: {state.get('status', '상태 파일 대기')} | 단계: {labels.get(stage, stage)}",
             f"감독 상태 갱신: {state.get('updated_at_KST', '-')}"]
    current = process_info(state.get('child_pid'))
    if current:
        cpu = current['cpu_seconds'] / current['age'] * 100
        label = '실행 평균'
        if previous and previous.get('pid') == current['pid']:
            cpu = (current['cpu_seconds'] - previous['cpu_seconds']) / max(.001, now - previous['sample_time']) * 100
            label = '최근 구간'
        current['sample_time'] = now
        lines.append(f"PID {current['pid']} | 프로세스 {current['state']} | CPU {cpu:.1f}% ({label}) | RAM {current['rss_mib'] / 1024:.2f} GiB")
    elif completed:
        lines.append(f"전체 작업 완료: {state.get('finished_at_KST', '-')} | 실행 중인 작업 없음")
    else:
        lines.append('현재 작업 PID 없음: 감독 프로세스의 다음 상태 갱신을 확인하세요.')
    attempts = state.get('stages', [])
    active = next((a for a in reversed(attempts) if a.get('stage') == stage), {})
    logfile = Path(active['log']) if active.get('log') else ROOT / 'logs' / f'{stage}_gpu0_20261126.log'
    lines.append(f'로그: {logfile}')
    event = last_event(logfile)
    if stage == 'gene_prior':
        prior = read_json(ROOT / 'assets/full_master_prior_20261126/prior_status.json')
        lines.append(f"Prior: {prior.get('status', '-')} | 유전자 {prior.get('encoded_genes', 0):,}/{prior.get('gene_count', 0):,} | GNN update {prior.get('completed_updates', 0)}/{prior.get('target_updates', '-')}")
        event = prior.get('latest_losses', event)
    elif stage == 'cell_readouts':
        prepared = ROOT / 'results/prepared_20261126'
        if 'processed_cells' in event:
            done, total = event['processed_cells'], event['total_cells']
            lines.append(f'세포 표현: {done:,}/{total:,} ({100 * done / total:.2f}%)')
        else:
            lines.append('세포 표현 처리량은 아직 미출력입니다. 메타데이터 저장 구간은 원래 로그 출력이 없습니다.')
        for name in ['metadata.tsv.gz', 'donor_splits.tsv', 'readouts.npy.partial', 'readouts.npy']:
            path = prepared / name
            try:
                stat = path.stat()
            except OSError:
                continue
            updated = datetime.fromtimestamp(stat.st_mtime, ZoneInfo('Asia/Seoul')).strftime('%H:%M:%S')
            lines.append(f'  {name}: {stat.st_size / 2**20:,.2f} MiB | 파일 갱신 {updated} KST')
        lines.append('파일 크기는 완료율이 아닙니다. 진단 학습 loss는 다음 단계에서 출력됩니다.')
    if event:
        lines.append('최근 로그 기록: ' + json.dumps(event, ensure_ascii=False))
    if state.get('error'):
        lines.append('오류: ' + str(state['error']))
    lines.append('Ctrl+C: 이 확인 화면을 종료합니다.' if completed else
                 'Ctrl+C: 이 화면만 종료합니다. 실제 작업은 계속됩니다.')
    return '\n'.join(lines), current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='print one snapshot and exit')
    parser.add_argument('--interval', type=float, default=5, help='refresh seconds (1–60)')
    args = parser.parse_args()
    if not 1 <= args.interval <= 60:
        parser.error('--interval must be between 1 and 60')
    previous = None
    try:
        while True:
            output, previous = snapshot(previous)
            if sys.stdout.isatty() and not args.once:
                print('\033[2J\033[H', end='')
            print(output, flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return


if __name__ == '__main__':
    main()
