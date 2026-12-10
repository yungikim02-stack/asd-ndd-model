#!/usr/bin/env python3
"""Observe selected local atlas downloads without downloading or modifying data.

Completion trusts an existing validation receipt only while its source signature
and stat identity still match. This monitor does not rehash large files, send HTTP
requests, restart downloaders, or change QC/model files.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_public_atlases import atomic_json, destination, identity, signature

MANIFESTS = ('selected_full_RNA_20261129.json', 'duan_KO_full_RNA_20261129.json')
MANAGERS = ('download_status_20261129.json', 'duan_KO_download_status_20261129.json')
REPORT_NAME = 'collection_status_20261129'
EXPECTED_FILES = 46


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def timestamp_kst():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def inspect_asset(root, asset, cache=None):
    """Count final files as verified only when the validation receipt matches."""
    path = destination(root, asset['relative_path'])
    expected = asset.get('expected_bytes')
    expected = int(expected) if expected is not None else None
    result = dict(asset_id=asset['id'], dataset=asset['dataset'],
                  relative_path=asset['relative_path'], expected_bytes=expected,
                  status='missing', downloaded_bytes=0, verified_bytes=0,
                  observed_bytes=0, error=None)
    receipt_path = path.with_name(path.name + '.receipt.json')
    partial = path.with_name(path.name + '.partial')
    partial_meta = path.with_name(path.name + '.partial.json')
    try:
        if path.is_file():
            current = identity(path)
            result['observed_bytes'] = current['bytes']
            if not receipt_path.exists():
                result.update(status='unverified_final',
                              downloaded_bytes=min(current['bytes'], expected or current['bytes']))
                return result
            receipt_identity = identity(receipt_path)
            cached = cache.get(str(path)) if cache is not None else None
            if cached and cached['signature'] == signature(asset) and cached['file_identity'] == current and cached['receipt_identity'] == receipt_identity:
                return dict(cached['result'])
            receipt = read_json(receipt_path)
            problems = []
            if receipt.get('status') != 'complete':
                problems.append('receipt status is not complete')
            if receipt.get('asset_signature') != signature(asset):
                problems.append('receipt source signature mismatch')
            if receipt.get('file_identity') != current:
                problems.append('receipt file identity mismatch')
            if receipt.get('bytes') != current['bytes'] or expected is not None and current['bytes'] != expected:
                problems.append('receipt/manifest file size mismatch')
            if not re.fullmatch(r'[0-9a-fA-F]{64}', str(receipt.get('sha256', ''))):
                problems.append('receipt SHA256 missing or invalid')
            if not receipt.get('integrity'):
                problems.append('receipt integrity result missing')
            for key in ('md5', 'sha256'):
                if asset.get(key) and str(receipt.get(key, '')).lower() != asset[key].lower():
                    problems.append(f'receipt {key} differs from manifest')
            if problems:
                result.update(status='receipt_mismatch', error='; '.join(problems))
            else:
                result.update(status='complete', downloaded_bytes=current['bytes'],
                              verified_bytes=current['bytes'])
                if cache is not None:
                    cache[str(path)] = dict(signature=signature(asset), file_identity=current,
                                            receipt_identity=receipt_identity, result=dict(result))
            return result
        if partial.is_file():
            size = partial.stat().st_size
            result['observed_bytes'] = size
            metadata = read_json(partial_meta) if partial_meta.exists() else None
            if not metadata or metadata.get('asset_signature') != signature(asset):
                result.update(status='partial_mismatch', error='partial source signature missing or mismatched')
            elif expected is not None and size > expected:
                result.update(status='partial_mismatch', error='partial exceeds expected size')
            else:
                result.update(status='partial', downloaded_bytes=size)
                if expected is not None and size == expected:
                    result['status'] = 'validation_pending'
        elif receipt_path.exists():
            result.update(status='missing', error='receipt exists but final file is missing')
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        result.update(status='read_error', error=f'{type(exc).__name__}: {exc}')
    return result


def inspect_managers(root):
    managers = []
    for name in MANAGERS:
        path = root / 'reports' / name
        try:
            value = read_json(path)
            pid = int(value['pid'])
            # Check the command as well as process existence to avoid PID reuse.
            try:
                command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            except FileNotFoundError:
                command = ''
            alive = 'download_public_atlases.py' in command and str(root) in command
            errors = [dict(asset_id=key, status=item.get('status'), error=item.get('error'))
                      for key, item in value.get('assets', {}).items()
                      if item.get('status') in ('failed', 'blocked')]
            managers.append(dict(status_file=str(path), pid=pid, alive=alive,
                                 status=value.get('status'), errors=errors))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            managers.append(dict(status_file=str(path), alive=False, error=f'{type(exc).__name__}: {exc}'))
    return managers


def scan_collection(root, *, expected_files=EXPECTED_FILES, cache=None):
    started = time.monotonic()
    root = Path(root).resolve()
    assets, manifests, errors, ids, paths = [], [], [], set(), set()
    for name in MANIFESTS:
        path = root / 'manifests' / name
        try:
            raw = path.read_bytes()
            manifest = json.loads(raw)
            if manifest.get('schema_version') != 1 or Path(manifest['root']).resolve() != root:
                raise ValueError('manifest schema/root mismatch')
            manifests.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                                  asset_count=len(manifest['assets'])))
            for asset in manifest['assets']:
                dest = destination(root, asset['relative_path'])
                signature(asset)  # Validate public URL without requesting it.
                if asset['id'] in ids or str(dest) in paths:
                    raise ValueError('duplicate asset ID or destination')
                ids.add(asset['id']); paths.add(str(dest))
                assets.append(inspect_asset(root, asset, cache))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(dict(path=str(path), error=f'{type(exc).__name__}: {exc}'))
    if len(assets) != expected_files:
        errors.append(dict(error=f'Expected {expected_files} selected files, found {len(assets)}'))
    datasets = {}
    for item in assets:
        group = datasets.setdefault(item['dataset'], dict(planned_files=0, complete_files=0,
                     total_bytes=0, downloaded_bytes=0, verified_bytes=0, states={}))
        group['planned_files'] += 1
        group['complete_files'] += item['status'] == 'complete'
        for key in ('downloaded_bytes', 'verified_bytes'):
            group[key] += item[key]
        group['total_bytes'] += item['expected_bytes'] or 0
        group['states'][item['status']] = group['states'].get(item['status'], 0) + 1
    states = dict(Counter(item['status'] for item in assets))
    complete = not errors and len(manifests) == len(MANIFESTS) and states.get('complete', 0) == expected_files
    managers = inspect_managers(root)
    running_pids = sorted({item['pid'] for item in managers if item.get('alive')})
    return dict(schema_version=1, updated_KST=timestamp_kst(),
                updated_UTC=datetime.now(timezone.utc).isoformat(),
                monitor_pid=os.getpid(), scan_elapsed_seconds=time.monotonic() - started,
                root=str(root), status='complete' if complete else 'running' if running_pids else 'incomplete',
                monitor_status='running', download_execution_status='running' if running_pids else 'not_running',
                expected_files=expected_files, planned_files=len(assets), complete_files=states.get('complete', 0),
                total_bytes=sum(item['expected_bytes'] or 0 for item in assets),
                downloaded_bytes=sum(item['downloaded_bytes'] for item in assets),
                verified_bytes=sum(item['verified_bytes'] for item in assets),
                states=states, manifests=manifests, manifest_errors=errors,
                missing_files=[item['asset_id'] for item in assets if item['status'] == 'missing'],
                error_files=[dict(asset_id=item['asset_id'], error=item['error']) for item in assets if item['error']],
                running_download_pids=running_pids,
                managers=managers, datasets=datasets, assets=assets)


def measure_rate(history, timestamp, current):
    """Retain a bounded monotonic byte history; never invent a stalled-file rate."""
    history = [point for point in history if timestamp - 900 <= point[0] <= timestamp]
    if history and current < history[-1][1]:
        history = []
    history.append([timestamp, current])
    elapsed = timestamp - history[0][0]
    measured = (current - history[0][1]) / elapsed if elapsed >= 120 else None
    rate = measured if measured is not None and measured > 0 else None
    return history, elapsed, rate


def update_rate(report, previous=None, *, timestamp=None):
    timestamp = time.time() if timestamp is None else timestamp
    scope = hashlib.sha256(json.dumps(report['manifests'], sort_keys=True).encode()).hexdigest()
    same_scope = previous and previous.get('scope_signature') == scope
    history = previous.get('rate_history', []) if same_scope else []
    current = report['downloaded_bytes']
    history, elapsed, rate = measure_rate(history, timestamp, current)
    remaining = max(0, report['total_bytes'] - current)
    aggregate_estimate = remaining / rate if rate and remaining else None
    asset_history, per_asset_rates, asset_estimates, unestimated = {}, {}, {}, []
    old_asset_history = previous.get('asset_rate_history', {}) if same_scope else {}
    # A pre-upgrade status has one genuine prior per-file observation, not a
    # recoverable full per-file history. Seed only that one observed point.
    old_assets = {item['asset_id']: item for item in previous.get('assets', [])} if same_scope else {}
    old_timestamp = previous.get('rate_history', [[None]])[-1][0] if same_scope and previous.get('rate_history') else None
    for item in report['assets']:
        key = item['asset_id']
        points = old_asset_history.get(key, [])
        if not points and key in old_assets and old_timestamp is not None:
            points = [[old_timestamp, old_assets[key]['downloaded_bytes']]]
        points, window, asset_rate = measure_rate(points, timestamp, item['downloaded_bytes'])
        asset_history[key] = points
        asset_remaining = max(0, item['expected_bytes'] - item['downloaded_bytes']) if item['expected_bytes'] is not None else None
        estimate = asset_remaining / asset_rate if asset_rate and asset_remaining else None
        per_asset_rates[key] = dict(measured_bytes_per_second=asset_rate,
                                   rate_window_seconds=window, remaining_transfer_bytes=asset_remaining,
                                   estimated_remaining_transfer_seconds=estimate)
        if estimate is not None:
            asset_estimates[key] = estimate
        elif asset_remaining is None or asset_remaining > 0:
            unestimated.append(key)
    bottleneck = max(asset_estimates, key=asset_estimates.get) if asset_estimates else None
    bottleneck_estimate = asset_estimates.get(bottleneck)
    estimates = [value for value in (aggregate_estimate, bottleneck_estimate) if value is not None]
    report.update(scope_signature=scope, rate_history=history,
                  rate_window_seconds=elapsed, measured_bytes_per_second=rate,
                  remaining_transfer_bytes=remaining,
                  aggregate_remaining_transfer_seconds=aggregate_estimate,
                  asset_rate_history=asset_history, per_asset_rates=per_asset_rates,
                  bottleneck_asset_id=bottleneck, bottleneck_remaining_transfer_seconds=bottleneck_estimate,
                  unestimated_remaining_asset_ids=unestimated,
                  estimated_remaining_transfer_seconds=max(estimates) if estimates else None,
                  estimate_note='Maximum of aggregate and known per-file remaining/rate estimates, each from >=120 seconds of monotonic observations. Queued/unmeasured files, validation time and future throttling remain uncertain; not a completion guarantee.')
    return report


def human_bytes(value):
    return f'{value / (1 << 30):.3f} GiB ({value:,} bytes)'


def markdown(report):
    rate = report['measured_bytes_per_second']
    seconds = report['estimated_remaining_transfer_seconds']
    lines = ['# 공개 RNA 아틀라스 수집 현황', '', f"- 갱신: {report['updated_KST']} (KST)",
             f"- 상태: {report['status']} / 검증 완료 **{report['complete_files']}/{report['expected_files']}개**",
             f"- 전체 예정: {human_bytes(report['total_bytes'])}",
             f"- 전송 진행: {human_bytes(report['downloaded_bytes'])}",
             f"- 검증 완료: {human_bytes(report['verified_bytes'])}",
             f"- 실행 중 다운로드 PID: {', '.join(map(str, report['running_download_pids'])) or '없음'}",
             f"- 모니터 PID: {report['monitor_pid']}",
             f"- 모니터 / 다운로드 실행: {report['monitor_status']} / {report['download_execution_status']}",
             f"- 이번 로컬 파일 스캔 소요: {report['scan_elapsed_seconds']:.1f}초",
             f"- 최근 실측 전송 속도: {rate / (1 << 20):.3f} MiB/s" if rate else '- 최근 실측 전송 속도: 산출 불가 (최소 120초 관측 필요 또는 증가 없음)',
             f"- 병목을 반영한 남은 전송시간 추정: {seconds / 3600:.2f}시간" if seconds else '- 남은 전송시간 추정: 산출 불가',
             f"- 가장 느린 잔여 파일 추정: `{report['bottleneck_asset_id']}` ({report['bottleneck_remaining_transfer_seconds'] / 3600:.2f}시간)" if report['bottleneck_asset_id'] else '- 파일별 잔여시간 추정: 아직 충분한 실측 없음',
             f"- 전송률 미확보 잔여 파일: {len(report['unestimated_remaining_asset_ids'])}개 (대기 중인 파일 포함)", '',
             '전송시간은 전체 전송률 추정과 120초 이상 실측한 파일별 잔여시간 중 큰 값을 사용하며 확정 ETA가 아닙니다. '
             '전송률을 확보하지 못한 대기 파일의 실제 소요시간, 검증·압축 무결성 확인 시간과 향후 서버 속도 변화는 알 수 없습니다.', '',
             '완료는 canonical manifest의 source signature와 현재 파일 identity가 검증 receipt에 일치할 때만 인정합니다. '
             '`.partial`은 전송 중이며, 최종 파일에 receipt가 없으면 검증 대기 상태입니다. 파일 재해시·네트워크 요청·다운로더 재시작은 하지 않습니다.', '',
             '| 데이터셋 | 검증 파일 / 예정 | 전송 / 전체 (GiB) | 세부 상태 |',
             '| --- | ---: | ---: | --- |']
    for name, item in sorted(report['datasets'].items()):
        lines.append(f"| {name} | {item['complete_files']} / {item['planned_files']} | "
                     f"{item['downloaded_bytes'] / (1 << 30):.3f} / {item['total_bytes'] / (1 << 30):.3f} | "
                     + ', '.join(f'{key}: {value}' for key, value in sorted(item['states'].items())) + ' |')
    for title, items in [('Manifest 오류', report['manifest_errors']), ('파일 오류', report['error_files'])]:
        lines.extend(['', f'## {title}', ''])
        lines.extend(f"- {item.get('asset_id', item.get('path', 'scope'))}: {item['error']}" for item in items)
        if not items:
            lines.append('없음.')
    lines.extend(['', '## 미완료 파일', ''])
    pending = [item for item in report['assets'] if item['status'] != 'complete']
    lines.extend(f"- `{item['relative_path']}`: {item['status']}; {item['downloaded_bytes']:,} / {item['expected_bytes'] or '?'} bytes" for item in pending)
    if not pending:
        lines.append('없음. 모든 대상 파일의 검증 receipt를 확인했습니다.')
    return '\n'.join(lines) + '\n'


def atomic_text(path, value):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
        stream.write(value); stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--poll-seconds', default=30, type=int)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not 5 <= args.poll_seconds <= 60:
        parser.error('--poll-seconds must be between 5 and 60')
    print(f'{timestamp_kst()} monitor_started PID={os.getpid()} root={args.root}', flush=True)
    root = args.root.resolve()
    reports = root / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    status_path = reports / (REPORT_NAME + '.json')
    with (reports / 'collection_monitor_20261129.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('another collection monitor holds the lock')
        try:
            previous = read_json(status_path)
        except (OSError, ValueError):
            previous = None
        cache = {}
        while True:
            print(f'{timestamp_kst()} scan_started; the next scan waits until this scan finishes', flush=True)
            report = update_rate(scan_collection(root, cache=cache), previous)
            atomic_json(status_path, report)
            atomic_text(reports / (REPORT_NAME + '.md'), markdown(report))
            print(f"{report['updated_KST']} {report['status']} {report['complete_files']}/46 verified; "
                  f"{report['downloaded_bytes']:,}/{report['total_bytes']:,} bytes; "
                  f"download PIDs={report['running_download_pids']}; "
                  f"scan_elapsed={report['scan_elapsed_seconds']:.1f}s", flush=True)
            if report['status'] == 'complete' or args.once:
                return
            previous = report
            time.sleep(args.poll_seconds)


if __name__ == '__main__':
    main()
